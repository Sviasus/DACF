"""
Estudio de Factibilidad Operativa y Calidad de Señal (bSQI) en Cohorte Ciega No Etiquetada
Dataset: PhysioNet / Computing in Cardiology Challenge 2013 — Set-B (b01 a b100).

Nota metodológica (Hallazgo H-01):
    CinC 2013 Set-B es una cohorte ciega SIN anotaciones públicas de picos (.fqrs) y
    SIN diagnósticos clínicos de arritmia fetal. En consecuencia, este módulo NO genera
    pseudo-etiquetas clínicas ni calcula métricas supervisadas circulares; evalúa
    exclusivamente:
      1. Cobertura real en disco frente a la cohorte oficial (b01..b100).
      2. Calidad bioeléctrica fetal (bSQI) con bloqueo diagnóstico estricto si bSQI < 0.45.
      3. Auditoría de rechazo materno (separación fBPM vs mBPM y coincidencia de fase mQRS).
      4. Tasa operativa de alertas positivas de IA únicamente sobre trazos limpios (bSQI >= 0.75).
"""

import argparse
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
import wfdb

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
SET_B_DIR = DATA_DIR / "cinc2013_real" / "set-b"
MD_OUTPUT_PATH = PROJECT_ROOT / "SET_B_ETIQUETAS_CLINICAS.md"

COHORTE_OFICIAL_SET_B = 100
BSQI_UMBRAL_APTO = 0.75
BSQI_UMBRAL_MARGINAL = 0.45
UMBRAL_PROXIMIDAD_MATERNA_BPM = 10.0
TOL_FASE_MATERNA_MS = 20.0

if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from fqrs_detector import (  # noqa: E402
    calcular_sqi_senal_fetal,
    detectar_picos_maternos,
    extraer_fqrs_optimo,
)
from feature_extraction import extraer_vector_caracteristicas_completo  # noqa: E402
from pipeline_inference import DiagnosticoArritmiaFetalPipeline  # noqa: E402


def descargar_set_b(max_records=100, set_b_dir=None):
    """
    Verifica la disponibilidad local de los registros del Set-B de CinC Challenge 2013
    (b01 a b100 por defecto) e intenta descargar desde PhysioNet los pares .hea/.dat
    faltantes. Si la descarga falla o no hay conectividad, informa los ausentes sin fallar.
    """
    target_dir = Path(set_b_dir) if set_b_dir is not None else SET_B_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    archivos_faltantes = []
    registros_faltantes = []

    for i in range(1, max_records + 1):
        rec = f"b{i:02d}"
        hea = target_dir / f"{rec}.hea"
        dat = target_dir / f"{rec}.dat"
        if not (hea.exists() and dat.exists()):
            registros_faltantes.append(rec)
            archivos_faltantes.extend([f"set-b/{rec}.hea", f"set-b/{rec}.dat"])

    if not archivos_faltantes:
        print(
            f"[OK] Los {max_records} registros de Set-B (b01 a b{max_records:02d}) "
            f"ya existen en {target_dir}."
        )
        return registros_faltantes

    print(
        f"Intentando descargar {len(registros_faltantes)} registro(s) faltante(s) "
        f"de CinC 2013 Set-B desde PhysioNet: {', '.join(registros_faltantes)}"
    )
    base_dl = target_dir.parent
    try:
        wfdb.dl_files(
            db="challenge-2013",
            dl_dir=str(base_dl),
            files=archivos_faltantes,
        )
        print("[OK] Descarga de registros faltantes de Set-B finalizada.")
    except Exception as exc:
        print(
            f"[AVISO] No se pudieron descargar registros faltantes desde PhysioNet ({exc}). "
            "Se continuará evaluando los registros presentes en disco."
        )

    aun_faltantes = [
        rec
        for rec in registros_faltantes
        if not ((target_dir / f"{rec}.hea").exists() and (target_dir / f"{rec}.dat").exists())
    ]
    return aun_faltantes


def clasificar_estrato_bsqi(bsqi):
    """
    Clasifica la calidad bioeléctrica fetal del registro según umbrales clínicos de bSQI:
      - bSQI >= 0.75         : Apto / Limpio
      - 0.45 <= bSQI < 0.75  : Marginal / Precaución
      - bSQI < 0.45          : Rechazado por ruido (Señal No Concluyente)
    """
    if bsqi >= BSQI_UMBRAL_APTO:
        return "Apto / Limpio"
    if bsqi >= BSQI_UMBRAL_MARGINAL:
        return "Marginal / Precaución"
    return "Rechazado por ruido"


def _calcular_bpm_materno(picos_maternos, fs):
    """Calcula la frecuencia cardíaca materna mediana (bpm) a partir de los picos mQRS."""
    if picos_maternos is None or len(picos_maternos) < 4:
        return np.nan
    rr_m = (np.diff(picos_maternos) / float(fs)) * 1000.0
    rr_m_val = rr_m[(rr_m >= 380.0) & (rr_m <= 1300.0)]
    if len(rr_m_val) < 3:
        return np.nan
    return float(60000.0 / np.median(rr_m_val))


def _calcular_coincidencia_materna(picos_fetales, picos_maternos, fs, tol_ms=TOL_FASE_MATERNA_MS):
    """
    Calcula la fracción [0, 1] de complejos maternos mQRS que coinciden en fase (±tol_ms)
    con algún pico fQRS detectado. Permite auditar fuga o captura residual del ECG materno.
    """
    if (
        picos_fetales is None
        or picos_maternos is None
        or len(picos_fetales) < 5
        or len(picos_maternos) < 5
    ):
        return np.nan

    pf = np.sort(np.asarray(picos_fetales, dtype=int))
    pm = np.asarray(picos_maternos, dtype=int)
    tol = int((tol_ms / 1000.0) * float(fs))
    idx_c = np.searchsorted(pf, pm)
    coinc = 0
    for k, pm_val in enumerate(pm):
        pos = idx_c[k]
        if (pos < len(pf) and abs(pf[pos] - pm_val) <= tol) or (
            pos > 0 and abs(pf[pos - 1] - pm_val) <= tol
        ):
            coinc += 1
    return float(coinc / len(pm))


def _cargar_pipeline_ml(models_dir=None):
    """
    Carga DiagnosticoArritmiaFetalPipeline con fallback seguro cuando los artefactos .pkl
    no existen en disco.
    """
    target_models = Path(models_dir) if models_dir is not None else MODELS_DIR
    try:
        try:
            from sklearn.exceptions import InconsistentVersionWarning
        except ImportError:
            InconsistentVersionWarning = UserWarning

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=InconsistentVersionWarning)
            pipeline = DiagnosticoArritmiaFetalPipeline(models_dir=target_models)
        return pipeline, None
    except FileNotFoundError as exc:
        msg = (
            f"Artefactos ML (.pkl) no encontrados en '{target_models}'. "
            "Se ejecuta modo fallback solo DSP + bSQI + auditoría materna."
        )
        print(f"[AVISO] {msg} ({exc})")
        return None, msg
    except Exception as exc:
        msg = (
            f"No fue posible inicializar DiagnosticoArritmiaFetalPipeline desde "
            f"'{target_models}': {exc}. Se ejecuta modo fallback solo DSP + bSQI."
        )
        print(f"[AVISO] {msg}")
        return None, msg


def evaluar_registro_set_b(rec_name, set_b_dir, pipeline=None):
    """
    Evalúa un registro individual de CinC 2013 Set-B en modo ciego no etiquetado.
    No inventa etiquetas clínicas ni emite veredicto diagnóstico cuando bSQI < 0.45.
    """
    hea_path = set_b_dir / f"{rec_name}.hea"
    dat_path = set_b_dir / f"{rec_name}.dat"

    if not (hea_path.exists() and dat_path.exists()):
        return {
            "Registro": rec_name,
            "Presente_Disco": False,
            "Estado_Disco": "Ausente en disco",
            "Duracion_s": np.nan,
            "Latidos_fQRS": 0,
            "Latidos_mQRS": 0,
            "fBPM": np.nan,
            "mBPM": np.nan,
            "Sep_fBPM_mBPM": np.nan,
            "Coinc_Fase_Materna_pct": np.nan,
            "SDNN": np.nan,
            "RMSSD": np.nan,
            "bSQI": np.nan,
            "bSQI_Sin_Penalizacion": np.nan,
            "Estrato_Calidad": "Ausente en disco",
            "Prob_IA_pct": np.nan,
            "Alerta_IA_Limpio": False,
            "Salida_Operativa_IA": "No evaluable (ausente en disco)",
            "Detalle_Error": f"Faltan archivos locales {rec_name}.hea / {rec_name}.dat",
        }

    try:
        record = wfdb.rdrecord(str(set_b_dir / rec_name))
        sig_4ch = np.asarray(record.p_signal, dtype=np.float64)
        fs = float(record.fs)
        duracion_s = len(sig_4ch) / fs if fs > 0 else np.nan
    except Exception as exc:
        return {
            "Registro": rec_name,
            "Presente_Disco": True,
            "Estado_Disco": "Error de lectura",
            "Duracion_s": np.nan,
            "Latidos_fQRS": 0,
            "Latidos_mQRS": 0,
            "fBPM": np.nan,
            "mBPM": np.nan,
            "Sep_fBPM_mBPM": np.nan,
            "Coinc_Fase_Materna_pct": np.nan,
            "SDNN": np.nan,
            "RMSSD": np.nan,
            "bSQI": 0.0,
            "bSQI_Sin_Penalizacion": 0.0,
            "Estrato_Calidad": "Rechazado por ruido",
            "Prob_IA_pct": np.nan,
            "Alerta_IA_Limpio": False,
            "Salida_Operativa_IA": "Señal No Concluyente (error de lectura)",
            "Detalle_Error": str(exc),
        }

    # 1. Detección materna para auditoría explícita fBPM vs mBPM y coincidencia de fase
    picos_mat, _ = detectar_picos_maternos(sig_4ch, fs=fs, thoracic_ref=None)
    mbpm = _calcular_bpm_materno(picos_mat, fs=fs)

    # 2. Extracción fQRS y evaluación ML vía DiagnosticoArritmiaFetalPipeline (o fallback DSP)
    prob_ia_cruda = np.nan
    umbral_ia = None
    feats = {}
    picos_fqrs = np.array([], dtype=int)
    fecg_aislado = np.array([], dtype=np.float64)

    if pipeline is not None:
        res_pipe = pipeline.diagnosticar(sig_4ch, fs=fs, thoracic_ref=None)
        picos_fqrs = np.asarray(res_pipe.get("picos_fqrs", []), dtype=int)
        fecg_aislado = np.asarray(res_pipe.get("fecg_ica", []), dtype=np.float64)
        if np.isnan(mbpm) and res_pipe.get("bpm_materno", 0.0) > 0:
            mbpm = float(res_pipe["bpm_materno"])
        if "error" not in res_pipe:
            feats = res_pipe.get("metricas_fhrv", {}) or {}
            prob_ia_cruda = float(res_pipe.get("probabilidad_arritmia", np.nan))
            umbral_ia = float(res_pipe.get("umbral_usado", pipeline.umbral_decision))
    else:
        picos_fqrs, fecg_aislado, _, _, _ = extraer_fqrs_optimo(
            sig_4ch, fs=fs, return_intermediates=True, thoracic_ref=None
        )
        if len(picos_fqrs) >= 10:
            feats = extraer_vector_caracteristicas_completo(picos_fqrs, fs=fs)

    # 3. Calidad bSQI considerando frecuencia y fase materna
    if len(picos_fqrs) >= 8 and len(fecg_aislado) > 0:
        mbpm_arg = None if np.isnan(mbpm) else float(mbpm)
        score_bsqi, sqi_base = calcular_sqi_senal_fetal(
            fecg_aislado,
            picos_fqrs,
            fs=fs,
            bpm_materno=mbpm_arg,
            picos_maternos=picos_mat,
        )
        bsqi_val = float(np.clip(score_bsqi, 0.0, 1.0))
        bsqi_base_val = float(np.clip(sqi_base, 0.0, 1.0))
    else:
        bsqi_val = 0.0
        bsqi_base_val = 0.0

    estrato = clasificar_estrato_bsqi(bsqi_val)

    fbpm = float(feats.get("BPM_mean", np.nan)) if feats else np.nan
    if fbpm == 0.0:
        fbpm = np.nan
    sdnn = float(feats.get("SDNN", np.nan)) if feats else np.nan
    rmssd = float(feats.get("RMSSD", np.nan)) if feats else np.nan

    sep_bpm = (
        float(abs(fbpm - mbpm))
        if (not np.isnan(fbpm) and not np.isnan(mbpm))
        else np.nan
    )
    coinc_mat = _calcular_coincidencia_materna(picos_fqrs, picos_mat, fs=fs)
    coinc_mat_pct = float(coinc_mat * 100.0) if not np.isnan(coinc_mat) else np.nan

    # 4. Guardia clínica estricta: bloquear veredicto diagnóstico cuando bSQI < 0.45
    prob_reportada = np.nan
    alerta_limpio = False

    if estrato == "Rechazado por ruido":
        salida_ia = "Señal No Concluyente (sin veredicto)"
    elif pipeline is None or np.isnan(prob_ia_cruda) or umbral_ia is None:
        salida_ia = "N/D (modelo .pkl ausente)"
    elif estrato == "Marginal / Precaución":
        prob_reportada = prob_ia_cruda
        salida_ia = "Precaución — bSQI marginal (sin veredicto autónomo)"
    else:
        # Estrato Apto / Limpio (bSQI >= 0.75)
        prob_reportada = prob_ia_cruda
        umbral_pct = umbral_ia * 100.0
        if prob_ia_cruda >= umbral_pct:
            alerta_limpio = True
            salida_ia = "Alerta Positiva IA (revisión clínica)"
        else:
            salida_ia = "Sin Alerta IA (perfil basal)"

    return {
        "Registro": rec_name,
        "Presente_Disco": True,
        "Estado_Disco": "Presente",
        "Duracion_s": duracion_s,
        "Latidos_fQRS": int(len(picos_fqrs)),
        "Latidos_mQRS": int(len(picos_mat)),
        "fBPM": fbpm,
        "mBPM": mbpm,
        "Sep_fBPM_mBPM": sep_bpm,
        "Coinc_Fase_Materna_pct": coinc_mat_pct,
        "SDNN": sdnn,
        "RMSSD": rmssd,
        "bSQI": bsqi_val,
        "bSQI_Sin_Penalizacion": bsqi_base_val,
        "Estrato_Calidad": estrato,
        "Prob_IA_pct": prob_reportada,
        "Alerta_IA_Limpio": alerta_limpio,
        "Salida_Operativa_IA": salida_ia,
        "Detalle_Error": "",
    }


def _fmt_num(val, decimales=1, sufijo=""):
    if val is None or (isinstance(val, (float, np.floating)) and np.isnan(val)):
        return "—"
    return f"{float(val):.{decimales}f}{sufijo}"


def _describir_serie(serie):
    s = pd.to_numeric(serie, errors="coerce").dropna()
    if len(s) == 0:
        return {"n": 0, "media": np.nan, "std": np.nan, "mediana": np.nan, "p25": np.nan, "p75": np.nan, "min": np.nan, "max": np.nan}
    return {
        "n": int(len(s)),
        "media": float(s.mean()),
        "std": float(s.std(ddof=1)) if len(s) > 1 else 0.0,
        "mediana": float(s.median()),
        "p25": float(s.quantile(0.25)),
        "p75": float(s.quantile(0.75)),
        "min": float(s.min()),
        "max": float(s.max()),
    }


def generar_reporte_markdown(
    df_res,
    md_output_path,
    max_records=100,
    set_b_dir=None,
    pipeline=None,
    fallback_msg=None,
):
    """
    Genera el informe técnico SET_B_ETIQUETAS_CLINICAS.md como Estudio de Factibilidad
    Operativa y Calidad bSQI en Cohorte Ciega No Etiquetada (sin validación circular).
    """
    output_path = Path(md_output_path)

    df_presentes = df_res[df_res["Presente_Disco"]].copy()
    df_ausentes = df_res[~df_res["Presente_Disco"]].copy()

    n_oficial = int(max_records)
    n_presentes = int(len(df_presentes))
    n_ausentes = int(len(df_ausentes))
    lista_ausentes = df_ausentes["Registro"].tolist()

    df_aptos = df_presentes[df_presentes["Estrato_Calidad"] == "Apto / Limpio"]
    df_marginales = df_presentes[df_presentes["Estrato_Calidad"] == "Marginal / Precaución"]
    df_rechazados = df_presentes[df_presentes["Estrato_Calidad"] == "Rechazado por ruido"]

    n_aptos = int(len(df_aptos))
    n_marginales = int(len(df_marginales))
    n_rechazados = int(len(df_rechazados))

    pct_aptos = (n_aptos / n_presentes * 100.0) if n_presentes > 0 else 0.0
    pct_marginales = (n_marginales / n_presentes * 100.0) if n_presentes > 0 else 0.0
    pct_rechazados = (n_rechazados / n_presentes * 100.0) if n_presentes > 0 else 0.0

    stats_bsqi = _describir_serie(df_presentes["bSQI"])
    stats_fbpm_all = _describir_serie(df_presentes["fBPM"])
    stats_mbpm_all = _describir_serie(df_presentes["mBPM"])
    stats_sep_all = _describir_serie(df_presentes["Sep_fBPM_mBPM"])
    stats_coinc_all = _describir_serie(df_presentes["Coinc_Fase_Materna_pct"])

    stats_fbpm_aptos = _describir_serie(df_aptos["fBPM"])
    stats_mbpm_aptos = _describir_serie(df_aptos["mBPM"])
    stats_sep_aptos = _describir_serie(df_aptos["Sep_fBPM_mBPM"])
    stats_coinc_aptos = _describir_serie(df_aptos["Coinc_Fase_Materna_pct"])

    n_cerca_mat_all = int((df_presentes["Sep_fBPM_mBPM"] < UMBRAL_PROXIMIDAD_MATERNA_BPM).sum())
    n_cerca_mat_aptos = int((df_aptos["Sep_fBPM_mBPM"] < UMBRAL_PROXIMIDAD_MATERNA_BPM).sum())
    n_coinc_alta_all = int((df_presentes["Coinc_Fase_Materna_pct"] > 35.0).sum())
    n_coinc_alta_aptos = int((df_aptos["Coinc_Fase_Materna_pct"] > 35.0).sum())

    modelo_activo = pipeline is not None
    umbral_ia = float(pipeline.umbral_decision) if modelo_activo else None
    modelo_cls = type(pipeline.modelo).__name__ if modelo_activo else "No cargado (fallback DSP)"

    n_alertas_limpios = int(df_aptos["Alerta_IA_Limpio"].sum()) if modelo_activo else 0
    tasa_alertas_limpios = (
        (n_alertas_limpios / n_aptos * 100.0) if (modelo_activo and n_aptos > 0) else np.nan
    )
    df_alertas_limpios = df_aptos[df_aptos["Alerta_IA_Limpio"]] if modelo_activo else df_aptos.iloc[0:0]
    n_alertas_gt160 = int((df_alertas_limpios["fBPM"] > 160.0).sum()) if len(df_alertas_limpios) > 0 else 0
    n_alertas_lt110 = int((df_alertas_limpios["fBPM"] < 110.0).sum()) if len(df_alertas_limpios) > 0 else 0
    n_alertas_110_160 = int(
        ((df_alertas_limpios["fBPM"] >= 110.0) & (df_alertas_limpios["fBPM"] <= 160.0)).sum()
    ) if len(df_alertas_limpios) > 0 else 0

    fecha_gen = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ausentes_txt = ", ".join(f"`{r}`" for r in lista_ausentes) if lista_ausentes else "Ninguno"

    with open(output_path, "w", encoding="utf-8") as f_md:
        f_md.write(
            "# Estudio de Factibilidad Operativa y Calidad bSQI en Cohorte Ciega No Etiquetada "
            "(CinC 2013 Set-B)\n\n"
        )
        f_md.write("**Proyecto:** Detección No Invasiva de Arritmias Cardíacas Fetales (ni-fECG & fHRV)  \n")
        f_md.write(
            f"**Cohorte Oficial Auditada:** PhysioNet / Computing in Cardiology Challenge 2013 "
            f"Set-B (`b01` a `b{n_oficial:02d}`, {n_oficial} registros abdominales de 4 canales, 1000 Hz, 60 s)  \n"
        )
        f_md.write("**Módulo Generador:** `src/procesar_set_b.py` (Resolución Hallazgo H-01)  \n")
        f_md.write(f"**Fecha de Generación:** {fecha_gen}  \n\n")

        f_md.write("> **DESCARGO METODOLÓGICO EXPLÍCITO (COHORTE CIEGA SIN ETIQUETAS CLÍNICAS):**  \n")
        f_md.write(
            "> PhysioNet Computing in Cardiology Challenge 2013 **Set-B NO posee diagnósticos clínicos "
            "de arritmia fetal ni archivos públicos de anotaciones `.fqrs`**. Por rigor científico, "
            "este estudio **NO** genera pseudo-etiquetas médicas a partir de reglas sobre los picos "
            "detectados ni reporta exactitud, sensibilidad, especificidad o concordancia circular. "
            "Su objetivo exclusivo es auditar la factibilidad operativa del motor DSP (TS-SVD + FastICA "
            "+ Pan-Tompkins fetal), la calidad bioeléctrica (`bSQI`), el rechazo efectivo del pulso "
            "materno (`fBPM` vs `mBPM`) y la tasa operativa de alertas positivas de IA únicamente "
            "sobre trazos limpios (`bSQI >= 0.75`).\n\n"
        )

        f_md.write("---\n\n")
        f_md.write("## 1. Cobertura de Disco vs Cohorte Oficial (`b01`–`b100`)\n\n")
        f_md.write("| Indicador de Cobertura | Cantidad | Porcentaje sobre Cohorte Oficial | Detalle |\n")
        f_md.write("| :--- | :---: | :---: | :--- |\n")
        f_md.write(
            f"| **Cohorte oficial esperada (CinC 2013 Set-B)** | {n_oficial} | 100.0% | "
            f"`b01` a `b{n_oficial:02d}` (4 derivaciones abdominales sin canal torácico) |\n"
        )
        f_md.write(
            f"| **Registros presentes en disco y procesados** | **{n_presentes}** | "
            f"**{(n_presentes / n_oficial * 100.0) if n_oficial else 0.0:.1f}%** | "
            "Pares `.hea` + `.dat` verificados localmente |\n"
        )
        f_md.write(
            f"| **Registros ausentes en disco** | **{n_ausentes}** | "
            f"**{(n_ausentes / n_oficial * 100.0) if n_oficial else 0.0:.1f}%** | "
            f"{ausentes_txt} (registrado explícitamente sin omitir ni fallar) |\n\n"
        )

        f_md.write("---\n\n")
        f_md.write("## 2. Distribución de Calidad de Señal Bioeléctrica (`bSQI`)\n\n")
        f_md.write(
            "Cada registro presente en disco se evalúa con `extraer_fqrs_optimo()`, "
            "`detectar_picos_maternos()` y `calcular_sqi_senal_fetal()` (incorporando rechazo de "
            "frecuencia y sincronía de fase materna) y se estratifica bajo el protocolo clínico de "
            "guardia de calidad:\n\n"
        )
        f_md.write(
            "| Estrato de Calidad bSQI | Regla Clínica | Registros | % sobre Presentes "
            f"(N={n_presentes}) | % sobre Cohorte Oficial (N={n_oficial}) | Política de Decisión IA |\n"
        )
        f_md.write("| :--- | :---: | :---: | :---: | :---: | :--- |\n")
        f_md.write(
            f"| **Apto / Limpio** | `bSQI >= {BSQI_UMBRAL_APTO:.2f}` | **{n_aptos}** | "
            f"**{pct_aptos:.1f}%** | {(n_aptos / n_oficial * 100.0) if n_oficial else 0.0:.1f}% | "
            "Habilitado para tasa operativa de alertas IA |\n"
        )
        f_md.write(
            f"| **Marginal / Precaución** | `{BSQI_UMBRAL_MARGINAL:.2f} <= bSQI < {BSQI_UMBRAL_APTO:.2f}` | "
            f"**{n_marginales}** | **{pct_marginales:.1f}%** | "
            f"{(n_marginales / n_oficial * 100.0) if n_oficial else 0.0:.1f}% | "
            "Señal con precaución; excluido de la tasa limpia y sin veredicto autónomo |\n"
        )
        f_md.write(
            f"| **Rechazado por ruido (Señal No Concluyente)** | `bSQI < {BSQI_UMBRAL_MARGINAL:.2f}` | "
            f"**{n_rechazados}** | **{pct_rechazados:.1f}%** | "
            f"{(n_rechazados / n_oficial * 100.0) if n_oficial else 0.0:.1f}% | "
            "**Bloqueado** — NO se emite veredicto diagnóstico de arritmia |\n\n"
        )

        f_md.write(
            f"- **Resumen `bSQI` (N={stats_bsqi['n']} presentes):** "
            f"Mediana = **{_fmt_num(stats_bsqi['mediana'], 3)}** "
            f"(IQR: {_fmt_num(stats_bsqi['p25'], 3)} – {_fmt_num(stats_bsqi['p75'], 3)}), "
            f"Media ± DE = {_fmt_num(stats_bsqi['media'], 3)} ± {_fmt_num(stats_bsqi['std'], 3)}, "
            f"Rango = [{_fmt_num(stats_bsqi['min'], 3)}, {_fmt_num(stats_bsqi['max'], 3)}].\n\n"
        )

        f_md.write("---\n\n")
        f_md.write("## 3. Auditoría de Rechazo Materno (`fBPM` vs `mBPM`)\n\n")
        f_md.write(
            "Para verificar que el motor TS-SVD + FastICA no captura el pulso cardíaco materno "
            "(error sistémico observado en la versión obsoleta del reporte), se compara la frecuencia "
            "fetal extraída (`fBPM`) frente a la frecuencia materna de referencia (`mBPM`) y la "
            f"coincidencia temporal de picos dentro de ±{TOL_FASE_MATERNA_MS:.0f} ms:\n\n"
        )
        f_md.write(
            "| Métrica de Separación Materno-Fetal | Todos los Presentes "
            f"(N={n_presentes}) | Trazos Aptos / Limpios (`bSQI >= 0.75`, N={n_aptos}) |\n"
        )
        f_md.write("| :--- | :---: | :---: |\n")
        f_md.write(
            f"| **fBPM — Mediana (IQR)** | {_fmt_num(stats_fbpm_all['mediana'], 1, ' bpm')} "
            f"({_fmt_num(stats_fbpm_all['p25'], 1)}–{_fmt_num(stats_fbpm_all['p75'], 1)}) | "
            f"{_fmt_num(stats_fbpm_aptos['mediana'], 1, ' bpm')} "
            f"({_fmt_num(stats_fbpm_aptos['p25'], 1)}–{_fmt_num(stats_fbpm_aptos['p75'], 1)}) |\n"
        )
        f_md.write(
            f"| **fBPM — Media ± DE [Mín, Máx]** | {_fmt_num(stats_fbpm_all['media'], 1)} ± "
            f"{_fmt_num(stats_fbpm_all['std'], 1)} [{_fmt_num(stats_fbpm_all['min'], 1)}, "
            f"{_fmt_num(stats_fbpm_all['max'], 1)}] | {_fmt_num(stats_fbpm_aptos['media'], 1)} ± "
            f"{_fmt_num(stats_fbpm_aptos['std'], 1)} [{_fmt_num(stats_fbpm_aptos['min'], 1)}, "
            f"{_fmt_num(stats_fbpm_aptos['max'], 1)}] |\n"
        )
        f_md.write(
            f"| **mBPM — Mediana (IQR)** | {_fmt_num(stats_mbpm_all['mediana'], 1, ' bpm')} "
            f"({_fmt_num(stats_mbpm_all['p25'], 1)}–{_fmt_num(stats_mbpm_all['p75'], 1)}) | "
            f"{_fmt_num(stats_mbpm_aptos['mediana'], 1, ' bpm')} "
            f"({_fmt_num(stats_mbpm_aptos['p25'], 1)}–{_fmt_num(stats_mbpm_aptos['p75'], 1)}) |\n"
        )
        f_md.write(
            f"| **Separación `abs(fBPM - mBPM)` — Mediana [Mín, Máx]** | "
            f"**{_fmt_num(stats_sep_all['mediana'], 1, ' bpm')}** "
            f"[{_fmt_num(stats_sep_all['min'], 1)}, {_fmt_num(stats_sep_all['max'], 1)}] | "
            f"**{_fmt_num(stats_sep_aptos['mediana'], 1, ' bpm')}** "
            f"[{_fmt_num(stats_sep_aptos['min'], 1)}, {_fmt_num(stats_sep_aptos['max'], 1)}] |\n"
        )
        f_md.write(
            f"| **Registros con proximidad materna (`abs(fBPM - mBPM) < {UMBRAL_PROXIMIDAD_MATERNA_BPM:.0f} bpm`)** | "
            f"**{n_cerca_mat_all} / {n_presentes}** | **{n_cerca_mat_aptos} / {n_aptos}** |\n"
        )
        f_md.write(
            f"| **Coincidencia de fase mQRS (±{TOL_FASE_MATERNA_MS:.0f} ms) — Mediana** | "
            f"{_fmt_num(stats_coinc_all['mediana'], 1, '%')} "
            f"(>35%: {n_coinc_alta_all}/{n_presentes}) | "
            f"{_fmt_num(stats_coinc_aptos['mediana'], 1, '%')} "
            f"(>35%: {n_coinc_alta_aptos}/{n_aptos}) |\n\n"
        )

        f_md.write("---\n\n")
        f_md.write("## 4. Tasa Operativa de Alertas Positivas de IA en Trazos Limpios (`bSQI >= 0.75`)\n\n")

        if modelo_activo:
            f_md.write(
                f"- **Pipeline de Inferencia Activo:** `DiagnosticoArritmiaFetalPipeline` "
                f"(`{modelo_cls}`, umbral de decisión leído de `models/decision_threshold.pkl`: "
                f"**{umbral_ia:.3f}** / **{umbral_ia * 100.0:.1f}%**).\n"
            )
            f_md.write(
                f"- **Trazos Aptos / Limpios Evaluados (`bSQI >= 0.75`):** **{n_aptos}** de {n_presentes} "
                f"registros presentes en disco ({pct_aptos:.1f}%).\n"
            )
            f_md.write(
                f"- **Tasa de Alertas Positivas IA en Trazos Limpios:** "
                f"**{n_alertas_limpios} / {n_aptos} ({_fmt_num(tasa_alertas_limpios, 1, '%')})**.\n"
            )
            f_md.write(
                f"- **Caracterización descriptiva de las {n_alertas_limpios} alertas en trazos limpios "
                "(sin constituir diagnóstico confirmado ni etiqueta de verdad):** "
                f"{n_alertas_gt160} con `fBPM > 160 bpm`, "
                f"{n_alertas_lt110} con `fBPM < 110 bpm`, y "
                f"{n_alertas_110_160} en banda normocárdica `110–160 bpm`.\n"
            )
            f_md.write(
                f"- **Guardia de Seguridad Clínica:** Los **{n_rechazados}** trazos con `bSQI < 0.45` "
                "fueron bloqueados estrictamente como **Señal No Concluyente** (0 veredictos diagnósticos "
                f"emitidos), y los **{n_marginales}** trazos marginales (`0.45 <= bSQI < 0.75`) "
                "permanecen segregados con etiqueta de precaución.\n\n"
            )
        else:
            f_md.write(
                f"- **Modo Fallback Activo (sin inferencia IA):** {fallback_msg}\n"
            )
            f_md.write(
                f"- Los **{n_aptos}** trazos limpios (`bSQI >= 0.75`) quedan auditados a nivel DSP, "
                "calidad `bSQI` y separación materno-fetal; ejecute `src/model_trainer.py` para "
                "habilitar la tasa operativa de alertas IA.\n\n"
            )

        f_md.write("---\n\n")
        f_md.write(f"## 5. Detalle Registro a Registro de la Cohorte Oficial (`b01` a `b{n_oficial:02d}`)\n\n")
        f_md.write(
            "| Registro | Estado Disco | Latidos fQRS | fBPM (bpm) | mBPM (bpm) | "
            "ΔBPM (f−m) | SDNN (ms) | bSQI | Estrato Calidad | Prob. IA (%) | Salida Operativa IA |\n"
        )
        f_md.write("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :--- |\n")

        for _, r in df_res.iterrows():
            if not r["Presente_Disco"]:
                f_md.write(
                    f"| **`{r['Registro']}`** | Ausente en disco | — | — | — | — | — | — | "
                    "Ausente en disco | — | No evaluable (ausente en disco) |\n"
                )
                continue

            if r["Estrato_Calidad"] == "Rechazado por ruido":
                prob_str = "— (Bloqueado)"
            elif pd.isna(r["Prob_IA_pct"]):
                prob_str = "N/D"
            else:
                prob_str = f"**{r['Prob_IA_pct']:.1f}%**"

            f_md.write(
                f"| **`{r['Registro']}`** | {r['Estado_Disco']} | {int(r['Latidos_fQRS'])} | "
                f"{_fmt_num(r['fBPM'], 1)} | {_fmt_num(r['mBPM'], 1)} | "
                f"{_fmt_num(r['Sep_fBPM_mBPM'], 1)} | {_fmt_num(r['SDNN'], 1)} | "
                f"{_fmt_num(r['bSQI'], 3)} | {r['Estrato_Calidad']} | {prob_str} | "
                f"{r['Salida_Operativa_IA']} |\n"
            )

        f_md.write("\n---\n\n")
        f_md.write(
            "*Estudio de factibilidad operativa generado automáticamente por `src/procesar_set_b.py` "
            "(CinC 2013 Set-B, cohorte ciega no etiquetada — sin validación circular).*  \n"
        )

    print(f"[OK] Reporte de factibilidad operativa generado en: {output_path}")


def procesar_y_generar_reporte(
    max_records=100,
    set_b_dir=None,
    models_dir=None,
    md_output_path=None,
    descargar_faltantes=False,
):
    """
    Ejecuta el Estudio de Factibilidad Operativa y Calidad bSQI sobre CinC 2013 Set-B
    (b01 a b{max_records:02d}) y regenera SET_B_ETIQUETAS_CLINICAS.md.
    """
    target_set_b = Path(set_b_dir) if set_b_dir is not None else SET_B_DIR
    target_md = Path(md_output_path) if md_output_path is not None else MD_OUTPUT_PATH

    if descargar_faltantes:
        descargar_set_b(max_records=max_records, set_b_dir=target_set_b)

    pipeline, fallback_msg = _cargar_pipeline_ml(models_dir=models_dir)

    print(
        f"\nEvaluando cohorte ciega CinC 2013 Set-B (b01 a b{max_records:02d}) "
        f"desde: {target_set_b}"
    )

    filas_resultados = []
    for i in tqdm(range(1, max_records + 1), desc="Factibilidad Set-B"):
        rec_name = f"b{i:02d}"
        fila = evaluar_registro_set_b(rec_name, set_b_dir=target_set_b, pipeline=pipeline)
        filas_resultados.append(fila)

    df_res = pd.DataFrame(filas_resultados)

    df_presentes = df_res[df_res["Presente_Disco"]]
    df_ausentes = df_res[~df_res["Presente_Disco"]]
    n_presentes = len(df_presentes)
    n_ausentes = len(df_ausentes)

    n_aptos = int((df_presentes["Estrato_Calidad"] == "Apto / Limpio").sum())
    n_marginales = int((df_presentes["Estrato_Calidad"] == "Marginal / Precaución").sum())
    n_rechazados = int((df_presentes["Estrato_Calidad"] == "Rechazado por ruido").sum())
    n_cerca_mat = int((df_presentes["Sep_fBPM_mBPM"] < UMBRAL_PROXIMIDAD_MATERNA_BPM).sum())
    n_alertas_limpios = int(df_presentes["Alerta_IA_Limpio"].sum()) if pipeline is not None else 0

    pct_aptos = (n_aptos / n_presentes * 100.0) if n_presentes > 0 else 0.0
    pct_marginales = (n_marginales / n_presentes * 100.0) if n_presentes > 0 else 0.0
    pct_rechazados = (n_rechazados / n_presentes * 100.0) if n_presentes > 0 else 0.0

    print("\n================================================================")
    print(" ESTUDIO DE FACTIBILIDAD OPERATIVA Y CALIDAD bSQI (SET-B CIEGO) ")
    print("================================================================")
    print(f"Cohorte Oficial Esperada         : {max_records} (b01..b{max_records:02d})")
    print(f"Presentes en Disco               : {n_presentes} / {max_records}")
    if n_ausentes > 0:
        print(f"Ausentes en Disco                : {n_ausentes} ({', '.join(df_ausentes['Registro'].tolist())})")
    else:
        print("Ausentes en Disco                : 0")
    print(f"Apto / Limpio (bSQI >= 0.75)     : {n_aptos} / {n_presentes} ({pct_aptos:.1f}%)")
    print(f"Marginal (0.45 <= bSQI < 0.75)   : {n_marginales} / {n_presentes} ({pct_marginales:.1f}%)")
    print(f"Rechazado por ruido (bSQI < 0.45): {n_rechazados} / {n_presentes} ({pct_rechazados:.1f}%)")
    print(f"Proximidad materna (<10 bpm)     : {n_cerca_mat} / {n_presentes}")
    if pipeline is not None:
        tasa_pos = (n_alertas_limpios / n_aptos * 100.0) if n_aptos > 0 else 0.0
        print(
            f"Alertas Positivas IA (bSQI>=0.75): {n_alertas_limpios} / {n_aptos} "
            f"({tasa_pos:.1f}%) [umbral={pipeline.umbral_decision:.3f}]"
        )
    else:
        print("Alertas Positivas IA             : N/D (modo fallback sin .pkl)")
    print("================================================================")

    generar_reporte_markdown(
        df_res=df_res,
        md_output_path=target_md,
        max_records=max_records,
        set_b_dir=target_set_b,
        pipeline=pipeline,
        fallback_msg=fallback_msg,
    )
    return df_res


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Estudio de Factibilidad Operativa y Calidad bSQI en CinC 2013 Set-B "
            "(cohorte ciega no etiquetada b01..b100)."
        )
    )
    parser.add_argument(
        "--set-b-dir",
        type=Path,
        default=SET_B_DIR,
        help="Directorio local con archivos .dat/.hea de CinC 2013 Set-B.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=MODELS_DIR,
        help="Directorio con los artefactos serializados (.pkl) del modelo.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=MD_OUTPUT_PATH,
        help="Ruta de salida para el reporte Markdown (por defecto SET_B_ETIQUETAS_CLINICAS.md).",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=COHORTE_OFICIAL_SET_B,
        help="Cantidad de registros oficiales a evaluar (por defecto 100: b01..b100).",
    )
    parser.add_argument(
        "--descargar",
        action="store_true",
        help="Intentar descargar registros faltantes desde PhysioNet antes de evaluar.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    procesar_y_generar_reporte(
        max_records=args.max_records,
        set_b_dir=args.set_b_dir,
        models_dir=args.models_dir,
        md_output_path=args.output,
        descargar_faltantes=args.descargar,
    )
