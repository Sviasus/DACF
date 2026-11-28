import hashlib
import importlib
import os
import sys
import tempfile
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import wfdb

shap: Any = None
try:
    shap = importlib.import_module("shap")
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

# Configuración de rutas internas
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(CURRENT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

try:
    from src.data_loader import _remuestrear_polifasico  # type: ignore
    from src.pipeline_inference import (  # type: ignore
        DiagnosticoArritmiaFetalPipeline,
        UMBRAL_BSQI_BLOQUEO,
        UMBRAL_BSQI_OPTIMO,
        VEREDICTO_NO_CONCLUYENTE,
        clasificar_calidad_bsqi,
    )
except ImportError:
    from data_loader import _remuestrear_polifasico  # type: ignore
    from pipeline_inference import (  # type: ignore
        DiagnosticoArritmiaFetalPipeline,
        UMBRAL_BSQI_BLOQUEO,
        UMBRAL_BSQI_OPTIMO,
        VEREDICTO_NO_CONCLUYENTE,
        clasificar_calidad_bsqi,
    )


ESTILOS_CSS_APP = """
    <style>
        html, body, [class*="css"] { 
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; 
        }
        .metric-card {
            background-color: #1e293b;
            border: 1px solid #334155;
            border-radius: 10px;
            padding: 16px;
            text-align: center;
            margin-bottom: 10px;
        }
        .metric-title {
            color: #94a3b8;
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 4px;
        }
        .metric-value {
            color: #f8fafc;
            font-size: 1.6rem;
            font-weight: 700;
        }
        .status-box-normal {
            background-color: rgba(16, 185, 129, 0.15);
            border: 1px solid #10b981;
            border-radius: 10px;
            padding: 16px;
            color: #34d399;
            font-size: 1.25rem;
            font-weight: 700;
            text-align: center;
        }
        .status-box-warning {
            background-color: rgba(245, 158, 11, 0.15);
            border: 1px solid #f59e0b;
            border-radius: 10px;
            padding: 16px;
            color: #fbbf24;
            font-size: 1.25rem;
            font-weight: 700;
            text-align: center;
        }
        .status-box-alert {
            background-color: rgba(239, 68, 68, 0.15);
            border: 1px solid #ef4444;
            border-radius: 10px;
            padding: 16px;
            color: #f87171;
            font-size: 1.25rem;
            font-weight: 700;
            text-align: center;
        }
        .status-box-inconclusive {
            background-color: rgba(100, 116, 139, 0.22);
            border: 1px solid #94a3b8;
            border-radius: 10px;
            padding: 16px;
            color: #cbd5e1;
            font-size: 1.15rem;
            font-weight: 700;
            text-align: center;
        }
        .oof-audit-box {
            background-color: rgba(56, 189, 248, 0.10);
            border: 1px solid #0284c7;
            border-radius: 10px;
            padding: 14px 16px;
            margin-top: 8px;
            margin-bottom: 12px;
        }
    </style>
"""


MODELS_DIR = os.path.join(CURRENT_DIR, "models")
DATA_DIR = os.path.join(CURRENT_DIR, "data")
DATASET_FEATURES_PATH = os.path.join(DATA_DIR, "dataset_features.csv")
OOF_AUDIT_PATH = os.path.join(DATA_DIR, "oof_audit_predictions.csv")


# ----------------- CARGA DE PIPELINE Y AUDITORÍA OOF -----------------
@st.cache_resource
def cargar_pipeline_inferencia() -> Optional[DiagnosticoArritmiaFetalPipeline]:
    """
    Inicializa y cachea `DiagnosticoArritmiaFetalPipeline` desde `models/`.
    Si los artefactos serializados fallan al cargarse, intenta sincronizarlos
    entrenando desde `data/dataset_features.csv`.
    """
    try:
        return DiagnosticoArritmiaFetalPipeline(models_dir=MODELS_DIR)
    except Exception as err_load:
        try:
            try:
                from src.model_trainer import cargar_dataset, entrenar_modelo_calibrado  # type: ignore
            except ImportError:
                from model_trainer import cargar_dataset, entrenar_modelo_calibrado  # type: ignore

            if os.path.exists(DATASET_FEATURES_PATH):
                X, y, groups, features, df_tr = cargar_dataset(DATASET_FEATURES_PATH)
                mod, scl, fts, thr = entrenar_modelo_calibrado(X, y, groups, features, df_train=df_tr)
                return DiagnosticoArritmiaFetalPipeline(
                    models_dir=MODELS_DIR,
                    modelo=mod,
                    scaler=scl,
                    feature_names=fts,
                    umbral_decision=float(thr),
                )
            st.error(f"Error cargando modelos de inferencia: {err_load}")
            return None
        except Exception as err_train:
            st.error(f"Error cargando o sincronizando modelos: {err_load} | {err_train}")
            return None


@st.cache_data(show_spinner=False)
def cargar_auditoria_oof_nifea(csv_path: str) -> Optional[pd.DataFrame]:
    """
    Lee de manera defensiva `data/oof_audit_predictions.csv` para mostrar la
    predicción ciega Out-Of-Fold (Nested LOPO) en pacientes de NIFEA DB.
    """
    if not os.path.exists(csv_path):
        return None
    try:
        df_oof = pd.read_csv(csv_path)
        if df_oof.empty or "Registro" not in df_oof.columns:
            return None
        return df_oof
    except Exception:
        return None


def obtener_resumen_oof_paciente(df_oof: Optional[pd.DataFrame], registro_id: str) -> Optional[dict]:
    """Extrae de forma segura el resumen OOF LOPO a nivel de paciente para `registro_id`."""
    if df_oof is None or "Registro" not in df_oof.columns:
        return None
    sub = df_oof[df_oof["Registro"].astype(str).str.strip() == str(registro_id).strip()]
    if sub.empty:
        return None

    def _valor_columna(col_name: str):
        if col_name not in sub.columns:
            return None
        serie = sub[col_name].dropna()
        if serie.empty:
            return None
        return serie.iloc[0]

    prob_lopo = _valor_columna("Prob_OOF_LOPO_Paciente")
    pred_lopo = _valor_columna("Pred_OOF_LOPO_Paciente")
    umbral_fold = _valor_columna("Umbral_LOPO_Fold")
    prob_sgkf = _valor_columna("Prob_OOF_SGKF_Paciente")
    target_real = _valor_columna("Target")

    if prob_lopo is None and pred_lopo is None:
        return None

    return {
        "registro": registro_id,
        "prob_oof_lopo": float(prob_lopo) if prob_lopo is not None else None,
        "pred_oof_lopo": int(round(float(pred_lopo))) if pred_lopo is not None else None,
        "umbral_lopo_fold": float(umbral_fold) if umbral_fold is not None else None,
        "prob_oof_sgkf": float(prob_sgkf) if prob_sgkf is not None else None,
        "target_real": int(round(float(target_real))) if target_real is not None else None,
        "n_ventanas_oof": int(len(sub)),
    }


# ----------------- EXPLICABILIDAD SHAP SOBRE ENSAMBLE COMPLETO (H-07) -----------------
@st.cache_resource(show_spinner=False)
def construir_explicador_shap(_pipeline: DiagnosticoArritmiaFetalPipeline, csv_path: str):
    """
    Construye y cachea un `shap.Explainer` sobre `predict_proba` del ensamble/pipeline
    COMPLETO (clase 1 = Arritmia), empleando un conjunto de fondo determinístico y
    balanceado por paciente (1 mediana por cada uno de los 24 pacientes únicos de NIFEA DB)
    cargado desde `data/dataset_features.csv`.
    """
    if not SHAP_AVAILABLE or shap is None or _pipeline is None:
        return None, "SHAP no está disponible en el entorno actual."

    if not os.path.exists(csv_path):
        return None, f"No se encontró `{csv_path}` para construir el conjunto de fondo SHAP."

    try:
        df_bg = pd.read_csv(csv_path)
        if "Dataset" in df_bg.columns:
            df_bg = df_bg[df_bg["Dataset"] == "NIFEA_DB"].copy()
        if "Registro" in df_bg.columns:
            mask_dup = df_bg["Registro"].astype(str).isin(["NR_13", "NR_14"]) | df_bg["Registro"].astype(str).str.contains("_aug")
            df_bg = df_bg[~mask_dup].copy()

        if df_bg.empty:
            return None, "El archivo de características no contiene filas válidas de NIFEA_DB para el fondo SHAP."

        feature_names = list(_pipeline.feature_names)
        for col in feature_names:
            if col not in df_bg.columns:
                df_bg[col] = np.nan

        # Resumen determinístico y balanceado 1:1 por paciente (24 medianas de pacientes únicos)
        if "Registro" in df_bg.columns and df_bg["Registro"].nunique() >= 4:
            df_resumen = (
                df_bg.groupby("Registro", sort=True)[feature_names]
                .median(numeric_only=True)
                .reset_index(drop=True)
            )
            if len(df_resumen) > 32:
                idx_det = np.linspace(0, len(df_resumen) - 1, 32, dtype=int)
                df_resumen = df_resumen.iloc[idx_det].reset_index(drop=True)
        else:
            n_bg = min(24, len(df_bg))
            idx_det = np.linspace(0, len(df_bg) - 1, n_bg, dtype=int)
            df_resumen = df_bg.iloc[idx_det][feature_names].reset_index(drop=True)

        bg_matrix = _pipeline.preparar_matriz_features(df_resumen, permitir_nans=False)

        def predict_fn_ensamble_completo(X_in):
            return _pipeline.predict_proba_clase_positiva(X_in)

        explainer = shap.Explainer(
            predict_fn_ensamble_completo,
            bg_matrix,
            feature_names=feature_names,
        )
        return explainer, None
    except Exception as exc:
        return None, str(exc)


def _extraer_shap_1d_clase_positiva(shap_output, explainer) -> tuple[np.ndarray, float]:
    """
    Extrae de forma segura `(valores_shap_1d, valor_base)` para la clase positiva (Arritmia)
    soportando diferencias de dimensiones (1D / 2D / 3D / list / Explanation) entre versiones de SHAP.
    """
    valor_base = None
    valores = None

    if hasattr(shap_output, "values"):
        valores = np.asarray(shap_output.values, dtype=np.float64)
        base_raw = getattr(shap_output, "base_values", None)
        if base_raw is not None:
            base_arr = np.asarray(base_raw, dtype=np.float64)
            if base_arr.ndim == 0:
                valor_base = float(base_arr)
            elif base_arr.ndim == 1:
                valor_base = float(base_arr[1] if (valores.ndim == 2 and valores.shape[-1] == 2 and len(base_arr) == 2) else base_arr[0])
            else:
                valor_base = float(base_arr[0, 1] if base_arr.shape[-1] == 2 else base_arr.ravel()[0])
    elif isinstance(shap_output, list):
        arr_c1 = np.asarray(shap_output[1] if len(shap_output) > 1 else shap_output[0], dtype=np.float64)
        valores = arr_c1
    else:
        valores = np.asarray(shap_output, dtype=np.float64)

    # Normalizar forma de `valores` a vector 1D (n_features,)
    if valores.ndim == 3:
        # (n_samples, n_features, n_classes)
        cls_idx = 1 if valores.shape[2] > 1 else 0
        valores_1d = valores[0, :, cls_idx]
    elif valores.ndim == 2:
        if valores.shape[0] == 1:
            valores_1d = valores[0]
        elif valores.shape[1] == 2:
            valores_1d = valores[:, 1]
        else:
            valores_1d = valores[0]
    else:
        valores_1d = valores.ravel()

    if valor_base is None:
        exp_val = getattr(explainer, "expected_value", 0.5)
        exp_arr = np.asarray(exp_val, dtype=np.float64)
        if exp_arr.ndim == 0:
            valor_base = float(exp_arr)
        elif len(exp_arr.ravel()) > 1:
            valor_base = float(exp_arr.ravel()[1])
        else:
            valor_base = float(exp_arr.ravel()[0])

    return np.asarray(valores_1d, dtype=np.float64), float(valor_base)


@st.cache_data(show_spinner="Calculando contribuciones SHAP del ensamble completo...")
def calcular_shap_vector(
    _explainer,
    _pipeline: DiagnosticoArritmiaFetalPipeline,
    x_tuple: tuple,
):
    """Calcula y cachea la explicación SHAP del ensamble completo para un vector clínico."""
    x_mat = np.asarray([list(x_tuple)], dtype=np.float64)
    n_feats = x_mat.shape[1]
    max_evals = max(2 * n_feats + 1, 160)
    try:
        shap_exp = _explainer(x_mat, max_evals=max_evals)
    except TypeError:
        shap_exp = _explainer(x_mat)
    valores_1d, valor_base = _extraer_shap_1d_clase_positiva(shap_exp, _explainer)
    prob_directa = float(_pipeline.predict_proba_clase_positiva(x_mat)[0])
    return valores_1d, valor_base, prob_directa


# ----------------- UTILIDADES DE CARGA DE SEÑALES -----------------
def _separar_canales_abdominales_y_toracico(p_sig_mat: np.ndarray, sig_names: list):
    """Separa derivaciones abdominales de un eventual canal torácico materno ('ECG'/'Thorax')."""
    if p_sig_mat.ndim == 1:
        return p_sig_mat[:, np.newaxis], None
    if not sig_names or len(sig_names) != p_sig_mat.shape[1]:
        return p_sig_mat, None

    has_abd_label = any("abd" in str(name).lower() for name in sig_names)
    if has_abd_label:
        indices_abd = [i for i, name in enumerate(sig_names) if "abd" in str(name).lower()]
        indices_tho = [i for i, name in enumerate(sig_names) if "abd" not in str(name).lower()]
    else:
        indices_tho = [
            i
            for i, name in enumerate(sig_names)
            if (
                "tho" in str(name).lower()
                or "chest" in str(name).lower()
                or str(name).strip().upper() == "ECG"
            )
        ]
        indices_abd = [i for i in range(len(sig_names)) if i not in indices_tho]

    if not indices_abd:
        return p_sig_mat, None

    signal_abd = p_sig_mat[:, indices_abd]
    thoracic_ref = p_sig_mat[:, indices_tho[0]] if indices_tho else None
    return signal_abd, thoracic_ref


@st.cache_data(show_spinner="Cargando registro biomédico CinC 2013...")
def cargar_registro_cinc(subconjunto: str, registro_id: str):
    subfolder = "set-a" if "Set-A" in subconjunto else "set-b"
    pn_dir = "challenge-2013/1.0.0/set-a" if "Set-A" in subconjunto else "challenge-2013/1.0.0/set-b"

    ruta_local = os.path.join(DATA_DIR, "cinc2013_real", subfolder, registro_id)
    if os.path.exists(f"{ruta_local}.hea"):
        rec = wfdb.rdrecord(ruta_local)
        p_sig = getattr(rec, "p_signal", None)
        rec_fs = float(getattr(rec, "fs", 1000.0) or 1000.0)
        if p_sig is not None:
            return np.array(p_sig, dtype=np.float64, copy=True), rec_fs, "Disco Local", None

    rec = wfdb.rdrecord(registro_id, pn_dir=pn_dir)
    p_sig = getattr(rec, "p_signal", None)
    rec_fs = float(getattr(rec, "fs", 1000.0) or 1000.0)
    if p_sig is None:
        raise ValueError(f"No se pudo extraer señal del registro {registro_id}")
    return np.array(p_sig, dtype=np.float64, copy=True), rec_fs, "PhysioNet Cloud", None


@st.cache_data(show_spinner="Cargando grabación clínica completa NIFEA DB...")
def cargar_registro_nifea(registro_id: str):
    """
    Carga la grabación COMPLETA de NIFEA DB (sin truncar a 60 s) priorizando caché en
    disco local (`data/nifeadb`) con respaldo en PhysioNet Cloud. Separa el canal materno
    torácico ('ECG') como referencia TS-SVD y remuestrea polifásicamente a 1000 Hz si aplica.
    """
    local_path = os.path.join(DATA_DIR, "nifeadb", registro_id)
    if os.path.exists(f"{local_path}.hea"):
        rec = wfdb.rdrecord(local_path)
        origen = "Disco Local"
    else:
        rec = wfdb.rdrecord(registro_id, pn_dir="nifeadb/1.0.0")
        origen = "PhysioNet Cloud"

    p_sig = getattr(rec, "p_signal", None)
    rec_fs = float(getattr(rec, "fs", 1000.0) or 1000.0)
    sig_names = list(getattr(rec, "sig_name", []) or [])
    if p_sig is None:
        raise ValueError(f"No se pudo leer señal de {registro_id}")

    p_sig_mat = np.asarray(p_sig, dtype=np.float64)
    signal_abd, thoracic_ref = _separar_canales_abdominales_y_toracico(p_sig_mat, sig_names)

    target_fs = 1000.0
    if abs(rec_fs - target_fs) > 1e-3 and rec_fs > 0:
        signal_abd, fs_final = _remuestrear_polifasico(signal_abd, rec_fs, target_fs)
        if thoracic_ref is not None:
            thoracic_ref, _ = _remuestrear_polifasico(thoracic_ref[:, None], rec_fs, target_fs)
            thoracic_ref = thoracic_ref.ravel()
    else:
        fs_final = rec_fs

    return np.array(signal_abd, dtype=np.float64, copy=True), fs_final, origen, thoracic_ref


def _huella_senal(sig_arr: np.ndarray, fs: float, thoracic_ref=None) -> str:
    """Genera una huella determinística para cachear la inferencia multiventana."""
    h = hashlib.sha1()
    h.update(f"{sig_arr.shape}|{fs:.4f}".encode("utf-8"))
    # Muestreo determinístico rápido para grabaciones muy extensas + extremos
    n = sig_arr.shape[0]
    step = max(1, n // 4096)
    h.update(np.ascontiguousarray(sig_arr[::step]).tobytes())
    if thoracic_ref is not None:
        tho_c = np.asarray(thoracic_ref, dtype=np.float64).ravel()
        h.update(b"|tho|")
        h.update(np.ascontiguousarray(tho_c[::step]).tobytes())
    return h.hexdigest()


@st.cache_data(show_spinner="Ejecutando pipeline multiventana (60 s / paso 30 s)...")
def ejecutar_pipeline_cacheado(
    _pipeline: DiagnosticoArritmiaFetalPipeline,
    cache_key: str,
    _sig_raw: np.ndarray,
    fs: float,
    _thoracic_ref=None,
):
    """
    Ejecuta `DiagnosticoArritmiaFetalPipeline.diagnosticar(...)` con ventaneo homogéneo
    de 60 s / paso 30 s y cachea el resultado para que ajustar el umbral o la ventana de
    visualización no repita el procesamiento DSP.
    """
    _ = cache_key
    return _pipeline.diagnosticar(
        _sig_raw,
        fs=fs,
        thoracic_ref=_thoracic_ref,
        duracion_ventana_s=60.0,
        paso_s=30.0,
    )


# ----------------- BLOQUE MODULAR DE VEREDICTO Y GUARDIA DURA bSQI (H-11) -----------------
def _resolver_bsqi(
    sqi_promedio: Optional[float] = None,
    bsqi: Optional[float] = None,
    sqi_global: Optional[float] = None,
) -> float:
    """Resuelve de forma segura el índice bSQI desde `bsqi`, `sqi_promedio` o `sqi_global`."""
    raw = bsqi if bsqi is not None else (sqi_promedio if sqi_promedio is not None else sqi_global)
    if raw is None:
        return 0.0
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(val):
        return 0.0
    return val


def evaluar_estado_veredicto(
    prob_patologia: float,
    umbral_clinico: float,
    sqi_promedio: Optional[float] = None,
    bsqi: Optional[float] = None,
    sqi_global: Optional[float] = None,
) -> dict:
    """
    Evalúa el veredicto clínico a partir de la probabilidad agregada del paciente,
    el umbral clínico y la calidad bioeléctrica de señal (`sqi_promedio` / `bsqi` / `sqi_global`).

    Guardia dura H-11 ante ruido severo:
    - `bSQI < 0.45`: BLOQUEA el veredicto diagnóstico automático categórico (no emite ni
      arritmia ni ritmo normal/sano) y declara explícitamente como veredicto principal:
      `"Señal No Concluyente — Reposicionar Electrodos"` con estilo `.status-box-inconclusive`.
    - `0.45 <= bSQI < 0.75`: calidad moderada / precaución; conserva advertencia clínica
      explícita permitiendo el veredicto asistido.
    - `bSQI >= 0.75`: calidad bioeléctrica óptima para veredicto asistido.
    """
    bsqi_val = _resolver_bsqi(sqi_promedio=sqi_promedio, bsqi=bsqi, sqi_global=sqi_global)
    nivel_calidad = clasificar_calidad_bsqi(bsqi_val)

    if nivel_calidad == "rechazado_ruido":
        return {
            "estado": "no_concluyente",
            "nivel_calidad": nivel_calidad,
            "css_class": "status-box-inconclusive",
            "icono": "🚫",
            "titulo": VEREDICTO_NO_CONCLUYENTE,
            "veredicto": VEREDICTO_NO_CONCLUYENTE,
            "diagnostico": VEREDICTO_NO_CONCLUYENTE,
            "detalle": (
                f"Trazo No Concluyente (`bSQI = {bsqi_val:.3f} < {UMBRAL_BSQI_BLOQUEO:.2f}`, "
                f"**{bsqi_val * 100:.1f}% < 45%**): la relación señal-ruido es insuficiente para emitir "
                "un diagnóstico automático confiable. Veredicto bloqueado para evitar falsas alarmas por "
                "artefactos electromiográficos o pérdida de contacto; reposicione los electrodos abdominales."
            ),
            "advertencia_calidad": (
                f"Calidad insuficiente (bSQI = {bsqi_val * 100:.1f}% < 45%): "
                "diagnóstico automático bloqueado por relación señal-ruido insuficiente."
            ),
            "bloqueado_por_sqi": True,
            "es_arritmia": None,
            "sqi_promedio": bsqi_val,
            "bsqi": bsqi_val,
            "sqi_global": bsqi_val,
        }

    advertencia_moderada: Optional[str] = None
    nota_detalle_calidad = f" | Calidad óptima (bSQI: **{bsqi_val * 100:.1f}%**)"
    if nivel_calidad == "marginal_precaucion":
        advertencia_moderada = (
            f"Calidad moderada / precaución (45% ≤ bSQI < 75% — actual: {bsqi_val * 100:.1f}%): "
            "se permite el veredicto asistido, pero se recomienda interpretar con cautela clínica."
        )
        nota_detalle_calidad = f" | Precaución: calidad moderada (bSQI: **{bsqi_val * 100:.1f}%**)"

    if prob_patologia < (umbral_clinico - 0.10):
        titulo_veredicto = "Ritmo Fetal Normal (Control)"
        return {
            "estado": "normal",
            "nivel_calidad": nivel_calidad,
            "css_class": "status-box-normal",
            "icono": "✅",
            "titulo": f"✅ {titulo_veredicto}",
            "veredicto": titulo_veredicto,
            "diagnostico": titulo_veredicto,
            "detalle": (
                f"Probabilidad de arritmia: **{prob_patologia * 100:.1f}%** | "
                f"Certeza Normal: **{(1.0 - prob_patologia) * 100:.1f}%**"
                f"{nota_detalle_calidad}"
            ),
            "advertencia_calidad": advertencia_moderada,
            "bloqueado_por_sqi": False,
            "es_arritmia": 0,
            "sqi_promedio": bsqi_val,
            "bsqi": bsqi_val,
            "sqi_global": bsqi_val,
        }

    if prob_patologia < umbral_clinico:
        titulo_veredicto = "Observación Clínica (Límite)"
        return {
            "estado": "limite",
            "nivel_calidad": nivel_calidad,
            "css_class": "status-box-warning",
            "icono": "🟡",
            "titulo": f"🟡 {titulo_veredicto}",
            "veredicto": titulo_veredicto,
            "diagnostico": titulo_veredicto,
            "detalle": (
                f"Probabilidad de arritmia: **{prob_patologia * 100:.1f}%** | "
                f"Cercano al umbral ({umbral_clinico * 100:.0f}%)."
                f"{nota_detalle_calidad}"
            ),
            "advertencia_calidad": advertencia_moderada,
            "bloqueado_por_sqi": False,
            "es_arritmia": 0,
            "sqi_promedio": bsqi_val,
            "bsqi": bsqi_val,
            "sqi_global": bsqi_val,
        }

    titulo_veredicto = "ALERTA: Patología / Arritmia Fetal"
    return {
        "estado": "alerta",
        "nivel_calidad": nivel_calidad,
        "css_class": "status-box-alert",
        "icono": "⚠️",
        "titulo": f"⚠️ {titulo_veredicto}",
        "veredicto": titulo_veredicto,
        "diagnostico": titulo_veredicto,
        "detalle": (
            f"Probabilidad de arritmia: **{prob_patologia * 100:.1f}%** | "
            f"Supera umbral clínico ({umbral_clinico * 100:.0f}%)."
            f"{nota_detalle_calidad}"
        ),
        "advertencia_calidad": advertencia_moderada,
        "bloqueado_por_sqi": False,
        "es_arritmia": 1,
        "sqi_promedio": bsqi_val,
        "bsqi": bsqi_val,
        "sqi_global": bsqi_val,
    }


def renderizar_bloque_veredicto(
    prob_patologia: float,
    umbral_clinico: float,
    sqi_promedio: Optional[float] = None,
    bsqi: Optional[float] = None,
    sqi_global: Optional[float] = None,
) -> dict:
    """Renderiza el veredicto clínico principal de forma modular y retorna el estado."""
    veredicto = evaluar_estado_veredicto(
        prob_patologia=prob_patologia,
        umbral_clinico=umbral_clinico,
        sqi_promedio=sqi_promedio,
        bsqi=bsqi,
        sqi_global=sqi_global,
    )
    texto_caja = (
        f"{veredicto['icono']} {veredicto['titulo']}"
        if veredicto.get("bloqueado_por_sqi")
        else veredicto["titulo"]
    )
    st.markdown(
        f'<div class="{veredicto["css_class"]}">{texto_caja}</div>',
        unsafe_allow_html=True,
    )
    st.caption(veredicto["detalle"])
    return veredicto


def renderizar_alerta_calidad_bsqi(bsqi_val: float) -> str:
    """
    Renderiza el semáforo clínico de calidad de señal bSQI (H-11):
    - bSQI < 0.45: guardia dura (bloqueo diagnóstico por relación señal-ruido insuficiente).
    - 0.45 <= bSQI < 0.75: advertencia de calidad moderada / precaución permitiendo veredicto asistido.
    - bSQI >= 0.75: indicador de calidad bioeléctrica óptima.
    """
    nivel = clasificar_calidad_bsqi(bsqi_val)
    if nivel == "rechazado_ruido":
        st.error(
            f"🛑 **Señal No Concluyente — Guardia por Ruido Severo (`bSQI = {bsqi_val * 100:.1f}% < 45%`):** "
            "Con `bSQI < 0.45` la relación señal-ruido de las derivaciones abdominales es insuficiente para "
            "emitir un diagnóstico automático confiable, evitando falsas alarmas por artefactos electromiográficos, "
            "movimiento materno-fetal o pérdida de contacto. **Verifique el gel conductor y reposicione los electrodos.**"
        )
    elif nivel == "marginal_precaucion":
        st.warning(
            f"⚠️ **Calidad de Señal Moderada / Precaución (`45% ≤ bSQI < 75%` — actual: `{bsqi_val * 100:.1f}%`):** "
            "Se permite el veredicto diagnóstico asistido, pero se detectan artefactos parciales. "
            "Interprete los biomarcadores de fHRV con cautela clínica y verifique el contacto de las derivaciones si es necesario."
        )
    else:
        st.success(
            f"✅ **Calidad de Señal Óptima (`bSQI = {bsqi_val * 100:.1f}% ≥ 75%`):** "
            "Relación señal-ruido adecuada y aislamiento fQRS consistente para análisis diagnóstico asistido."
        )
    return nivel


def _en_ejecucion_streamlit() -> bool:
    """Detecta si el script corre dentro de una sesión activa de Streamlit."""
    try:
        from streamlit.runtime import exists as _st_runtime_exists

        return bool(_st_runtime_exists())
    except Exception:
        return False


def main() -> None:
    st.set_page_config(
        page_title="CardioFetal AI | Detección No Invasiva de Arritmias",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(ESTILOS_CSS_APP, unsafe_allow_html=True)

    # ----------------- INICIALIZACIÓN DEL PIPELINE -----------------
    pipeline_clinico = cargar_pipeline_inferencia()
    default_threshold = float(pipeline_clinico.umbral_decision) if pipeline_clinico is not None else 0.48
    df_oof_nifea = cargar_auditoria_oof_nifea(OOF_AUDIT_PATH)

    # ----------------- BARRA LATERAL: ENTRADA DE DATOS -----------------
    st.sidebar.title("🩺 Control de Análisis")
    st.sidebar.markdown("---")

    modo_entrada = st.sidebar.radio(
        "Fuente de datos:",
        [
            "Base de datos CinC 2013 (Set-A y Set-B)",
            "Base de datos NIFEA (Clínica Real)",
            "Subir archivo propio (WFDB / CSV)",
        ],
        index=0,
    )

    sig_raw = None
    thoracic_ref = None
    fs = 1000.0
    nombre_muestra = ""
    registro_nifea_activo: Optional[str] = None

    if modo_entrada == "Base de datos CinC 2013 (Set-A y Set-B)":
        cinc_set_tipo = st.sidebar.radio("Subconjunto CinC:", ["Set-A (a01 - a75)", "Set-B (b01 - b100)"])

        if "Set-A" in cinc_set_tipo:
            registros_cinc = [f"a{i:02d}" for i in range(1, 76)]
            registro_cinc_sel = st.sidebar.selectbox("Registro CinC 2013 (Set-A):", registros_cinc, index=0)
        else:
            registros_cinc = [f"b{i:02d}" for i in range(1, 101)]
            registro_cinc_sel = st.sidebar.selectbox("Registro CinC 2013 (Set-B):", registros_cinc, index=0)

        nombre_muestra = f"CinC 2013 - {registro_cinc_sel}"
        try:
            sig_raw, fs, origen_dato, thoracic_ref = cargar_registro_cinc(cinc_set_tipo, registro_cinc_sel)
            st.sidebar.success(
                f"Registro `{registro_cinc_sel}` listo ({len(sig_raw)/fs:.0f}s, {fs:.0f} Hz) [{origen_dato}]."
            )
        except Exception as e:
            st.sidebar.error(f"Error cargando registro CinC: {e}")

    elif modo_entrada == "Base de datos NIFEA (Clínica Real)":
        # 24 pacientes clínicos únicos verificados (excluyendo NR_13 y NR_14 que son duplicados MD5 en PhysioNet)
        registros_nifea = (
            [f"NR_{i:02d}" for i in range(1, 13)]
            + [f"ARR_{i:02d}" for i in range(1, 13)]
        )
        registro_sel = st.sidebar.selectbox("Registro Fetal (NIFEA DB):", registros_nifea, index=0)
        registro_nifea_activo = registro_sel
        nombre_muestra = f"NIFEA DB - {registro_sel}"
        try:
            sig_raw, fs, origen_dato, thoracic_ref = cargar_registro_nifea(registro_sel)
            dur_min = (len(sig_raw) / fs) / 60.0
            st.sidebar.success(
                f"Grabación completa `{registro_sel}` lista ({len(sig_raw)/fs:.0f}s / {dur_min:.1f} min, "
                f"{fs:.0f} Hz) [{origen_dato}]."
            )
        except Exception as e:
            st.sidebar.error(f"Error cargando registro NIFEA: {e}")

    else:
        st.sidebar.markdown("**Carga de Archivos Externos**")
        archivos_subidos = st.sidebar.file_uploader(
            "Selecciona los archivos (.dat y .hea juntos, o un archivo .csv):",
            accept_multiple_files=True,
            type=["dat", "hea", "csv"],
        )

        if archivos_subidos:
            csv_file = next((f for f in archivos_subidos if f.name.lower().endswith(".csv")), None)
            dat_file = next((f for f in archivos_subidos if f.name.lower().endswith(".dat")), None)
            hea_file = next((f for f in archivos_subidos if f.name.lower().endswith(".hea")), None)

            if csv_file:
                try:
                    df_subido = pd.read_csv(csv_file)
                    sig_raw = np.asarray(df_subido.select_dtypes(include=[np.number]).values, dtype=np.float64)
                    nombre_muestra = csv_file.name
                    fs = float(
                        st.sidebar.number_input(
                            "Frecuencia de muestreo (Hz):",
                            min_value=100.0,
                            max_value=2000.0,
                            value=1000.0,
                        )
                    )
                except Exception as e:
                    st.sidebar.error(f"Error leyendo CSV: {e}")
            elif dat_file and hea_file:
                st.sidebar.info(f"Archivos listos: `{dat_file.name}` y `{hea_file.name}`")
                upload_sig_id = f"{dat_file.name}|{dat_file.size}|{hea_file.name}|{hea_file.size}"
                btn_procesar = st.sidebar.button("▶ Procesar Registro WFDB", type="primary")
                if btn_procesar or st.session_state.get("cached_wfdb_id") == upload_sig_id:
                    if btn_procesar or st.session_state.get("cached_wfdb_id") != upload_sig_id:
                        upload_tmp = os.path.join(tempfile.gettempdir(), "cardiofetal_wfdb")
                        os.makedirs(upload_tmp, exist_ok=True)
                        base_name = os.path.splitext(dat_file.name)[0]
                        p_dat = os.path.join(upload_tmp, dat_file.name)
                        p_hea = os.path.join(upload_tmp, hea_file.name)
                        with open(p_dat, "wb") as f_out:
                            f_out.write(dat_file.getbuffer())
                        with open(p_hea, "wb") as f_out:
                            f_out.write(hea_file.getbuffer())
                        try:
                            record = wfdb.rdrecord(os.path.join(upload_tmp, base_name))
                            p_sig_up = getattr(record, "p_signal", None)
                            fs_up = float(getattr(record, "fs", 1000.0) or 1000.0)
                            sig_names_up = list(getattr(record, "sig_name", []) or [])
                            if p_sig_up is not None:
                                sig_mat_up = np.asarray(p_sig_up, dtype=np.float64)
                                sig_abd_up, tho_up = _separar_canales_abdominales_y_toracico(
                                    sig_mat_up, sig_names_up
                                )
                                if abs(fs_up - 1000.0) > 1e-3 and 100.0 <= fs_up < 1000.0:
                                    sig_abd_up, fs_up_final = _remuestrear_polifasico(sig_abd_up, fs_up, 1000.0)
                                    if tho_up is not None:
                                        tho_up, _ = _remuestrear_polifasico(tho_up[:, None], fs_up, 1000.0)
                                        tho_up = tho_up.ravel()
                                    fs_up = fs_up_final
                                st.session_state["cached_wfdb_id"] = upload_sig_id
                                st.session_state["cached_sig_raw"] = np.array(sig_abd_up, dtype=np.float64, copy=True)
                                st.session_state["cached_tho_ref"] = tho_up
                                st.session_state["cached_fs"] = fs_up
                                st.session_state["cached_name"] = base_name
                        except Exception as e:
                            st.sidebar.error(f"Error interpretando WFDB: {e}")

                    if st.session_state.get("cached_wfdb_id") == upload_sig_id:
                        sig_raw = st.session_state["cached_sig_raw"]
                        thoracic_ref = st.session_state.get("cached_tho_ref")
                        fs = float(st.session_state["cached_fs"])
                        nombre_muestra = st.session_state["cached_name"]
            else:
                st.sidebar.warning("Para registros WFDB, sube tanto el archivo .dat como el .hea simultáneamente.")

    tiempo_visualizar = st.sidebar.slider(
        "Ventana de Señal a Visualizar (s):", min_value=3.0, max_value=20.0, value=8.0, step=1.0
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("⚙️ Calibración Diagnóstica")
    umbral_clinico = st.sidebar.slider(
        "Umbral de Decisión Clínico",
        min_value=0.20,
        max_value=0.80,
        value=float(default_threshold),
        step=0.02,
        help="Define el punto de corte de probabilidad para alertar arritmias fetales (activo cuando bSQI ≥ 0.45).",
    )

    # ----------------- PANEL PRINCIPAL -----------------
    st.title("🩺 Sistema de Monitoreo y Detección de Arritmias Fetales")
    st.markdown(
        "Plataforma clínica de procesamiento digital de señales bioeléctricas abdominales (**ni-fECG**), "
        "sustracción materna por subespacio (**TS-SVD**), aislamiento por **FastICA + Selector bSQI**, "
        "ventaneo clínico homogéneo (**60 s / paso 30 s**) y análisis multiparamétrico de **fHRV**."
    )

    if sig_raw is not None:
        if pipeline_clinico is None:
            st.error("El pipeline de inferencia no pudo inicializarse. Verifique los artefactos en `models/`.")
        else:
            try:
                duracion_sec = len(sig_raw) / fs
                cache_key = f"{nombre_muestra}|{_huella_senal(sig_raw, fs, thoracic_ref)}"

                resultado = ejecutar_pipeline_cacheado(
                    pipeline_clinico,
                    cache_key,
                    sig_raw,
                    fs,
                    thoracic_ref,
                )

                # Exponer explícitamente sqi_global / sqi_promedio / bsqi para guardia dura H-11
                sqi_global = float(resultado.get("sqi_global", resultado.get("sqi", 0.0)))
                sqi_promedio = float(resultado.get("sqi_promedio", sqi_global))
                bsqi = float(resultado.get("bsqi", sqi_promedio))
                bpm_materno = float(resultado.get("bpm_materno", 0.0))
                num_ventanas = int(resultado.get("num_ventanas", 0))
                num_ventanas_totales = int(resultado.get("num_ventanas_totales", 0))
                fqrs_peaks = resultado.get("picos_fqrs", np.array([], dtype=int))
                fecg_ica = resultado.get("fecg_ica", np.array([], dtype=np.float64))
                sig_filt = resultado.get("sig_filtrada", np.array([], dtype=np.float64))
                rr_clean = resultado.get("tacograma_rr", np.array([], dtype=np.float64))
                features_dict = resultado.get("features_agregadas") or resultado.get("metricas_fhrv") or {}
                ventana_rep = resultado.get("ventana_representativa") or {}
                ventana_shap = resultado.get("ventana_shap") or {}
                detalle_ventanas = resultado.get("detalle_ventanas") or []

                st.info(
                    f"📋 **Muestra Activa:** `{nombre_muestra}` | **Duración Total:** `{duracion_sec:.1f} s` | "
                    f"**Fs:** `{fs:.0f} Hz` | **Ventanas 60s Válidas:** `{num_ventanas}/{num_ventanas_totales}` | "
                    f"**Latidos fQRS (Ventana Rep.):** `{len(fqrs_peaks)}` | "
                    f"**FC Materna Ref:** `{bpm_materno:.1f} bpm` | **Calidad Señal (bSQI):** `{bsqi * 100:.1f}%`"
                )

                if "error" in resultado:
                    renderizar_bloque_veredicto(
                        prob_patologia=0.0,
                        umbral_clinico=umbral_clinico,
                        sqi_promedio=sqi_promedio,
                        bsqi=bsqi,
                        sqi_global=sqi_global,
                    )
                    st.error(f"⚠️ {resultado['error']}")
                else:
                    renderizar_alerta_calidad_bsqi(bsqi)

                    prob_patologia = float(
                        resultado.get("probabilidad_final", resultado.get("probabilidad_arritmia", 0.0) / 100.0)
                    )
                    prob_wmean = float(resultado.get("probabilidad_media_ponderada", prob_patologia))
                    prob_p75 = float(resultado.get("probabilidad_p75", prob_patologia))

                    # --- BLOQUE DE VEREDICTO CLÍNICO Y TARJETAS PRINCIPALES ---
                    col_diag, col_bpm, col_sdnn, col_ect = st.columns([1.4, 1, 1, 1])

                    with col_diag:
                        veredicto_ui = renderizar_bloque_veredicto(
                            prob_patologia=prob_patologia,
                            umbral_clinico=umbral_clinico,
                            sqi_promedio=sqi_promedio,
                            bsqi=bsqi,
                            sqi_global=sqi_global,
                        )
                        if veredicto_ui["bloqueado_por_sqi"]:
                            if num_ventanas_totales > 1:
                                st.caption(
                                    f"Evaluación multiventana ({num_ventanas}/{num_ventanas_totales} ventanas de 60 s): "
                                    "clasificación categórica retenida por `bSQI < 0.45`."
                                )
                        elif num_ventanas > 1:
                            st.caption(
                                f"Agregación clínica ({num_ventanas} ventanas de 60 s): "
                                f"0.65×Media_SQI ({prob_wmean * 100:.1f}%) + 0.35×P75 ({prob_p75 * 100:.1f}%)."
                            )

                    sufijo_ruido = " (no concluyente)" if veredicto_ui["bloqueado_por_sqi"] else ""

                    with col_bpm:
                        st.markdown(
                            f"""
                            <div class="metric-card">
                                <div class="metric-title">FC Fetal (vs Materna {bpm_materno:.0f} bpm){sufijo_ruido}</div>
                                <div class="metric-value">{features_dict.get('BPM_mean', 0):.1f} <span style="font-size: 0.9rem;">bpm</span></div>
                            </div>
                        """,
                            unsafe_allow_html=True,
                        )

                    with col_sdnn:
                        st.markdown(
                            f"""
                            <div class="metric-card">
                                <div class="metric-title">SDNN (Variabilidad Total){sufijo_ruido}</div>
                                <div class="metric-value">{features_dict.get('SDNN', 0):.1f} <span style="font-size: 0.9rem;">ms</span></div>
                            </div>
                        """,
                            unsafe_allow_html=True,
                        )

                    with col_ect:
                        st.markdown(
                            f"""
                            <div class="metric-card">
                                <div class="metric-title">Índice de Ectopia / Irregularidad{sufijo_ruido}</div>
                                <div class="metric-value">{features_dict.get('Ectopic_Beat_Ratio', 0):.1f} <span style="font-size: 0.9rem;">%</span></div>
                            </div>
                        """,
                            unsafe_allow_html=True,
                        )

                    # --- AUDITORÍA TRANSPARENTE OUT-OF-FOLD (LOPO) PARA PACIENTES NIFEA DB ---
                    if registro_nifea_activo is not None:
                        resumen_oof = obtener_resumen_oof_paciente(df_oof_nifea, registro_nifea_activo)
                        if resumen_oof is not None:
                            prob_oof_txt = (
                                f"{resumen_oof['prob_oof_lopo'] * 100:.1f}%"
                                if resumen_oof["prob_oof_lopo"] is not None
                                else "N/D"
                            )
                            pred_oof_txt = (
                                "Arritmia Fetal (1)"
                                if resumen_oof["pred_oof_lopo"] == 1
                                else ("Ritmo Normal (0)" if resumen_oof["pred_oof_lopo"] == 0 else "N/D")
                            )
                            umbral_fold_txt = (
                                f"{resumen_oof['umbral_lopo_fold'] * 100:.1f}%"
                                if resumen_oof["umbral_lopo_fold"] is not None
                                else "N/D"
                            )
                            st.markdown(
                                f"""
                                <div class="oof-audit-box">
                                    <strong>🔍 Auditoría Ciega Out-Of-Fold (Nested LOPO — Paciente <code>{registro_nifea_activo}</code>):</strong><br/>
                                    • <b>Probabilidad ciega LOPO (fuera de entrenamiento):</b> <code>{prob_oof_txt}</code> &nbsp;|&nbsp;
                                    <b>Predicción OOF LOPO:</b> <code>{pred_oof_txt}</code> &nbsp;|&nbsp;
                                    <b>Umbral del pliegue LOPO:</b> <code>{umbral_fold_txt}</code><br/>
                                    <span style="color:#94a3b8; font-size:0.86rem;">
                                        Nota de transparencia: El artefacto en producción (<code>detector_arritmias_fetal.pkl</code>) es un modelo <b>Full-Fit</b>
                                        entrenado con los 24 pacientes únicos de NIFEA DB; la predicción principal superior es <i>in-sample</i>, mientras que el
                                        valor OOF LOPO proviene de un modelo que jamás vio a <code>{registro_nifea_activo}</code> durante el entrenamiento ni la calibración del umbral.
                                    </span>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                        else:
                            st.info(
                                f"ℹ️ **Nota de transparencia (NIFEA DB — `{registro_nifea_activo}`):** "
                                "El modelo en producción (`detector_arritmias_fetal.pkl`) es un modelo **Full-Fit** entrenado "
                                "sobre los 24 pacientes únicos de NIFEA DB (evaluación *in-sample*). "
                                "Ejecute `src/model_trainer.py` para generar `data/oof_audit_predictions.csv` y visualizar aquí la "
                                "predicción ciega Out-Of-Fold (Nested LOPO) de este paciente."
                            )

                    # --- DETALLE MULTIVENTANA (60 s / paso 30 s) ---
                    if num_ventanas_totales > 1 and detalle_ventanas:
                        with st.expander(
                            f"🪟 Desglose Multiventana Homogéneo ({num_ventanas} válidas / {num_ventanas_totales} ventanas de 60 s, paso 30 s)"
                        ):
                            df_win = pd.DataFrame(detalle_ventanas)
                            cols_ver = [
                                c
                                for c in [
                                    "ventana",
                                    "inicio_s",
                                    "fin_s",
                                    "SQI",
                                    "Prob",
                                    "BPM_mean",
                                    "SDNN",
                                    "Ectopic_Beat_Ratio",
                                    "num_latidos_validos",
                                    "valida",
                                ]
                                if c in df_win.columns
                            ]
                            st.dataframe(df_win[cols_ver], width="stretch")

                    # --- EXPLICABILIDAD CLÍNICA CON SHAP SOBRE EL ENSAMBLE COMPLETO (H-07) ---
                    with st.expander("🧠 ¿Por qué el modelo tomó esta decisión? (Análisis SHAP del Ensamble Completo)"):
                        if veredicto_ui["bloqueado_por_sqi"]:
                            st.info(
                                f"🚫 **Explicación diagnóstica retenida (`bSQI = {bsqi * 100:.1f}% < 45%`):** "
                                "Dado que el registro fue clasificado como **Señal No Concluyente — Reposicionar Electrodos**, "
                                "se omite el desglose SHAP de probabilidad patológica para evitar interpretar intervalos RR "
                                "contaminados por ruido o pérdida de contacto."
                            )
                        else:
                            st.markdown(
                                "Este gráfico de cascada explica la probabilidad de arritmia (**clase 1**) generada por "
                                "**todo el ensamble/pipeline completo** (`predict_proba`), mostrando cómo cada biomarcador "
                                "sumó (rojo) o restó (azul) respecto al valor esperado sobre el fondo clínico de NIFEA DB."
                            )
                            if not SHAP_AVAILABLE or shap is None:
                                st.info(
                                    "El módulo opcional `shap` no está instalado en este entorno. "
                                    "Ejecute `pip install shap` para habilitar la explicabilidad SHAP del ensamble completo."
                                )
                            else:
                                explainer_shap, err_bg = construir_explicador_shap(
                                    pipeline_clinico, DATASET_FEATURES_PATH
                                )
                                if explainer_shap is None:
                                    st.warning(
                                        f"No se pudo inicializar el explicador SHAP del ensamble completo: {err_bg}"
                                    )
                                else:
                                    try:
                                        features_para_shap = resultado.get("features_shap") or features_dict
                                        if num_ventanas > 1 and ventana_shap:
                                            st.caption(
                                                f"Perfil explicado: Ventana #{ventana_shap.get('ventana', '?')} "
                                                f"[{ventana_shap.get('inicio_s', 0):.0f}–{ventana_shap.get('fin_s', 60):.0f} s] "
                                                f"(bSQI: {ventana_shap.get('SQI', bsqi) * 100:.1f}%, "
                                                f"P(Arritmia) ventana: {ventana_shap.get('Prob', prob_patologia) * 100:.1f}%), "
                                                f"seleccionada por ser la ventana clínica real más alineada al puntaje agregado "
                                                f"del paciente ({prob_patologia * 100:.1f}%)."
                                            )

                                        x_raw_mat = pipeline_clinico.preparar_matriz_features(
                                            features_para_shap, permitir_nans=False
                                        )
                                        x_tuple = tuple(float(v) for v in x_raw_mat[0])
                                        valores_shap_1d, valor_base, prob_shap = calcular_shap_vector(
                                            explainer_shap, pipeline_clinico, x_tuple
                                        )

                                        fig_shap, _ = plt.subplots(figsize=(10, 4.4))
                                        shap.waterfall_plot(
                                            shap.Explanation(
                                                values=valores_shap_1d,
                                                base_values=float(valor_base),
                                                data=x_raw_mat[0],
                                                feature_names=list(pipeline_clinico.feature_names),
                                            ),
                                            max_display=10,
                                            show=False,
                                        )
                                        st.pyplot(fig_shap)
                                        plt.close(fig_shap)
                                        st.caption(
                                            f"Verificación aditiva SHAP (ensamble completo): "
                                            f"E[f(X)] = {valor_base:.3f} + Σφ = {valor_base + float(np.sum(valores_shap_1d)):.3f} "
                                            f"(P(Arritmia) ensamble = {prob_shap:.3f})."
                                        )
                                    except Exception as e_shap:
                                        st.warning(
                                            f"No se pudo generar la explicación SHAP sobre el ensamble completo. "
                                            f"Detalle técnico: {e_shap}"
                                        )

                    st.markdown("---")

                    # Visualización de Señales (Ventana Representativa de Alta Calidad)
                    titulo_vis = "📈 Señales Electrocardiográficas Abdominales y fECG Reconstruido"
                    if ventana_rep and num_ventanas_totales > 1:
                        titulo_vis += (
                            f" — Ventana Representativa #{ventana_rep.get('ventana', 1)} "
                            f"({ventana_rep.get('inicio_s', 0):.0f}–{ventana_rep.get('fin_s', 60):.0f} s, "
                            f"bSQI: {ventana_rep.get('SQI', bsqi) * 100:.1f}%)"
                        )
                    st.subheader(titulo_vis)

                    if len(fecg_ica) > 0 and sig_filt.size > 0:
                        dur_vis_disponible = len(fecg_ica) / fs
                        n_pts = int(min(tiempo_visualizar, dur_vis_disponible) * fs)
                        t_offset = float(ventana_rep.get("inicio_s", 0.0)) if ventana_rep else 0.0
                        t_vec = np.linspace(t_offset, t_offset + (n_pts / fs), n_pts)

                        fig_signals = make_subplots(
                            rows=3,
                            cols=1,
                            shared_xaxes=True,
                            subplot_titles=(
                                "Canal Abdominal 1 (Señal Preprocesada)",
                                "Componente Fetal Aislado (TS-SVD + FastICA + Selector bSQI)",
                                "Detección de Complejos fQRS (Pan-Tompkins Fetal Adaptativo)",
                            ),
                            vertical_spacing=0.08,
                        )

                        ch1_vis = sig_filt[:n_pts, 0] if sig_filt.ndim == 2 else sig_filt[:n_pts]
                        fig_signals.add_trace(
                            go.Scatter(x=t_vec, y=ch1_vis, line=dict(color="#38bdf8", width=1.2), name="Abdominal Ch1"),
                            row=1,
                            col=1,
                        )
                        fig_signals.add_trace(
                            go.Scatter(x=t_vec, y=fecg_ica[:n_pts], line=dict(color="#a855f7", width=1.2), name="fECG Aislado"),
                            row=2,
                            col=1,
                        )
                        fig_signals.add_trace(
                            go.Scatter(x=t_vec, y=fecg_ica[:n_pts], line=dict(color="#34d399", width=1.2), name="fQRS"),
                            row=3,
                            col=1,
                        )

                        picos_plot = [int(p) for p in fqrs_peaks if int(p) < n_pts]
                        if picos_plot:
                            fig_signals.add_trace(
                                go.Scatter(
                                    x=t_offset + (np.array(picos_plot) / fs),
                                    y=fecg_ica[picos_plot],
                                    mode="markers",
                                    marker=dict(symbol="circle", size=8, color="#ef4444"),
                                    name="Picos fQRS",
                                ),
                                row=3,
                                col=1,
                            )

                        fig_signals.update_layout(
                            height=550,
                            template="plotly_dark",
                            margin=dict(l=20, r=20, t=30, b=20),
                            showlegend=False,
                        )
                        st.plotly_chart(fig_signals, width="stretch")

                    st.markdown("---")

                    # Gráficas fHRV
                    st.subheader("📊 Análisis de Variabilidad del Ritmo Cardíaco Fetal (fHRV)")
                    col_taco, col_poincare, col_hist = st.columns(3)

                    with col_taco:
                        fig_taco = go.Figure()
                        fig_taco.add_trace(
                            go.Scatter(
                                y=rr_clean,
                                mode="lines+markers",
                                marker=dict(size=3),
                                line=dict(color="#38bdf8", width=1.2),
                            )
                        )
                        fig_taco.update_layout(
                            title="Tacograma RR Fetal (Ventana Representativa)",
                            xaxis_title="Latido",
                            yaxis_title="RR (ms)",
                            template="plotly_dark",
                            height=340,
                        )
                        st.plotly_chart(fig_taco, width="stretch")

                    with col_poincare:
                        if len(rr_clean) > 2:
                            fig_poinc = go.Figure()
                            fig_poinc.add_trace(
                                go.Scatter(
                                    x=rr_clean[:-1],
                                    y=rr_clean[1:],
                                    mode="markers",
                                    marker=dict(color="#f472b6", size=4, opacity=0.7),
                                )
                            )
                            fig_poinc.update_layout(
                                title="Diagrama de Poincaré",
                                xaxis_title="RR_n (ms)",
                                yaxis_title="RR_{n+1} (ms)",
                                template="plotly_dark",
                                height=340,
                            )
                            st.plotly_chart(fig_poinc, width="stretch")

                    with col_hist:
                        fig_hist = go.Figure()
                        fig_hist.add_trace(
                            go.Histogram(x=rr_clean, nbinsx=30, marker_color="#fbbf24", opacity=0.8)
                        )
                        fig_hist.update_layout(
                            title="Distribución de Intervalos RR",
                            xaxis_title="RR (ms)",
                            yaxis_title="Frecuencia",
                            template="plotly_dark",
                            height=340,
                        )
                        st.plotly_chart(fig_hist, width="stretch")

                    with st.expander("🔬 Ver Tabla Detallada de Biomarcadores Fisiológicos (Agregados por SQI)"):
                        df_display = pd.DataFrame([features_dict]).T.reset_index()
                        df_display.columns = ["Biomarcador / Métrica", "Valor Calculado"]
                        st.dataframe(df_display, width="stretch")

            except Exception as err:
                st.error(f"Error procesando la señal: {err}")
    else:
        st.warning(
            "Selecciona un registro de la base de datos o sube archivos locales desde la barra lateral izquierda para comenzar."
        )


if __name__ == "__main__" or _en_ejecucion_streamlit():
    main()
