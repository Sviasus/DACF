from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from tqdm import tqdm
import wfdb  # type: ignore

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from data_loader import _remuestrear_polifasico, cargar_nifeadb_con_toracico
from data_streamer import stream_nifeadb
from feature_extraction import extraer_vector_caracteristicas_completo
from fqrs_detector import calcular_sqi_senal_fetal, extraer_fqrs_optimo

DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
CSV_PATH = str(DATA_DIR / "dataset_features_full.csv")

# Auditoría criptográfica MD5 sobre PhysioNet (nifeadb/1.0.0), alineada con build_dataset.py:
# - NR_13.dat es idéntico bit a bit a ARR_02.dat (MD5: cae5c8115a5b5b5a124aaddbe3f49dd0, etiquetas opuestas)
# - NR_14.dat es idéntico bit a bit a NR_07.dat  (MD5: c38be00d62f120aa65b1995574fde554, paciente duplicado)
NIFEA_DUPLICADOS_MD5_EXCLUIDOS = frozenset({"NR_13", "NR_14"})

# Taxonomía fisiológica oficial de escenarios en FECGSYNDB (Andreotti et al., 2016):
# - c0: Ritmo fetal basal normal sin eventos fisiológicos anómalos -> Target = 0 (Control sano)
# - c3: Extrasístoles / latidos ectópicos (arritmia fetal sintética) -> Target = 1 (Arritmia)
# - c1 (contracciones uterinas), c2 (aceleración/desaceleración FC), c4 (embarazo gemelar),
#   c5 (movimiento/estrés combinado), etc. NO representan arritmias -> DESCARTADOS explícitamente.
FECGSYNDB_ESCENARIOS_VALIDOS = {
    "c0": 0,
    "c3": 1,
}
FECGSYNDB_FUENTES_AISLADAS_EXCLUIDAS = frozenset({"mecg", "noise", "noise1", "noise2", "fecg2"})


def obtener_registros_nifea_unicos():
    """
    Retorna los 24 pacientes clínicos únicos de NIFEA DB (ARR_01..ARR_12 y NR_01..NR_12),
    excluyendo explícitamente los duplicados bit a bit MD5 (NR_13 y NR_14).
    """
    todos = [f"ARR_{i:02d}" for i in range(1, 13)] + [
        f"NR_{i:02d}" for i in range(1, 15)
    ]
    return [r for r in todos if r not in NIFEA_DUPLICADOS_MD5_EXCLUIDOS]


def clasificar_escenario_fecgsyndb(rec_name_or_path):
    """
    Determina la etiqueta clínica válida para un registro de FECGSYNDB:
    - Escenario `c0` (basal normal) -> `(0, "c0")`
    - Escenario `c3` (extrasístoles / arritmia fetal) -> `(1, "c3")`
    - Cualquier otro escenario (`c1` contracciones uterinas, `c2` aceleración/desaceleración,
      `c4` gemelos, `c5` eventos combinados, o pistas aisladas de ruido/mECG) -> `(None, motivo)`
      para su descarte explícito y trazable.
    """
    base_name = os.path.basename(str(rec_name_or_path).strip())
    if base_name.lower().endswith((".hea", ".dat")):
        base_name = os.path.splitext(base_name)[0]

    tokens = [t for t in re.split(r"[_/\-.]+", base_name.lower()) if t]
    if not tokens:
        return None, "nombre_vacio"

    # Descartar pistas individuales que no contienen ECG fetal primario (ej. ruido puro o mECG aislado)
    fuentes_excl = [t for t in tokens if t in FECGSYNDB_FUENTES_AISLADAS_EXCLUIDAS]
    if fuentes_excl:
        return None, f"fuente_aislada_{fuentes_excl[0]}"

    escenarios = [t for t in tokens if re.fullmatch(r"c\d+", t)]
    if len(escenarios) != 1:
        return None, "sin_escenario_c0_c3"

    escenario = escenarios[0]
    if escenario in FECGSYNDB_ESCENARIOS_VALIDOS:
        return FECGSYNDB_ESCENARIOS_VALIDOS[escenario], escenario

    # Descarte explícito de c1, c2, c4, c5, etc.
    return None, escenario


def procesar_registro_individual(sig_4ch, fs, thoracic_ref=None, min_latidos=10):
    """
    Ejecuta el detector fQRS óptimo y extrae el vector completo de biomarcadores fHRV + SQI.
    """
    try:
        picos, fecg, _, _, _ = extraer_fqrs_optimo(
            sig_4ch, fs, return_intermediates=True, thoracic_ref=thoracic_ref
        )
        if len(picos) < min_latidos:
            return None
        _, sqi = calcular_sqi_senal_fetal(fecg, picos, fs=fs)
        feats = extraer_vector_caracteristicas_completo(picos, fs)
        if feats.get("Num_Latidos_Validos", 0) < max(5, min_latidos // 2):
            return None
        feats["SQI"] = float(np.round(sqi, 4))
        return feats
    except Exception:
        return None


def extraer_ventanas_homogeneas(
    sig_abd, fs, thoracic_ref=None, duracion_ventana_s=60.0, paso_s=30.0
):
    """
    Segmenta grabaciones largas en ventanas homogéneas de 60 s con paso de 30 s,
    alineando la escala temporal con `src/build_dataset.py`.
    """
    n_samples = len(sig_abd)
    pts_ventana = int(duracion_ventana_s * fs)
    pts_paso = int(paso_s * fs)
    vectores = []

    if n_samples < pts_ventana:
        v = procesar_registro_individual(
            sig_abd, fs, thoracic_ref=thoracic_ref, min_latidos=25
        )
        if v is not None:
            vectores.append(v)
        return vectores

    for inicio in range(0, n_samples - pts_ventana + 1, pts_paso):
        fin = inicio + pts_ventana
        sub_sig = sig_abd[inicio:fin]
        sub_tho = thoracic_ref[inicio:fin] if thoracic_ref is not None else None
        v_seg = procesar_registro_individual(
            sub_sig, fs, thoracic_ref=sub_tho, min_latidos=25
        )
        if v_seg is not None:
            vectores.append(v_seg)

    return vectores


def guardar_lote_csv(lista_dicts, csv_path=None):
    if not lista_dicts:
        return
    ruta_destino = csv_path or CSV_PATH
    df_lote = pd.DataFrame(lista_dicts)
    if not os.path.exists(ruta_destino):
        df_lote.to_csv(ruta_destino, index=False)
    else:
        df_lote.to_csv(ruta_destino, mode="a", header=False, index=False)


def obtener_registros_ya_procesados(csv_path=None):
    ruta_destino = csv_path or CSV_PATH
    if os.path.exists(ruta_destino):
        try:
            df = pd.read_csv(ruta_destino)
            return set(df["Registro"].dropna().unique())
        except Exception:
            return set()
    return set()


def procesar_un_caso_fecgsyndb(item, target_fs=1000.0):
    """
    Procesa un registro individual de FECGSYNDB aplicando gobernanza estricta de etiquetas:
    - Target = 1 exclusivamente para `c3` (extrasístoles / arritmia fetal).
    - Target = 0 exclusivamente para `c0` (ritmo basal normal).
    - Omite explícitamente `c1`, `c2`, `c4`, `c5` y demás escenarios no arrítmicos.
    """
    sub_folder, rec_name = os.path.split(str(item))
    target, escenario = clasificar_escenario_fecgsyndb(rec_name)
    if target is None:
        # Descartar explícitamente contracciones (c1), cambios de FC (c2), gemelos (c4), etc.
        return None

    indices_cruz = [3, 12, 15, 27]
    try:
        pn_path = f"fecgsyndb/1.0.0/{sub_folder}" if sub_folder else "fecgsyndb/1.0.0"
        record = wfdb.rdrecord(rec_name, pn_dir=pn_path)
        sig_4ch = np.asarray(record.p_signal[:, indices_cruz], dtype=np.float64)
        fs = float(record.fs)

        if target_fs is not None and abs(fs - target_fs) > 1e-3:
            sig_4ch, fs = _remuestrear_polifasico(sig_4ch, fs, target_fs)

        feats = procesar_registro_individual(sig_4ch, fs)
        if feats is not None:
            feats["Registro"] = rec_name
            feats["Dataset"] = "FECGSYNDB"
            feats["Target"] = int(target)
            return feats
    except Exception:
        pass
    return None


def filtrar_lista_fecgsyndb_c0_c3(lista_completa, total_objetivo=1500):
    """
    Filtra una lista de rutas de FECGSYNDB reteniendo únicamente `c0` (Target=0) y `c3` (Target=1),
    descartando con trazabilidad explícita `c1`, `c2`, `c4`, `c5`, etc., y realizando un muestreo
    estratificado balanceado entre `c0` y `c3` hasta `total_objetivo`.
    """
    casos_c0 = []
    casos_c3 = []
    conteo_descartados = Counter()

    for item in lista_completa:
        _, rec_name = os.path.split(str(item))
        target, motivo = clasificar_escenario_fecgsyndb(rec_name)
        if target == 0 and motivo == "c0":
            casos_c0.append(item)
        elif target == 1 and motivo == "c3":
            casos_c3.append(item)
        else:
            conteo_descartados[motivo] += 1

    cupo_por_clase = max(1, total_objetivo // 2)

    def _muestrear_uniforme(lista, cupo):
        if len(lista) <= cupo:
            return list(lista)
        paso = max(1, len(lista) // cupo)
        return lista[::paso][:cupo]

    sel_c0 = _muestrear_uniforme(casos_c0, cupo_por_clase)
    sel_c3 = _muestrear_uniforme(casos_c3, total_objetivo - len(sel_c0))
    seleccionados = sel_c0 + sel_c3

    resumen_trazabilidad = {
        "disponibles_c0": len(casos_c0),
        "disponibles_c3": len(casos_c3),
        "seleccionados_c0": len(sel_c0),
        "seleccionados_c3": len(sel_c3),
        "descartados_por_escenario": dict(sorted(conteo_descartados.items())),
    }
    return seleccionados, resumen_trazabilidad


def ejecutar_extraccion_masiva(max_workers=6, total_objetivo=1500):
    # 1. NIFEA DB: 24 pacientes únicos verificados (excluyendo NR_13 == ARR_02 y NR_14 == NR_07 por MD5)
    registros_nifea = obtener_registros_nifea_unicos()
    ya_procesados = obtener_registros_ya_procesados()

    # Limpieza defensiva si en un CSV previo existían duplicados MD5 prohibidos
    duplicados_en_csv = ya_procesados.intersection(NIFEA_DUPLICADOS_MD5_EXCLUIDOS)
    if duplicados_en_csv and os.path.exists(CSV_PATH):
        df_prev = pd.read_csv(CSV_PATH)
        df_prev = df_prev[~df_prev["Registro"].isin(NIFEA_DUPLICADOS_MD5_EXCLUIDOS)]
        df_prev.to_csv(CSV_PATH, index=False)
        ya_procesados = set(df_prev["Registro"].dropna().unique())
        print(
            f"[Auditoría MD5] Eliminados registros duplicados previos del CSV: {sorted(duplicados_en_csv)}"
        )

    pendientes_nifea = [r for r in registros_nifea if r not in ya_procesados]

    print(
        "\n--- Procesando NIFEA DB (Validación Clínica Real: 24 Pacientes Únicos) ---"
    )
    print(
        f"[Auditoría MD5] Excluidos explícitamente {sorted(NIFEA_DUPLICADOS_MD5_EXCLUIDOS)} "
        "(duplicados exactos de ARR_02 y NR_07)."
    )
    if pendientes_nifea:
        for rec in tqdm(
            pendientes_nifea,
            desc="NIFEA DB (24 únicos)",
            unit="paciente",
            dynamic_ncols=True,
        ):
            try:
                try:
                    sig_abd, fs, _, tho_ref = cargar_nifeadb_con_toracico(
                        rec, max_abd_channels=None
                    )
                except Exception:
                    sig_abd, fs, _ = stream_nifeadb(rec)
                    tho_ref = None

                ventanas = extraer_ventanas_homogeneas(
                    sig_abd, fs, thoracic_ref=tho_ref, duracion_ventana_s=60.0, paso_s=30.0
                )
                lote_paciente = []
                for feats in ventanas:
                    feats["Registro"] = rec
                    feats["Dataset"] = "NIFEA_DB"
                    feats["Target"] = 1 if "ARR" in rec else 0
                    lote_paciente.append(feats)
                guardar_lote_csv(lote_paciente)
            except Exception as e:
                print(f"\n[Aviso] Error procesando {rec}: {e}")
    else:
        print("Los 24 pacientes únicos de NIFEA DB ya se encuentran en el archivo CSV.")

    # 2. FECGSYNDB: Banco sintético controlado exclusivamente con escenario c3 (arritmia) vs c0 (basal)
    print(
        f"\n--- Procesando FECGSYNDB Controlado (c3 Extrasístoles vs c0 Basal, objetivo ~{total_objetivo}, {max_workers} hilos) ---"
    )
    try:
        lista_completa = wfdb.get_record_list("fecgsyndb")
    except Exception as e:
        print(f"Error consultando la lista remota de PhysioNet: {e}")
        return

    lista_seleccionada, trazabilidad = filtrar_lista_fecgsyndb_c0_c3(
        lista_completa, total_objetivo=total_objetivo
    )
    print(
        f"[Filtro Clínico FECGSYNDB] Disponibles c0 (Target=0): {trazabilidad['disponibles_c0']} | "
        f"c3 (Target=1): {trazabilidad['disponibles_c3']}"
    )
    print(
        f"[Filtro Clínico FECGSYNDB] Seleccionados -> c0: {trazabilidad['seleccionados_c0']}, "
        f"c3: {trazabilidad['seleccionados_c3']} | "
        f"Descartados explícitamente (no arritmia): {trazabilidad['descartados_por_escenario']}"
    )

    ya_procesados = obtener_registros_ya_procesados()
    casos_pendientes = [
        c for c in lista_seleccionada if os.path.split(str(c))[1] not in ya_procesados
    ]
    print(
        f"Casos válidos (c0/c3) pendientes a procesar: {len(casos_pendientes)} de {len(lista_seleccionada)}"
    )

    buffer = []
    batch_size = 15

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futuros = {
            executor.submit(procesar_un_caso_fecgsyndb, caso): caso
            for caso in casos_pendientes
        }

        for future in tqdm(
            as_completed(futuros),
            total=len(futuros),
            desc="FECGSYNDB (c3 vs c0)",
            unit="registro",
            dynamic_ncols=True,
        ):
            res = future.result()
            if res is not None:
                buffer.append(res)
                if len(buffer) >= batch_size:
                    guardar_lote_csv(buffer)
                    buffer = []

    if buffer:
        guardar_lote_csv(buffer)

    if os.path.exists(CSV_PATH):
        df_final = pd.read_csv(CSV_PATH)
        print("\n=======================================================")
        print("Extracción masiva finalizada con éxito.")
        print(f"Archivo generado: {CSV_PATH}")
        print(f"Total de registros consolidados: {len(df_final)}")
        print(
            f"Distribución por Dataset y Target:\n"
            f"{df_final.groupby(['Dataset', 'Target']).size().to_string()}"
        )
        print("=======================================================")


if __name__ == "__main__":
    ejecutar_extraccion_masiva(max_workers=6)
