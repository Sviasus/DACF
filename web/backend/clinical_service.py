"""
Servicio clínico central de CardioFetal Web.

Envuelve `DiagnosticoArritmiaFetalPipeline` (sin modificar `DACF/src/` ni `DACF/models/`)
con paridad matemática 1:1 respecto a `DACF/app.py`, gestión acotada de memoria RAM
mediante cachés LRU thread-safe (`OrderedDict` + `Lock`), guardia dura H-11 (`bSQI < 0.45`),
auditoría ciega Out-Of-Fold (Nested LOPO) y explicabilidad SHAP diferida sobre el ensamble
completo (H-07).
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import importlib
import io
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
from typing import Any, Generic, Optional, TypeVar

import numpy as np
import pandas as pd
import wfdb

from web.backend.downsampling import downsample_clinical_waveforms

# Configuración de rutas hacia DACF y DACF/src sin tocar archivos existentes
BACKEND_DIR = Path(__file__).resolve().parent
WEB_DIR = BACKEND_DIR.parent
DACF_ROOT = WEB_DIR.parent
SRC_DIR = DACF_ROOT / "src"
MODELS_DIR = DACF_ROOT / "models"
DATA_DIR = DACF_ROOT / "data"
DATASET_FEATURES_PATH = DATA_DIR / "dataset_features.csv"
OOF_AUDIT_PATH = DATA_DIR / "oof_audit_predictions.csv"

for _p in (str(DACF_ROOT), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.data_loader import _remuestrear_polifasico  # type: ignore  # noqa: E402
from src.pipeline_inference import (  # type: ignore  # noqa: E402
    DiagnosticoArritmiaFetalPipeline,
    UMBRAL_BSQI_BLOQUEO,
    UMBRAL_BSQI_OPTIMO,
    VEREDICTO_NO_CONCLUYENTE,
    clasificar_calidad_bsqi,
)

shap: Any = None
try:
    shap = importlib.import_module("shap")
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


T = TypeVar("T")


class ClinicalInputError(ValueError):
    """Error de validación de parámetros o archivos de entrada del usuario (HTTP 400)."""


class AnalysisNotFoundError(KeyError):
    """Error cuando un `analysis_id` no existe en caché ni es recuperable (HTTP 404)."""


class BoundedLRUCache(Generic[T]):
    """Caché LRU estrictamente acotada y segura entre hilos (`OrderedDict` + `Lock`)."""

    def __init__(self, max_entries: int) -> None:
        if max_entries < 1:
            raise ValueError("max_entries debe ser >= 1")
        self.max_entries = int(max_entries)
        self._store: OrderedDict[str, T] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[T]:
        with self._lock:
            if key not in self._store:
                return None
            self._store.move_to_end(key)
            return self._store[key]

    def set(self, key: str, value: T) -> None:
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                self._store[key] = value
            else:
                self._store[key] = value
                while len(self._store) > self.max_entries:
                    self._store.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)


# Catálogo clínico canónico de biomarcadores en español con unidades y agrupación editorial
# Grupos exactos:
# - "Dominio Temporal"
# - "Ectopia e Irregularidad"
# - "Espectral y Tiempo-Frecuencia"
# - "Dinámica No Lineal"
# - "Calidad y Energía"
BIOMARKER_CATALOG: list[tuple[str, str, str, str]] = [
    # Dominio Temporal
    ("BPM_mean", "Frecuencia Cardíaca Fetal Media", "Dominio Temporal", "bpm"),
    ("BPM_Materno", "Frecuencia Cardíaca Materna Ref.", "Dominio Temporal", "bpm"),
    ("SDNN", "SDNN (Variabilidad Global)", "Dominio Temporal", "ms"),
    ("RMSSD", "RMSSD (Variabilidad Corto Plazo)", "Dominio Temporal", "ms"),
    ("RR_variance", "Varianza de Intervalos RR", "Dominio Temporal", "ms²"),
    ("RR_min", "Intervalo RR Mínimo", "Dominio Temporal", "ms"),
    ("RR_max", "Intervalo RR Máximo", "Dominio Temporal", "ms"),
    ("RR_range", "Rango Dinámico RR", "Dominio Temporal", "ms"),
    ("pNN50", "pNN50 (Saltos > 50 ms)", "Dominio Temporal", "%"),
    ("pNN20", "pNN20 (Saltos > 20 ms)", "Dominio Temporal", "%"),
    ("RR_skewness", "Asimetría RR (Skewness)", "Dominio Temporal", "adim."),
    ("RR_kurtosis", "Curtosis RR (Colas Pesadas)", "Dominio Temporal", "adim."),
    # Ectopia e Irregularidad
    ("Ectopic_Beat_Ratio", "Índice de Ectopia", "Ectopia e Irregularidad", "%"),
    ("Prematurity_Index", "Índice de Prematuridad", "Ectopia e Irregularidad", "adim."),
    ("Compensatory_Pause_Ratio", "Razón de Pausa Compensatoria", "Ectopia e Irregularidad", "adim."),
    ("CV_RR_Robust", "Coef. de Variación Robusto (IQR)", "Ectopia e Irregularidad", "%"),
    ("nRMSSD", "RMSSD Normalizado (nRMSSD)", "Ectopia e Irregularidad", "%"),
    ("Bradytachy_Score", "Desviación ACOG/FIGO (110–160 bpm)", "Ectopia e Irregularidad", "bpm"),
    # Espectral y Tiempo-Frecuencia
    ("VLF", "Potencia Muy Baja Frecuencia (VLF)", "Espectral y Tiempo-Frecuencia", "ms²"),
    ("LF", "Potencia Baja Frecuencia (LF)", "Espectral y Tiempo-Frecuencia", "ms²"),
    ("HF", "Potencia Alta Frecuencia (HF)", "Espectral y Tiempo-Frecuencia", "ms²"),
    ("LF_HF_ratio", "Balance Autonómico LF/HF", "Espectral y Tiempo-Frecuencia", "adim."),
    ("STFT_Power_Mean", "Potencia Media STFT", "Espectral y Tiempo-Frecuencia", "ms²"),
    ("STFT_Power_Var", "Varianza Temporal de Potencia STFT", "Espectral y Tiempo-Frecuencia", "ms⁴"),
    ("STFT_LF_HF_Mean", "Balance Dinámico STFT LF/HF", "Espectral y Tiempo-Frecuencia", "adim."),
    ("STFT_Spectral_Entropy", "Entropía Espectral STFT", "Espectral y Tiempo-Frecuencia", "adim."),
    # Dinámica No Lineal
    ("SD1", "Poincaré SD1 (Eje Transversal)", "Dinámica No Lineal", "ms"),
    ("SD2", "Poincaré SD2 (Eje Longitudinal)", "Dinámica No Lineal", "ms"),
    ("SD1_SD2_ratio", "Razón Poincaré SD1/SD2", "Dinámica No Lineal", "adim."),
    ("SampEn", "Entropía Muestral (SampEn)", "Dinámica No Lineal", "nats"),
    ("DFA_alpha1", "Fluctuación Fractal DFA α1", "Dinámica No Lineal", "adim."),
    # Calidad y Energía
    ("SQI", "Índice de Calidad Fetal (bSQI)", "Calidad y Energía", "0–1"),
    ("Signal_Energy", "Energía Dinámica dRR", "Calidad y Energía", "ms²"),
    ("Signal_Power", "Potencia Dinámica Media dRR", "Calidad y Energía", "ms²"),
    ("Num_Latidos_Validos", "Latidos Válidos Acumulados", "Calidad y Energía", "latidos"),
]

BIOMARKER_META_MAP: dict[str, tuple[str, str, str]] = {
    key: (label, group, unit) for key, label, group, unit in BIOMARKER_CATALOG
}

NIFEA_CONTROL_RECORDS = [f"NR_{i:02d}" for i in range(1, 13)]
NIFEA_ARR_RECORDS = [f"ARR_{i:02d}" for i in range(1, 13)]
NIFEA_RECORDS = NIFEA_CONTROL_RECORDS + NIFEA_ARR_RECORDS
CINC_A_RECORDS = [f"a{i:02d}" for i in range(1, 76)]
CINC_B_RECORDS = [f"b{i:02d}" for i in range(1, 101)]


def _finite_float(val: Any, default: float = 0.0, decimals: Optional[int] = None) -> float:
    """Convierte a `float` finito seguro para JSON."""
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(fval):
        return default
    return round(fval, decimals) if decimals is not None else fval


def _optional_finite_float(val: Any, decimals: Optional[int] = None) -> Optional[float]:
    """Convierte a `float` finito o `None` si el valor es nulo o no finito."""
    if val is None:
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fval):
        return None
    return round(fval, decimals) if decimals is not None else fval


def _sanitize_json(obj: Any) -> Any:
    """Sanitiza recursivamente cualquier `NaN`/`Inf` o escalar NumPy para JSON estricto."""
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        fval = float(obj)
        return fval if math.isfinite(fval) else 0.0
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    return obj


def _separar_canales_abdominales_y_toracico(
    p_sig_mat: np.ndarray, sig_names: list[str]
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Paridad 1:1 con `DACF/app.py`: separa derivaciones abdominales de un eventual
    canal torácico materno ('ECG' / 'Thorax' / 'Chest').
    """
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


def _huella_senal(sig_arr: np.ndarray, fs: float, thoracic_ref: Optional[np.ndarray] = None) -> str:
    """Genera una huella SHA-1 determinística de la señal (independiente del umbral)."""
    h = hashlib.sha1()
    h.update(f"{sig_arr.shape}|{fs:.4f}".encode("utf-8"))
    n = sig_arr.shape[0]
    step = max(1, n // 4096)
    h.update(np.ascontiguousarray(sig_arr[::step]).tobytes())
    if thoracic_ref is not None:
        tho_c = np.asarray(thoracic_ref, dtype=np.float64).ravel()
        h.update(b"|tho|")
        h.update(np.ascontiguousarray(tho_c[::step]).tobytes())
    return h.hexdigest()


def _extraer_shap_1d_clase_positiva(shap_output: Any, explainer: Any) -> tuple[np.ndarray, float]:
    """
    Paridad 1:1 con `DACF/app.py`: extrae `(valores_shap_1d, valor_base)` para la clase
    positiva (Arritmia = 1) de forma compatible entre distintas versiones de SHAP.
    """
    valor_base: Optional[float] = None
    valores: Any = None

    if hasattr(shap_output, "values"):
        valores = np.asarray(shap_output.values, dtype=np.float64)
        base_raw = getattr(shap_output, "base_values", None)
        if base_raw is not None:
            base_arr = np.asarray(base_raw, dtype=np.float64)
            if base_arr.ndim == 0:
                valor_base = float(base_arr)
            elif base_arr.ndim == 1:
                valor_base = float(
                    base_arr[1]
                    if (valores.ndim == 2 and valores.shape[-1] == 2 and len(base_arr) == 2)
                    else base_arr[0]
                )
            else:
                valor_base = float(
                    base_arr[0, 1] if base_arr.shape[-1] == 2 else base_arr.ravel()[0]
                )
    elif isinstance(shap_output, list):
        arr_c1 = np.asarray(
            shap_output[1] if len(shap_output) > 1 else shap_output[0], dtype=np.float64
        )
        valores = arr_c1
    else:
        valores = np.asarray(shap_output, dtype=np.float64)

    if valores.ndim == 3:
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


def evaluar_veredicto_clinico(
    prob_patologia: float,
    prob_media_ponderada: float,
    prob_p75: float,
    umbral_clinico: float,
    default_threshold: float,
    bsqi: float,
) -> dict[str, Any]:
    """
    Evalúa el veredicto clínico respetando estrictamente la guardia dura H-11 y la
    escala de tres estados asistidos de `DACF/app.py` (sin emojis en `titulo`).
    """
    bsqi_val = _finite_float(bsqi, default=0.0)
    prob_val = _finite_float(prob_patologia, default=0.0)
    prob_wmean_val = _finite_float(prob_media_ponderada, default=prob_val)
    prob_p75_val = _finite_float(prob_p75, default=prob_val)
    thr_val = _finite_float(umbral_clinico, default=default_threshold)
    def_thr_val = _finite_float(default_threshold, default=0.4138)

    nivel_calidad = clasificar_calidad_bsqi(bsqi_val)

    if nivel_calidad == "rechazado_ruido":
        return {
            "estado": "no_concluyente",
            "nivel_calidad": "rechazado_ruido",
            "titulo": VEREDICTO_NO_CONCLUYENTE,
            "detalle": (
                f"Trazo No Concluyente (bSQI = {bsqi_val:.3f} < {UMBRAL_BSQI_BLOQUEO:.2f}, "
                f"{bsqi_val * 100:.1f}% < 45%): la relación señal-ruido es insuficiente para emitir "
                "un diagnóstico automático confiable. Veredicto bloqueado para evitar falsas alarmas por "
                "artefactos electromiográficos o pérdida de contacto; reposicione los electrodos abdominales."
            ),
            "advertencia_calidad": (
                f"Calidad insuficiente (bSQI = {bsqi_val * 100:.1f}% < 45%): "
                "diagnóstico automático bloqueado por relación señal-ruido insuficiente."
            ),
            "bloqueado_por_sqi": True,
            "es_arritmia": None,
            "prob_patologia": round(prob_val, 4),
            "prob_media_ponderada": round(prob_wmean_val, 4),
            "prob_p75": round(prob_p75_val, 4),
            "umbral_clinico": round(thr_val, 4),
            "default_threshold": round(def_thr_val, 4),
            "bsqi": round(bsqi_val, 4),
        }

    advertencia_moderada: Optional[str] = None
    nota_calidad = f" | Calidad óptima (bSQI: {bsqi_val * 100:.1f}%)"
    if nivel_calidad == "marginal_precaucion":
        advertencia_moderada = (
            f"Calidad moderada / precaución (45% ≤ bSQI < 75% — actual: {bsqi_val * 100:.1f}%): "
            "se permite el veredicto asistido, pero se recomienda interpretar con cautela clínica."
        )
        nota_calidad = f" | Precaución: calidad moderada (bSQI: {bsqi_val * 100:.1f}%)"

    if prob_val < (thr_val - 0.10):
        estado = "normal"
        titulo = "Ritmo Fetal Normal (Control)"
        es_arritmia = 0
        detalle = (
            f"Probabilidad de arritmia: {prob_val * 100:.1f}% | "
            f"Certeza Normal: {(1.0 - prob_val) * 100:.1f}%"
            f"{nota_calidad}"
        )
    elif prob_val < thr_val:
        estado = "limite"
        titulo = "Observación Clínica (Límite)"
        es_arritmia = 0
        detalle = (
            f"Probabilidad de arritmia: {prob_val * 100:.1f}% | "
            f"Cercano al umbral clínico ({thr_val * 100:.1f}%)."
            f"{nota_calidad}"
        )
    else:
        estado = "alerta"
        titulo = "Patología / Arritmia Fetal"
        es_arritmia = 1
        detalle = (
            f"Probabilidad de arritmia: {prob_val * 100:.1f}% | "
            f"Supera umbral clínico ({thr_val * 100:.1f}%)."
            f"{nota_calidad}"
        )

    return {
        "estado": estado,
        "nivel_calidad": nivel_calidad,
        "titulo": titulo,
        "detalle": detalle,
        "advertencia_calidad": advertencia_moderada,
        "bloqueado_por_sqi": False,
        "es_arritmia": es_arritmia,
        "prob_patologia": round(prob_val, 4),
        "prob_media_ponderada": round(prob_wmean_val, 4),
        "prob_p75": round(prob_p75_val, 4),
        "umbral_clinico": round(thr_val, 4),
        "default_threshold": round(def_thr_val, 4),
        "bsqi": round(bsqi_val, 4),
    }


def _construir_fhrv_payload(tacograma_rr: Any) -> dict[str, Any]:
    """Construye el bloque `fhrv` (tacograma RR + Poincaré SD1/SD2) desde `tacograma_rr`."""
    if tacograma_rr is None:
        arr = np.empty(0, dtype=np.float64)
    else:
        raw = np.asarray(tacograma_rr, dtype=np.float64).ravel()
        arr = raw[np.isfinite(raw)]

    if arr.size == 0:
        return {
            "rr_ms": [],
            "poincare_x": [],
            "poincare_y": [],
            "sd1_ms": 0.0,
            "sd2_ms": 0.0,
            "rr_mean_ms": 0.0,
        }

    rr_list = np.round(arr, 2).tolist()
    if arr.size >= 2:
        poincare_x = rr_list[:-1]
        poincare_y = rr_list[1:]
        diff_rr = np.diff(arr)
        var_rr = float(np.var(arr, ddof=1))
        var_diff = float(np.var(diff_rr, ddof=1)) if diff_rr.size >= 2 else float(0.5 * (diff_rr[0] ** 2))
        sd1 = float(np.sqrt(max(0.0, 0.5 * var_diff)))
        sd2 = float(np.sqrt(max(0.0, 2.0 * var_rr - 0.5 * var_diff)))
    else:
        poincare_x = []
        poincare_y = []
        sd1 = 0.0
        sd2 = 0.0

    return {
        "rr_ms": rr_list,
        "poincare_x": poincare_x,
        "poincare_y": poincare_y,
        "sd1_ms": _finite_float(sd1, default=0.0, decimals=2),
        "sd2_ms": _finite_float(sd2, default=0.0, decimals=2),
        "rr_mean_ms": _finite_float(float(np.mean(arr)), default=0.0, decimals=2),
    }


def _construir_biomarkers_list(features_dict: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Construye la lista estructurada de biomarcadores agrupados en las 5 categorías clínicas
    del contrato, sanitizando `NaN`/`Inf`.
    """
    if not features_dict:
        return []

    out: list[dict[str, Any]] = []
    seen: set[str] = set()

    for key, label, group, unit in BIOMARKER_CATALOG:
        if key in features_dict:
            seen.add(key)
            out.append(
                {
                    "key": key,
                    "label": label,
                    "group": group,
                    "unit": unit,
                    "value": _finite_float(features_dict.get(key), default=0.0, decimals=4),
                }
            )

    for extra_key, extra_val in features_dict.items():
        if extra_key in seen:
            continue
        out.append(
            {
                "key": str(extra_key),
                "label": str(extra_key).replace("_", " "),
                "group": "Calidad y Energía",
                "unit": "adim.",
                "value": _finite_float(extra_val, default=0.0, decimals=4),
            }
        )

    return out


class ClinicalFetalService:
    """
    Orquestador singleton thread-safe para inferencia ni-fECG, catálogo clínico,
    auditoría OOF LOPO y explicabilidad SHAP diferida con memoria acotada (< 350 MB RAM).
    """

    def __init__(self) -> None:
        self._init_lock = threading.Lock()
        self._shap_lock = threading.Lock()

        # Cachés LRU estrictamente acotadas
        self._signal_cache: BoundedLRUCache[dict[str, Any]] = BoundedLRUCache(max_entries=3)
        self._analysis_cache: BoundedLRUCache[dict[str, Any]] = BoundedLRUCache(max_entries=8)
        self._shap_cache: BoundedLRUCache[dict[str, Any]] = BoundedLRUCache(max_entries=16)

        self._pipeline: Optional[DiagnosticoArritmiaFetalPipeline] = self._cargar_pipeline()
        self._df_oof: Optional[pd.DataFrame] = self._cargar_oof_csv()
        self._shap_explainer: Any = None
        self._shap_init_error: Optional[str] = None

    def _cargar_pipeline(self) -> Optional[DiagnosticoArritmiaFetalPipeline]:
        """Carga artefactos desde `models/` con respaldo de re-sincronización idéntico a `DACF/app.py`."""
        try:
            return DiagnosticoArritmiaFetalPipeline(models_dir=MODELS_DIR)
        except Exception:
            try:
                from src.model_trainer import cargar_dataset, entrenar_modelo_calibrado  # type: ignore

                if DATASET_FEATURES_PATH.exists():
                    X, y, groups, features, df_tr = cargar_dataset(str(DATASET_FEATURES_PATH))
                    mod, scl, fts, thr = entrenar_modelo_calibrado(
                        X, y, groups, features, df_train=df_tr
                    )
                    return DiagnosticoArritmiaFetalPipeline(
                        models_dir=MODELS_DIR,
                        modelo=mod,
                        scaler=scl,
                        feature_names=fts,
                        umbral_decision=float(thr),
                    )
            except Exception:
                return None
        return None

    def _cargar_oof_csv(self) -> Optional[pd.DataFrame]:
        if not OOF_AUDIT_PATH.exists():
            return None
        try:
            df = pd.read_csv(OOF_AUDIT_PATH)
            if df.empty or "Registro" not in df.columns:
                return None
            return df
        except Exception:
            return None

    @property
    def default_threshold(self) -> float:
        if self._pipeline is not None:
            return round(float(self._pipeline.umbral_decision), 4)
        return 0.4138

    def _normalizar_umbral(self, threshold: Optional[float]) -> float:
        if threshold is None:
            return self.default_threshold
        val = _optional_finite_float(threshold)
        if val is None:
            return self.default_threshold
        if not (0.01 <= val <= 0.99):
            raise ClinicalInputError("El parámetro `threshold` debe estar entre 0.01 y 0.99.")
        return float(val)

    # ----------------- ENDPOINTS DE METADATOS -----------------
    def get_health(self) -> dict[str, Any]:
        feature_count = len(self._pipeline.feature_names) if self._pipeline is not None else 0
        return {
            "status": "ok" if self._pipeline is not None else "degraded",
            "model_loaded": self._pipeline is not None,
            "shap_available": bool(SHAP_AVAILABLE and DATASET_FEATURES_PATH.exists()),
            "default_threshold": self.default_threshold,
            "bsqi_thresholds": {
                "block": float(UMBRAL_BSQI_BLOQUEO),
                "optimal": float(UMBRAL_BSQI_OPTIMO),
            },
            "feature_count": int(feature_count),
        }

    def get_catalog(self) -> dict[str, Any]:
        nifea_records = []
        for rec_id in NIFEA_RECORDS:
            is_ctrl = rec_id.startswith("NR_")
            is_local = (DATA_DIR / "nifeadb" / f"{rec_id}.hea").exists()
            nifea_records.append(
                {
                    "id": rec_id,
                    "group": "control" if is_ctrl else "arrhythmia",
                    "group_label": "Control Sano" if is_ctrl else "Arritmia Clínica",
                    "local": bool(is_local),
                }
            )

        cinc_a_records = [
            {
                "id": rec_id,
                "group": "cinc_a",
                "group_label": "Set-A",
                "local": bool((DATA_DIR / "cinc2013_real" / "set-a" / f"{rec_id}.hea").exists()),
            }
            for rec_id in CINC_A_RECORDS
        ]

        cinc_b_records = [
            {
                "id": rec_id,
                "group": "cinc_b",
                "group_label": "Set-B",
                "local": bool((DATA_DIR / "cinc2013_real" / "set-b" / f"{rec_id}.hea").exists()),
            }
            for rec_id in CINC_B_RECORDS
        ]

        return {
            "default_threshold": self.default_threshold,
            "bsqi_thresholds": {
                "block": float(UMBRAL_BSQI_BLOQUEO),
                "optimal": float(UMBRAL_BSQI_OPTIMO),
            },
            "datasets": {
                "nifea": {
                    "id": "nifea",
                    "label": "Cohorte Clínica NIFEA",
                    "short_label": "NIFEA Clínica",
                    "description": "24 grabaciones clínicas reales verificadas (12 controles sanos, 12 arritmias fetales)",
                    "records": nifea_records,
                },
                "cinc_a": {
                    "id": "cinc_a",
                    "label": "PhysioNet CinC 2013 · Set-A",
                    "short_label": "CinC Set-A",
                    "description": "75 registros abdominales multicanal (a01 – a75)",
                    "records": cinc_a_records,
                },
                "cinc_b": {
                    "id": "cinc_b",
                    "label": "PhysioNet CinC 2013 · Set-B",
                    "short_label": "CinC Set-B",
                    "description": "100 registros de validación clínica (b01 – b100)",
                    "records": cinc_b_records,
                },
            },
        }

    # ----------------- AUDITORÍA OOF LOPO -----------------
    def _obtener_oof_audit(self, dataset: str, record_id: str) -> dict[str, Any]:
        empty_audit = {
            "available": False,
            "registro": record_id if dataset == "nifea" else None,
            "prob_oof_lopo": None,
            "pred_oof_lopo": None,
            "umbral_lopo_fold": None,
            "prob_oof_sgkf": None,
            "target_real": None,
            "n_ventanas_oof": 0,
        }
        if dataset != "nifea" or self._df_oof is None or "Registro" not in self._df_oof.columns:
            return empty_audit

        sub = self._df_oof[
            self._df_oof["Registro"].astype(str).str.strip() == str(record_id).strip()
        ]
        if sub.empty:
            return empty_audit

        def _col_val(col_name: str) -> Any:
            if col_name not in sub.columns:
                return None
            serie = sub[col_name].dropna()
            if serie.empty:
                return None
            return serie.iloc[0]

        prob_lopo = _optional_finite_float(_col_val("Prob_OOF_LOPO_Paciente"), decimals=4)
        pred_raw = _optional_finite_float(_col_val("Pred_OOF_LOPO_Paciente"))
        pred_lopo = int(round(pred_raw)) if pred_raw is not None else None
        umbral_fold = _optional_finite_float(_col_val("Umbral_LOPO_Fold"), decimals=4)
        prob_sgkf = _optional_finite_float(_col_val("Prob_OOF_SGKF_Paciente"), decimals=4)
        target_raw = _optional_finite_float(_col_val("Target"))
        target_real = int(round(target_raw)) if target_raw is not None else None

        if prob_lopo is None and pred_lopo is None:
            return empty_audit

        return {
            "available": True,
            "registro": str(record_id).strip(),
            "prob_oof_lopo": prob_lopo,
            "pred_oof_lopo": pred_lopo,
            "umbral_lopo_fold": umbral_fold,
            "prob_oof_sgkf": prob_sgkf,
            "target_real": target_real,
            "n_ventanas_oof": int(len(sub)),
        }

    # ----------------- CARGA DE SEÑALES CON PARIDAD 1:1 -----------------
    def _cargar_senal_preset(self, dataset: str, record_id: str) -> dict[str, Any]:
        dataset_norm = str(dataset).strip().lower()
        rec_norm = str(record_id).strip()

        if dataset_norm == "nifea":
            if rec_norm not in NIFEA_RECORDS:
                raise ClinicalInputError(
                    f"Registro NIFEA inválido `{rec_norm}`. Valores permitidos: NR_01..NR_12, ARR_01..ARR_12."
                )
        elif dataset_norm == "cinc_a":
            if rec_norm not in CINC_A_RECORDS:
                raise ClinicalInputError(
                    f"Registro CinC Set-A inválido `{rec_norm}`. Valores permitidos: a01..a75."
                )
        elif dataset_norm == "cinc_b":
            if rec_norm not in CINC_B_RECORDS:
                raise ClinicalInputError(
                    f"Registro CinC Set-B inválido `{rec_norm}`. Valores permitidos: b01..b100."
                )
        else:
            raise ClinicalInputError(
                f"Dataset desconocido `{dataset}`. Use `nifea`, `cinc_a` o `cinc_b`."
            )

        sig_key = f"{dataset_norm}:{rec_norm}"
        cached_sig = self._signal_cache.get(sig_key)
        if cached_sig is not None:
            return cached_sig

        if dataset_norm == "nifea":
            local_path = DATA_DIR / "nifeadb" / rec_norm
            if local_path.with_suffix(".hea").exists():
                rec = wfdb.rdrecord(str(local_path))
                origen = "Disco Local"
            else:
                rec = wfdb.rdrecord(rec_norm, pn_dir="nifeadb/1.0.0")
                origen = "PhysioNet Cloud"

            p_sig = getattr(rec, "p_signal", None)
            rec_fs = float(getattr(rec, "fs", 1000.0) or 1000.0)
            sig_names = list(getattr(rec, "sig_name", []) or [])
            if p_sig is None:
                raise ClinicalInputError(f"No se pudo leer señal bioeléctrica de `{rec_norm}`.")

            p_sig_mat = np.asarray(p_sig, dtype=np.float64)
            signal_abd, thoracic_ref = _separar_canales_abdominales_y_toracico(p_sig_mat, sig_names)

            target_fs = 1000.0
            if abs(rec_fs - target_fs) > 1e-3 and rec_fs > 0:
                signal_abd, fs_final = _remuestrear_polifasico(signal_abd, rec_fs, target_fs)
                if thoracic_ref is not None:
                    thoracic_ref, _ = _remuestrear_polifasico(
                        thoracic_ref[:, None], rec_fs, target_fs
                    )
                    thoracic_ref = thoracic_ref.ravel()
            else:
                fs_final = rec_fs

            sample_name = f"NIFEA DB · {rec_norm}"
            sig_out = np.array(signal_abd, dtype=np.float64, copy=True)
            tho_out = (
                np.array(thoracic_ref, dtype=np.float64, copy=True)
                if thoracic_ref is not None
                else None
            )
        else:
            subfolder = "set-a" if dataset_norm == "cinc_a" else "set-b"
            pn_dir = f"challenge-2013/1.0.0/{subfolder}"
            set_label = "Set-A" if dataset_norm == "cinc_a" else "Set-B"
            local_path = DATA_DIR / "cinc2013_real" / subfolder / rec_norm

            if local_path.with_suffix(".hea").exists():
                rec = wfdb.rdrecord(str(local_path))
                origen = "Disco Local"
            else:
                rec = wfdb.rdrecord(rec_norm, pn_dir=pn_dir)
                origen = "PhysioNet Cloud"

            p_sig = getattr(rec, "p_signal", None)
            fs_final = float(getattr(rec, "fs", 1000.0) or 1000.0)
            if p_sig is None:
                raise ClinicalInputError(f"No se pudo extraer señal del registro `{rec_norm}`.")

            sample_name = f"CinC 2013 {set_label} · {rec_norm}"
            sig_out = np.array(p_sig, dtype=np.float64, copy=True)
            tho_out = None

        sha1_sig = _huella_senal(sig_out, fs_final, tho_out)
        entry = {
            "sig_raw": sig_out,
            "fs": float(fs_final),
            "source": origen,
            "thoracic_ref": tho_out,
            "sample_name": sample_name,
            "dataset": dataset_norm,
            "record_id": rec_norm,
            "sha1": sha1_sig,
        }
        self._signal_cache.set(sig_key, entry)
        return entry

    # ----------------- EJECUCIÓN Y EMPAQUETADO EN MEMORIA ACOTADA -----------------
    def _ejecutar_y_cachear_diagnostico(
        self,
        analysis_id: str,
        sig_raw: np.ndarray,
        fs: float,
        thoracic_ref: Optional[np.ndarray],
        sample_name: str,
        dataset: str,
        record_id: str,
        source: str,
    ) -> dict[str, Any]:
        cached = self._analysis_cache.get(analysis_id)
        if cached is not None:
            return cached

        if self._pipeline is None:
            raise RuntimeError(
                "El pipeline clínico de inferencia no está disponible. Verifique `DACF/models/`."
            )

        resultado = self._pipeline.diagnosticar(
            sig_raw,
            fs=fs,
            thoracic_ref=thoracic_ref,
            duracion_ventana_s=60.0,
            paso_s=30.0,
        )

        error_msg: Optional[str] = resultado.get("error")
        sqi_global = _finite_float(resultado.get("sqi_global", resultado.get("sqi", 0.0)))
        sqi_promedio = _finite_float(resultado.get("sqi_promedio", sqi_global))
        bsqi = _finite_float(resultado.get("bsqi", sqi_promedio))
        bpm_materno = _finite_float(resultado.get("bpm_materno", 0.0))
        num_ventanas = int(resultado.get("num_ventanas", 0))
        num_ventanas_totales = int(resultado.get("num_ventanas_totales", 0))
        duration_s = _finite_float(
            resultado.get("duracion_total_s", (len(sig_raw) / fs) if fs > 0 else 0.0), decimals=2
        )

        prob_final = _finite_float(
            resultado.get(
                "probabilidad_final",
                _finite_float(resultado.get("probabilidad_arritmia", 0.0)) / 100.0,
            )
        )
        prob_wmean = _finite_float(resultado.get("probabilidad_media_ponderada", prob_final))
        prob_p75 = _finite_float(resultado.get("probabilidad_p75", prob_final))

        fqrs_peaks_arr = np.asarray(resultado.get("picos_fqrs", []), dtype=np.int32).ravel()
        mqrs_peaks_arr = np.asarray(resultado.get("picos_maternos", []), dtype=np.int32).ravel()

        fecg_raw = resultado.get("fecg_ica", np.empty(0, dtype=np.float32))
        sig_filt_raw = resultado.get("sig_filtrada", np.empty(0, dtype=np.float32))

        # Almacenar únicamente Canal 1 y fECG aislado en float32 (descartando `fuentes` multicanal)
        fecg_f32 = np.asarray(fecg_raw, dtype=np.float32).ravel()
        sig_filt_arr = np.asarray(sig_filt_raw)
        if sig_filt_arr.ndim == 2 and sig_filt_arr.shape[1] > 0:
            abd_ch1_f32 = np.asarray(sig_filt_arr[:, 0], dtype=np.float32).ravel()
        else:
            abd_ch1_f32 = np.asarray(sig_filt_arr, dtype=np.float32).ravel()

        ventana_rep_raw = dict(resultado.get("ventana_representativa") or {})
        rep_ini = _finite_float(ventana_rep_raw.get("inicio_s", 0.0), decimals=2)
        rep_fin = _finite_float(ventana_rep_raw.get("fin_s", 0.0), decimals=2)
        rep_dur = _finite_float(
            ventana_rep_raw.get("duracion_s", max(0.0, rep_fin - rep_ini)), decimals=2
        )
        rep_bsqi = _finite_float(
            ventana_rep_raw.get("bsqi", ventana_rep_raw.get("SQI", bsqi)), decimals=4
        )
        rep_prob = _optional_finite_float(ventana_rep_raw.get("Prob"), decimals=4)

        representative_window = {
            "ventana": int(ventana_rep_raw.get("ventana", 1) or 1),
            "inicio_s": rep_ini,
            "fin_s": rep_fin,
            "duracion_s": rep_dur,
            "bsqi": rep_bsqi,
            "prob": rep_prob,
        }

        waveforms = downsample_clinical_waveforms(
            fecg_ica=fecg_f32,
            sig_filtrada=abd_ch1_f32,
            picos_fqrs=fqrs_peaks_arr,
            picos_maternos=mqrs_peaks_arr,
            fs=fs,
            t_offset_s=rep_ini,
            target_points=6000,
        )

        rr_clean_f32 = np.asarray(resultado.get("tacograma_rr", []), dtype=np.float32).ravel()
        fhrv_payload = _construir_fhrv_payload(rr_clean_f32)

        features_dict = dict(
            resultado.get("features_agregadas") or resultado.get("metricas_fhrv") or {}
        )
        features_shap = dict(resultado.get("features_shap") or features_dict)
        ventana_shap_raw = dict(resultado.get("ventana_shap") or {})

        summary = {
            "bpm_fetal": _finite_float(features_dict.get("BPM_mean", 0.0), decimals=2),
            "bpm_materno": _finite_float(bpm_materno, decimals=2),
            "sdnn_ms": _finite_float(features_dict.get("SDNN", 0.0), decimals=2),
            "rmssd_ms": _finite_float(features_dict.get("RMSSD", 0.0), decimals=2),
            "ectopic_ratio_pct": _finite_float(
                features_dict.get("Ectopic_Beat_Ratio", 0.0), decimals=2
            ),
            "bsqi": round(bsqi, 4),
            "num_ventanas_validas": num_ventanas,
            "num_ventanas_totales": num_ventanas_totales,
            "num_latidos_ventana_rep": int(len(fqrs_peaks_arr)),
        }

        windows_clean: list[dict[str, Any]] = []
        for w in resultado.get("detalle_ventanas") or []:
            windows_clean.append(
                {
                    "ventana": int(w.get("ventana", 1)),
                    "inicio_s": _finite_float(w.get("inicio_s", 0.0), decimals=2),
                    "fin_s": _finite_float(w.get("fin_s", 0.0), decimals=2),
                    "duracion_s": _finite_float(w.get("duracion_s", 60.0), decimals=2),
                    "SQI": _finite_float(w.get("SQI", w.get("bsqi", 0.0)), decimals=4),
                    "Prob": _optional_finite_float(w.get("Prob"), decimals=4),
                    "BPM_mean": _finite_float(w.get("BPM_mean", 0.0), decimals=2),
                    "BPM_Materno": _finite_float(w.get("BPM_Materno", bpm_materno), decimals=2),
                    "SDNN": _finite_float(w.get("SDNN", 0.0), decimals=2),
                    "Ectopic_Beat_Ratio": _finite_float(
                        w.get("Ectopic_Beat_Ratio", 0.0), decimals=2
                    ),
                    "num_latidos_validos": int(w.get("num_latidos_validos", 0)),
                    "valida": bool(w.get("valida", False)),
                }
            )

        biomarkers = _construir_biomarkers_list(features_dict)
        oof_audit = self._obtener_oof_audit(dataset=dataset, record_id=record_id)

        shap_ventana_info = {
            "ventana": int(ventana_shap_raw.get("ventana", representative_window["ventana"]) or 1),
            "inicio_s": _finite_float(
                ventana_shap_raw.get("inicio_s", representative_window["inicio_s"]), decimals=2
            ),
            "fin_s": _finite_float(
                ventana_shap_raw.get("fin_s", representative_window["fin_s"]), decimals=2
            ),
            "bsqi": _finite_float(
                ventana_shap_raw.get("SQI", ventana_shap_raw.get("bsqi", bsqi)), decimals=4
            ),
            "prob": _optional_finite_float(
                ventana_shap_raw.get("Prob", prob_final if error_msg is None else None), decimals=4
            ),
        }

        artifact = {
            "analysis_id": analysis_id,
            "sample_name": sample_name,
            "dataset": dataset,
            "record_id": record_id,
            "source": source,
            "fs": round(float(fs), 2),
            "duration_s": duration_s,
            "error": error_msg,
            "prob_final": prob_final,
            "prob_wmean": prob_wmean,
            "prob_p75": prob_p75,
            "bsqi": bsqi,
            "summary": summary,
            "oof_audit": oof_audit,
            "representative_window": representative_window,
            "waveforms": waveforms,
            "fhrv": fhrv_payload,
            "windows": windows_clean,
            "biomarkers": biomarkers,
            "features_shap": {k: _finite_float(v, default=0.0) for k, v in features_shap.items()},
            "ventana_shap_info": shap_ventana_info,
            # Trazos compactos en float32 por si se requieren inspecciones posteriores
            "_fecg_f32": fecg_f32,
            "_abd_ch1_f32": abd_ch1_f32,
            "_tacograma_f32": rr_clean_f32,
        }

        self._analysis_cache.set(analysis_id, artifact)
        return artifact

    def _ensamblar_respuesta(self, artifact: dict[str, Any], threshold: float) -> dict[str, Any]:
        bsqi_efectivo = 0.0 if artifact["error"] is not None else artifact["bsqi"]
        verdict = evaluar_veredicto_clinico(
            prob_patologia=artifact["prob_final"],
            prob_media_ponderada=artifact["prob_wmean"],
            prob_p75=artifact["prob_p75"],
            umbral_clinico=threshold,
            default_threshold=self.default_threshold,
            bsqi=bsqi_efectivo,
        )

        v_shap = artifact["ventana_shap_info"]
        shap_eligible = bool(
            not verdict["bloqueado_por_sqi"]
            and artifact["error"] is None
            and SHAP_AVAILABLE
            and bool(artifact["features_shap"])
        )

        shap_meta = {
            "eligible": shap_eligible,
            "ventana": v_shap["ventana"],
            "inicio_s": v_shap["inicio_s"],
            "fin_s": v_shap["fin_s"],
            "bsqi": v_shap["bsqi"],
            "prob_ventana": v_shap["prob"],
        }

        response = {
            "analysis_id": artifact["analysis_id"],
            "sample_name": artifact["sample_name"],
            "dataset": artifact["dataset"],
            "record_id": artifact["record_id"],
            "source": artifact["source"],
            "fs": artifact["fs"],
            "duration_s": artifact["duration_s"],
            "error": artifact["error"],
            "verdict": verdict,
            "summary": artifact["summary"],
            "oof_audit": artifact["oof_audit"],
            "representative_window": artifact["representative_window"],
            "waveforms": artifact["waveforms"],
            "fhrv": artifact["fhrv"],
            "windows": artifact["windows"],
            "biomarkers": artifact["biomarkers"],
            "shap_meta": shap_meta,
        }
        return _sanitize_json(response)

    # ----------------- ENDPOINTS DE ANÁLISIS -----------------
    def analyze_preset(
        self, dataset: str, record_id: str, threshold: Optional[float] = None
    ) -> dict[str, Any]:
        thr = self._normalizar_umbral(threshold)
        dataset_norm = str(dataset).strip().lower()
        rec_norm = str(record_id).strip()

        # Verificar primero si ya existe el diagnóstico cacheado por ID determinístico
        # (evita incluso leer el disco/PhysioNet cuando solo se mueve el slider `threshold`)
        prefix_id = f"{dataset_norm}__{rec_norm}"
        cached_direct = self._analysis_cache.get(prefix_id)
        if cached_direct is not None:
            return self._ensamblar_respuesta(cached_direct, threshold=thr)

        sig_entry = self._cargar_senal_preset(dataset_norm, rec_norm)
        # ID determinístico recuperable respaldado por validación de huella SHA-1
        analysis_id = prefix_id

        artifact = self._ejecutar_y_cachear_diagnostico(
            analysis_id=analysis_id,
            sig_raw=sig_entry["sig_raw"],
            fs=sig_entry["fs"],
            thoracic_ref=sig_entry["thoracic_ref"],
            sample_name=sig_entry["sample_name"],
            dataset=sig_entry["dataset"],
            record_id=sig_entry["record_id"],
            source=sig_entry["source"],
        )
        return self._ensamblar_respuesta(artifact, threshold=thr)

    def analyze_upload(
        self,
        uploaded_files: list[tuple[str, bytes]],
        fs: Optional[float] = 1000.0,
        threshold: Optional[float] = None,
    ) -> dict[str, Any]:
        if not uploaded_files:
            raise ClinicalInputError(
                "No se recibieron archivos. Suba un archivo `.csv` o el par `.dat` + `.hea`."
            )

        thr = self._normalizar_umbral(threshold)
        fs_val = _optional_finite_float(fs)
        if fs_val is None:
            fs_val = 1000.0
        if not (100.0 <= fs_val <= 5000.0):
            raise ClinicalInputError(
                "La frecuencia de muestreo `fs` debe estar entre 100 Hz y 5000 Hz."
            )

        csv_item = next(
            ((os.path.basename(name), data) for name, data in uploaded_files if name.lower().endswith(".csv")),
            None,
        )
        dat_item = next(
            ((os.path.basename(name), data) for name, data in uploaded_files if name.lower().endswith(".dat")),
            None,
        )
        hea_item = next(
            ((os.path.basename(name), data) for name, data in uploaded_files if name.lower().endswith(".hea")),
            None,
        )

        sig_raw: Optional[np.ndarray] = None
        thoracic_ref: Optional[np.ndarray] = None
        fs_effective = float(fs_val)
        record_id = "upload"
        sample_name = "Archivo Subido"

        if csv_item is not None:
            csv_name, csv_bytes = csv_item
            if not csv_bytes:
                raise ClinicalInputError(f"El archivo CSV `{csv_name}` está vacío.")
            try:
                df_subido = pd.read_csv(io.BytesIO(csv_bytes))
                num_df = df_subido.select_dtypes(include=[np.number])
                if num_df.empty:
                    # Respaldo para CSV sin cabecera
                    df_no_hdr = pd.read_csv(io.BytesIO(csv_bytes), header=None)
                    num_df = df_no_hdr.select_dtypes(include=[np.number])
                sig_raw = np.asarray(num_df.values, dtype=np.float64)
            except Exception as exc:
                raise ClinicalInputError(f"Error leyendo archivo CSV `{csv_name}`: {exc}") from exc

            if sig_raw.size == 0 or sig_raw.shape[0] < int(max(100, fs_effective * 3)):
                raise ClinicalInputError(
                    f"El archivo `{csv_name}` no contiene suficientes muestras numéricas válidas (mínimo 3 segundos)."
                )
            record_id = os.path.splitext(csv_name)[0] or "csv_upload"
            sample_name = csv_name

        elif dat_item is not None and hea_item is not None:
            dat_name, dat_bytes = dat_item
            hea_name, hea_bytes = hea_item
            if not dat_bytes or not hea_bytes:
                raise ClinicalInputError("Los archivos WFDB `.dat` y `.hea` no pueden estar vacíos.")

            base_dat = os.path.splitext(dat_name)[0]
            base_hea = os.path.splitext(hea_name)[0]
            if base_dat != base_hea:
                raise ClinicalInputError(
                    f"Los nombres base WFDB deben coincidir (`{dat_name}` vs `{hea_name}`)."
                )

            with tempfile.TemporaryDirectory(prefix="cardiofetal_wfdb_") as tmp_dir:
                p_dat = os.path.join(tmp_dir, dat_name)
                p_hea = os.path.join(tmp_dir, hea_name)
                with open(p_dat, "wb") as f_out:
                    f_out.write(dat_bytes)
                with open(p_hea, "wb") as f_out:
                    f_out.write(hea_bytes)

                try:
                    record = wfdb.rdrecord(os.path.join(tmp_dir, base_hea))
                except Exception as exc:
                    raise ClinicalInputError(
                        f"Error interpretando registro WFDB `{base_hea}`: {exc}"
                    ) from exc

                p_sig_up = getattr(record, "p_signal", None)
                fs_up = float(getattr(record, "fs", 1000.0) or 1000.0)
                sig_names_up = list(getattr(record, "sig_name", []) or [])
                if p_sig_up is None:
                    raise ClinicalInputError(
                        f"El registro WFDB `{base_hea}` no contiene señal física válida (`p_signal`)."
                    )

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

                sig_raw = np.array(sig_abd_up, dtype=np.float64, copy=True)
                thoracic_ref = (
                    np.array(tho_up, dtype=np.float64, copy=True) if tho_up is not None else None
                )
                fs_effective = float(fs_up)
                record_id = base_hea
                sample_name = f"WFDB · {base_hea}"
        else:
            raise ClinicalInputError(
                "Formato no soportado. Suba un archivo `.csv`, o ambos archivos `.dat` y `.hea` simultáneamente."
            )

        sha1_hash = _huella_senal(sig_raw, fs_effective, thoracic_ref)
        analysis_id = f"upload__{sha1_hash[:16]}"

        artifact = self._ejecutar_y_cachear_diagnostico(
            analysis_id=analysis_id,
            sig_raw=sig_raw,
            fs=fs_effective,
            thoracic_ref=thoracic_ref,
            sample_name=sample_name,
            dataset="upload",
            record_id=record_id,
            source="Archivo Subido",
        )
        return self._ensamblar_respuesta(artifact, threshold=thr)

    # ----------------- EXPLICABILIDAD SHAP DIFERIDA (H-07 + H-11) -----------------
    def _obtener_explicador_shap(self) -> tuple[Any, Optional[str]]:
        """
        Inicializa perezosamente y cachea el `shap.Explainer` sobre `predict_proba_clase_positiva`
        del ensamble completo empleando las 24 medianas determinísticas de NIFEA DB (`DACF/app.py`).
        """
        if self._shap_explainer is not None:
            return self._shap_explainer, None

        with self._shap_lock:
            if self._shap_explainer is not None:
                return self._shap_explainer, None

            if not SHAP_AVAILABLE or shap is None or self._pipeline is None:
                self._shap_init_error = "SHAP no está disponible en el entorno actual."
                return None, self._shap_init_error

            if not DATASET_FEATURES_PATH.exists():
                self._shap_init_error = (
                    f"No se encontró `{DATASET_FEATURES_PATH.name}` para construir el conjunto de fondo SHAP."
                )
                return None, self._shap_init_error

            try:
                df_bg = pd.read_csv(DATASET_FEATURES_PATH)
                if "Dataset" in df_bg.columns:
                    df_bg = df_bg[df_bg["Dataset"] == "NIFEA_DB"].copy()
                if "Registro" in df_bg.columns:
                    mask_dup = (
                        df_bg["Registro"].astype(str).isin(["NR_13", "NR_14"])
                        | df_bg["Registro"].astype(str).str.contains("_aug")
                    )
                    df_bg = df_bg[~mask_dup].copy()

                if df_bg.empty:
                    self._shap_init_error = (
                        "El archivo de características no contiene filas válidas de NIFEA_DB para el fondo SHAP."
                    )
                    return None, self._shap_init_error

                feature_names = list(self._pipeline.feature_names)
                for col in feature_names:
                    if col not in df_bg.columns:
                        df_bg[col] = np.nan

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

                bg_matrix = self._pipeline.preparar_matriz_features(
                    df_resumen, permitir_nans=False
                )
                pipeline_ref = self._pipeline

                def predict_fn_ensamble_completo(x_in: Any) -> np.ndarray:
                    return pipeline_ref.predict_proba_clase_positiva(x_in)

                self._shap_explainer = shap.Explainer(
                    predict_fn_ensamble_completo,
                    bg_matrix,
                    feature_names=feature_names,
                )
                self._shap_init_error = None
                return self._shap_explainer, None
            except Exception as exc:
                self._shap_init_error = str(exc)
                return None, self._shap_init_error

    @staticmethod
    def _parsear_preset_recuperable(analysis_id: str) -> Optional[tuple[str, str]]:
        """
        Extrae `(dataset, record_id)` si `analysis_id` corresponde a un registro preset
        (`nifea__ARR_02`, `cinc_a__a01`, `nifea:ARR_02`, etc.) para recarga transparente.
        """
        raw = str(analysis_id).strip()
        parts: list[str] = []
        if "__" in raw:
            parts = raw.split("__")
        elif ":" in raw:
            parts = raw.split(":")

        if len(parts) >= 2:
            ds = parts[0].strip().lower()
            rec = parts[1].strip()
            if ds in ("nifea", "cinc_a", "cinc_b") and rec:
                return ds, rec
        return None

    def get_shap_explanation(self, analysis_id: str) -> dict[str, Any]:
        req_id = str(analysis_id).strip()
        cached_shap = self._shap_cache.get(req_id)
        if cached_shap is not None:
            return cached_shap

        artifact = self._analysis_cache.get(req_id)
        if artifact is None:
            preset_pair = self._parsear_preset_recuperable(req_id)
            if preset_pair is not None:
                ds, rec = preset_pair
                canonical_id = f"{ds}__{rec}"
                artifact = self._analysis_cache.get(canonical_id)
                if artifact is None:
                    sig_entry = self._cargar_senal_preset(ds, rec)
                    artifact = self._ejecutar_y_cachear_diagnostico(
                        analysis_id=canonical_id,
                        sig_raw=sig_entry["sig_raw"],
                        fs=sig_entry["fs"],
                        thoracic_ref=sig_entry["thoracic_ref"],
                        sample_name=sig_entry["sample_name"],
                        dataset=sig_entry["dataset"],
                        record_id=sig_entry["record_id"],
                        source=sig_entry["source"],
                    )
            else:
                raise AnalysisNotFoundError(
                    f"No se encontró el análisis `{req_id}` en memoria activa. "
                    "Vuelva a ejecutar el análisis del archivo para generar su explicación SHAP."
                )

        canonical_key = artifact["analysis_id"]
        cached_canonical = self._shap_cache.get(canonical_key)
        if cached_canonical is not None:
            if canonical_key != req_id:
                out_copy = dict(cached_canonical)
                out_copy["analysis_id"] = req_id
                return out_copy
            return cached_canonical

        bsqi_val = 0.0 if artifact["error"] is not None else float(artifact["bsqi"])
        nivel_calidad = clasificar_calidad_bsqi(bsqi_val)
        ventana_info = dict(artifact["ventana_shap_info"])

        # Guardia dura H-11: si bSQI < 0.45 bloquear desglose SHAP
        if nivel_calidad == "rechazado_ruido" or artifact["error"] is not None:
            blocked_payload = _sanitize_json(
                {
                    "analysis_id": canonical_key,
                    "blocked_by_sqi": True,
                    "reason": (
                        f"Explicación diagnóstica retenida (bSQI = {bsqi_val * 100:.1f}% < 45%): "
                        f"dado que el registro fue clasificado como {VEREDICTO_NO_CONCLUYENTE}, "
                        "se omite el desglose SHAP de probabilidad patológica para evitar interpretar "
                        "intervalos RR contaminados por ruido o pérdida de contacto."
                    ),
                    "base_value": None,
                    "prob_shap": None,
                    "sum_contributions": None,
                    "ventana_info": ventana_info,
                    "contributions": [],
                }
            )
            self._shap_cache.set(canonical_key, blocked_payload)
            if canonical_key != req_id:
                out_alias = dict(blocked_payload)
                out_alias["analysis_id"] = req_id
                return out_alias
            return blocked_payload

        explainer, err_init = self._obtener_explicador_shap()
        if explainer is None or self._pipeline is None:
            unavailable_payload = _sanitize_json(
                {
                    "analysis_id": canonical_key,
                    "blocked_by_sqi": False,
                    "reason": err_init or "Explicador SHAP no disponible.",
                    "base_value": None,
                    "prob_shap": None,
                    "sum_contributions": None,
                    "ventana_info": ventana_info,
                    "contributions": [],
                }
            )
            return unavailable_payload

        features_para_shap = artifact["features_shap"]
        x_raw_mat = self._pipeline.preparar_matriz_features(features_para_shap, permitir_nans=False)
        n_feats = x_raw_mat.shape[1]
        max_evals = max(2 * n_feats + 1, 160)

        with self._shap_lock:
            try:
                shap_exp = explainer(x_raw_mat, max_evals=max_evals)
            except TypeError:
                shap_exp = explainer(x_raw_mat)

        valores_1d, valor_base = _extraer_shap_1d_clase_positiva(shap_exp, explainer)
        prob_shap = float(self._pipeline.predict_proba_clase_positiva(x_raw_mat)[0])
        sum_contrib = float(np.sum(valores_1d))

        feature_names = list(self._pipeline.feature_names)
        contributions: list[dict[str, Any]] = []
        for idx, feat_name in enumerate(feature_names):
            meta = BIOMARKER_META_MAP.get(feat_name)
            label = meta[0] if meta is not None else feat_name.replace("_", " ")
            unit = meta[2] if meta is not None else "adim."
            raw_val = _finite_float(x_raw_mat[0, idx], default=0.0, decimals=4)
            shap_val = _finite_float(valores_1d[idx], default=0.0, decimals=5)
            contributions.append(
                {
                    "feature": feat_name,
                    "label": label,
                    "unit": unit,
                    "raw_value": raw_val,
                    "shap_value": shap_val,
                }
            )

        # Ordenar descendentemente por magnitud absoluta de contribución SHAP
        contributions.sort(key=lambda item: abs(float(item["shap_value"])), reverse=True)

        shap_payload = _sanitize_json(
            {
                "analysis_id": canonical_key,
                "blocked_by_sqi": False,
                "reason": None,
                "base_value": _finite_float(valor_base, default=0.5, decimals=5),
                "prob_shap": _finite_float(prob_shap, default=0.0, decimals=5),
                "sum_contributions": _finite_float(sum_contrib, default=0.0, decimals=5),
                "ventana_info": ventana_info,
                "contributions": contributions,
            }
        )

        self._shap_cache.set(canonical_key, shap_payload)
        if canonical_key != req_id:
            out_alias = dict(shap_payload)
            out_alias["analysis_id"] = req_id
            return out_alias
        return shap_payload


_SERVICE_INSTANCE: Optional[ClinicalFetalService] = None
_SERVICE_LOCK = threading.Lock()


def get_clinical_service() -> ClinicalFetalService:
    """Retorna la instancia singleton thread-safe de `ClinicalFetalService`."""
    global _SERVICE_INSTANCE
    if _SERVICE_INSTANCE is None:
        with _SERVICE_LOCK:
            if _SERVICE_INSTANCE is None:
                _SERVICE_INSTANCE = ClinicalFetalService()
    return _SERVICE_INSTANCE
