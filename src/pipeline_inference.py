import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.append(str(CURRENT_DIR))

try:
    from src.preprocessing import imputar_nans_multicanal  # type: ignore
    from src.fqrs_detector import (  # type: ignore
        extraer_fqrs_optimo,
        calcular_sqi_senal_fetal,
        detectar_picos_maternos,
    )
    from src.feature_extraction import (  # type: ignore
        calcular_tacograma_rr,
        extraer_vector_caracteristicas_completo,
    )
except ImportError:
    from preprocessing import imputar_nans_multicanal  # type: ignore
    from fqrs_detector import (  # type: ignore
        extraer_fqrs_optimo,
        calcular_sqi_senal_fetal,
        detectar_picos_maternos,
    )
    from feature_extraction import (  # type: ignore
        calcular_tacograma_rr,
        extraer_vector_caracteristicas_completo,
    )

MODELS_DIR = PROJECT_ROOT / "models"

# Umbrales clínicos de calidad de señal fetal (bSQI) — Guardia dura H-11
UMBRAL_BSQI_BLOQUEO = 0.45
UMBRAL_BSQI_OPTIMO = 0.75
VEREDICTO_NO_CONCLUYENTE = "Señal No Concluyente — Reposicionar Electrodos"


def clasificar_calidad_bsqi(bsqi: float) -> str:
    """
    Clasifica la calidad bioeléctrica bSQI en tres niveles operativos (H-11):
    - 'rechazado_ruido': bSQI < 0.45 (bloqueo estricto de veredicto diagnóstico automático)
    - 'marginal_precaucion': 0.45 <= bSQI < 0.75 (calidad moderada, veredicto asistido con precaución)
    - 'optimo': bSQI >= 0.75 (calidad óptima)
    """
    try:
        val = float(bsqi)
    except (TypeError, ValueError):
        return "rechazado_ruido"
    if not np.isfinite(val) or val < UMBRAL_BSQI_BLOQUEO:
        return "rechazado_ruido"
    if val < UMBRAL_BSQI_OPTIMO:
        return "marginal_precaucion"
    return "optimo"


def _registrar_compatibilidad_sklearn():
    """Garantiza compatibilidad al deserializar artefactos entre versiones de scikit-learn."""
    try:
        import sklearn._loss as _sk_loss

        if "_loss" not in sys.modules:
            sys.modules["_loss"] = _sk_loss
    except Exception:
        pass


def _modelo_incluye_preprocesamiento(estimador, _visitados=None) -> bool:
    """
    Detecta de forma recursiva si el estimador cargado ya encapsula preprocesamiento
    interno (por ejemplo, un `sklearn.pipeline.Pipeline` con `SimpleImputer`/`RobustScaler`,
    o un `CalibratedClassifierCV` / calibrador que envuelve dicho `Pipeline`).
    Evita doble escalado cuando los artefactos ya integran escalador internamente.
    """
    if estimador is None:
        return False
    if _visitados is None:
        _visitados = set()
    obj_id = id(estimador)
    if obj_id in _visitados:
        return False
    _visitados.add(obj_id)

    cls_name = type(estimador).__name__.lower()

    # Caso 1: Pipeline de scikit-learn (o compatible con .steps)
    if hasattr(estimador, "steps") and isinstance(getattr(estimador, "steps"), (list, tuple)):
        steps = getattr(estimador, "steps")
        for step_name, step_obj in steps[:-1]:
            if step_obj is None or step_obj == "passthrough":
                continue
            s_name = str(step_name).lower()
            s_cls = type(step_obj).__name__.lower()
            if any(tok in s_name or tok in s_cls for tok in ("scaler", "imput", "transform", "preproc")):
                return True
            if hasattr(step_obj, "transform") and not hasattr(step_obj, "predict_proba"):
                return True
        if steps:
            return _modelo_incluye_preprocesamiento(steps[-1][1], _visitados)
        return False

    # Caso 2: CalibratedClassifierCV ya ajustado
    if hasattr(estimador, "calibrated_classifiers_"):
        cal_list = getattr(estimador, "calibrated_classifiers_", None) or []
        for cal_item in cal_list:
            for attr in ("estimator", "base_estimator"):
                sub = getattr(cal_item, attr, None)
                if sub is not None and _modelo_incluye_preprocesamiento(sub, _visitados):
                    return True

    # Caso 3: Wrappers genéricos (CalibratedClassifierCV sin ajustar, calibradores Platt, etc.)
    for attr in ("estimator", "base_estimator", "pipeline", "model", "base_model", "clf", "classifier"):
        sub = getattr(estimador, attr, None)
        if sub is not None and sub is not estimador:
            if _modelo_incluye_preprocesamiento(sub, _visitados):
                return True

    # Caso 4: Ensamble cuyos estimadores individuales son todos Pipelines
    if hasattr(estimador, "estimators_"):
        est_list = getattr(estimador, "estimators_", None) or []
        if len(est_list) > 0 and all(_modelo_incluye_preprocesamiento(e, _visitados) for e in est_list):
            return True

    return "pipeline" in cls_name


def _modelo_incluye_imputador(estimador, _visitados=None) -> bool:
    """Detecta si el estimador incluye un paso de imputación (SimpleImputer/KNNImputer/etc.)."""
    if estimador is None:
        return False
    if _visitados is None:
        _visitados = set()
    obj_id = id(estimador)
    if obj_id in _visitados:
        return False
    _visitados.add(obj_id)

    if hasattr(estimador, "steps") and isinstance(getattr(estimador, "steps"), (list, tuple)):
        for step_name, step_obj in getattr(estimador, "steps"):
            if step_obj is None or step_obj == "passthrough":
                continue
            s_name = str(step_name).lower()
            s_cls = type(step_obj).__name__.lower()
            if "imput" in s_name or "imput" in s_cls:
                return True
        return False

    if hasattr(estimador, "calibrated_classifiers_"):
        for cal_item in getattr(estimador, "calibrated_classifiers_", None) or []:
            for attr in ("estimator", "base_estimator"):
                sub = getattr(cal_item, attr, None)
                if sub is not None and _modelo_incluye_imputador(sub, _visitados):
                    return True

    for attr in ("estimator", "base_estimator", "pipeline", "model", "base_model", "clf", "classifier"):
        sub = getattr(estimador, attr, None)
        if sub is not None and sub is not estimador:
            if _modelo_incluye_imputador(sub, _visitados):
                return True

    return False


def _calcular_bpm_materno(picos_mat, fs: float) -> float:
    """Estima la frecuencia cardíaca materna mediana (bpm) a partir de picos mQRS."""
    if picos_mat is None or len(picos_mat) < 4 or fs <= 0:
        return 0.0
    rr_m = (np.diff(picos_mat) / float(fs)) * 1000.0
    rr_m_val = rr_m[(rr_m >= 380.0) & (rr_m <= 1300.0)]
    if len(rr_m_val) < 3:
        return 0.0
    return float(60000.0 / np.median(rr_m_val))


def agregar_probabilidades_paciente(probs, sqis):
    """
    Aplica la fórmula clínica de agregación multiventana a nivel de paciente:
        P_paciente = 0.65 * Media_ponderada_SQI + 0.35 * P75
    donde el peso de cada ventana es w_i = clip(SQI_i, 0.2, 1.0)^2.
    Retorna: (prob_final, prob_media_ponderada, prob_p75) en [0.0, 1.0].
    """
    probs_arr = np.asarray(probs, dtype=np.float64).ravel()
    sqis_arr = np.asarray(sqis, dtype=np.float64).ravel()
    if len(probs_arr) == 0:
        return 0.0, 0.0, 0.0

    w = np.clip(sqis_arr, 0.2, 1.0) ** 2
    p_wmean = float(np.sum(probs_arr * w) / (np.sum(w) + 1e-12))
    p_p75 = float(np.percentile(probs_arr, 75))
    prob_final = float(np.clip(0.65 * p_wmean + 0.35 * p_p75, 0.0, 1.0))
    return prob_final, p_wmean, p_p75


def _agregar_features_ponderadas(vectores_validos, sqis_validos) -> dict:
    """
    Calcula un vector de biomarcadores agregado a nivel de paciente mediante promedio
    ponderado por calidad de señal (w = clip(SQI, 0.2, 1.0)^2) sobre todas las ventanas válidas.
    """
    if not vectores_validos:
        return {}
    if len(vectores_validos) == 1:
        return dict(vectores_validos[0])

    w = np.clip(np.asarray(sqis_validos, dtype=np.float64), 0.2, 1.0) ** 2
    w_sum = float(np.sum(w)) + 1e-12

    keys = list(vectores_validos[0].keys())
    agregado = {}
    for k in keys:
        vals = []
        valid_mask = []
        for v in vectores_validos:
            val = v.get(k, np.nan)
            try:
                fval = float(val)
                ok = np.isfinite(fval)
            except (TypeError, ValueError):
                fval = np.nan
                ok = False
            vals.append(fval)
            valid_mask.append(ok)

        mask_arr = np.asarray(valid_mask, dtype=bool)
        if np.any(mask_arr):
            vals_arr = np.asarray(vals, dtype=np.float64)[mask_arr]
            w_sub = w[mask_arr]
            agregado[k] = float(np.sum(vals_arr * w_sub) / (np.sum(w_sub) + 1e-12))
        else:
            agregado[k] = 0.0

    agregado["SQI"] = float(np.mean(sqis_validos))
    if "Num_Latidos_Validos" in agregado:
        agregado["Num_Latidos_Validos"] = float(np.sum([v.get("Num_Latidos_Validos", 0.0) for v in vectores_validos]))
    return agregado


class DiagnosticoArritmiaFetalPipeline:
    """
    Pipeline clínico de inferencia multiventana (60 s / paso 30 s, 50% solapamiento)
    para detección no invasiva de arritmias fetales (ni-fECG).
    Compatible tanto con artefactos separados (`scaler_fhrv.pkl` + `detector_arritmias_fetal.pkl`)
    como con modelos encapsulados en `sklearn.pipeline.Pipeline` o `CalibratedClassifierCV`.
    """

    def __init__(
        self,
        models_dir=None,
        modelo=None,
        scaler=None,
        feature_names=None,
        umbral_decision=None,
    ):
        _registrar_compatibilidad_sklearn()

        if modelo is not None and feature_names is not None:
            self.models_dir = Path(models_dir) if models_dir else MODELS_DIR
            self.modelo = modelo
            self.scaler = scaler
            self.feature_names = list(feature_names)
            self.umbral_decision = float(umbral_decision) if umbral_decision is not None else 0.48
        else:
            base_models = Path(models_dir) if models_dir else MODELS_DIR
            self.models_dir = base_models
            modelo_path = base_models / "detector_arritmias_fetal.pkl"
            scaler_path = base_models / "scaler_fhrv.pkl"
            features_path = base_models / "feature_names.pkl"
            threshold_path = base_models / "decision_threshold.pkl"

            if not all(p.exists() for p in [modelo_path, features_path, threshold_path]):
                raise FileNotFoundError(
                    f"Artefactos del modelo no encontrados en '{base_models}'. Ejecute src/model_trainer.py primero."
                )

            self.modelo = joblib.load(modelo_path)
            self.feature_names = list(joblib.load(features_path))
            self.umbral_decision = float(joblib.load(threshold_path))
            self.scaler = joblib.load(scaler_path) if scaler_path.exists() else None

        self.modelo_incluye_escalado = _modelo_incluye_preprocesamiento(self.modelo)
        self.modelo_incluye_imputador = _modelo_incluye_imputador(self.modelo)

        if not self.modelo_incluye_escalado and self.scaler is None:
            raise FileNotFoundError(
                f"El modelo cargado no incluye escalador interno y falta 'scaler_fhrv.pkl' en '{self.models_dir}'."
            )

    def _valores_relleno_nan(self) -> np.ndarray:
        """Retorna valores de respaldo finitos (mediana del escalador si existe, o 0.0)."""
        n_feats = len(self.feature_names)
        if self.scaler is not None and hasattr(self.scaler, "center_"):
            center = np.asarray(getattr(self.scaler, "center_"), dtype=np.float64).ravel()
            if len(center) == n_feats and np.all(np.isfinite(center)):
                return center
        return np.zeros(n_feats, dtype=np.float64)

    def preparar_matriz_features(self, X, permitir_nans: bool = False) -> np.ndarray:
        """
        Convierte un dict, lista de dicts, DataFrame o array (1D/2D) en una matriz
        float64 de forma `(n_samples, len(self.feature_names))` alineada a `self.feature_names`
        en escala clínica cruda.
        """
        n_feats = len(self.feature_names)

        if isinstance(X, dict):
            row = [X.get(f, np.nan) for f in self.feature_names]
            arr = np.asarray([row], dtype=np.float64)
        elif isinstance(X, pd.DataFrame):
            df_tmp = X.copy()
            for col in self.feature_names:
                if col not in df_tmp.columns:
                    df_tmp[col] = np.nan
            arr = np.asarray(df_tmp[self.feature_names].to_numpy(dtype=np.float64), dtype=np.float64)
        elif isinstance(X, (list, tuple)) and len(X) > 0 and isinstance(X[0], dict):
            rows = [[d.get(f, np.nan) for f in self.feature_names] for d in X]
            arr = np.asarray(rows, dtype=np.float64)
        else:
            arr = np.asarray(X, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            if arr.shape[1] != n_feats:
                raise ValueError(
                    f"Se esperaban {n_feats} características ({self.feature_names[:3]}...), "
                    f"pero se recibieron {arr.shape[1]}."
                )

        # Reemplazar infinitos por NaN
        arr = np.where(np.isfinite(arr), arr, np.nan)

        if not permitir_nans and np.isnan(arr).any():
            fill_vals = self._valores_relleno_nan()
            nan_rows, nan_cols = np.where(np.isnan(arr))
            arr = arr.copy()
            arr[nan_rows, nan_cols] = fill_vals[nan_cols]

        return arr

    def transformar_features(self, X) -> np.ndarray:
        """
        Aplica `self.scaler.transform` únicamente si el modelo no incluye ya un escalador
        interno, previniendo doble escalado.
        """
        arr = self.preparar_matriz_features(X, permitir_nans=self.modelo_incluye_imputador)
        if not self.modelo_incluye_escalado and self.scaler is not None:
            return np.asarray(self.scaler.transform(arr), dtype=np.float64)
        return arr

    def predict_proba_desde_features(
        self,
        X,
        return_positive_only: bool = False,
        ya_escalado: bool = False,
    ) -> np.ndarray:
        """
        Predice probabilidades del ensamble/pipeline COMPLETO a partir de un DataFrame,
        diccionario o array en escala clínica cruda (o ya escalado si `ya_escalado=True`).
        Evita doble escalado cuando `self.modelo` es un `Pipeline` o `CalibratedClassifierCV`
        que envuelve un `Pipeline`. Diseñado para inferencia consistente y explicabilidad SHAP.
        """
        arr = self.preparar_matriz_features(X, permitir_nans=self.modelo_incluye_imputador)

        if not ya_escalado and not self.modelo_incluye_escalado and self.scaler is not None:
            x_in = self.scaler.transform(arr)
        else:
            x_in = arr

        raw_probs = np.asarray(self.modelo.predict_proba(x_in), dtype=np.float64)
        if raw_probs.ndim == 1:
            p1 = np.clip(raw_probs, 0.0, 1.0)
            probs = np.column_stack([1.0 - p1, p1])
        elif raw_probs.shape[1] == 1:
            p1 = np.clip(raw_probs[:, 0], 0.0, 1.0)
            probs = np.column_stack([1.0 - p1, p1])
        else:
            probs = raw_probs

        if return_positive_only:
            return np.asarray(probs[:, 1], dtype=np.float64)
        return probs

    def predict_proba_clase_positiva(self, X, ya_escalado: bool = False) -> np.ndarray:
        """Retorna un vector 1D con la probabilidad de la clase 1 (Arritmia) para SHAP."""
        return self.predict_proba_desde_features(
            X, return_positive_only=True, ya_escalado=ya_escalado
        )

    def _predecir_ventana(self, vector_completo) -> float:
        return float(self.predict_proba_desde_features(vector_completo, return_positive_only=True)[0])

    @staticmethod
    def _generar_limites_ventanas(
        n_samples: int,
        fs: float,
        duracion_ventana_s: float = 60.0,
        paso_s: float = 30.0,
    ):
        """
        Genera límites homogéneos de ventanas de 60 s con paso de 30 s (solapamiento 50%):
        - T < 60 s: una sola ventana `[0, n_samples)`.
        - T == 60 s: una sola ventana `[0, win_pts)`.
        - 60 s < T < 90 s: ventana inicial `[0, win_pts)` y, si hay >= 5 s restantes,
          ventana final alineada `[n_samples - win_pts, n_samples)` (ambas de 60 s exactos).
        - T >= 90 s: rejilla homogénea idéntica a `src/build_dataset.py` (`step = 30 s`).
        """
        if n_samples <= 0 or fs <= 0:
            return []

        win_pts = int(round(duracion_ventana_s * fs))
        step_pts = max(1, int(round(paso_s * fs)))

        if n_samples <= win_pts:
            return [(0, n_samples)]

        inicios = list(range(0, n_samples - win_pts + 1, step_pts))
        if len(inicios) == 1 and (n_samples - win_pts) >= int(round(5.0 * fs)):
            inicios.append(n_samples - win_pts)

        return [(ini, ini + win_pts) for ini in inicios]

    def diagnosticar(
        self,
        sig_cruda_abd,
        fs: float = 1000.0,
        thoracic_ref=None,
        duracion_ventana_s: float = 60.0,
        paso_s: float = 30.0,
        umbral_decision=None,
        progreso_callback=None,
    ):
        """
        Ejecuta el pipeline clínico completo sobre un registro multicanal abdominal:
        1. Estima picos maternos globales de referencia (imputando NaNs si existen).
        2. Segmenta SIEMPRE registros con duración >= 60 s en ventanas homogéneas de 60 s
           con paso de 30 s (solapamiento 50%), manteniendo la escala temporal exacta del
           entrenamiento (evitando distorsiones de `Signal_Energy` y capturando arritmias
           paroxísticas a lo largo de toda la grabación).
        3. Agrega probabilidades por paciente con la fórmula clínica:
           `0.65 * Media_ponderada_SQI + 0.35 * P75`.
        4. Expone métricas globales, detalle por ventana (`SQI`, `Prob`), `sqi_promedio`/`bsqi`,
           biomarcadores agregados/representativos (para tarjetas y SHAP) y trazos DSP de una
           ventana representativa de alta calidad para visualización en la UI.
        """
        sig_cruda_abd = np.asarray(sig_cruda_abd, dtype=np.float64)
        if sig_cruda_abd.ndim == 1:
            sig_cruda_abd = sig_cruda_abd[:, np.newaxis]

        fs = float(fs)
        n_samples = int(sig_cruda_abd.shape[0])
        duracion_total_s = n_samples / fs if fs > 0 else 0.0
        umbral_activo = (
            float(umbral_decision) if umbral_decision is not None else float(self.umbral_decision)
        )

        tho_arr = None
        if thoracic_ref is not None:
            tho_cand = np.asarray(thoracic_ref, dtype=np.float64).ravel()
            if len(tho_cand) == n_samples:
                tho_arr = tho_cand

        # Detección materna global segura frente a NaN/Inf
        sig_para_mat = (
            imputar_nans_multicanal(sig_cruda_abd, fs=fs)
            if not np.all(np.isfinite(sig_cruda_abd))
            else sig_cruda_abd
        )
        tho_para_mat = None
        if tho_arr is not None:
            tho_para_mat = (
                imputar_nans_multicanal(tho_arr[:, np.newaxis], fs=fs).ravel()
                if not np.all(np.isfinite(tho_arr))
                else tho_arr
            )

        picos_mat_global, _ = detectar_picos_maternos(
            sig_para_mat, fs=fs, thoracic_ref=tho_para_mat
        )
        bpm_materno_global = _calcular_bpm_materno(picos_mat_global, fs)

        limites = self._generar_limites_ventanas(
            n_samples=n_samples,
            fs=fs,
            duracion_ventana_s=duracion_ventana_s,
            paso_s=paso_s,
        )
        total_ventanas = len(limites)

        detalle_ventanas = []
        ventanas_validas_meta = []  # (idx_ventana_1based, inicio_s, fin_s, vector, sqi, prob)

        # Ventana representativa para visualización DSP (máxima calidad SQI entre ventanas válidas)
        mejor_vis = None  # dict con waveforms + metadatos
        mejor_fallback = None  # respaldo si ninguna ventana alcanza el mínimo de latidos

        for idx_w, (inicio, fin) in enumerate(limites):
            if progreso_callback is not None:
                try:
                    progreso_callback(idx_w + 1, total_ventanas)
                except Exception:
                    pass

            sub_s = sig_cruda_abd[inicio:fin]
            sub_t = tho_arr[inicio:fin] if tho_arr is not None else None
            dur_w_s = (fin - inicio) / fs

            picos_mat_w = (
                picos_mat_global[(picos_mat_global >= inicio) & (picos_mat_global < fin)] - inicio
            )
            bpm_mat_w = _calcular_bpm_materno(picos_mat_w, fs)
            if bpm_mat_w <= 0.0:
                bpm_mat_w = bpm_materno_global

            pks_w, fecg_w, fuentes_w, idx_fetal_w, sig_filt_w = extraer_fqrs_optimo(
                sub_s, fs, return_intermediates=True, thoracic_ref=sub_t
            )
            _, sqi_w = calcular_sqi_senal_fetal(
                fecg_w,
                pks_w,
                fs=fs,
                bpm_materno=bpm_mat_w if bpm_mat_w > 0.0 else None,
                picos_maternos=picos_mat_w if len(picos_mat_w) >= 4 else None,
            )
            sqi_w = float(np.clip(sqi_w, 0.0, 1.0))

            v_w = extraer_vector_caracteristicas_completo(pks_w, fs)
            v_w["SQI"] = sqi_w
            v_w["BPM_Materno"] = float(bpm_mat_w)

            num_lat_val = int(v_w.get("Num_Latidos_Validos", 0))
            min_latidos = 25 if dur_w_s >= 45.0 else 10
            es_valida = (len(pks_w) >= min_latidos) and (num_lat_val >= min_latidos)

            prob_w = self._predecir_ventana(v_w) if es_valida else None

            info_win = {
                "ventana": idx_w + 1,
                "inicio_s": round(inicio / fs, 2),
                "fin_s": round(fin / fs, 2),
                "duracion_s": round(dur_w_s, 2),
                "num_picos_fqrs": int(len(pks_w)),
                "num_picos_maternos": int(len(picos_mat_w)),
                "num_latidos_validos": num_lat_val,
                "SQI": sqi_w,
                "bsqi": sqi_w,
                "Prob": float(prob_w) if prob_w is not None else None,
                "valida": bool(es_valida),
                "BPM_mean": float(v_w.get("BPM_mean", 0.0)),
                "BPM_Materno": float(bpm_mat_w),
                "SDNN": float(v_w.get("SDNN", 0.0)),
                "Ectopic_Beat_Ratio": float(v_w.get("Ectopic_Beat_Ratio", 0.0)),
            }
            detalle_ventanas.append(info_win)

            if es_valida and prob_w is not None:
                ventanas_validas_meta.append(
                    (idx_w + 1, info_win["inicio_s"], info_win["fin_s"], v_w, sqi_w, float(prob_w))
                )
                score_vis = (sqi_w, num_lat_val)
                if mejor_vis is None or score_vis > mejor_vis["score_vis"]:
                    mejor_vis = {
                        "score_vis": score_vis,
                        "info": info_win,
                        "vector": v_w,
                        "picos_fqrs": pks_w,
                        "picos_maternos": picos_mat_w,
                        "fecg_ica": fecg_w,
                        "fuentes": fuentes_w,
                        "idx_fetal": int(idx_fetal_w),
                        "sig_filtrada": sig_filt_w,
                    }
            else:
                score_fb = (len(pks_w), sqi_w)
                if mejor_fallback is None or score_fb > mejor_fallback["score_fb"]:
                    mejor_fallback = {
                        "score_fb": score_fb,
                        "info": info_win,
                        "vector": v_w,
                        "picos_fqrs": pks_w,
                        "picos_maternos": picos_mat_w,
                        "fecg_ica": fecg_w,
                        "fuentes": fuentes_w,
                        "idx_fetal": int(idx_fetal_w),
                        "sig_filtrada": sig_filt_w,
                    }

        # Respaldo controlado si ninguna ventana alcanzó min_latidos pero existe una con >=10 picos
        es_fallback_parcial = False
        if not ventanas_validas_meta and mejor_fallback is not None:
            fb_pks = mejor_fallback["picos_fqrs"]
            fb_vec = mejor_fallback["vector"]
            if len(fb_pks) >= 10 and int(fb_vec.get("Num_Latidos_Validos", 0)) >= 5:
                prob_fb = self._predecir_ventana(fb_vec)
                sqi_fb = float(mejor_fallback["info"]["SQI"])
                mejor_fallback["info"]["Prob"] = float(prob_fb)
                ventanas_validas_meta.append(
                    (
                        mejor_fallback["info"]["ventana"],
                        mejor_fallback["info"]["inicio_s"],
                        mejor_fallback["info"]["fin_s"],
                        fb_vec,
                        sqi_fb,
                        float(prob_fb),
                    )
                )
                mejor_vis = mejor_fallback
                es_fallback_parcial = True

        # Caso de señal totalmente insuficiente (< 10 picos en toda la grabación)
        if not ventanas_validas_meta or mejor_vis is None:
            fb = mejor_fallback or {}
            v_empty = fb.get("vector", {})
            return {
                "error": "Señal insuficiente o calidad muy baja para identificar complejos fQRS fetales.",
                "diagnostico": VEREDICTO_NO_CONCLUYENTE,
                "es_arritmia": None,
                "bloqueado_por_sqi": True,
                "nivel_calidad_bsqi": "rechazado_ruido",
                "probabilidad_arritmia": 0.0,
                "probabilidad_final": 0.0,
                "probabilidad_media_ponderada": 0.0,
                "probabilidad_p75": 0.0,
                "confianza": 0.0,
                "umbral_usado": umbral_activo,
                "sqi": 0.0,
                "sqi_global": 0.0,
                "sqi_promedio": 0.0,
                "bsqi": 0.0,
                "bpm_materno": bpm_materno_global,
                "duracion_total_s": float(duracion_total_s),
                "num_ventanas": 0,
                "num_ventanas_totales": total_ventanas,
                "detalle_ventanas": detalle_ventanas,
                "ventana_representativa": fb.get("info", {}),
                "ventana_shap": fb.get("info", {}),
                "picos_fqrs": fb.get("picos_fqrs", np.array([], dtype=int)),
                "picos_maternos": fb.get("picos_maternos", picos_mat_global),
                "fecg_ica": fb.get("fecg_ica", np.array([], dtype=np.float64)),
                "fuentes": fb.get("fuentes", np.array([], dtype=np.float64)),
                "idx_fetal": int(fb.get("idx_fetal", -1)),
                "sig_filtrada": fb.get("sig_filtrada", np.array([], dtype=np.float64)),
                "tacograma_rr": np.array([], dtype=np.float64),
                "metricas_fhrv": v_empty,
                "features_agregadas": v_empty,
                "features_representativas": v_empty,
                "features_shap": v_empty,
            }

        probs_win = [item[5] for item in ventanas_validas_meta]
        sqis_win = [item[4] for item in ventanas_validas_meta]
        vectores_win = [item[3] for item in ventanas_validas_meta]

        prob_arritmia, prob_wmean, prob_p75 = agregar_probabilidades_paciente(probs_win, sqis_win)
        sqi_global = float(np.mean(sqis_win))

        features_agregadas = _agregar_features_ponderadas(vectores_win, sqis_win)
        features_agregadas["SQI"] = sqi_global
        features_agregadas["BPM_Materno"] = float(bpm_materno_global)

        # Seleccionar ventana clínica más alineada con la probabilidad agregada del paciente para SHAP
        # (garantiza coherencia entre la explicación SHAP de 1 ventana real y el veredicto global)
        mejor_shap_item = min(
            ventanas_validas_meta,
            key=lambda item: (abs(item[5] - prob_arritmia), -item[4]),
        )
        ventana_shap_info = {
            "ventana": mejor_shap_item[0],
            "inicio_s": mejor_shap_item[1],
            "fin_s": mejor_shap_item[2],
            "SQI": float(mejor_shap_item[4]),
            "Prob": float(mejor_shap_item[5]),
        }
        features_shap = dict(mejor_shap_item[3])

        tacograma_rr_rep = calcular_tacograma_rr(mejor_vis["picos_fqrs"], fs)

        # Guardia dura H-11: si bSQI < 0.45 bloquear veredicto diagnóstico automático categórico
        nivel_calidad_bsqi = clasificar_calidad_bsqi(sqi_global)
        bloqueado_por_sqi = nivel_calidad_bsqi == "rechazado_ruido"

        if bloqueado_por_sqi:
            es_arritmia = None
            diagnostico_texto = VEREDICTO_NO_CONCLUYENTE
            confianza_pct = 0.0
        else:
            es_arritmia = int(prob_arritmia >= umbral_activo)
            diagnostico_texto = (
                "Patológico / Arritmia Fetal" if es_arritmia == 1 else "Ritmo Fetal Normal (Control)"
            )
            confianza_pct = (prob_arritmia if es_arritmia == 1 else (1.0 - prob_arritmia)) * 100.0

        return {
            "diagnostico": diagnostico_texto,
            "es_arritmia": es_arritmia,
            "bloqueado_por_sqi": bloqueado_por_sqi,
            "nivel_calidad_bsqi": nivel_calidad_bsqi,
            "probabilidad_arritmia": prob_arritmia * 100.0,
            "probabilidad_final": prob_arritmia,
            "probabilidad_media_ponderada": prob_wmean,
            "probabilidad_p75": prob_p75,
            "confianza": confianza_pct,
            "umbral_usado": umbral_activo,
            "sqi": sqi_global,
            "sqi_global": sqi_global,
            "sqi_promedio": sqi_global,
            "bsqi": sqi_global,
            "bpm_materno": bpm_materno_global,
            "duracion_total_s": float(duracion_total_s),
            "num_ventanas": len(ventanas_validas_meta),
            "num_ventanas_totales": total_ventanas,
            "es_fallback_pocos_latidos": es_fallback_parcial,
            "detalle_ventanas": detalle_ventanas,
            "ventana_representativa": mejor_vis["info"],
            "ventana_shap": ventana_shap_info,
            "picos_fqrs": mejor_vis["picos_fqrs"],
            "picos_maternos": mejor_vis["picos_maternos"],
            "fecg_ica": mejor_vis["fecg_ica"],
            "fuentes": mejor_vis["fuentes"],
            "idx_fetal": mejor_vis["idx_fetal"],
            "sig_filtrada": mejor_vis["sig_filtrada"],
            "tacograma_rr": tacograma_rr_rep,
            "metricas_fhrv": features_agregadas,
            "features_agregadas": features_agregadas,
            "features_representativas": dict(mejor_vis["vector"]),
            "features_shap": features_shap,
        }


if __name__ == "__main__":
    from data_loader import cargar_nifeadb_con_toracico

    pipeline = DiagnosticoArritmiaFetalPipeline()
    for test_rec in ["ARR_02", "NR_02"]:
        sig, fs, _, tho = cargar_nifeadb_con_toracico(test_rec, max_abd_channels=None)
        resultado = pipeline.diagnosticar(sig, fs, thoracic_ref=tho)
        print(f"\n--- RESULTADO INFERENCIA CLÍNICA: {test_rec} ---")
        print(f"Diagnóstico   : {resultado['diagnostico']}")
        print(
            f"Probabilidad  : {resultado['probabilidad_arritmia']:.2f}% de Arritmia "
            f"(Umbral: {resultado['umbral_usado']*100:.0f}%, Ventanas: {resultado['num_ventanas']}/{resultado['num_ventanas_totales']})"
        )
        print(f"Calidad (bSQI): {resultado['bsqi']*100:.1f}%")
        print(
            f"BPM Fetal     : {resultado['metricas_fhrv'].get('BPM_mean', 0.0):.1f} bpm | "
            f"BPM Materno: {resultado['bpm_materno']:.1f} bpm"
        )
        print(
            f"SDNN          : {resultado['metricas_fhrv'].get('SDNN', 0.0):.1f} ms | "
            f"Ectopic Ratio: {resultado['metricas_fhrv'].get('Ectopic_Beat_Ratio', 0.0):.1f}%"
        )
