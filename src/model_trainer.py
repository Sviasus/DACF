import os
import sys
from pathlib import Path
import joblib
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import (
    CalibratedClassifierCV,
    _CalibratedClassifier,
    _SigmoidCalibration,
)
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    LeaveOneGroupOut,
    StratifiedGroupKFold,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    ExtraTreesClassifier,
    VotingClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    f1_score,
    confusion_matrix,
    brier_score_loss,
    matthews_corrcoef,
)

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.append(str(CURRENT_DIR))

try:
    from feature_extraction import (
        ACOG_FIGO_BPM_MIN,
        ACOG_FIGO_BPM_MAX,
        calcular_bradytachy_score,
    )
except ImportError:
    from src.feature_extraction import (
        ACOG_FIGO_BPM_MIN,
        ACOG_FIGO_BPM_MAX,
        calcular_bradytachy_score,
    )

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)
CSV_PATH = DATA_DIR / "dataset_features.csv"
OOF_AUDIT_CSV_PATH = DATA_DIR / "oof_audit_predictions.csv"

OOF_AUDIT_COLUMNS = [
    "Registro",
    "Dataset",
    "Target",
    "SQI",
    "Prob_OOF_LOPO_Ventana",
    "Prob_OOF_LOPO_Paciente",
    "Pred_OOF_LOPO_Paciente",
    "Umbral_LOPO_Fold",
    "Prob_OOF_SGKF_Ventana",
    "Prob_OOF_SGKF_Paciente",
    "Pred_OOF_SGKF_Paciente",
]

# Biomarcadores clínicos seleccionados (26 características multimodales):
# Integra estadísticas temporales extendidas (SDNN, Varianza, Mínimo, Máximo, Rango, RMSSD, pNN50, pNN20),
# medidas de forma de distribución (Asimetría/Skewness, Curtosis), medidas energéticas (Energía, Potencia),
# biomarcadores de ectopia/arritmia clínica, dominio frecuencial (Welch LF, HF), dominio tiempo-frecuencia
# (STFT potencia media, varianza, balance LF/HF y entropía espectral) y dinámica no lineal (SD2, SampEn).
# Se emplea `Bradytachy_Score` (criterio obstétrico ACOG/FIGO 110-160 bpm, función única en
# `feature_extraction.calcular_bradytachy_score`) en lugar de `BPM_mean` crudo para penalizar
# únicamente desviaciones fuera de la banda normocárdica fetal sin sobreajustar a variaciones
# sinusales normales entre cohortes.
CLINICAL_FEATURES = [
    "SDNN",
    "RR_variance",
    "RR_min",
    "RR_max",
    "RR_range",
    "RMSSD",
    "pNN50",
    "pNN20",
    "RR_skewness",
    "RR_kurtosis",
    "Signal_Energy",
    "Signal_Power",
    "Ectopic_Beat_Ratio",
    "Prematurity_Index",
    "Compensatory_Pause_Ratio",
    "CV_RR_Robust",
    "nRMSSD",
    "Bradytachy_Score",
    "LF",
    "HF",
    "STFT_Power_Mean",
    "STFT_Power_Var",
    "STFT_LF_HF_Mean",
    "STFT_Spectral_Entropy",
    "SD2",
    "SampEn",
]


def _construir_estimador_base():
    """
    Ensamble híbrido clínico (Árboles de Decisión Someros + Regresión Logística Regularizada)
    que soporta nativamente `sample_weight` por paciente y captura tanto arritmias ectópicas
    (PAC/PVC) como bradicardias/taquicardias fetales sostenidas sin sobreajustar al individuo.

    Nota (H-08): NO se declara `class_weight="balanced"` en RF, ET ni LR porque
    `_calcular_pesos_clinicos()` ya impone paridad estricta 1:1 entre los 12 pacientes ARR
    y los 12 pacientes NR; añadir `class_weight="balanced"` duplicaría la ponderación por
    razón de ventanas (299/226 = 1.323x a favor de NR).
    """
    rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=3,
        min_samples_leaf=4,
        max_features=0.85,
        random_state=42,
    )
    et = ExtraTreesClassifier(
        n_estimators=150,
        max_depth=4,
        min_samples_leaf=3,
        max_features=0.85,
        random_state=42,
    )
    gb = GradientBoostingClassifier(
        n_estimators=65,
        learning_rate=0.05,
        max_depth=2,
        min_samples_leaf=5,
        subsample=0.80,
        random_state=42,
    )
    lr = LogisticRegression(
        C=0.50,
        max_iter=1000,
        random_state=42,
    )
    return VotingClassifier(
        estimators=[("rf", rf), ("et", et), ("gb", gb), ("lr", lr)],
        voting="soft",
        weights=[1.2, 0.8, 1.8, 1.0],
    )


def construir_preprocesador():
    """
    Construye el `Pipeline` de preprocesamiento numérico por pliegue (H-14):
        SimpleImputer(strategy="median") -> RobustScaler()

    Garantiza que tanto los estadísticos de imputación por mediana como el escalado
    robusto (mediana e IQR) se ajusten estrictamente dentro de cada pliegue de
    entrenamiento, sin `fillna(median)` global previo al particionado CV.
    Es además el objeto exportado en `models/scaler_fhrv.pkl` para compatibilidad
    retrocompatible con `DiagnosticoArritmiaFetalPipeline` (`scaler.transform(X)`).
    """
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )


def _construir_escalador():
    """Alias retrocompatible de `construir_preprocesador()` (H-14)."""
    return construir_preprocesador()


def construir_pipeline_completo(estimador=None):
    """
    Construye el `Pipeline` unificado libre de fuga de datos (H-14):
        SimpleImputer(strategy="median") -> RobustScaler() -> Clasificador

    Durante el entrenamiento de cada pliegue (interno/externo en Nested LOPO CV,
    SGKF 5-Fold y ajuste final) se invoca:
        `pipe.fit(X_train, y_train, classifier__sample_weight=w_train)`
    asegurando cero fuga de estadísticos de imputación o escalado hacia validación/prueba.
    """
    clf = _construir_estimador_base() if estimador is None else estimador
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            ("classifier", clf),
        ]
    )


def _sanitizar_matriz_cruda(X):
    """
    Convierte `X` a `np.ndarray` float64 preservando `NaN` para que `SimpleImputer`
    los impute estrictamente dentro de cada pliegue, convirtiendo `±inf` en `NaN`.
    """
    arr = np.asarray(X, dtype=np.float64).copy()
    arr[~np.isfinite(arr)] = np.nan
    return arr


def _empaquetar_clasificador_platt(estimador_ajustado, oof_probas_raw, y_sub, sample_weight=None):
    """
    Ajusta la calibración sigmoidea de Platt (`method="sigmoid"`, Platt 2000 con suavizado
    bayesiano de objetivos y soporte de `sample_weight`) sobre las probabilidades Out-Of-Fold
    crudas `oof_probas_raw` del ensamble, y empaqueta el clasificador ajustado junto con el
    calibrador sigmoideo dentro de una instancia estándar `sklearn.calibration.CalibratedClassifierCV`
    (`method="sigmoid"`, `ensemble=False`).

    Usar instancias nativas de `scikit-learn` evita dependencias de `__main__` al serializar
    con `joblib.dump` / `joblib.load` en `DiagnosticoArritmiaFetalPipeline` y `app.py`.
    """
    y_arr = np.asarray(y_sub, dtype=int)
    oof_arr = np.asarray(oof_probas_raw, dtype=np.float64).ravel()
    sw_arr = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64).ravel()
    classes = np.array([0, 1], dtype=int)

    calibrador_platt = _SigmoidCalibration()
    calibrador_platt.fit(oof_arr, y_arr, sample_weight=sw_arr)

    modelo_calibrado = CalibratedClassifierCV(
        estimator=clone(_construir_estimador_base()),
        method="sigmoid",
        ensemble=False,
    )
    modelo_calibrado.classes_ = classes
    modelo_calibrado.calibrated_classifiers_ = [
        _CalibratedClassifier(
            estimador_ajustado,
            [calibrador_platt],
            classes=classes,
            method="sigmoid",
        )
    ]
    if hasattr(estimador_ajustado, "n_features_in_"):
        modelo_calibrado.n_features_in_ = estimador_ajustado.n_features_in_
    if hasattr(estimador_ajustado, "feature_names_in_"):
        modelo_calibrado.feature_names_in_ = estimador_ajustado.feature_names_in_

    oof_probas_cal = np.asarray(calibrador_platt.predict(oof_arr), dtype=np.float64)
    return modelo_calibrado, calibrador_platt, oof_probas_cal


def _generar_splits_internos(X_sub, y_sub, groups_sub, df_sub=None, n_inner_splits=5):
    """
    Genera particiones internas agrupadas estrictamente por paciente (`StratifiedGroupKFold`)
    para estimar probabilidades Out-Of-Fold internas sin fuga de individuo.
    """
    y_arr = np.asarray(y_sub, dtype=int)
    if groups_sub is not None:
        groups_arr = np.asarray(groups_sub)
        if df_sub is not None and "Registro" in df_sub.columns and "Target" in df_sub.columns:
            n_min_class = min(
                df_sub[df_sub["Target"] == 0]["Registro"].nunique(),
                df_sub[df_sub["Target"] == 1]["Registro"].nunique(),
            )
        else:
            n_pos_grp = len(np.unique(groups_arr[y_arr == 1]))
            n_neg_grp = len(np.unique(groups_arr[y_arr == 0]))
            n_min_class = min(n_pos_grp, n_neg_grp)

        if n_min_class >= 2:
            n_eff = max(2, min(int(n_inner_splits), int(n_min_class)))
            sgkf = StratifiedGroupKFold(n_splits=n_eff)
            splits = list(sgkf.split(X_sub, y_arr, groups_arr))
            # Verificar que todo pliegue de entrenamiento contenga ambas clases
            if all(len(np.unique(y_arr[tr])) >= 2 for tr, _ in splits):
                return splits

    # Respaldo únicamente para pruebas unitarias sintéticas diminutas (<2 grupos por clase)
    counts = np.bincount(y_arr, minlength=2)
    n_eff = max(2, min(int(n_inner_splits), int(np.min(counts))))
    skf = StratifiedKFold(n_splits=n_eff, shuffle=True, random_state=42)
    return list(skf.split(X_sub, y_arr))


def _ajustar_modelo_calibrado_platt_oof(
    X_train,
    y_train,
    groups_train=None,
    df_train_sub=None,
    sample_weight_train=None,
    n_inner_splits=5,
):
    """
    Entrena de forma libre de fuga sobre un conjunto de entrenamiento `(X_train, y_train)`:
      1. Ejecuta CV interna agrupada por paciente ajustando `construir_pipeline_completo()`
         (`SimpleImputer(median) + RobustScaler + VotingClassifier`) estrictamente en cada
         sub-pliegue interno para obtener las probabilidades OOF crudas `inner_oof_raw`.
      2. Ajusta el calibrador sigmoideo de Platt (`method="sigmoid"`) sobre `inner_oof_raw`
         con los pesos clínicos `w_train` y obtiene `inner_oof_cal` (probabilidades OOF
         internas calibradas para selección honesta de umbral).
      3. Ajusta `construir_pipeline_completo()` sobre la totalidad de `(X_train, y_train)` y
         separa:
           - `preproc_ajustado`: `Pipeline([("imputer", ...), ("scaler", ...)])`
           - `modelo_calibrado`: `CalibratedClassifierCV` (`method="sigmoid"`, `ensemble=False`)
             que recibe `X_scaled = preproc_ajustado.transform(X)` y retorna probabilidades
             calibradas sigmoideamente por Platt.
    """
    X_tr = _sanitizar_matriz_cruda(X_train)
    y_tr = np.asarray(y_train, dtype=int)

    if df_train_sub is not None:
        df_tr = df_train_sub.reset_index(drop=True)
    else:
        df_tr = None

    if sample_weight_train is not None:
        w_tr = np.asarray(sample_weight_train, dtype=np.float64)
    elif df_tr is not None:
        w_tr = _calcular_pesos_clinicos(df_tr)
    else:
        w_tr = np.ones(len(y_tr), dtype=np.float64)

    splits_in = _generar_splits_internos(
        X_tr, y_tr, groups_sub=groups_train, df_sub=df_tr, n_inner_splits=n_inner_splits
    )
    inner_oof_raw = np.zeros(len(y_tr), dtype=np.float64)

    for in_tr_idx, in_va_idx in splits_in:
        if df_tr is not None and "Registro" in df_tr.columns:
            w_in_tr = _calcular_pesos_clinicos(df_tr.iloc[in_tr_idx])
        else:
            w_in_tr = w_tr[in_tr_idx]

        pipe_in = construir_pipeline_completo()
        pipe_in.fit(
            X_tr[in_tr_idx],
            y_tr[in_tr_idx],
            classifier__sample_weight=w_in_tr,
        )
        inner_oof_raw[in_va_idx] = pipe_in.predict_proba(X_tr[in_va_idx])[:, 1]

    pipe_full = construir_pipeline_completo()
    pipe_full.fit(X_tr, y_tr, classifier__sample_weight=w_tr)

    preproc_ajustado = Pipeline(
        steps=[
            ("imputer", pipe_full.named_steps["imputer"]),
            ("scaler", pipe_full.named_steps["scaler"]),
        ]
    )
    clf_ajustado = pipe_full.named_steps["classifier"]

    modelo_calibrado, _, inner_oof_cal = _empaquetar_clasificador_platt(
        estimador_ajustado=clf_ajustado,
        oof_probas_raw=inner_oof_raw,
        y_sub=y_tr,
        sample_weight=w_tr,
    )
    return preproc_ajustado, modelo_calibrado, inner_oof_cal, w_tr


def _ajustar_y_predecir_pliegue(
    X_train,
    y_train,
    X_val,
    sample_weight_train=None,
    groups_train=None,
    df_train_sub=None,
    n_inner_splits=5,
):
    """
    Ajusta el preprocesador `Pipeline(SimpleImputer + RobustScaler)` (H-14) y el ensamble
    calibrado sigmoideamente por Platt OOF (H-10) exclusivamente sobre el subconjunto de
    entrenamiento del pliegue, y retorna las probabilidades calibradas sobre validación (clase 1).
    """
    preproc, modelo_cal, _, _ = _ajustar_modelo_calibrado_platt_oof(
        X_train=X_train,
        y_train=y_train,
        groups_train=groups_train,
        df_train_sub=df_train_sub,
        sample_weight_train=sample_weight_train,
        n_inner_splits=n_inner_splits,
    )
    X_va_clean = _sanitizar_matriz_cruda(X_val)
    X_va_scaled = preproc.transform(X_va_clean)
    probs_val = modelo_cal.predict_proba(X_va_scaled)[:, 1]
    return probs_val, modelo_cal, preproc


def _calcular_pesos_clinicos(df_sub):
    """
    Asigna pesos muestrales (sample_weight) tales que:
    1. Cada paciente único del subconjunto contribuye exactamente con el mismo peso total
       (paridad 1:1 entre los 12 pacientes ARR y los 12 NR en el conjunto completo).
    2. Dentro de cada paciente, las ventanas con mayor calidad de señal (SQI) reciben mayor peso.
    """
    sqi = df_sub["SQI"].values if "SQI" in df_sub.columns else np.ones(len(df_sub))
    sqi_w = np.clip(sqi, 0.15, 1.0) ** 1.5
    registros = df_sub["Registro"].values
    pesos = np.zeros(len(df_sub), dtype=np.float64)

    for rec in np.unique(registros):
        mask = registros == rec
        pesos[mask] = sqi_w[mask] / (np.sum(sqi_w[mask]) + 1e-8)

    pesos = pesos * (len(df_sub) / (np.sum(pesos) + 1e-8))
    return pesos


def _aplicar_bradytachy_unificado(df):
    """
    Recalcula `Bradytachy_Score` únicamente en memoria usando la función única ACOG/FIGO
    (110-160 bpm) de `feature_extraction.calcular_bradytachy_score`, sin modificar el CSV en disco.
    """
    df_out = df.copy()
    if "BPM_mean" in df_out.columns:
        df_out["Bradytachy_Score"] = calcular_bradytachy_score(
            df_out["BPM_mean"],
            bpm_min=ACOG_FIGO_BPM_MIN,
            bpm_max=ACOG_FIGO_BPM_MAX,
        )
    return df_out


def cargar_dataset(csv_path):
    """
    Carga `data/dataset_features.csv` en modo estrictamente de solo lectura (H-14):
      - Jamás sobreescribe ni modifica el CSV en disco.
      - Excluye duplicados criptográficos MD5 de PhysioNet (`NR_13`, `NR_14`) y filas `_aug`.
      - Recalcula `Bradytachy_Score` en memoria bajo criterio ACOG/FIGO (110-160 bpm).
      - NO aplica `fillna(median)` global antes de la validación cruzada: preserva `NaN`
        para que `SimpleImputer(strategy="median")` dentro del `Pipeline` impute usando
        únicamente estadísticos del subconjunto de entrenamiento de cada pliegue.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"No se encontró el dataset en {csv_path}")
    df = pd.read_csv(csv_path)

    # Eliminar duplicados bit-a-bit documentados en PhysioNet NIFEA DB (NR_13 == ARR_02, NR_14 == NR_07)
    # y cualquier fila sintética residual (_aug) si existiese
    mask_dup = df["Registro"].astype(str).isin(["NR_13", "NR_14"]) | df["Registro"].astype(str).str.contains("_aug")
    if mask_dup.any():
        df = df[~mask_dup].copy().reset_index(drop=True)

    # Unificar Bradytachy_Score en memoria bajo criterio ACOG/FIGO 110-160 bpm SIN sobreescribir el CSV
    df = _aplicar_bradytachy_unificado(df)

    nifea_mask = df["Dataset"] == "NIFEA_DB"
    df_train = df[nifea_mask].copy().reset_index(drop=True)

    features = [c for c in CLINICAL_FEATURES if c in df_train.columns]
    X_df = df_train[features].copy()
    y = df_train["Target"].values.astype(int)
    groups = df_train["Registro"].values

    # H-14: Sin fillna(median) global; SimpleImputer(strategy="median") imputa dentro de cada pliegue CV
    X = _sanitizar_matriz_cruda(X_df.to_numpy(dtype=np.float64))
    return X, y, groups, features, df_train


def _imprimir_metricas_exhaustivas(titulo, y_true, y_prob, umbral=0.50, y_pred=None):
    if y_pred is None:
        y_pred = (y_prob >= umbral).astype(int)
        etiqueta_umbral = f"Umbral={umbral:.3f}"
    else:
        y_pred = np.asarray(y_pred, dtype=int)
        etiqueta_umbral = f"Umbral anidado (mediana={umbral:.3f})" if umbral is not None else "Umbral anidado por fold"

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    acc = accuracy_score(y_true, y_pred)
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    esp = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    f1_bin = f1_score(y_true, y_pred, average="binary", zero_division=0)
    f1_mac = f1_score(y_true, y_pred, average="macro", zero_division=0)
    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    mcc = matthews_corrcoef(y_true, y_pred)
    brier = brier_score_loss(y_true, y_prob)

    print(f"\n--- {titulo} (N={len(y_true)}, {etiqueta_umbral}) ---")
    print(f"  Matriz de Confusión : TN={tn} | FP={fp} | FN={fn} | TP={tp}")
    print(f"  Accuracy (Exactitud): {acc * 100:.2f}% | F1-Macro: {f1_mac * 100:.2f}% | F1-Binario: {f1_bin * 100:.2f}%")
    print(f"  Sensibilidad (TPR)  : {sens * 100:.2f}% ({tp}/{tp+fn}) | Especificidad (TNR): {esp * 100:.2f}% ({tn}/{tn+fp})")
    print(f"  Precisión (PPV)     : {ppv * 100:.2f}% | NPV (Valor Pred. Neg.): {npv * 100:.2f}%")
    print(f"  ROC-AUC             : {roc_auc * 100:.2f}% | PR-AUC: {pr_auc * 100:.2f}% | MCC: {mcc:+.4f} | Brier: {brier:.4f}")
    return {
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "Accuracy": acc, "Sensitivity": sens, "Specificity": esp,
        "PPV": ppv, "NPV": npv, "F1_Bin": f1_bin, "F1_Macro": f1_mac,
        "ROC_AUC": roc_auc, "PR_AUC": pr_auc, "MCC": mcc, "Brier": brier,
    }


def _agregar_probabilidad_paciente(df_eval, oof_probas):
    """
    Agrega las probabilidades Out-Of-Fold de las ventanas de cada paciente
    ponderando por la calidad de señal (SQI) de cada ventana.
    """
    df_tmp = df_eval[["Registro", "Target"]].copy()
    df_tmp["SQI"] = df_eval["SQI"].values if "SQI" in df_eval.columns else 1.0
    df_tmp["Prob"] = oof_probas

    pat_rows = []
    for rec, grp in df_tmp.groupby("Registro", sort=True):
        w = np.clip(grp["SQI"].values, 0.2, 1.0) ** 2
        p_wmean = float(np.sum(grp["Prob"].values * w) / np.sum(w))
        p_p75 = float(np.percentile(grp["Prob"].values, 75))
        prob_pat = 0.65 * p_wmean + 0.35 * p_p75
        pat_rows.append({
            "Registro": rec,
            "Target": int(grp["Target"].iloc[0]),
            "Prob": prob_pat,
        })
    return pd.DataFrame(pat_rows)


def _youden_j(y_true, y_pred, sample_weight=None):
    """Calcula el índice J de Youden (Sensibilidad + Especificidad - 1), opcionalmente ponderado."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    w = np.ones(len(y_true), dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)

    pos_mask = y_true == 1
    neg_mask = y_true == 0
    w_pos = float(np.sum(w[pos_mask]))
    w_neg = float(np.sum(w[neg_mask]))
    sens = float(np.sum(w[pos_mask & (y_pred == 1)])) / w_pos if w_pos > 0 else 0.0
    esp = float(np.sum(w[neg_mask & (y_pred == 0)])) / w_neg if w_neg > 0 else 0.0
    return sens + esp - 1.0


def seleccionar_umbral_optimo(df_sub, oof_probas_sub, sample_weights_sub=None, grid=None):
    """
    Selecciona el umbral óptimo de decisión estrictamente dentro de un subconjunto de
    entrenamiento interno (sin fuga del paciente de prueba) sobre probabilidades calibradas
    por Platt OOF, maximizando el índice J de Youden combinado entre nivel paciente
    (agregación clínica 0.65*Media_SQI + 0.35*P75) y nivel ventana ponderado por paciente.

    Ante mesetas de empate en N pequeña, toma la mediana de los umbrales óptimos para
    situar la frontera en el centro de máximo margen.
    """
    if grid is None:
        grid = np.linspace(0.25, 0.75, 101)
    grid = np.asarray(grid, dtype=np.float64)

    df_pat_sub = _agregar_probabilidad_paciente(df_sub, oof_probas_sub)
    y_pat = df_pat_sub["Target"].values.astype(int)
    p_pat = df_pat_sub["Prob"].values.astype(np.float64)

    y_win = df_sub["Target"].values.astype(int)
    p_win = np.asarray(oof_probas_sub, dtype=np.float64)
    w_win = _calcular_pesos_clinicos(df_sub) if sample_weights_sub is None else np.asarray(sample_weights_sub, dtype=np.float64)

    scores = np.empty(len(grid), dtype=np.float64)
    for idx, thr in enumerate(grid):
        j_pat = _youden_j(y_pat, (p_pat >= thr).astype(int))
        j_win = _youden_j(y_win, (p_win >= thr).astype(int), sample_weight=w_win)
        scores[idx] = 0.5 * j_pat + 0.5 * j_win

    max_score = float(np.max(scores))
    mejores_umbrales = grid[scores >= max_score - 1e-9]
    umbral_optimo = float(np.median(mejores_umbrales))
    return umbral_optimo, max_score


def _ejecutar_pliegue_sgkf(train_idx, val_idx, X_clean, y, groups, df_train, n_inner_splits=5):
    df_tr_sub = df_train.iloc[train_idx].reset_index(drop=True)
    w_tr = _calcular_pesos_clinicos(df_tr_sub)
    probs_va, _, _ = _ajustar_y_predecir_pliegue(
        X_clean[train_idx],
        y[train_idx],
        X_clean[val_idx],
        sample_weight_train=w_tr,
        groups_train=groups[train_idx],
        df_train_sub=df_tr_sub,
        n_inner_splits=n_inner_splits,
    )
    return val_idx, probs_va


def evaluar_sgkf_5fold(X, y, groups, df_train, n_splits=5, n_inner_splits=5, n_jobs=-1):
    """
    Validación cruzada 5-Fold agrupada estrictamente por paciente (StratifiedGroupKFold),
    con `Pipeline(SimpleImputer + RobustScaler + VotingClassifier)` (H-14) y calibración
    sigmoidea de Platt OOF interna por pliegue (H-10).
    """
    X_clean = _sanitizar_matriz_cruda(X)
    n_min_class = min(
        df_train[df_train["Target"] == 0]["Registro"].nunique(),
        df_train[df_train["Target"] == 1]["Registro"].nunique(),
    )
    n_splits_eff = max(2, min(int(n_splits), int(n_min_class)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits_eff)
    splits = list(sgkf.split(X_clean, y, groups))

    resultados = Parallel(n_jobs=n_jobs)(
        delayed(_ejecutar_pliegue_sgkf)(
            train_idx, val_idx, X_clean, y, groups, df_train, n_inner_splits
        )
        for train_idx, val_idx in splits
    )

    oof_probas_gkf = np.zeros(len(y), dtype=np.float64)
    for val_idx, probs_va in resultados:
        oof_probas_gkf[val_idx] = probs_va

    df_pat_gkf = _agregar_probabilidad_paciente(df_train, oof_probas_gkf)
    return oof_probas_gkf, df_pat_gkf


def _ejecutar_pliegue_nested_lopo(train_idx, val_idx, X_clean, y, groups, df_train, n_inner_splits=5):
    rec_val = str(groups[val_idx[0]])
    df_outer_tr = df_train.iloc[train_idx].reset_index(drop=True)
    X_outer_tr = X_clean[train_idx]
    y_outer_tr = y[train_idx]
    groups_outer_tr = groups[train_idx]
    w_outer_tr = _calcular_pesos_clinicos(df_outer_tr)

    preproc_outer, modelo_cal_outer, inner_oof_cal, _ = _ajustar_modelo_calibrado_platt_oof(
        X_train=X_outer_tr,
        y_train=y_outer_tr,
        groups_train=groups_outer_tr,
        df_train_sub=df_outer_tr,
        sample_weight_train=w_outer_tr,
        n_inner_splits=n_inner_splits,
    )

    umbral_fold, _ = seleccionar_umbral_optimo(
        df_outer_tr, inner_oof_cal, sample_weights_sub=w_outer_tr
    )

    X_va_scaled = preproc_outer.transform(X_clean[val_idx])
    probs_outer_va = modelo_cal_outer.predict_proba(X_va_scaled)[:, 1]
    return val_idx, rec_val, float(umbral_fold), probs_outer_va


def evaluar_nested_lopo(X, y, groups, df_train, n_inner_splits=5, n_jobs=-1):
    """
    Validación Cruzada Anidada Leave-One-Patient-Out (Nested LOPO CV) sobre los 24 pacientes
    únicos de NIFEA DB con `Pipeline(SimpleImputer + RobustScaler)` (H-14) y calibración
    sigmoidea de Platt OOF (H-10):
      - Pliegue externo (LeaveOneGroupOut): 23 pacientes de entrenamiento -> 1 paciente de prueba.
      - Pliegue interno (StratifiedGroupKFold sobre los 23 pacientes): ajusta en cada sub-pliegue
        el `Pipeline` completo para obtener las probabilidades OOF crudas del `VotingClassifier`,
        entrena el calibrador sigmoideo de Platt (`method="sigmoid"`) sobre esas probabilidades OOF
        y selecciona el umbral óptimo sobre las probabilidades OOF calibradas internas SIN ver jamás
        al paciente 24.
      - Predice al paciente 24 aplicando el preprocesador + ensamble + calibrador sigmoideo de Platt
        ajustados exclusivamente en los 23 pacientes, y clasifica con `Umbral_LOPO_Fold`.
    """
    X_clean = _sanitizar_matriz_cruda(X)
    logo = LeaveOneGroupOut()
    splits = list(logo.split(X_clean, y, groups))

    resultados = Parallel(n_jobs=n_jobs)(
        delayed(_ejecutar_pliegue_nested_lopo)(
            train_idx, val_idx, X_clean, y, groups, df_train, n_inner_splits
        )
        for train_idx, val_idx in splits
    )

    oof_probas_lopo = np.zeros(len(y), dtype=np.float64)
    umbrales_por_ventana = np.zeros(len(y), dtype=np.float64)
    umbrales_por_paciente = {}

    for val_idx, rec_val, umbral_fold, probs_outer_va in resultados:
        umbrales_por_paciente[rec_val] = umbral_fold
        umbrales_por_ventana[val_idx] = umbral_fold
        oof_probas_lopo[val_idx] = probs_outer_va

    df_pat_lopo = _agregar_probabilidad_paciente(df_train, oof_probas_lopo)
    df_pat_lopo["Umbral_LOPO_Fold"] = df_pat_lopo["Registro"].astype(str).map(umbrales_por_paciente)
    df_pat_lopo["Pred_OOF_LOPO_Paciente"] = (
        df_pat_lopo["Prob"] >= df_pat_lopo["Umbral_LOPO_Fold"]
    ).astype(int)

    umbral_clinico_mediana = float(np.median(df_pat_lopo["Umbral_LOPO_Fold"].values))
    return oof_probas_lopo, df_pat_lopo, umbrales_por_ventana, umbral_clinico_mediana


def exportar_oof_audit_predictions(
    df_train,
    oof_probas_lopo,
    df_pat_lopo,
    oof_probas_sgkf,
    df_pat_sgkf,
    umbral_sgkf,
    output_path=OOF_AUDIT_CSV_PATH,
):
    """
    Construye y exporta `data/oof_audit_predictions.csv` con las probabilidades calibradas
    por Platt y decisiones Out-Of-Fold (Nested LOPO y SGKF 5-Fold) a nivel ventana y paciente.
    """
    lopo_prob_map = dict(zip(df_pat_lopo["Registro"].astype(str), df_pat_lopo["Prob"].values))
    lopo_pred_map = dict(zip(df_pat_lopo["Registro"].astype(str), df_pat_lopo["Pred_OOF_LOPO_Paciente"].values))
    lopo_thr_map = dict(zip(df_pat_lopo["Registro"].astype(str), df_pat_lopo["Umbral_LOPO_Fold"].values))

    sgkf_prob_map = dict(zip(df_pat_sgkf["Registro"].astype(str), df_pat_sgkf["Prob"].values))
    sgkf_pred_map = dict(
        zip(
            df_pat_sgkf["Registro"].astype(str),
            (df_pat_sgkf["Prob"].values >= float(umbral_sgkf)).astype(int),
        )
    )

    registros = df_train["Registro"].astype(str)
    df_oof = pd.DataFrame(
        {
            "Registro": registros,
            "Dataset": df_train["Dataset"].values if "Dataset" in df_train.columns else "NIFEA_DB",
            "Target": df_train["Target"].values.astype(int),
            "SQI": df_train["SQI"].values.astype(float) if "SQI" in df_train.columns else 1.0,
            "Prob_OOF_LOPO_Ventana": np.asarray(oof_probas_lopo, dtype=np.float64),
            "Prob_OOF_LOPO_Paciente": registros.map(lopo_prob_map).astype(float),
            "Pred_OOF_LOPO_Paciente": registros.map(lopo_pred_map).astype(int),
            "Umbral_LOPO_Fold": registros.map(lopo_thr_map).astype(float),
            "Prob_OOF_SGKF_Ventana": np.asarray(oof_probas_sgkf, dtype=np.float64),
            "Prob_OOF_SGKF_Paciente": registros.map(sgkf_prob_map).astype(float),
            "Pred_OOF_SGKF_Paciente": registros.map(sgkf_pred_map).astype(int),
        }
    )[OOF_AUDIT_COLUMNS]

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_oof.to_csv(out_path, index=False)

    return df_oof


def evaluar_especificidad_externa_cinc(
    modelo_final,
    scaler_final,
    features,
    umbral_clinico,
    csv_path=CSV_PATH,
    umbrales_sqi=(0.50, 0.65, 0.80),
):
    """
    Evalúa la especificidad externa en CinC 2013 Set-A (asumiendo Target=0) aplicando la
    MISMA fórmula clínica ACOG/FIGO (110-160 bpm) de `Bradytachy_Score` que en entrenamiento
    (sin alteración ad-hoc en tiempo de prueba), imputando y escalando con `scaler_final`
    (`Pipeline(SimpleImputer + RobustScaler)`) y evaluando `modelo_final` calibrado por Platt,
    desglosado por rangos de SQI.
    """
    resultados = {}
    if not os.path.exists(csv_path):
        return resultados

    df_all = pd.read_csv(csv_path)
    df_cinc = df_all[df_all["Dataset"] == "CinC_2013"].copy()
    if len(df_cinc) == 0:
        return resultados

    # Aplicar exactamente la misma regla ACOG/FIGO 110-160 bpm en memoria (cero alteración ad-hoc)
    df_cinc = _aplicar_bradytachy_unificado(df_cinc)

    X_cinc_raw = _sanitizar_matriz_cruda(df_cinc[features].to_numpy(dtype=np.float64))
    X_cinc_in = scaler_final.transform(X_cinc_raw) if scaler_final is not None else X_cinc_raw
    prob_cinc = modelo_final.predict_proba(X_cinc_in)[:, 1]
    pred_cinc = (prob_cinc >= float(umbral_clinico)).astype(int)

    sqi_vals = df_cinc["SQI"].values.astype(float)
    print(
        f"\n--- 5. VALIDACIÓN EXTERNA CINC 2013 SET-A "
        f"(ACOG/FIGO 110-160 bpm SIN ALTERAR, PLATT SIGMOID, Umbral={umbral_clinico:.3f}) ---"
    )
    if len(sqi_vals) > 0 and float(np.min(sqi_vals)) >= 0.65:
        print(
            f"  Nota: dataset_features.csv contiene {len(df_cinc)} registros CinC_2013 "
            f"(SQI mínimo={np.min(sqi_vals):.4f}; por ello SQI>=0.50 coincide con SQI>=0.65)."
        )

    for sqi_min in umbrales_sqi:
        mask = sqi_vals >= float(sqi_min)
        n_sub = int(np.sum(mask))
        if n_sub == 0:
            resultados[sqi_min] = {"N": 0, "TN": 0, "FP": 0, "Specificity": np.nan, "FPR": np.nan}
            print(f"  SQI >= {sqi_min:.2f} (N=0): sin registros disponibles.")
            continue
        tn_c = int(np.sum(pred_cinc[mask] == 0))
        fp_c = int(np.sum(pred_cinc[mask] == 1))
        esp_c = tn_c / n_sub
        fpr_c = fp_c / n_sub
        resultados[sqi_min] = {
            "N": n_sub,
            "TN": tn_c,
            "FP": fp_c,
            "Specificity": esp_c,
            "FPR": fpr_c,
        }
        print(
            f"  SQI >= {sqi_min:.2f} (N={n_sub:2d}) -> "
            f"Especificidad (TN): {tn_c:2d}/{n_sub:2d} ({esp_c * 100:.2f}%) | "
            f"Falsos Positivos (FP): {fp_c:2d}/{n_sub:2d} ({fpr_c * 100:.2f}%)"
        )

    return resultados


def entrenar_modelo_calibrado(
    X,
    y,
    groups,
    features,
    df_train=None,
    exportar_artefactos=True,
    models_dir=MODELS_DIR,
    oof_csv_path=OOF_AUDIT_CSV_PATH,
    csv_path=CSV_PATH,
):
    print("\n" + "=" * 78)
    print("  ENTRENAMIENTO Y VALIDACIÓN CLÍNICA SIN FUGA (PIPELINE + PLATT SIGMOID OOF)  ")
    print("=" * 78)

    X_clean = _sanitizar_matriz_cruda(X)

    if df_train is None:
        df_train = pd.DataFrame(X_clean, columns=features)
        df_train["Registro"] = groups
        df_train["Dataset"] = "NIFEA_DB"
        df_train["Target"] = y
        df_train["SQI"] = 0.75

    # 1. Validación Cruzada 5-Fold Agrupada Estrictamente por Paciente (StratifiedGroupKFold + Platt OOF)
    oof_probas_gkf, df_pat_gkf = evaluar_sgkf_5fold(X_clean, y, groups, df_train, n_splits=5)

    # 2. Validación Clínica Anidada Leave-One-Patient-Out (Nested LOPO CV + Platt OOF, 24 folds externos)
    (
        oof_probas_lopo,
        df_pat_lopo,
        umbrales_lopo_ventana,
        umbral_clinico,
    ) = evaluar_nested_lopo(X_clean, y, groups, df_train, n_inner_splits=5)

    umbrales_fold = df_pat_lopo["Umbral_LOPO_Fold"].values
    print(
        f"\n[Nested LOPO CV + Platt Sigmoid] Umbrales aprendidos internamente en {len(umbrales_fold)} pliegues: "
        f"mediana={umbral_clinico:.3f} | media={np.mean(umbrales_fold):.3f} ± {np.std(umbrales_fold):.3f} | "
        f"rango=[{np.min(umbrales_fold):.3f}, {np.max(umbrales_fold):.3f}]"
    )

    # Reportar todas las métricas Out-Of-Fold calibradas reales (Cero Fuga de Datos)
    _imprimir_metricas_exhaustivas(
        "1. VALIDACIÓN 5-FOLD STRATIFIED GROUP K-FOLD (NIVEL VENTANA - PLATT OOF)",
        y,
        oof_probas_gkf,
        umbral=umbral_clinico,
    )
    _imprimir_metricas_exhaustivas(
        "2. VALIDACIÓN 5-FOLD STRATIFIED GROUP K-FOLD (NIVEL PACIENTE N=24 - PLATT OOF)",
        df_pat_gkf["Target"].values,
        df_pat_gkf["Prob"].values,
        umbral=umbral_clinico,
    )
    _imprimir_metricas_exhaustivas(
        "3. VALIDACIÓN NESTED LOPO CV (NIVEL VENTANA - PLATT OOF + UMBRAL ANIDADO)",
        y,
        oof_probas_lopo,
        umbral=umbral_clinico,
        y_pred=(oof_probas_lopo >= umbrales_lopo_ventana).astype(int),
    )
    _imprimir_metricas_exhaustivas(
        "4. VALIDACIÓN NESTED LOPO CV (NIVEL PACIENTE N=24 - PLATT OOF SIN FUGA)",
        df_pat_lopo["Target"].values,
        df_pat_lopo["Prob"].values,
        umbral=umbral_clinico,
        y_pred=df_pat_lopo["Pred_OOF_LOPO_Paciente"].values,
    )

    # Exportar predicciones OOF auditables (Nested LOPO y SGKF, nivel ventana y paciente)
    if oof_csv_path is not None:
        exportar_oof_audit_predictions(
            df_train=df_train,
            oof_probas_lopo=oof_probas_lopo,
            df_pat_lopo=df_pat_lopo,
            oof_probas_sgkf=oof_probas_gkf,
            df_pat_sgkf=df_pat_gkf,
            umbral_sgkf=umbral_clinico,
            output_path=oof_csv_path,
        )
        print(f"\n[OK] Predicciones OOF auditables exportadas en: {oof_csv_path}")

    # 3. Entrenamiento del Modelo Final de Producción:
    #    - `scaler_final`: Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", RobustScaler())])
    #    - `modelo_final`: CalibratedClassifierCV(VotingClassifier, method="sigmoid", ensemble=False)
    #      ajustado sobre probabilidades OOF libres de fuga de los 24 pacientes con paridad 1:1 y SQI
    sample_weights_full = _calcular_pesos_clinicos(df_train)
    scaler_final, modelo_final, _, _ = _ajustar_modelo_calibrado_platt_oof(
        X_train=X_clean,
        y_train=y,
        groups_train=groups,
        df_train_sub=df_train,
        sample_weight_train=sample_weights_full,
        n_inner_splits=5,
    )

    cal_sig = modelo_final.calibrated_classifiers_[0].calibrators[0]
    print(
        f"\n[Calibración Sigmoidea Platt Full-Fit OOF] "
        f"Pendiente A={cal_sig.a_:+.4f} | Intercepto B={cal_sig.b_:+.4f} "
        f"(P_cal = sigmoid(-(A * P_raw + B)))"
    )

    # 4. Validación externa de especificidad en CinC 2013 Set-A por rangos de SQI (sin alterar Bradytachy_Score)
    evaluar_especificidad_externa_cinc(
        modelo_final=modelo_final,
        scaler_final=scaler_final,
        features=features,
        umbral_clinico=umbral_clinico,
        csv_path=csv_path,
        umbrales_sqi=(0.50, 0.65, 0.80),
    )

    # Exportar artefactos clínicos 100% compatibles con DiagnosticoArritmiaFetalPipeline
    if exportar_artefactos:
        out_models = Path(models_dir)
        out_models.mkdir(parents=True, exist_ok=True)
        joblib.dump(modelo_final, out_models / "detector_arritmias_fetal.pkl")
        joblib.dump(scaler_final, out_models / "scaler_fhrv.pkl")
        joblib.dump(features, out_models / "feature_names.pkl")
        joblib.dump(umbral_clinico, out_models / "decision_threshold.pkl")
        print(
            f"\n[OK] Artefactos clínicos exportados en: {out_models} "
            f"(Umbral óptimo Nested LOPO Platt: {umbral_clinico:.3f})"
        )

    print("=" * 78)
    return modelo_final, scaler_final, features, umbral_clinico


if __name__ == "__main__":
    X, y, groups, features, df_train = cargar_dataset(CSV_PATH)
    entrenar_modelo_calibrado(X, y, groups, features, df_train=df_train)
