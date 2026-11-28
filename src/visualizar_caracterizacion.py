# ============================================================
# VISUALIZACIÓN DE LA CARACTERIZACIÓN DE SEÑALES Y ANÁLISIS ESTADÍSTICO
# Protocolo riguroso post-auditoría (H-05):
# - Uso del 100% de muestras reales (sin MAX_MUESTRAS=100)
# - Separación explícita de cohortes: NIFEA_DB clínico vs CinC_2013 externo
# - Agregación por paciente (Registro, N=24) para evitar pseudorreplicación
# - Inclusión de las 6 métricas de ectopia y ritmo clínico
# - Estratificación por subtipos clínicos ACOG/FIGO (110–160 bpm)
# ============================================================

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy.stats import shapiro, mannwhitneyu, ttest_ind  # type: ignore

# ============================================================
# CONFIGURACIÓN DE RUTAS
# ============================================================
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
CSV_PATH = DATA_DIR / "dataset_features.csv"
RESULTADOS = PROJECT_ROOT / "resultados_caracterizacion"

# ============================================================
# CONFIGURACIÓN DE CARACTERÍSTICAS (32 BIOMARCADORES FISIOLÓGICOS)
# ============================================================
FEATURES_TEMPORALES = [
    "BPM_mean", "SDNN", "RR_variance", "RR_min", "RR_max", "RR_range", "RMSSD", "pNN50", "pNN20"
]
FEATURES_ENERGIA_FORMA = ["Signal_Energy", "Signal_Power", "RR_skewness", "RR_kurtosis"]
FEATURES_ECTOPIA_RITMO = [
    "Ectopic_Beat_Ratio",
    "Prematurity_Index",
    "Compensatory_Pause_Ratio",
    "CV_RR_Robust",
    "nRMSSD",
    "Bradytachy_Score",
]
FEATURES_FRECUENCIALES = ["VLF", "LF", "HF", "LF_HF_ratio"]
FEATURES_TIEMPO_FRECUENCIA = [
    "STFT_Power_Mean", "STFT_Power_Var", "STFT_LF_HF_Mean", "STFT_Spectral_Entropy"
]
FEATURES_NO_LINEALES = ["SD1", "SD2", "SD1_SD2_ratio", "SampEn", "DFA_alpha1"]

FEATURES = (
    FEATURES_TEMPORALES
    + FEATURES_ENERGIA_FORMA
    + FEATURES_ECTOPIA_RITMO
    + FEATURES_FRECUENCIALES
    + FEATURES_TIEMPO_FRECUENCIA
    + FEATURES_NO_LINEALES
)

# Umbrales obstétricos ACOG/FIGO para frecuencia cardíaca fetal basal
ACOG_BRADI_BPM = 110.0
ACOG_TAQUI_BPM = 160.0

SUBTIPOS_ORDEN = [
    "Ritmo Sinusal Normal",
    "Bradicardia (<110 bpm)",
    "Extrasístole / Normocárdica (110-160 bpm)",
    "Taquicardia (>160 bpm)",
]

SUBTIPOS_COLORES = {
    "Ritmo Sinusal Normal": "#4CAF50",
    "Bradicardia (<110 bpm)": "#2196F3",
    "Extrasístole / Normocárdica (110-160 bpm)": "#FF9800",
    "Taquicardia (>160 bpm)": "#F44336",
}

SUBTIPOS_ETIQUETA_CORTA = {
    "Ritmo Sinusal Normal": "Normal",
    "Bradicardia (<110 bpm)": "Bradicardia\n(<110 bpm)",
    "Extrasístole / Normocárdica (110-160 bpm)": "Extrasístole /\nNormoc. (110-160)",
    "Taquicardia (>160 bpm)": "Taquicardia\n(>160 bpm)",
}


# ============================================================
# FUNCIONES DE COHORTES, AGREGACIÓN Y ESTRATIFICACIÓN CLÍNICA
# ============================================================
def separar_cohortes(df):
    """
    Separa explícitamente la cohorte clínica principal (NIFEA_DB) de la cohorte
    externa de controles (CinC_2013), impidiendo mezclar CinC_2013 en Target==0.
    """
    if "Dataset" in df.columns:
        df_nifea = df[df["Dataset"] == "NIFEA_DB"].copy()
        df_cinc = df[df["Dataset"] == "CinC_2013"].copy()
    else:
        print(
            "[AVISO] La columna 'Dataset' no existe en el CSV; se procesará todo el "
            "archivo como cohorte clínica única."
        )
        df_nifea = df.copy()
        df_cinc = pd.DataFrame(columns=df.columns)
    return df_nifea, df_cinc


def clasificar_subtipo_clinico(df_in):
    """
    Asigna subtipos clínicos usando umbrales obstétricos ACOG/FIGO reales:
      - Target == 0                          -> Ritmo Sinusal Normal
      - Target == 1 & BPM_mean < 110         -> Bradicardia (<110 bpm)
      - Target == 1 & BPM_mean > 160         -> Taquicardia (>160 bpm)
      - Target == 1 & 110 <= BPM_mean <= 160 -> Extrasístole / Normocárdica (110-160 bpm)
    """
    df_out = df_in.copy()
    condiciones = [
        df_out["Target"] == 0,
        (df_out["Target"] == 1) & (df_out["BPM_mean"] < ACOG_BRADI_BPM),
        (df_out["Target"] == 1)
        & (df_out["BPM_mean"] >= ACOG_BRADI_BPM)
        & (df_out["BPM_mean"] <= ACOG_TAQUI_BPM),
        (df_out["Target"] == 1) & (df_out["BPM_mean"] > ACOG_TAQUI_BPM),
    ]
    df_out["Subtipo_Clinico"] = np.select(
        condiciones,
        SUBTIPOS_ORDEN,
        default="Sin Clasificar",
    )
    return df_out


def agregar_por_paciente(df_cohort, features_cols):
    """
    Agrega todas las ventanas de un mismo paciente (`Registro`) mediante la media
    por sujeto (N=24 en NIFEA_DB), eliminando la pseudorreplicación por ventanas
    solapadas en las pruebas de hipótesis estadísticas.
    """
    if df_cohort.empty:
        return pd.DataFrame(columns=["Registro", "Target", "Num_Ventanas"] + list(features_cols))

    if "Registro" not in df_cohort.columns:
        df_tmp = df_cohort.copy()
        df_tmp["Registro"] = [f"OBS_{i:04d}" for i in range(len(df_tmp))]
    else:
        df_tmp = df_cohort.copy()

    agg_dict = {col: "mean" for col in features_cols if col in df_tmp.columns}
    if "SQI" in df_tmp.columns and "SQI" not in agg_dict:
        agg_dict["SQI"] = "mean"
    agg_dict["Target"] = "first"

    df_pac = df_tmp.groupby("Registro", as_index=False).agg(agg_dict)
    conteos = df_tmp.groupby("Registro").size().rename("Num_Ventanas").reset_index()
    df_pac = df_pac.merge(conteos, on="Registro", how="left")
    df_pac["Target"] = df_pac["Target"].astype(int)

    if "BPM_mean" in df_pac.columns:
        df_pac = clasificar_subtipo_clinico(df_pac)
    return df_pac


# ============================================================
# FUNCIONES ESTADÍSTICAS (SHAPIRO-WILK, WELCH/MWU, COHEN'S D)
# ============================================================
def cohens_d(grupo1, grupo2):
    g1 = np.asarray(grupo1, dtype=np.float64)
    g2 = np.asarray(grupo2, dtype=np.float64)
    g1 = g1[np.isfinite(g1)]
    g2 = g2[np.isfinite(g2)]
    n1, n2 = len(g1), len(g2)
    if n1 < 2 or n2 < 2:
        return np.nan
    var1, var2 = np.var(g1, ddof=1), np.var(g2, ddof=1)
    denom = n1 + n2 - 2
    if denom <= 0:
        return np.nan
    s = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / denom)
    if s == 0 or not np.isfinite(s):
        return 0.0
    return float((np.mean(g1) - np.mean(g2)) / s)


def _shapiro_seguro(datos):
    arr = np.asarray(datos, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 3:
        return np.nan
    if np.ptp(arr) < 1e-12:
        return 0.0
    return float(shapiro(arr)[1])


def evaluar_pares(feature, nombre_g1, data_g1, nombre_g2, data_g2):
    """
    Evalúa normalidad (Shapiro-Wilk), prueba comparativa (Welch t-test si ambos
    grupos son normales, Mann-Whitney U en caso contrario) y tamaño del efecto
    (Cohen's d). Maneja con seguridad grupos vacíos o con N < 3 sin excepciones.
    """
    g1 = np.asarray(data_g1, dtype=np.float64)
    g2 = np.asarray(data_g2, dtype=np.float64)
    g1 = g1[np.isfinite(g1)]
    g2 = g2[np.isfinite(g2)]
    n1, n2 = len(g1), len(g2)

    if n1 < 3 or n2 < 3:
        return {
            "Característica": feature,
            "Comparación": f"{nombre_g1} vs {nombre_g2}",
            "N_G1": n1,
            "N_G2": n2,
            "Norm_G1 (p-Shapiro)": np.nan,
            "Norm_G2 (p-Shapiro)": np.nan,
            "Prueba": "Insuficiente (N < 3)",
            "P-valor": np.nan,
            "Cohen's d": round(cohens_d(g1, g2), 4) if (n1 >= 2 and n2 >= 2) else np.nan,
            "Relevancia": "No evaluable (N < 3)",
        }

    p_shap_g1 = _shapiro_seguro(g1)
    p_shap_g2 = _shapiro_seguro(g2)
    ambos_normales = (p_shap_g1 > 0.05) and (p_shap_g2 > 0.05)

    if ambos_normales:
        _, p_valor = ttest_ind(g1, g2, equal_var=False)
        prueba_usada = "T-Test (Welch)"
    else:
        _, p_valor = mannwhitneyu(g1, g2, alternative="two-sided")
        prueba_usada = "Mann-Whitney U"

    d_cohen = cohens_d(g1, g2)
    abs_d = abs(d_cohen) if np.isfinite(d_cohen) else 0.0
    relevancia = "Alta" if abs_d > 0.8 else ("Media" if abs_d > 0.5 else "Baja")

    return {
        "Característica": feature,
        "Comparación": f"{nombre_g1} vs {nombre_g2}",
        "N_G1": n1,
        "N_G2": n2,
        "Norm_G1 (p-Shapiro)": round(p_shap_g1, 4),
        "Norm_G2 (p-Shapiro)": round(p_shap_g2, 4),
        "Prueba": prueba_usada,
        "P-valor": round(float(p_valor), 4),
        "Cohen's d": round(float(d_cohen), 4) if np.isfinite(d_cohen) else np.nan,
        "Relevancia": relevancia,
    }


def resumir_subtipos(df_pac, features_disponibles):
    """Genera estadísticas descriptivas (N, media, DE, mediana, IQR) por subtipo ACOG/FIGO."""
    filas = []
    for subtipo in SUBTIPOS_ORDEN:
        sub = df_pac[df_pac["Subtipo_Clinico"] == subtipo]
        n = len(sub)
        for feat in features_disponibles:
            vals = sub[feat].dropna().to_numpy(dtype=np.float64) if n > 0 else np.array([])
            filas.append({
                "Subtipo_Clinico": subtipo,
                "Característica": feat,
                "N_Pacientes": n,
                "Media": round(float(np.mean(vals)), 4) if n > 0 else np.nan,
                "DE": round(float(np.std(vals, ddof=1)), 4) if n > 1 else np.nan,
                "Mediana": round(float(np.median(vals)), 4) if n > 0 else np.nan,
                "IQR": round(float(np.percentile(vals, 75) - np.percentile(vals, 25)), 4) if n > 0 else np.nan,
            })
    return pd.DataFrame(filas)


# ============================================================
# VISUALIZACIONES (SEGURAS ANTE SUBGRUPOS VACÍOS O N < 3)
# ============================================================
def _finalizar_figura(fig, ruta_salida, show=False):
    plt.tight_layout()
    fig.savefig(ruta_salida, dpi=300, bbox_inches="tight")
    if show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def crear_boxplot_subtipos(
    df_pac,
    columnas,
    features_disponibles,
    titulo,
    ruta_salida,
    show=False,
):
    columnas_plot = [c for c in columnas if c in features_disponibles]
    if not columnas_plot or df_pac.empty:
        return

    subtipos_activos = [
        s for s in SUBTIPOS_ORDEN if len(df_pac[df_pac["Subtipo_Clinico"] == s]) > 0
    ]
    subtipos_vacios = [s for s in SUBTIPOS_ORDEN if s not in subtipos_activos]
    if not subtipos_activos:
        return

    n_total = len(columnas_plot)
    n_cols = min(5, n_total)
    n_rows = int(np.ceil(n_total / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.8 * n_cols, 5.2 * n_rows))
    axes_flat = np.atleast_1d(axes).ravel()

    etiquetas = [
        f"{SUBTIPOS_ETIQUETA_CORTA[s]}\n(N={len(df_pac[df_pac['Subtipo_Clinico'] == s])})"
        for s in subtipos_activos
    ]
    colores = [SUBTIPOS_COLORES[s] for s in subtipos_activos]
    rng = np.random.default_rng(42)

    for i, col in enumerate(columnas_plot):
        ax = axes_flat[i]
        data_to_plot = [
            df_pac.loc[df_pac["Subtipo_Clinico"] == s, col].dropna().to_numpy(dtype=np.float64)
            for s in subtipos_activos
        ]

        bplot = ax.boxplot(
            data_to_plot,
            patch_artist=True,
            tick_labels=etiquetas,
            showmeans=True,
        )

        for patch, color in zip(bplot["boxes"], colores):
            patch.set_facecolor(color)
            patch.set_alpha(0.65)

        # Superponer puntos individuales por paciente (transparencia en N pequeño)
        for pos, vals in enumerate(data_to_plot, start=1):
            if len(vals) > 0:
                jitter = rng.normal(0.0, 0.04, size=len(vals))
                ax.scatter(
                    np.full(len(vals), pos) + jitter,
                    vals,
                    color="black",
                    alpha=0.65,
                    s=20,
                    zorder=3,
                )

        ax.set_title(col, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", labelsize=8)

    for j in range(n_total, len(axes_flat)):
        axes_flat[j].set_visible(False)

    subtitulo = f"NIFEA_DB agregado por paciente (N={len(df_pac)}) | Umbrales ACOG/FIGO"
    if subtipos_vacios:
        subtitulo += f" | Sin casos (N=0): {', '.join(subtipos_vacios)}"
    fig.suptitle(f"{titulo}\n{subtitulo}", fontsize=13, fontweight="bold", y=1.02)
    _finalizar_figura(fig, ruta_salida, show=show)


def crear_matriz_correlacion(df_pac, features_disponibles, ruta_salida, show=False):
    if df_pac.empty or len(features_disponibles) < 2:
        return
    corr = df_pac[features_disponibles].corr(method="pearson")
    cols_corr = list(corr.columns)
    corr_vals = corr.to_numpy(dtype=np.float64)

    fig, ax = plt.subplots(figsize=(18, 15))
    im = ax.imshow(corr_vals, cmap="coolwarm", interpolation="nearest", aspect="auto", vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax, label="Correlación de Pearson (N=24 pacientes NIFEA_DB)")

    ax.set_xticks(range(len(cols_corr)))
    ax.set_xticklabels(cols_corr, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(cols_corr)))
    ax.set_yticklabels(cols_corr, fontsize=8.5)
    ax.set_title(
        f"Matriz de Correlación de Biomarcadores (32 variables incl. Ectopia) — NIFEA_DB (N={len(df_pac)} pacientes)",
        fontsize=14,
        fontweight="bold",
    )

    for i in range(len(cols_corr)):
        for j in range(len(cols_corr)):
            valor = float(corr_vals[i, j])
            if np.isfinite(valor):
                color_texto = "white" if abs(valor) > 0.6 else "black"
                ax.text(j, i, f"{valor:.2f}", ha="center", va="center", fontsize=6.0, color=color_texto)

    _finalizar_figura(fig, ruta_salida, show=show)


def crear_dispersion_subtipos(df_pac, f_x, f_y, titulo, ruta_salida, marcar_acog_x=False, show=False):
    if df_pac.empty or f_x not in df_pac.columns or f_y not in df_pac.columns:
        return

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    for subtipo in SUBTIPOS_ORDEN:
        grupo = df_pac[df_pac["Subtipo_Clinico"] == subtipo]
        if not grupo.empty:
            ax.scatter(
                grupo[f_x],
                grupo[f_y],
                c=SUBTIPOS_COLORES[subtipo],
                label=f"{subtipo} (N={len(grupo)})",
                alpha=0.82,
                edgecolors="k",
                s=75,
            )

    if marcar_acog_x:
        ax.axvline(ACOG_BRADI_BPM, color="#2196F3", linestyle="--", alpha=0.6, label="ACOG 110 bpm")
        ax.axvline(ACOG_TAQUI_BPM, color="#F44336", linestyle="--", alpha=0.6, label="ACOG 160 bpm")

    ax.set_title(f"{titulo} — NIFEA_DB (N={len(df_pac)} pacientes)", fontsize=13, fontweight="bold")
    ax.set_xlabel(f_x)
    ax.set_ylabel(f_y)
    ax.legend(title="Subtipo Clínico (ACOG/FIGO)", fontsize=8.5)
    ax.grid(alpha=0.3)
    _finalizar_figura(fig, ruta_salida, show=show)


def crear_barras_subtipos(df_pac, bar_features, ruta_salida, show=False):
    cols = [f for f in bar_features if f in df_pac.columns]
    if not cols or df_pac.empty:
        return

    subtipos_activos = [
        s for s in SUBTIPOS_ORDEN if len(df_pac[df_pac["Subtipo_Clinico"] == s]) > 0
    ]
    if not subtipos_activos:
        return

    n_sub = len(subtipos_activos)
    x = np.arange(len(cols))
    width = 0.78 / max(1, n_sub)

    fig, ax = plt.subplots(figsize=(13, 6.2))
    for idx, subtipo in enumerate(subtipos_activos):
        grupo = df_pac[df_pac["Subtipo_Clinico"] == subtipo]
        medias = [float(grupo[f].mean()) for f in cols]
        stds = [
            float(grupo[f].std(ddof=1)) if len(grupo[f].dropna()) > 1 else 0.0
            for f in cols
        ]
        offset = (idx - (n_sub - 1) / 2.0) * width
        ax.bar(
            x + offset,
            medias,
            width,
            yerr=stds,
            label=f"{subtipo} (N={len(grupo)})",
            color=SUBTIPOS_COLORES[subtipo],
            alpha=0.82,
            capsize=4,
            edgecolor="black",
        )

    ax.set_ylabel("Valor Promedio por Paciente (± DE)")
    ax.set_title(
        f"Biomarcadores Clave (incl. Ectopia) por Subtipo ACOG/FIGO — NIFEA_DB (N={len(df_pac)} pacientes)",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(cols, fontsize=10, rotation=18)
    ax.legend(title="Subtipo Clínico (ACOG/FIGO)", fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    _finalizar_figura(fig, ruta_salida, show=show)


# ============================================================
# PIPELINE PRINCIPAL DE ANÁLISIS Y VISUALIZACIÓN
# ============================================================
def ejecutar_analisis(csv_path=CSV_PATH, output_dir=RESULTADOS, show=False):
    csv_path = Path(csv_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("ANÁLISIS ESTADÍSTICO Y CARACTERIZACIÓN CLÍNICA (AGREGACIÓN POR PACIENTE N=24)")
    print("=" * 78)

    if not csv_path.exists():
        raise FileNotFoundError(f"No se encontró el dataset: {csv_path}")

    df_raw = pd.read_csv(csv_path)
    features_disponibles = [f for f in FEATURES if f in df_raw.columns]

    # Limpieza numérica preservando columnas de cohorte y trazabilidad por paciente
    cols_meta = [c for c in ["Registro", "Dataset", "Target", "SQI"] if c in df_raw.columns]
    df_clean = df_raw[features_disponibles + cols_meta].copy()
    df_clean[features_disponibles] = df_clean[features_disponibles].apply(pd.to_numeric, errors="coerce")
    df_clean = df_clean.dropna(subset=features_disponibles + ["Target"])

    # Separación estricta de cohortes (NIFEA_DB clínico vs CinC_2013 externo)
    df_nifea_win, df_cinc_win = separar_cohortes(df_clean)
    df_nifea_pac = agregar_por_paciente(df_nifea_win, features_disponibles)
    df_cinc_pac = agregar_por_paciente(df_cinc_win, features_disponibles) if not df_cinc_win.empty else pd.DataFrame()

    print(f"Total filas válidas en CSV              : {len(df_clean)} (100% de muestras reales, sin submuestreo)")
    print(f"Cohorte clínica NIFEA_DB (ventanas)     : {len(df_nifea_win)}")
    print(f"Cohorte clínica NIFEA_DB (pacientes)    : {len(df_nifea_pac)} únicos (agrupado por Registro)")
    print(f"Cohorte externa CinC_2013 (separada)    : {len(df_cinc_win)} registros (NO mezclados en Target==0)")
    print(f"Biomarcadores evaluados                 : {len(features_disponibles)} / {len(FEATURES)}")

    # Conteo por subtipo clínico ACOG/FIGO (nivel paciente)
    print("\n--- Distribución por Subtipo Clínico ACOG/FIGO (NIFEA_DB, Nivel Paciente) ---")
    for subtipo in SUBTIPOS_ORDEN:
        n_pac = int((df_nifea_pac["Subtipo_Clinico"] == subtipo).sum()) if not df_nifea_pac.empty else 0
        nota = "  [N < 3: solo resumen descriptivo]" if n_pac < 3 else ""
        print(f"  {subtipo:<44s}: N = {n_pac:2d}{nota}")

    # ============================================================
    # PARTE 1 — PRUEBAS ESTADÍSTICAS POR PACIENTE (N = 24, SIN PSEUDORREPLICACIÓN)
    # ============================================================
    print("\n" + "=" * 78)
    print("PARTE 1 — PRUEBAS DE HIPÓTESIS POR PACIENTE (NIFEA_DB, N=24)")
    print("=" * 78)

    sanos_pac = df_nifea_pac[df_nifea_pac["Target"] == 0]
    arritmia_pac = df_nifea_pac[df_nifea_pac["Target"] == 1]

    resultados_binarios = []
    resultados_subtipos = []

    for feature in features_disponibles:
        # 1A. Comparación clínica principal por paciente: Ritmo Sinusal Normal vs Arritmia Fetal
        resultados_binarios.append(
            evaluar_pares(
                feature,
                "Ritmo Sinusal Normal",
                sanos_pac[feature].to_numpy(dtype=np.float64),
                "Arritmia Fetal (Global)",
                arritmia_pac[feature].to_numpy(dtype=np.float64),
            )
        )

        # 1B. Comparaciones por subtipo ACOG/FIGO frente a Ritmo Sinusal Normal
        for subtipo in SUBTIPOS_ORDEN[1:]:
            sub_df = df_nifea_pac[df_nifea_pac["Subtipo_Clinico"] == subtipo]
            resultados_subtipos.append(
                evaluar_pares(
                    feature,
                    "Ritmo Sinusal Normal",
                    sanos_pac[feature].to_numpy(dtype=np.float64),
                    subtipo,
                    sub_df[feature].to_numpy(dtype=np.float64),
                )
            )

    df_stats_bin = pd.DataFrame(resultados_binarios)
    df_stats_sub = pd.DataFrame(resultados_subtipos)
    df_stats_completo = pd.concat([df_stats_bin, df_stats_sub], ignore_index=True)
    df_resumen_sub = resumir_subtipos(df_nifea_pac, features_disponibles)

    print("\n--- Comparación Clínica Principal (Normal vs Arritmia, N=24 Pacientes NIFEA_DB) ---")
    print(df_stats_bin.to_string(index=False))

    ruta_csv_stats = output_dir / "analisis_estadistico_shapiro_cohen_pacientes_n24.csv"
    df_stats_completo.to_csv(ruta_csv_stats, index=False)
    print(f"\n[OK] Análisis por paciente exportado a: {ruta_csv_stats}")

    ruta_csv_sub = output_dir / "resumen_subtipos_acog_figo_n24.csv"
    df_resumen_sub.to_csv(ruta_csv_sub, index=False)
    print(f"[OK] Resumen descriptivo ACOG/FIGO exportado a: {ruta_csv_sub}")

    # Reporte separado de la cohorte externa CinC_2013 (auditoría de especificidad externa)
    if not df_cinc_pac.empty:
        filas_cinc = []
        for feat in features_disponibles:
            vals_c = df_cinc_pac[feat].dropna().to_numpy(dtype=np.float64)
            vals_n = sanos_pac[feat].dropna().to_numpy(dtype=np.float64)
            comp = evaluar_pares(feat, "NIFEA_DB Normal", vals_n, "CinC_2013 Externo", vals_c)
            filas_cinc.append({
                "Característica": feat,
                "N_CinC": len(vals_c),
                "Media_CinC": round(float(np.mean(vals_c)), 4) if len(vals_c) else np.nan,
                "DE_CinC": round(float(np.std(vals_c, ddof=1)), 4) if len(vals_c) > 1 else np.nan,
                "Media_NIFEA_NR": round(float(np.mean(vals_n)), 4) if len(vals_n) else np.nan,
                "Prueba_Desplazamiento": comp["Prueba"],
                "P-valor_Cohorte": comp["P-valor"],
                "Cohen_d_Cohorte": comp["Cohen's d"],
            })
        df_cinc_res = pd.DataFrame(filas_cinc)
        ruta_csv_cinc = output_dir / "resumen_cohorte_externa_cinc2013.csv"
        df_cinc_res.to_csv(ruta_csv_cinc, index=False)
        print(f"[OK] Cohorte externa CinC_2013 (separada, N={len(df_cinc_pac)}) exportada a: {ruta_csv_cinc}")

    # ============================================================
    # PARTE 2 — BOXPLOTS POR SUBTIPOS CLÍNICOS ACOG/FIGO (N = 24)
    # ============================================================
    print("\n" + "=" * 78)
    print("PARTE 2 — GENERANDO BOXPLOTS POR SUBTIPOS CLÍNICOS ACOG/FIGO (N=24)")
    print("=" * 78)

    crear_boxplot_subtipos(
        df_nifea_pac,
        FEATURES_TEMPORALES,
        features_disponibles,
        "Subtipos Clínicos ACOG/FIGO — Biomarcadores Temporales",
        output_dir / "07_boxplot_comp_temporales_nuevo.png",
        show=show,
    )
    crear_boxplot_subtipos(
        df_nifea_pac,
        FEATURES_ENERGIA_FORMA,
        features_disponibles,
        "Subtipos Clínicos ACOG/FIGO — Energía, Potencia, Asimetría y Curtosis",
        output_dir / "14_boxplot_comp_energia_forma_nuevo.png",
        show=show,
    )
    crear_boxplot_subtipos(
        df_nifea_pac,
        FEATURES_ECTOPIA_RITMO,
        features_disponibles,
        "Subtipos Clínicos ACOG/FIGO — Métricas de Ectopia y Ritmo Clínico (6 variables)",
        output_dir / "17_boxplot_comp_ectopia_ritmo_nuevo.png",
        show=show,
    )
    crear_boxplot_subtipos(
        df_nifea_pac,
        FEATURES_FRECUENCIALES,
        features_disponibles,
        "Subtipos Clínicos ACOG/FIGO — Biomarcadores Espectrales (Welch)",
        output_dir / "08_boxplot_comp_frecuenciales_nuevo.png",
        show=show,
    )
    crear_boxplot_subtipos(
        df_nifea_pac,
        FEATURES_TIEMPO_FRECUENCIA,
        features_disponibles,
        "Subtipos Clínicos ACOG/FIGO — Tiempo-Frecuencia (STFT)",
        output_dir / "15_boxplot_comp_stft_tiempo_frecuencia_nuevo.png",
        show=show,
    )
    crear_boxplot_subtipos(
        df_nifea_pac,
        FEATURES_NO_LINEALES,
        features_disponibles,
        "Subtipos Clínicos ACOG/FIGO — Biomarcadores No Lineales",
        output_dir / "09_boxplot_comp_no_lineales_nuevo.png",
        show=show,
    )

    # ============================================================
    # PARTE 3 — MATRIZ DE CORRELACIÓN (32 BIOMARCADORES, NIFEA_DB N=24)
    # ============================================================
    print("\n" + "=" * 78)
    print("PARTE 3 — MATRIZ DE CORRELACIÓN (INCL. 6 MÉTRICAS DE ECTOPIA)")
    print("=" * 78)
    crear_matriz_correlacion(
        df_nifea_pac,
        features_disponibles,
        output_dir / "10_matriz_correlacion_nuevo.png",
        show=show,
    )

    # ============================================================
    # PARTE 4 — DISPERSIÓN BIDIMENSIONAL Y BARRAS POR SUBTIPO ACOG/FIGO
    # ============================================================
    print("\n" + "=" * 78)
    print("PARTE 4 — DIAGRAMAS DE DISPERSIÓN Y BARRAS POR SUBTIPO ACOG/FIGO")
    print("=" * 78)

    crear_dispersion_subtipos(
        df_nifea_pac,
        "BPM_mean",
        "RMSSD",
        "Dispersión Clínica ACOG/FIGO: BPM_mean vs RMSSD",
        output_dir / "11_dispersion_BPM_mean_vs_RMSSD_nuevo.png",
        marcar_acog_x=True,
        show=show,
    )
    crear_dispersion_subtipos(
        df_nifea_pac,
        "SDNN",
        "LF_HF_ratio",
        "Dispersión Clínica ACOG/FIGO: SDNN vs LF_HF_ratio",
        output_dir / "12_dispersion_SDNN_vs_LF_HF_ratio_nuevo.png",
        show=show,
    )
    crear_dispersion_subtipos(
        df_nifea_pac,
        "STFT_Spectral_Entropy",
        "RR_skewness",
        "Dispersión Clínica ACOG/FIGO: STFT_Spectral_Entropy vs RR_skewness",
        output_dir / "16_dispersion_STFT_Spectral_Entropy_vs_RR_skewness_nuevo.png",
        show=show,
    )
    crear_dispersion_subtipos(
        df_nifea_pac,
        "Ectopic_Beat_Ratio",
        "Prematurity_Index",
        "Dispersión Clínica de Ectopia: Ectopic_Beat_Ratio vs Prematurity_Index",
        output_dir / "18_dispersion_Ectopic_vs_Prematurity_nuevo.png",
        show=show,
    )

    crear_barras_subtipos(
        df_nifea_pac,
        [
            "BPM_mean",
            "SDNN",
            "nRMSSD",
            "Ectopic_Beat_Ratio",
            "CV_RR_Robust",
            "Bradytachy_Score",
        ],
        output_dir / "13_barras_comparativas_nuevo.png",
        show=show,
    )

    print("\n" + "=" * 78)
    print("PROCESO COMPLETADO EXITOSAMENTE")
    print("=" * 78)
    return {
        "df_nifea_pacientes": df_nifea_pac,
        "df_cinc_externo": df_cinc_pac,
        "df_stats_binario": df_stats_bin,
        "df_stats_subtipos": df_stats_sub,
    }


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Caracterización estadística por paciente (NIFEA_DB N=24) y subtipos ACOG/FIGO."
    )
    parser.add_argument("--csv", type=Path, default=CSV_PATH, help="Ruta al archivo dataset_features.csv")
    parser.add_argument("--output-dir", type=Path, default=RESULTADOS, help="Directorio de salida")
    parser.add_argument("--show", action="store_true", help="Mostrar figuras interactivamente")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if not args.show:
        matplotlib.use("Agg")
    ejecutar_analisis(csv_path=args.csv, output_dir=args.output_dir, show=args.show)
