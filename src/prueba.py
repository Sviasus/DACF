# ============================================================
# VISUALIZACIÓN DE LA CARACTERIZACIÓN BINARIA Y ANÁLISIS ESTADÍSTICO
# Protocolo riguroso post-auditoría (H-05):
# - Uso del 100% de muestras reales (sin MAX_MUESTRAS=100)
# - Separación explícita de cohortes: NIFEA_DB clínico vs CinC_2013 externo
# - Agregación por paciente (Registro, N=24) para evitar pseudorreplicación
# - Inclusión de las 6 métricas de ectopia y ritmo clínico
# - Estratificación auxiliar por subtipos ACOG/FIGO (<110, 110-160, >160 bpm)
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

ACOG_BRADI_BPM = 110.0
ACOG_TAQUI_BPM = 160.0


# ============================================================
# FUNCIONES DE COHORTES Y ESTADÍSTICA POR PACIENTE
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


def separar_cohortes(df):
    if "Dataset" in df.columns:
        return df[df["Dataset"] == "NIFEA_DB"].copy(), df[df["Dataset"] == "CinC_2013"].copy()
    return df.copy(), pd.DataFrame(columns=df.columns)


def agregar_por_paciente(df_cohort, features_cols):
    if df_cohort.empty:
        return pd.DataFrame(columns=["Registro", "Target", "Num_Ventanas"] + list(features_cols))
    df_tmp = df_cohort.copy()
    if "Registro" not in df_tmp.columns:
        df_tmp["Registro"] = [f"OBS_{i:04d}" for i in range(len(df_tmp))]

    agg_dict = {col: "mean" for col in features_cols if col in df_tmp.columns}
    if "SQI" in df_tmp.columns and "SQI" not in agg_dict:
        agg_dict["SQI"] = "mean"
    agg_dict["Target"] = "first"

    df_pac = df_tmp.groupby("Registro", as_index=False).agg(agg_dict)
    conteos = df_tmp.groupby("Registro").size().rename("Num_Ventanas").reset_index()
    df_pac = df_pac.merge(conteos, on="Registro", how="left")
    df_pac["Target"] = df_pac["Target"].astype(int)
    return df_pac


def _finalizar_figura(fig, ruta_salida, show=False):
    plt.tight_layout()
    fig.savefig(ruta_salida, dpi=300, bbox_inches="tight")
    if show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def crear_boxplot_binario(sanos, patologicos, columnas, features_disponibles, titulo, ruta_salida, show=False):
    columnas_plot = [c for c in columnas if c in features_disponibles]
    if not columnas_plot or (sanos.empty and patologicos.empty):
        return

    n_total = len(columnas_plot)
    n_cols = min(5, n_total)
    n_rows = int(np.ceil(n_total / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.5 * n_cols, 5.2 * n_rows))
    axes_flat = np.atleast_1d(axes).ravel()

    grupos_activos = []
    etiquetas = []
    colores = []
    if not sanos.empty:
        grupos_activos.append(sanos)
        etiquetas.append(f"Normal (0)\n(N={len(sanos)})")
        colores.append("#4CAF50")
    if not patologicos.empty:
        grupos_activos.append(patologicos)
        etiquetas.append(f"Arritmia (1)\n(N={len(patologicos)})")
        colores.append("#FF9800")

    rng = np.random.default_rng(42)
    for i, col in enumerate(columnas_plot):
        ax = axes_flat[i]
        data_to_plot = [g[col].dropna().to_numpy(dtype=np.float64) for g in grupos_activos]

        bplot = ax.boxplot(
            data_to_plot,
            patch_artist=True,
            tick_labels=etiquetas,
            showmeans=True,
        )
        for patch, color in zip(bplot["boxes"], colores):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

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

    for j in range(n_total, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(f"{titulo} — NIFEA_DB (Nivel Paciente, N={len(sanos) + len(patologicos)})", fontsize=14, fontweight="bold", y=1.02)
    _finalizar_figura(fig, ruta_salida, show=show)


def ejecutar_analisis_binario(csv_path=CSV_PATH, output_dir=RESULTADOS, show=False):
    csv_path = Path(csv_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print("ANÁLISIS ESTADÍSTICO BINARIO POR PACIENTE (NIFEA_DB, N=24)")
    print("=" * 76)

    if not csv_path.exists():
        raise FileNotFoundError(f"No se encontró el dataset: {csv_path}")

    df_raw = pd.read_csv(csv_path)
    features_disponibles = [f for f in FEATURES if f in df_raw.columns]

    cols_meta = [c for c in ["Registro", "Dataset", "Target", "SQI"] if c in df_raw.columns]
    df_clean = df_raw[features_disponibles + cols_meta].copy()
    df_clean[features_disponibles] = df_clean[features_disponibles].apply(pd.to_numeric, errors="coerce")
    df_clean = df_clean.dropna(subset=features_disponibles + ["Target"])

    df_nifea_win, df_cinc_win = separar_cohortes(df_clean)
    df_pac = agregar_por_paciente(df_nifea_win, features_disponibles)

    print(f"Total filas válidas en CSV           : {len(df_clean)} (100% reales, sin submuestreo)")
    print(f"NIFEA_DB ventanas / pacientes únicos : {len(df_nifea_win)} ventanas -> {len(df_pac)} pacientes")
    print(f"CinC_2013 externo (separado)         : {len(df_cinc_win)} registros (NO mezclados en Target==0)")
    print(f"Biomarcadores analizados             : {len(features_disponibles)} / {len(FEATURES)}")

    sanos = df_pac[df_pac["Target"] == 0]
    patologicos = df_pac[df_pac["Target"] == 1]

    if "BPM_mean" in df_pac.columns:
        n_bradi = int((patologicos["BPM_mean"] < ACOG_BRADI_BPM).sum())
        n_normo = int(
            ((patologicos["BPM_mean"] >= ACOG_BRADI_BPM) & (patologicos["BPM_mean"] <= ACOG_TAQUI_BPM)).sum()
        )
        n_taqui = int((patologicos["BPM_mean"] > ACOG_TAQUI_BPM).sum())
        print(
            f"Desglose ACOG/FIGO en Arritmias (N={len(patologicos)}): "
            f"Bradicardia (<110 bpm)={n_bradi} | Extrasístole/Normocárdica (110-160 bpm)={n_normo} | "
            f"Taquicardia (>160 bpm)={n_taqui}"
        )

    # ============================================================
    # PARTE 1 — PRUEBAS ESTADÍSTICAS BINARIAS POR PACIENTE (N = 24)
    # ============================================================
    print("\n" + "=" * 76)
    print("PARTE 1 — NORMALIDAD (SHAPIRO-WILK) Y COMPARACIÓN BINARIA POR PACIENTE")
    print("=" * 76)

    resultados_estadisticos = []
    for feature in features_disponibles:
        data_sanos = sanos[feature].dropna().to_numpy(dtype=np.float64)
        data_pato = patologicos[feature].dropna().to_numpy(dtype=np.float64)

        if len(data_sanos) < 3 or len(data_pato) < 3:
            resultados_estadisticos.append({
                "Característica": feature,
                "N_Sanos": len(data_sanos),
                "N_Arritmia": len(data_pato),
                "Norm. Sanos (p-val)": np.nan,
                "Norm. Arritmia (p-val)": np.nan,
                "Prueba Comparativa": "Insuficiente (N < 3)",
                "P-valor (Diferencia)": np.nan,
                "Cohen's d": np.nan,
                "Relevancia": "Baja",
            })
            continue

        p_shap_sanos = _shapiro_seguro(data_sanos)
        p_shap_pato = _shapiro_seguro(data_pato)
        ambos_normales = (p_shap_sanos > 0.05) and (p_shap_pato > 0.05)

        if ambos_normales:
            _, p_valor = ttest_ind(data_sanos, data_pato, equal_var=False)
            prueba_usada = "T-Test (Welch)"
        else:
            _, p_valor = mannwhitneyu(data_sanos, data_pato, alternative="two-sided")
            prueba_usada = "Mann-Whitney U"

        d_cohen = cohens_d(data_sanos, data_pato)
        abs_d = abs(d_cohen) if np.isfinite(d_cohen) else 0.0

        resultados_estadisticos.append({
            "Característica": feature,
            "N_Sanos": len(data_sanos),
            "N_Arritmia": len(data_pato),
            "Norm. Sanos (p-val)": round(p_shap_sanos, 4),
            "Norm. Arritmia (p-val)": round(p_shap_pato, 4),
            "Prueba Comparativa": prueba_usada,
            "P-valor (Diferencia)": round(float(p_valor), 4),
            "Cohen's d": round(float(d_cohen), 4) if np.isfinite(d_cohen) else np.nan,
            "Relevancia": "Alta" if abs_d > 0.8 else ("Media" if abs_d > 0.5 else "Baja"),
        })

    df_stats = pd.DataFrame(resultados_estadisticos)
    if not df_stats.empty:
        orden = ["Alta", "Media", "Baja"]
        df_stats["Relevancia"] = pd.Categorical(df_stats["Relevancia"], categories=orden, ordered=True)
        df_stats["Abs_Cohen"] = df_stats["Cohen's d"].abs().fillna(-1.0)
        df_stats = (
            df_stats.sort_values(by=["Relevancia", "Abs_Cohen"], ascending=[True, False])
            .drop(columns=["Abs_Cohen"])
        )

    print("\n--- Resultados del Análisis Estadístico Binario (NIFEA_DB, N=24 Pacientes) ---")
    print(df_stats.to_string(index=False))

    ruta_csv = output_dir / "analisis_estadistico_shapiro_cohen_binario_n24.csv"
    df_stats.to_csv(ruta_csv, index=False)
    print(f"\n[OK] Análisis binario por paciente exportado a: {ruta_csv}")

    # ============================================================
    # PARTE 2 — BOXPLOTS BINARIOS POR PACIENTE (INCL. 6 MÉTRICAS DE ECTOPIA)
    # ============================================================
    crear_boxplot_binario(
        sanos, patologicos, FEATURES_TEMPORALES, features_disponibles,
        "Comparación Binaria — Temporales",
        output_dir / "07_boxplot_comp_temporales_binario.png", show=show,
    )
    crear_boxplot_binario(
        sanos, patologicos, FEATURES_ENERGIA_FORMA, features_disponibles,
        "Comparación Binaria — Energía y Forma",
        output_dir / "14_boxplot_comp_energia_forma_binario.png", show=show,
    )
    crear_boxplot_binario(
        sanos, patologicos, FEATURES_ECTOPIA_RITMO, features_disponibles,
        "Comparación Binaria — Ectopia y Ritmo Clínico (6 variables)",
        output_dir / "17_boxplot_comp_ectopia_ritmo_binario.png", show=show,
    )
    crear_boxplot_binario(
        sanos, patologicos, FEATURES_FRECUENCIALES, features_disponibles,
        "Comparación Binaria — Espectrales (Welch)",
        output_dir / "08_boxplot_comp_frecuenciales_binario.png", show=show,
    )
    crear_boxplot_binario(
        sanos, patologicos, FEATURES_TIEMPO_FRECUENCIA, features_disponibles,
        "Comparación Binaria — STFT Tiempo-Frecuencia",
        output_dir / "15_boxplot_comp_stft_binario.png", show=show,
    )
    crear_boxplot_binario(
        sanos, patologicos, FEATURES_NO_LINEALES, features_disponibles,
        "Comparación Binaria — No Lineales",
        output_dir / "09_boxplot_comp_no_lineales_binario.png", show=show,
    )

    # ============================================================
    # PARTE 3 — MATRIZ DE CORRELACIÓN (NIFEA_DB, N=24 PACIENTES)
    # ============================================================
    if not df_pac.empty and len(features_disponibles) >= 2:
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
            f"Matriz de Correlación Binaria (32 biomarcadores incl. Ectopia) — NIFEA_DB (N={len(df_pac)})",
            fontsize=14,
            fontweight="bold",
        )
        for i in range(len(cols_corr)):
            for j in range(len(cols_corr)):
                val = float(corr_vals[i, j])
                if np.isfinite(val):
                    ax.text(
                        j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=6.0, color="white" if abs(val) > 0.6 else "black",
                    )
        _finalizar_figura(fig, output_dir / "10_matriz_correlacion_binario.png", show=show)

    # ============================================================
    # PARTE 4 — DISPERSIÓN Y BARRAS BINARIAS POR PACIENTE
    # ============================================================
    colores_bin = ["#4CAF50", "#FF9800"]
    etiquetas_bin = [f"Normal (N={len(sanos)})", f"Arritmia (N={len(patologicos)})"]
    grupos_bin = [sanos, patologicos]

    for fx, fy, fname in [
        ("BPM_mean", "RMSSD", "11_dispersion_BPM_mean_vs_RMSSD_binario.png"),
        ("SDNN", "LF_HF_ratio", "12_dispersion_SDNN_vs_LF_HF_ratio_binario.png"),
        ("Ectopic_Beat_Ratio", "Prematurity_Index", "18_dispersion_Ectopic_vs_Prematurity_binario.png"),
    ]:
        if fx in df_pac.columns and fy in df_pac.columns:
            fig, ax = plt.subplots(figsize=(9, 6))
            for grupo, color, etiqueta in zip(grupos_bin, colores_bin, etiquetas_bin):
                if not grupo.empty:
                    ax.scatter(grupo[fx], grupo[fy], c=color, label=etiqueta, alpha=0.8, edgecolors="k", s=70)
            if fx == "BPM_mean":
                ax.axvline(ACOG_BRADI_BPM, color="#2196F3", linestyle="--", alpha=0.6, label="ACOG 110 bpm")
                ax.axvline(ACOG_TAQUI_BPM, color="#F44336", linestyle="--", alpha=0.6, label="ACOG 160 bpm")
            ax.set_title(f"Dispersión Binaria (NIFEA_DB, N={len(df_pac)}): {fx} vs {fy}", fontsize=13, fontweight="bold")
            ax.set_xlabel(fx)
            ax.set_ylabel(fy)
            ax.legend(title="Clase Clínica")
            ax.grid(alpha=0.3)
            _finalizar_figura(fig, output_dir / fname, show=show)

    bar_features = [
        f for f in ["BPM_mean", "SDNN", "nRMSSD", "Ectopic_Beat_Ratio", "CV_RR_Robust", "Bradytachy_Score"]
        if f in df_pac.columns
    ]
    if bar_features:
        medias_sanos = [float(sanos[f].mean()) if not sanos.empty else 0.0 for f in bar_features]
        medias_pato = [float(patologicos[f].mean()) if not patologicos.empty else 0.0 for f in bar_features]
        std_sanos = [float(sanos[f].std(ddof=1)) if len(sanos) > 1 else 0.0 for f in bar_features]
        std_pato = [float(patologicos[f].std(ddof=1)) if len(patologicos) > 1 else 0.0 for f in bar_features]

        x = np.arange(len(bar_features))
        width = 0.35
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.bar(x - width / 2, medias_sanos, width, yerr=std_sanos, label=etiquetas_bin[0], color=colores_bin[0], alpha=0.8, capsize=5, edgecolor="black")
        ax.bar(x + width / 2, medias_pato, width, yerr=std_pato, label=etiquetas_bin[1], color=colores_bin[1], alpha=0.8, capsize=5, edgecolor="black")
        ax.set_ylabel("Valor Promedio por Paciente (± DE)")
        ax.set_title(f"Comparación de Biomarcadores Clave incl. Ectopia (NIFEA_DB, N={len(df_pac)})", fontsize=13, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(bar_features, fontsize=10, rotation=15)
        ax.legend(title="Clase Clínica")
        ax.grid(axis="y", alpha=0.3)
        _finalizar_figura(fig, output_dir / "13_barras_comparativas_binario.png", show=show)

    print("\n" + "=" * 76)
    print("PROCESO COMPLETADO EXITOSAMENTE")
    print("=" * 76)
    return {"df_nifea_pacientes": df_pac, "df_stats_binario": df_stats}


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Caracterización estadística binaria por paciente (NIFEA_DB, N=24)."
    )
    parser.add_argument("--csv", type=Path, default=CSV_PATH, help="Ruta al archivo dataset_features.csv")
    parser.add_argument("--output-dir", type=Path, default=RESULTADOS, help="Directorio de salida")
    parser.add_argument("--show", action="store_true", help="Mostrar figuras interactivamente")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if not args.show:
        matplotlib.use("Agg")
    ejecutar_analisis_binario(csv_path=args.csv, output_dir=args.output_dir, show=args.show)
