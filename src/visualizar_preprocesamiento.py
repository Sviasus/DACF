# ============================================================
# VISUALIZACIÓN DEL PIPELINE
# Detector de Arritmias Cardíacas Fetales
#
# Este archivo NO modifica el detector.
# Utiliza las funciones y parámetros EXACTOS de fqrs_detector.py
# y preprocessing.py para visualizar las etapas del procesamiento.
# ============================================================

from pathlib import Path
import sys

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal as sp_signal  # type: ignore
from scipy.signal import butter, filtfilt, find_peaks  # type: ignore
import wfdb  # type: ignore

# Asegurar resolución limpia de módulos en src/ sin importar el directorio de ejecución
SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Importamos las funciones REALES del proyecto
from fqrs_detector import (
    detectar_picos_maternos,
    cancelar_complejos_maternos,
    aislar_componente_fecg,
    detector_pan_tompkins_fetal,
    extraer_fqrs_optimo,
)
from preprocessing import preprocesar_senal_multicanal
from feature_extraction import (
    calcular_tacograma_rr,
    extraer_vector_caracteristicas_completo,
)


# ============================================================
# 1. CONFIGURACIÓN Y CONSTANTES SINCRONIZADAS CON fqrs_detector.py
# ============================================================

REGISTRO = "a01"

# Canal que utilizaremos para las gráficas iniciales
CANAL = 0

# Segundos que queremos visualizar
DURACION_SEGUNDOS = 10

# Rutas por defecto del proyecto
DATA_DIR = ROOT / "data" / "cinc2013_real" / "set-a"
RESULTADOS = ROOT / "resultados_preprocesamiento"

# Parámetros exactos vigentes en preprocessing.py y fqrs_detector.py:
PREPROC_LOW_HZ = 3.0
PREPROC_HIGH_HZ = 45.0
ICA_LOW_HZ = 8.0
ICA_HIGH_HZ = 40.0

# Parámetros exactos vigentes de detector_pan_tompkins_fetal() en fqrs_detector.py:
PT_BANDPASS_LOW_HZ = 10.0
PT_BANDPASS_HIGH_HZ = 38.0
PT_BUTTER_ORDER = 2
PT_INTEG_WIN_S = 0.050       # Media móvil de 50 ms (ancho fisiológico fQRS 20–40 ms)
PT_REFRACTORY_S = 0.235      # Período refractario fetal de 235 ms
PT_ADAPT_WIN_S = 2.5         # Ventana adaptativa de 2.5 s
PT_THR_PERCENTILE = 94       # Percentil local P94
PT_THR_ALPHA = 0.24          # Factor de umbral: mediana + 0.24 * (P94 - mediana)
PT_SEARCH_WIN_S = 0.030      # Refinamiento al máximo en banda fQRS (±30 ms)


def _separar_referencia_toracica(signals, sig_names):
    """
    Si el registro incluye un canal materno torácico explícito ('ECG', 'Thorax', 'Chest'),
    lo separa como `thoracic_ref` preservando las derivaciones abdominales igual que en
    data_loader.py. En registros puramente abdominales (ej. CinC 2013 Set-A), retorna None.
    """
    signals = np.asarray(signals, dtype=np.float64)
    if not sig_names or signals.ndim != 2:
        return signals, None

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

    if indices_tho and indices_abd:
        return signals[:, indices_abd], signals[:, indices_tho[0]].ravel()
    return signals, None


def reconstruir_etapas_pan_tompkins_fetal(fecg_aislado, fs=1000.0):
    """
    Reconstruye paso a paso las etapas internas de `detector_pan_tompkins_fetal`
    empleando exactamente las mismas constantes vigentes en `src/fqrs_detector.py`:
    1. Filtro pasa-banda Butterworth orden 2 en 10–38 Hz.
    2. Derivada de primer orden (`np.gradient`).
    3. Elevación al cuadrado (`sig_diff ** 2`).
    4. Integración por media móvil de 50 ms (`0.050 * fs`).
    5. Umbralización adaptativa en ventanas de 2.5 s con período refractario de 235 ms
       y umbral local `mediana + 0.24 * (P94 - mediana)`.
    """
    fecg_aislado = np.asarray(fecg_aislado, dtype=np.float64).ravel()
    n_total = len(fecg_aislado)

    # Etapa 1 — Filtro pasa-banda específico fQRS (10–38 Hz, orden 2)
    nyq = 0.5 * fs
    low = PT_BANDPASS_LOW_HZ / nyq
    high = min(PT_BANDPASS_HIGH_HZ / nyq, 0.99)
    b, a = butter(PT_BUTTER_ORDER, [low, high], btype="bandpass")
    sig_band = filtfilt(b, a, fecg_aislado)

    # Etapa 2 — Derivada
    sig_diff = np.gradient(sig_band)

    # Etapa 3 — Elevación al cuadrado
    sig_sq = sig_diff ** 2

    # Etapa 4 — Integración por media móvil de 50 ms
    w_len = max(1, int(PT_INTEG_WIN_S * fs))
    kernel = np.ones(w_len, dtype=np.float64) / w_len
    sig_integ = np.convolve(sig_sq, kernel, mode="same")

    # Etapa 5 — Umbralización adaptativa en ventanas de 2.5 s (P94, factor 0.24, refractario 235 ms)
    dist_minima = int(PT_REFRACTORY_S * fs)
    win_size = int(PT_ADAPT_WIN_S * fs)
    todos_picos_integ = []
    umbral_traza = np.full(n_total, np.nan, dtype=np.float64)

    for start in range(0, n_total, win_size):
        end = min(start + win_size, n_total)
        segmento = sig_integ[start:end]
        if len(segmento) < dist_minima:
            continue
        med_local = np.median(segmento)
        p94 = np.percentile(segmento, PT_THR_PERCENTILE)
        umbral_local = med_local + PT_THR_ALPHA * (p94 - med_local)
        umbral_traza[start:end] = umbral_local
        picos_seg, _ = find_peaks(segmento, height=umbral_local, distance=dist_minima)
        todos_picos_integ.extend(start + picos_seg)

    todos_picos_integ = sorted(list(set(todos_picos_integ)))
    return {
        "sig_band": sig_band,
        "sig_diff": sig_diff,
        "sig_sq": sig_sq,
        "sig_integ": sig_integ,
        "umbral_traza": umbral_traza,
        "todos_picos_integ": todos_picos_integ,
    }


def ejecutar_visualizacion_pipeline(
    registro_nombre=REGISTRO,
    canal=CANAL,
    duracion_segundos=DURACION_SEGUNDOS,
    data_dir=DATA_DIR,
    resultados_dir=RESULTADOS,
    mostrar_graficas=True,
):
    """
    Ejecuta y grafica de extremo a extremo todas las etapas del pipeline DSP y extracción
    de biomarcadores fHRV manteniendo fidelidad exacta con `fqrs_detector.py`.
    """
    data_dir = Path(data_dir)
    resultados_dir = Path(resultados_dir)
    resultados_dir.mkdir(parents=True, exist_ok=True)

    def _finalizar_figura():
        if mostrar_graficas:
            plt.show()
        else:
            plt.close()

    print("=" * 70)
    print("VISUALIZACIÓN DEL PIPELINE")
    print("DETECTOR DE ARRITMIAS CARDÍACAS FETALES")
    print("=" * 70)

    print(f"\nRegistro: {registro_nombre}")
    print(f"Datos: {data_dir}")

    # ============================================================
    # 3. COMPROBAR ARCHIVOS
    # ============================================================
    archivo_hea = data_dir / f"{registro_nombre}.hea"
    archivo_dat = data_dir / f"{registro_nombre}.dat"

    if not archivo_hea.exists():
        print("\n❌ No existe:")
        print(archivo_hea)
        raise SystemExit(1)

    if not archivo_dat.exists():
        print("\n❌ No existe:")
        print(archivo_dat)
        raise SystemExit(1)

    print("\n✓ Archivos encontrados.")

    # ============================================================
    # 4. CARGAR REGISTRO
    # ============================================================
    print("\nCargando registro...")
    registro = wfdb.rdrecord(str(data_dir / registro_nombre))
    fs = float(registro.fs)
    signals_raw = np.asarray(registro.p_signal, dtype=np.float64)
    signals, thoracic_ref_full = _separar_referencia_toracica(signals_raw, registro.sig_name)

    print("✓ Registro cargado.")
    print(f"\nFrecuencia de muestreo: {fs} Hz")
    print(f"Número de muestras: {signals.shape[0]}")
    print(f"Número de canales abdominales: {signals.shape[1]}")
    if registro.sig_name:
        print(f"Canales originales: {registro.sig_name}")

    # ============================================================
    # 5. SELECCIONAR EL SEGMENTO DE EJEMPLO
    # ============================================================
    n_muestras = min(int(duracion_segundos * fs), signals.shape[0])
    signals_demo = signals[:n_muestras, :]
    thoracic_ref_demo = (
        thoracic_ref_full[:n_muestras] if thoracic_ref_full is not None else None
    )
    tiempo = np.arange(n_muestras) / fs

    print(f"\nDuración utilizada: {n_muestras / fs:.2f} segundos")

    # ============================================================
    #                 PARTE A — PREPROCESAMIENTO
    # ============================================================
    print("\n")
    print("=" * 70)
    print("PARTE A — PREPROCESAMIENTO")
    print("=" * 70)
    print("\nAplicando preprocesamiento real del proyecto (doble mediana + 3–45 Hz + Notch 50/60 Hz)...")

    sig_filtrada = preprocesar_senal_multicanal(
        signals_demo,
        fs=fs,
        aplicar_notch=True,
    )
    print("✓ Preprocesamiento terminado.")

    # 6. GRÁFICA — SEÑAL ORIGINAL VS PREPROCESADA
    senal_original = signals_demo[:, canal]
    senal_preprocesada = sig_filtrada[:, canal]

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    axes[0].plot(tiempo, senal_original)
    axes[0].set_title(
        f"Señal abdominal original — {registro_nombre}",
        fontsize=14,
        fontweight="bold",
    )
    axes[0].set_ylabel("Amplitud")
    axes[0].grid(alpha=0.3)

    axes[1].plot(tiempo, senal_preprocesada)
    axes[1].set_title(
        f"Señal preprocesada (doble mediana + pasa-banda {PREPROC_LOW_HZ:.0f}–{PREPROC_HIGH_HZ:.0f} Hz + Notch 50/60 Hz)",
        fontsize=14,
        fontweight="bold",
    )
    axes[1].set_xlabel("Tiempo (s)")
    axes[1].set_ylabel("Amplitud")
    axes[1].grid(alpha=0.3)

    fig.suptitle(
        f"Comparación del preprocesamiento — {registro_nombre}",
        fontsize=17,
        fontweight="bold",
    )
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    plt.savefig(
        resultados_dir / f"01_original_vs_preprocesada_{registro_nombre}_nuevo.png",
        dpi=300,
        bbox_inches="tight",
    )
    _finalizar_figura()

    # ============================================================
    #              PARTE B — CANCELACIÓN MATERNA (TS-SVD)
    # ============================================================
    print("\n")
    print("=" * 70)
    print("PARTE B — CANCELACIÓN DE COMPLEJOS MATERNOS (TS-SVD)")
    print("=" * 70)
    print("\nDetectando complejos mQRS (6–25 Hz) y cancelando plantilla materna TS-SVD...")

    # Detección explícita de picos maternos igual que en fqrs_detector.py
    picos_maternos_det, _ = detectar_picos_maternos(
        sig_filtrada,
        fs=fs,
        thoracic_ref=thoracic_ref_demo,
    )
    sig_sin_materno, picos_maternos = cancelar_complejos_maternos(
        sig_filtrada,
        fs=fs,
        thoracic_ref=thoracic_ref_demo,
    )
    if len(picos_maternos) == 0 and len(picos_maternos_det) > 0:
        picos_maternos = list(picos_maternos_det)

    print("✓ Cancelación materna TS-SVD terminada.")
    print(f"Complejos maternos detectados: {len(picos_maternos)}")

    # 7. GRÁFICA — CANCELACIÓN MATERNA
    senal_antes_materno = sig_filtrada[:, canal]
    senal_despues_materno = sig_sin_materno[:, canal]

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    axes[0].plot(tiempo, senal_antes_materno)
    axes[0].set_title(
        "Antes de la cancelación de complejos maternos",
        fontsize=14,
        fontweight="bold",
    )
    axes[0].set_ylabel("Amplitud")
    axes[0].grid(alpha=0.3)

    axes[1].plot(tiempo, senal_despues_materno)
    if len(picos_maternos) > 0:
        picos_visibles = [p for p in picos_maternos if p < len(senal_despues_materno)]
        if len(picos_visibles) > 0:
            axes[1].scatter(
                np.array(picos_visibles) / fs,
                senal_despues_materno[picos_visibles],
                marker="o",
                label="mQRS detectados",
            )
            axes[1].legend()

    axes[1].set_title(
        "Después de la sustracción materna TS-SVD (ventana Tukey -200 a +400 ms)",
        fontsize=14,
        fontweight="bold",
    )
    axes[1].set_xlabel("Tiempo (s)")
    axes[1].set_ylabel("Amplitud")
    axes[1].grid(alpha=0.3)

    fig.suptitle(
        "Cancelación de complejos maternos por subespacio SVD (TS-SVD)",
        fontsize=17,
        fontweight="bold",
    )
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    plt.savefig(
        resultados_dir / f"02_cancelacion_materna_{registro_nombre}_nuevo.png",
        dpi=300,
        bbox_inches="tight",
    )
    _finalizar_figura()

    # ============================================================
    #                 PARTE C — FastICA Y SELECTOR bSQI
    # ============================================================
    print("\n")
    print("=" * 70)
    print("PARTE C — AISLAMIENTO DE LA COMPONENTE FETAL (FastICA + Selector bSQI)")
    print("=" * 70)
    print("\nEjecutando FastICA (8–40 Hz) y selector de candidatos con rechazo materno...")

    # Sincronizado con extraer_fqrs_optimo() en fqrs_detector.py: pasar picos_maternos
    fecg_aislado, fuentes, idx_fetal = aislar_componente_fecg(
        sig_sin_materno,
        fs=fs,
        picos_maternos=picos_maternos,
    )

    print("✓ Aislamiento fECG terminado.")
    print(f"Componente fetal seleccionada: {idx_fetal}")
    print(f"Número de componentes graficadas: {fuentes.shape[1]}")

    # 8. GRÁFICA — COMPONENTES ICA
    fig, axes = plt.subplots(
        fuentes.shape[1],
        1,
        figsize=(14, 3 * fuentes.shape[1]),
        sharex=True,
    )
    axes_ica = list(np.atleast_1d(axes).ravel())

    for i in range(fuentes.shape[1]):
        axes_ica[i].plot(tiempo, fuentes[:, i])
        if i == idx_fetal:
            axes_ica[i].set_title(
                f"Componente {i} — COMPONENTE FETAL SELECCIONADA (bSQI óptimo)",
                fontweight="bold",
            )
        else:
            axes_ica[i].set_title(f"Componente {i}")
        axes_ica[i].set_ylabel("Amplitud")
        axes_ica[i].grid(alpha=0.3)

    axes_ica[-1].set_xlabel("Tiempo (s)")
    fig.suptitle(
        f"Componentes obtenidas mediante FastICA ({ICA_LOW_HZ:.0f}–{ICA_HIGH_HZ:.0f} Hz) y selector bSQI",
        fontsize=17,
        fontweight="bold",
    )
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    plt.savefig(
        resultados_dir / f"03_componentes_ICA_{registro_nombre}_nuevo.png",
        dpi=300,
        bbox_inches="tight",
    )
    _finalizar_figura()

    # 9. GRÁFICA — fECG AISLADO
    plt.figure(figsize=(14, 5))
    plt.plot(tiempo, fecg_aislado)
    plt.title(
        f"Componente fECG fetal aislada (FastICA {ICA_LOW_HZ:.0f}–{ICA_HIGH_HZ:.0f} Hz + selector bSQI)",
        fontsize=15,
        fontweight="bold",
    )
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Amplitud")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        resultados_dir / f"04_fECG_aislado_{registro_nombre}_nuevo.png",
        dpi=300,
        bbox_inches="tight",
    )
    _finalizar_figura()

    # ============================================================
    #              PARTE D — PAN-TOMPKINS FETAL
    # ============================================================
    print("\n")
    print("=" * 70)
    print("PARTE D — DETECCIÓN DE fQRS (PAN-TOMPKINS FETAL)")
    print("=" * 70)
    print("\nEjecutando detector Pan-Tompkins fetal...")

    picos_fqrs = detector_pan_tompkins_fetal(
        fecg_aislado,
        fs=fs,
    )

    print("✓ Detección fQRS terminada.")
    print(f"Complejos fQRS detectados: {len(picos_fqrs)}")

    # 10. RECONSTRUIR LAS ETAPAS INTERNAS EXACTAMENTE COMO ESTÁN EN fqrs_detector.py
    etapas_pt = reconstruir_etapas_pan_tompkins_fetal(fecg_aislado, fs=fs)
    sig_band = etapas_pt["sig_band"]
    sig_diff = etapas_pt["sig_diff"]
    sig_sq = etapas_pt["sig_sq"]
    sig_integ = etapas_pt["sig_integ"]
    umbral_traza = etapas_pt["umbral_traza"]
    todos_picos_integ = etapas_pt["todos_picos_integ"]

    # 11. GRÁFICAS DEL PAN-TOMPKINS
    # GRÁFICA 5 — FILTRO 10–38 Hz
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    axes[0].plot(tiempo, fecg_aislado)
    axes[0].set_title("Entrada: fECG aislado", fontweight="bold")
    axes[0].set_ylabel("Amplitud")
    axes[0].grid(alpha=0.3)

    axes[1].plot(tiempo, sig_band)
    axes[1].set_title(
        f"Después del filtro pasa-banda {PT_BANDPASS_LOW_HZ:.0f}–{PT_BANDPASS_HIGH_HZ:.0f} Hz (Butterworth orden {PT_BUTTER_ORDER})",
        fontweight="bold",
    )
    axes[1].set_xlabel("Tiempo (s)")
    axes[1].set_ylabel("Amplitud")
    axes[1].grid(alpha=0.3)

    fig.suptitle(
        f"Pan-Tompkins — Filtro pasa-banda fQRS ({PT_BANDPASS_LOW_HZ:.0f}–{PT_BANDPASS_HIGH_HZ:.0f} Hz)",
        fontsize=17,
        fontweight="bold",
    )
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    plt.savefig(
        resultados_dir / f"05_filtro_pan_tompkins_{registro_nombre}_nuevo.png",
        dpi=300,
        bbox_inches="tight",
    )
    _finalizar_figura()

    # GRÁFICA 6 — DERIVADA
    plt.figure(figsize=(14, 5))
    plt.plot(tiempo, sig_diff)
    plt.title(
        "Pan-Tompkins — Derivada",
        fontsize=15,
        fontweight="bold",
    )
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Amplitud")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        resultados_dir / f"06_derivada_{registro_nombre}_nuevo.png",
        dpi=300,
        bbox_inches="tight",
    )
    _finalizar_figura()

    # GRÁFICA 7 — ELEVACIÓN AL CUADRADO
    plt.figure(figsize=(14, 5))
    plt.plot(tiempo, sig_sq)
    plt.title(
        "Pan-Tompkins — Elevación al cuadrado",
        fontsize=15,
        fontweight="bold",
    )
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Amplitud²")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        resultados_dir / f"07_elevacion_cuadrado_{registro_nombre}_nuevo.png",
        dpi=300,
        bbox_inches="tight",
    )
    _finalizar_figura()

    # GRÁFICA 8 — INTEGRACIÓN (50 ms)
    integ_ms = int(round(PT_INTEG_WIN_S * 1000.0))
    plt.figure(figsize=(14, 5))
    plt.plot(tiempo, sig_integ)
    plt.title(
        f"Pan-Tompkins — Integración por media móvil ({integ_ms} ms)",
        fontsize=15,
        fontweight="bold",
    )
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Energía integrada")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        resultados_dir / f"08_integracion_{registro_nombre}_nuevo.png",
        dpi=300,
        bbox_inches="tight",
    )
    _finalizar_figura()

    # 12. GRÁFICA 9 — PUNTOS DETECTADOS EN LA SEÑAL INTEGRADA
    refrac_ms = int(round(PT_REFRACTORY_S * 1000.0))
    plt.figure(figsize=(14, 5))
    plt.plot(
        tiempo,
        sig_integ,
        label=f"Señal integrada ({integ_ms} ms)",
    )
    if np.any(np.isfinite(umbral_traza)):
        plt.plot(
            tiempo,
            umbral_traza,
            linestyle="--",
            color="#d62728",
            linewidth=1.3,
            label=(
                f"Umbral adaptativo ({PT_ADAPT_WIN_S:.1f} s: "
                f"mediana + {PT_THR_ALPHA:.2f}·(P{PT_THR_PERCENTILE} − mediana))"
            ),
        )
    if len(todos_picos_integ) > 0:
        tiempos_picos_integracion = np.array(todos_picos_integ) / fs
        amplitudes_picos_integracion = sig_integ[todos_picos_integ]
        plt.scatter(
            tiempos_picos_integracion,
            amplitudes_picos_integracion,
            marker="o",
            label=f"Picos candidatos (refractario {refrac_ms} ms)",
        )

    plt.title(
        f"Pan-Tompkins — Detección adaptativa de candidatos (ventanas {PT_ADAPT_WIN_S:.1f} s, P{PT_THR_PERCENTILE}, refractario {refrac_ms} ms)",
        fontsize=15,
        fontweight="bold",
    )
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Señal integrada")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        resultados_dir / f"09_candidatos_qrs_{registro_nombre}_nuevo.png",
        dpi=300,
        bbox_inches="tight",
    )
    _finalizar_figura()

    # 13. RESULTADO FINAL — fQRS
    search_ms = int(round(PT_SEARCH_WIN_S * 1000.0))
    plt.figure(figsize=(14, 6))
    plt.plot(tiempo, fecg_aislado, label="fECG fetal aislado")

    if len(picos_fqrs) > 0:
        picos_visibles = [p for p in picos_fqrs if p < len(fecg_aislado)]
        tiempos_fqrs = np.array(picos_visibles) / fs
        amplitudes_fqrs = fecg_aislado[picos_visibles]
        plt.scatter(
            tiempos_fqrs,
            amplitudes_fqrs,
            marker="o",
            s=50,
            label=f"fQRS detectados (refinamiento ±{search_ms} ms + Search-Back)",
        )

    plt.title(
        "Resultado final — Complejos fQRS detectados",
        fontsize=16,
        fontweight="bold",
    )
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Amplitud")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        resultados_dir / f"10_fQRS_finales_{registro_nombre}_nuevo.png",
        dpi=300,
        bbox_inches="tight",
    )
    _finalizar_figura()

    # ============================================================
    #              PARTE E — CARACTERIZACIÓN Y TIEMPO-FRECUENCIA
    # ============================================================
    print("\n")
    print("=" * 70)
    print("PARTE E — EXTRACCIÓN DE NUEVAS CARACTERÍSTICAS (TIEMPO, ENERGÍA, FORMA, STFT)")
    print("=" * 70)

    # Evaluar el registro completo (ej. 60 s) pasando también thoracic_ref si existe
    picos_full = extraer_fqrs_optimo(signals, fs=fs, thoracic_ref=thoracic_ref_full)
    rr_ms_full = calcular_tacograma_rr(picos_full, fs=fs)
    feats_full = extraer_vector_caracteristicas_completo(picos_full, fs=fs)

    print("\nResumen de Características Extraídas (Registro completo):")
    for clave in [
        "BPM_mean", "SDNN", "RR_variance", "RR_min", "RR_max", "RR_range",
        "Signal_Energy", "Signal_Power", "RR_skewness", "RR_kurtosis",
        "STFT_Power_Mean", "STFT_Power_Var", "STFT_LF_HF_Mean", "STFT_Spectral_Entropy",
    ]:
        print(f"  - {clave:24s}: {feats_full.get(clave, 0.0):.4f}")

    if len(rr_ms_full) >= 15:
        # GRÁFICA 11 — DISTRIBUCIÓN RR, ESTADÍSTICAS Y FORMA
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

        t_rr = np.cumsum(rr_ms_full) / 1000.0
        axes[0].plot(
            t_rr, rr_ms_full, marker="o", markersize=3, linewidth=1.2,
            color="#1f77b4", label="Intervalo RR (ms)",
        )
        axes[0].axhline(
            feats_full["RR_min"], color="#2ca02c", linestyle="--", linewidth=1.2,
            label=f"RR_min = {feats_full['RR_min']:.1f} ms",
        )
        axes[0].axhline(
            feats_full["RR_max"], color="#d62728", linestyle="--", linewidth=1.2,
            label=f"RR_max = {feats_full['RR_max']:.1f} ms",
        )
        axes[0].fill_between(
            t_rr, feats_full["RR_min"], feats_full["RR_max"],
            color="#ff7f0e", alpha=0.08, label=f"RR_range = {feats_full['RR_range']:.1f} ms",
        )
        axes[0].set_title(
            f"Tacograma RR — {registro_nombre} (BPM_mean={feats_full['BPM_mean']:.1f})",
            fontweight="bold",
        )
        axes[0].set_xlabel("Tiempo (s)")
        axes[0].set_ylabel("Intervalo RR (ms)")
        axes[0].legend(fontsize=8.5)
        axes[0].grid(alpha=0.3)

        axes[1].hist(
            rr_ms_full, bins=18, density=True, color="#4C72B0", alpha=0.75, edgecolor="black"
        )
        axes[1].axvline(
            np.mean(rr_ms_full), color="#d62728", linestyle="-", linewidth=1.5,
            label=f"Media RR = {np.mean(rr_ms_full):.1f} ms",
        )
        info_txt = (
            f"SDNN = {feats_full['SDNN']:.2f} ms\n"
            f"Varianza = {feats_full['RR_variance']:.2f} ms²\n"
            f"Asimetría (Skewness) = {feats_full['RR_skewness']:.3f}\n"
            f"Curtosis (Kurtosis) = {feats_full['RR_kurtosis']:.3f}"
        )
        axes[1].text(
            0.97, 0.95, info_txt, transform=axes[1].transAxes,
            ha="right", va="top", fontsize=9.5,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="gray"),
        )
        axes[1].set_title("Distribución de Intervalos RR y Forma", fontweight="bold")
        axes[1].set_xlabel("Intervalo RR (ms)")
        axes[1].set_ylabel("Densidad")
        axes[1].legend(loc="upper left", fontsize=8.5)
        axes[1].grid(alpha=0.3)

        fig.suptitle(
            f"Estadísticas Básicas y Forma de Distribución — {registro_nombre}",
            fontsize=15, fontweight="bold",
        )
        plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
        plt.savefig(
            resultados_dir / f"11_distribucion_rr_forma_{registro_nombre}_nuevo.png",
            dpi=300, bbox_inches="tight",
        )
        _finalizar_figura()

        # GRÁFICA 12 — ENERGÍA Y POTENCIA PROMEDIO DE VARIACIÓN
        diff_rr = np.diff(rr_ms_full)
        energia_inst = diff_rr ** 2
        energia_acum = np.cumsum(energia_inst)

        fig, axes = plt.subplots(2, 1, figsize=(14, 7.5), sharex=True)
        idx_lat = np.arange(1, len(energia_inst) + 1)

        axes[0].bar(
            idx_lat, energia_inst, color="#e67e22", alpha=0.8,
            label="Energía instantánea |ΔRR[n]|²",
        )
        axes[0].axhline(
            feats_full["Signal_Power"], color="#c0392b", linestyle="--", linewidth=1.6,
            label=f"Potencia promedio (Signal_Power) = {feats_full['Signal_Power']:.2f} ms²",
        )
        axes[0].set_title("Potencia Instantánea vs Potencia Promedio Latido a Latido", fontweight="bold")
        axes[0].set_ylabel("Energía por latido (ms²)")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].plot(
            idx_lat, energia_acum, color="#2c3e50", linewidth=2,
            label=f"Energía acumulada total (Signal_Energy) = {feats_full['Signal_Energy']:.1f} ms²",
        )
        axes[1].fill_between(idx_lat, 0, energia_acum, color="#3498db", alpha=0.15)
        axes[1].set_title("Energía Total Acumulada de Variabilidad (Signal_Energy)", fontweight="bold")
        axes[1].set_xlabel("Índice de latido (n)")
        axes[1].set_ylabel("Energía acumulada (ms²)")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        fig.suptitle(
            f"Medidas Energéticas de la Señal RR — {registro_nombre}",
            fontsize=15, fontweight="bold",
        )
        plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
        plt.savefig(
            resultados_dir / f"12_energia_potencia_senal_{registro_nombre}_nuevo.png",
            dpi=300, bbox_inches="tight",
        )
        _finalizar_figura()

        # GRÁFICA 13 — DOMINIO TIEMPO-FRECUENCIA (ESPECTROGRAMA STFT)
        fs_interp = 4.0
        tiempo_acum = np.cumsum(rr_ms_full) / 1000.0
        tiempo_rel = tiempo_acum - tiempo_acum[0]
        t_interp = np.arange(0.0, tiempo_rel[-1], 1.0 / fs_interp)

        if len(t_interp) >= 24:
            rr_interp = np.asarray(np.interp(t_interp, tiempo_rel, rr_ms_full), dtype=np.float64)
            rr_detrend = sp_signal.detrend(rr_interp, type="linear")
            nperseg = max(8, min(len(rr_detrend), int(fs_interp * 16)))
            noverlap = int(nperseg * 0.75)
            nfft = max(256, nperseg)

            f_stft, t_stft, zxx = sp_signal.stft(
                rr_detrend, fs=fs_interp, window="hann",
                nperseg=nperseg, noverlap=noverlap, nfft=nfft, boundary=None,
            )
            potencia_tf = np.abs(zxx) ** 2
            potencia_db = 10.0 * np.log10(potencia_tf + 1e-12)

            fig, axes = plt.subplots(2, 1, figsize=(14, 8.5), gridspec_kw={"height_ratios": [2.2, 1]})
            mask_f = f_stft <= 1.0
            pcm = axes[0].pcolormesh(
                t_stft, f_stft[mask_f], potencia_db[mask_f, :], shading="gouraud", cmap="viridis"
            )
            axes[0].axhline(0.04, color="white", linestyle="--", linewidth=1.0, label="Límite VLF/LF (0.04 Hz)")
            axes[0].axhline(0.20, color="#ffeb3b", linestyle="--", linewidth=1.2, label="Límite LF/HF (0.20 Hz)")
            axes[0].set_title(
                f"Espectrograma STFT (Tiempo-Frecuencia) — {registro_nombre}", fontweight="bold"
            )
            axes[0].set_ylabel("Frecuencia (Hz)")
            axes[0].legend(loc="upper right", fontsize=8.5)
            fig.colorbar(pcm, ax=axes[0], label="Potencia Espectral (dB)")

            lf_mask = (f_stft >= 0.04) & (f_stft < 0.20)
            hf_mask = (f_stft >= 0.20) & (f_stft <= 1.00)
            lf_t = np.sum(potencia_tf[lf_mask, :], axis=0)
            hf_t = np.sum(potencia_tf[hf_mask, :], axis=0)
            ratio_t = lf_t / (hf_t + 1e-8)

            axes[1].plot(
                t_stft, ratio_t, color="#8e44ad", linewidth=1.8, marker="o", markersize=3,
                label=f"Balance LF/HF en el tiempo (Media = {feats_full['STFT_LF_HF_Mean']:.2f})",
            )
            stft_box = (
                f"STFT_Power_Mean = {feats_full['STFT_Power_Mean']:.2f}\n"
                f"STFT_Power_Var = {feats_full['STFT_Power_Var']:.2f}\n"
                f"STFT_Spectral_Entropy = {feats_full['STFT_Spectral_Entropy']:.3f}"
            )
            axes[1].text(
                0.98, 0.92, stft_box, transform=axes[1].transAxes,
                ha="right", va="top", fontsize=9,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="gray"),
            )
            axes[1].set_title("Dinámica Temporal del Balance LF/HF (STFT)", fontweight="bold")
            axes[1].set_xlabel("Tiempo (s)")
            axes[1].set_ylabel("Ratio LF / HF")
            axes[1].legend(loc="upper left", fontsize=9)
            axes[1].grid(alpha=0.3)

            fig.suptitle(
                f"Análisis Tiempo-Frecuencia STFT — {registro_nombre}",
                fontsize=15, fontweight="bold",
            )
            plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
            plt.savefig(
                resultados_dir / f"13_stft_tiempo_frecuencia_{registro_nombre}_nuevo.png",
                dpi=300, bbox_inches="tight",
            )
            _finalizar_figura()

    # ============================================================
    # 14. RESUMEN
    # ============================================================
    print("\n")
    print("=" * 70)
    print("✓ PIPELINE COMPLETO VISUALIZADO")
    print("=" * 70)
    print(f"\nRegistro utilizado: {registro_nombre}")
    print(f"Frecuencia de muestreo: {fs} Hz")
    print(f"Duración analizada: {n_muestras / fs:.2f} s")
    print(f"Complejos maternos detectados: {len(picos_maternos)}")
    print(f"Componente fetal seleccionada: {idx_fetal}")
    print(f"Complejos fQRS detectados: {len(picos_fqrs)}")
    print("\nResultados guardados en:")
    print(resultados_dir)
    print("\nArchivos:")
    for archivo in sorted(resultados_dir.glob(f"*_{registro_nombre}_nuevo.png")):
        print(f"  ✓ {archivo.name}")
    print("\n")

    return {
        "picos_maternos": picos_maternos,
        "fecg_aislado": fecg_aislado,
        "fuentes": fuentes,
        "idx_fetal": idx_fetal,
        "picos_fqrs": picos_fqrs,
        "etapas_pan_tompkins": etapas_pt,
        "features_registro_completo": feats_full,
    }


if __name__ == "__main__":
    ejecutar_visualizacion_pipeline()
