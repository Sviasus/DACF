# Especificación Técnica: Motor DSP de Extracción fECG y Detección fQRS (`src/fqrs_detector.py`)

---

## 1. Resumen Ejecutivo y Desempeño de Referencia

Este documento describe la arquitectura vigente de procesamiento digital de señales (**DSP**) implementada en `src/preprocessing.py` y `src/fqrs_detector.py` para el aislamiento no invasivo del electrocardiograma fetal (**ni-fECG**) y la localización precisa de complejos **fQRS**.

* **Benchmark cuantitativo oficial:** Evaluado sobre los **75 registros** del conjunto **CinC Challenge 2013 Set-A** (`data/cinc2013_real/set-a/a01..a75`, 4 derivaciones abdominales a $1000\text{ Hz}$, sin canal torácico materno) frente a las ~10,500 anotaciones manuales de cardiólogos expertos (`.fqrs`) bajo tolerancia estándar de $\pm 50\text{ ms}$, el detector `extraer_fqrs_optimo()` alcanza una **mediana $F_1 = 96.95\%$** con **$0 / 75$ capturas del ritmo materno**.
* **Principio de diseño para arritmias fetales:** Tanto la cancelación materna (**TS-SVD con ventana Tukey**) como el índice de calidad bioeléctrica (**bSQI morfológico y de consenso inter-canal**) están diseñados para **preservar complejos fQRS superpuestos al mQRS y no penalizar intervalos RR irregulares** producidos por extrasístoles supraventriculares/ventriculares (PAC/PVC), bradicardias o taquicardias reales.

---

## 2. Arquitectura Secuencial del Motor DSP

```mermaid
flowchart TD
    A["Señales Crudas Multicanal (Abdominales + 'ECG' Torácico opcional, Fs=1000 Hz)"] --> B["1. Imputación Acotada NaN/Inf (<=200 ms lineal, >200 ms mediana)"]
    B --> C["2. Eliminación de Deriva Basal (<1 Hz): Doble Mediana (200 ms + 600 ms) diezmada a 100 Hz"]
    C --> D["3. Filtrado Fase Cero: Butterworth Pasa-Banda 3-45 Hz (Orden 3) + Notch IIR 50/60 Hz (Q=30)"]
    D --> E["4. Detección mQRS Materna (Banda 6-25 Hz, Ref. Torácica 'ECG' o SVD-1 Abdominal)"]
    E --> F["5. Sustracción Materna en Subespacio TS-SVD (-200 a +400 ms) con Ventana Tukey (alpha=0.12)"]
    F --> G["6. Separación Ciega FastICA (Banda QRS Fetal 8-40 Hz, unit-variance, max_iter=1500)"]
    G --> H["7. Banco de 8 Candidatos (4 Componentes FastICA + 4 Canales Abdominales post-TS-SVD)"]
    H --> I["8. Selector Inteligente bSQI (SNR Morfológico + Consenso F1 +-35 ms + Rechazo Materno)"]
    I --> J["9. Detector Pan-Tompkins Fetal Adaptativo (10-38 Hz, ventana 50 ms, Search-Back)"]
```

---

## 3. Detalle Matemático y Algorítmico por Etapa

### 3.1 Acondicionamiento y Preprocesamiento Multicanal (`src/preprocessing.py`)
1. **Imputación acotada de muestras no finitas (`imputar_nans_multicanal`):**
   * Huecos breves ($\le 200\text{ ms}$) se reconstruyen por interpolación lineal.
   * Desconexiones prolongadas de electrodo ($> 200\text{ ms}$) o bordes con `NaN` se rellenan con la mediana del canal válido, evitando rampas artificiales que desestabilicen la matriz de covarianza de FastICA.
2. **Supresión rápida de deriva de línea base (`remover_deriva_linea_base`):**
   * Aplica dos filtros de mediana en cascada de $200\text{ ms}$ (suprime QRS/ondas rápidas de la estimación basal) y $600\text{ ms}$ (suprime onda T lenta y artefacto respiratorio $< 1\text{ Hz}$).
   * Para $F_s \ge 250\text{ Hz}$, estima la envolvente basal sobre una rejilla diezmada a $100\text{ Hz}$ e interpola linealmente a $F_s$, conservando intacta la morfología fQRS con una aceleración computacional de $\sim 35\times$ en grabaciones largas de NIFEA DB ($7\text{–}32\text{ min}$).
3. **Filtrado espectral de fase cero (`preprocesar_senal_multicanal`):**
   * **Butterworth pasa-banda de orden 3 entre $3.0\text{ y }45.0\text{ Hz}$** (`filtfilt`), eliminando deriva residual sin distorsión de fase.
   * **Doble filtro Notch IIR ($Q = 30$) a $50\text{ Hz}$ y $60\text{ Hz}$**, suprimiendo interferencia de red eléctrica europea y americana.

### 3.2 Detección de Complejos Maternos mQRS (`detectar_picos_maternos`)
* **Filtrado específico materno:** Pasa-banda Butterworth de orden 2 en **$6.0\text{–}25.0\text{ Hz}$**, donde domina la energía del complejo QRS materno frente al fQRS fetal más estrecho.
* **Referencia espacial:**
  * En **NIFEA DB**, emplea directamente el canal torácico materno dedicado (`thoracic_ref = 'ECG'`), garantizando localización exacta del mQRS libre de contaminación fetal.
  * En cohortes exclusivamente abdominales (**CinC 2013 Set-A / Set-B**, **FECGSYNDB**), proyecta los canales abdominales normalizados sobre su **primera componente singular (SVD-1)**.
* **Orientación y detección:** Corrige automáticamente la polaridad QRS (comparando percentiles $99.2$ vs $0.8$ en $10\text{–}35\text{ Hz}$), calcula la energía de la derivada integrada en ventana móvil de **$75\text{ ms}$**, aplica umbralización local en bloques de **$4.0\text{ s}$** ($P_{50} + 0.30(P_{96} - P_{50})$) con período refractario materno de **$420\text{ ms}$** ($\le 142\text{ bpm}$), y refina cada cúspide R en $\pm 40\text{ ms}$.

### 3.3 Sustracción de Plantilla Materna TS-SVD con Ventana Tukey (`cancelar_complejos_maternos`)
Para evitar la pérdida de complejos fetales coincidentes en el tiempo con el QRS materno, la cancelación materna opera en el **subespacio de valores singulares (TS-SVD / TS-PCA)**:
* **Segmentación P-QRS-T adaptativa:** Alrededor de cada pico materno $p_m$, extrae una ventana asimétrica desde $w_{\text{pre}} = \min(200\text{ ms}, 0.35 \cdot RR_{m,\text{med}})$ hasta $w_{\text{post}} = \min(400\text{ ms}, 0.55 \cdot RR_{m,\text{med}})$.
* **Descomposición SVD por canal:** Construye la matriz de latidos maternos $M \in \mathbb{R}^{K \times L}$ y retiene únicamente los primeros $n_{\text{svd}} \in [2, 4]$ modos singulares ($U_{:, :n_{\text{svd}}} \Sigma_{:n_{\text{svd}}} V_{:n_{\text{svd}}, :}^T$). Estos modos capturan la morfología materna cuasi-periódica y sus modulaciones respiratorias, mientras que los complejos **fQRS** (asíncronos respecto al ciclo materno) quedan en el subespacio ortogonal residual y **no son sustraídos**.
* **Atenuación suave de bordes con ventana Tukey:** Cada plantilla reconstruida se multiplica por una **ventana Tukey ($\alpha = 0.12$)** antes de restarse del canal abdominal, manteniendo ganancia unitaria en el núcleo P-QRS-T y transiciones continuas a cero en los extremos sin discontinuidades de alta frecuencia. En latidos de borde incompletos, ajusta por proyección escalar acotada ($[0, 2]$) la plantilla mediana.

### 3.4 Separación FastICA (8–40 Hz) y Banco de 8 Candidatos (`aislar_componente_fecg`)
1. **Realce espectral fQRS:** Las derivaciones libres de ECG materno se filtran con un Butterworth de orden 3 en la banda QRS fetal pura (**$8.0\text{–}40.0\text{ Hz}$**).
2. **Separación ciega de fuentes:** Se ejecuta `FastICA(n_components=min(C, 4), whiten="unit-variance", max_iter=1500, tol=1e-3, random_state=42)`.
3. **Banco híbrido de 8 candidatos:** Cuando la topología abdominal presenta baja relación señal-ruido en un electrodo o colinealidad espacial, una derivación post-TS-SVD individual puede superar a la mezcla ICA; inversamente, con múltiples derivaciones limpias, FastICA concentra la energía fetal. Por ello, el motor construye un banco de **hasta 8 candidatos** (las **4 componentes FastICA** + los **4–5 canales abdominales post-TS-SVD**), corrige la polaridad positiva de cada uno (`_corregir_polaridad_qrs`) y extrae su tren candidato de picos con `detector_pan_tompkins_fetal`.

### 3.5 Selector Inteligente y bSQI Desacoplado de la Irregularidad Arrítmica (`calcular_sqi_senal_fetal`, `_calcular_bsqi_consenso`)
Un requisito crítico auditado (Hallazgo **H-09**) es que el índice de calidad de señal **mida calidad bioeléctrica y validez fetal sin castigar saltos RR fisiológicos producidos por extrasístoles o arritmias reales**:

1. **SNR morfológico de complejos fQRS:** Evalúa la prominencia y amplitud mediana de los picos detectados en banda $10\text{–}38\text{ Hz}$ frente al piso de ruido basal fuera de las ventanas QRS (estimado de forma robusta mediante MAD / percentiles basales).
2. **Consenso inter-canal F1 (`_calcular_bsqi_consenso`):** Mide el acuerdo temporal ($F_1$ con tolerancia estricta de **$\pm 35\text{ ms}$**) entre los trenes de picos detectados independientemente en distintos canales/componentes candidatos. Un complejo fQRS genuino se proyecta simultáneamente en $\ge 2$ derivaciones, mientras que el ruido EMG local no guarda coherencia espacial.
3. **Desambiguación y rechazo explícito del ritmo materno:**
   * Penaliza exponencialmente cualquier candidato cuyos picos coincidan en fase dentro de **$\pm 20\text{ ms}$** con $> 35\%$ de `picos_maternos`.
   * Penaliza candidatos cuya frecuencia mediana coincida con `bpm_materno` ($\pm 7.5\text{ bpm}$) o con su primer armónico ($2 \times \text{bpm\_materno}$) en presencia de ruido.
4. **Tolerancia plena a ritmos arrítmicos:** Admite frecuencias cardíacas fetales dentro de márgenes fisiológicos amplios (incluyendo bradicardias severas $< 110\text{ bpm}$ y taquicardias $> 160\text{ bpm}$) y **prescinde de penalizaciones sobre diferencias sucesivas $\Delta RR$**, garantizando que trazos limpios con bigeminismo, trigeminismo o extrasístoles frecuentes conserven `bSQI >= 0.75`.

#### Umbrales Clínicos Operativos de Gobernanza `bSQI`
| Rango de `bSQI` | Categoría de Calidad | Acción en Inferencia (`app.py` / `procesar_set_b.py`) |
| :---: | :--- | :--- |
| **`bSQI >= 0.75`** | **Apto / Trazo Limpio** | Inferencia diagnóstica plena y máxima ponderación en agregación multiventana. |
| **`0.45 <= bSQI < 0.75`** | **Marginal / Precaución** | Inferencia permitida con ponderación reducida ($\text{SQI}^2$) y aviso de precaución. |
| **`bSQI < 0.45`** | **Rechazado / Ruido Severo** | **Bloqueo diagnóstico automático:** `"Señal No Concluyente — Reposicionar Electrodos"`. |

### 3.6 Detector Pan-Tompkins Fetal Adaptativo (`detector_pan_tompkins_fetal`)
Sobre el candidato óptimo seleccionado:
1. **Filtro pasa-banda fQRS:** Butterworth orden 2 entre **$10.0\text{ y }38.0\text{ Hz}$** (maximiza relación QRS/onda T fetal).
2. **Derivada cuadrática e integración corta:** $(\nabla x)^2$ convolucionada con una ventana rectangular de **$50\text{ ms}$** (ajustada a la duración estrecha del complejo fQRS fetal de $20\text{–}40\text{ ms}$).
3. **Umbralización local adaptativa:** Bloques de **$2.5\text{ s}$** con umbral $U = P_{50} + 0.24 \cdot (P_{94} - P_{50})$, distancia refractaria mínima de **$235\text{ ms}$** ($\sim 255\text{ bpm}$ máx.) y alineación exacta al máximo local en $\pm 30\text{ ms}$.
4. **Rescate selectivo *Search-Back*:** Si aparece una brecha aislada $1.72 \cdot RR_{\text{med}} \le \Delta t \le 2.35 \cdot RR_{\text{med}}$ (cuando $250\text{ ms} \le RR_{\text{med}} \le 650\text{ ms}$), inspecciona el intervalo central ($36\%\text{–}64\%$ de la brecha) y recupera un latido atenuado únicamente si la envolvente supera $1.35\times$ la mediana de fondo local y respeta el período refractario de $235\text{ ms}$ a ambos lados.
