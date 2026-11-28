# 🩺 DACF — CardioFetal AI: Detección No Invasiva de Arritmias Cardíacas Fetales

Sistema integral de ingeniería biomédica y aprendizaje automático clínico para el procesamiento de señales electrocardiográficas abdominales maternas no invasivas (**ni-fECG**), extracción de complejos **fQRS** y diagnóstico asistido de arritmias cardíacas fetales mediante análisis multiparamétrico de variabilidad del ritmo cardíaco fetal (**fHRV**).

---

## 📌 1. Visión General y Arquitectura Real del Sistema

El monitoreo no invasivo del electrocardiograma fetal (**ni-fECG**) permite evaluar la actividad eléctrica cardíaca prenatal sin recurrir a electrodos invasivos en cuero cabelludo intraparto. El sistema aborda los tres retos centrales del dominio bajo estricta gobernanza de datos y prevención de fuga entre pacientes:

1. **Acondicionamiento y Cancelación Materna No Destructiva (`src/preprocessing.py`, `src/fqrs_detector.py`):** Imputación acotada de artefactos `NaN`/`Inf`, eliminación de deriva de línea base por doble mediana diezmada a $100\text{ Hz}$, filtrado Butterworth de fase cero ($3\text{–}45\text{ Hz}$) + Notch ($50/60\text{ Hz}$), localización de complejos maternos ($mQRS$, $6\text{–}25\text{ Hz}$) y sustracción de plantilla materna en subespacio **TS-SVD con ventana Tukey** apoyada en la referencia torácica `'ECG'` cuando está disponible, preservando los latidos fetales superpuestos en el tiempo con el QRS materno.
2. **Separación Ciega y Selección por Calidad Bioeléctrica Desacoplada del Ritmo:** Separación multicanal con **FastICA ($8\text{–}40\text{ Hz}$)** y evaluación competitiva de **8 candidatos** (4 fuentes FastICA + derivaciones abdominales post-TS-SVD) mediante un selector **bSQI** cuyo índice eléctrico mide SNR morfológico, consenso inter-canal y asincronía materna, **desacoplado de la irregularidad RR arrítmica** para no penalizar extrasístoles reales.
3. **Caracterización Multiparamétrica y Clasificación Clínica Sin Fuga (`src/feature_extraction.py`, `src/model_trainer.py`):** Extracción de **33 descriptores fisiológicos** (temporales, forma/energía, 6 métricas de ectopia/ritmo con `Bradytachy_Score` unificado bajo criterio **ACOG/FIGO $110\text{–}160\text{ bpm}$**, espectrales Welch, tiempo-frecuencia STFT y no lineales), de los cuales **26 biomarcadores** alimentan un `Pipeline(SimpleImputer + RobustScaler + VotingClassifier[RF, ET, GB, LR])` validado mediante **Nested LOPO CV (24 folds)** y **SGKF 5-Fold** con calibración sigmoidea de Platt Out-Of-Fold (**OOF**).

---

## 🗄️ 2. Gobernanza de Datasets y Rol Exacto de Cada Cohorte

El modelo clasificador en producción entrena **única y exclusivamente** con las ventanas reales de los **24 pacientes únicos de NIFEA DB**. Ningún registro de CinC Challenge 2013 ni de FECGSYNDB ingresa jamás al ajuste (`.fit`) del clasificador:

| Base de Datos | Volumen y Topología | Rol Metodológico y Reglas de Gobernanza |
| :--- | :--- | :--- |
| **1. NIFEA DB** (`PhysioNet nifeadb`, `data/nifeadb/`) | **24 pacientes únicos** (**12 ARR**: `ARR_01`..`ARR_12` y **12 NR**: `NR_01`..`NR_12`). Canal torácico materno `'ECG'` + 4–5 canales abdominales (`Abdomen_1..5`), remuestreados polifásicamente (FIR Kaiser) a $1000\text{ Hz}$. | **Única fuente de entrenamiento y validación OOF ML.** Posee diagnóstico clínico real de arritmia fetal por ecocardiografía fetal. Se excluyen por verificación criptográfica MD5 los duplicados exactos de PhysioNet (`NR_13 == ARR_02` y `NR_14 == NR_07`). Segmentada en **525 ventanas homogéneas de $60\text{ s}$ con paso de $30\text{ s}$** ($299$ `Target=1` y $226$ `Target=0`, $\ge 25$ latidos válidos, cero clones sintéticos `_aug`). |
| **2. CinC Challenge 2013 — Set-A** (`data/cinc2013_real/set-a/`) | **75 registros** (`a01`..`a75`), 4 canales abdominales puros a $1000\text{ Hz}$ ($60\text{ s}$), sin referencia torácica, con anotaciones `.fqrs` de expertos (~10,500 latidos), sin etiquetas clínicas de arritmia. | **Benchmark cuantitativo DSP + Especificidad externa ML.** (a) Evalúa precisión temporal ($\pm 50\text{ ms}$) del detector `extraer_fqrs_optimo` contra los 75 archivos `.fqrs`. (b) Mide tasa de falsas alarmas fuera de muestra asumiendo controles sinusales (`Target=0`, 53 registros admitidos en `dataset_features.csv` con `SQI >= 0.65`), reportando especificidad por rangos de `SQI` (`>= 0.50`, `>= 0.65`, `>= 0.80`) **sin alterar la fórmula de `Bradytachy_Score`**. |
| **3. CinC Challenge 2013 — Set-B** (`data/cinc2013_real/set-b/`) | Cohorte ciega oficial `b01`..`b100` (4 canales abdominales a $1000\text{ Hz}$, $60\text{ s}$), **sin archivos `.fqrs` públicos ni etiquetas clínicas**. | **Estudio Ciego de Factibilidad Operativa y Calidad bSQI** (`src/procesar_set_b.py` $\rightarrow$ `SET_B_ETIQUETAS_CLINICAS.md`). Clasifica cada trazo según calidad eléctrica en **Apto / Limpio** (`bSQI >= 0.75`), **Marginal / Precaución** (`0.45 <= bSQI < 0.75`) y **Rechazado / No Concluyente** (`bSQI < 0.45`), auditando separación `fBPM` vs `mBPM` y tasa de alertas IA solo en trazos limpios, sin validación circular. |
| **4. FECGSYNDB** (`PhysioNet fecgsyndb`) | Simulador multicanal ($250\text{ Hz} \rightarrow 1000\text{ Hz}$ FIR polifásico sobre la cruz abdominal `[3, 12, 15, 27]`). | **Banco sintético externo controlado de sensibilidad y ablación.** Compara exclusivamente el escenario **`c3`** (extrasístoles fetales con verdad de campo exacta, `Target=1`) frente a **`c0`** (basal normal, `Target=0`) a través de niveles de SNR ($0\text{ a }12\text{ dB}$), descartando escenarios no arrítmicos (`c1` contracciones, `c4` gemelos, etc.). |

---

## 🚀 3. Guía de Instalación e Inicio Rápido

### Paso 1: Clonar el repositorio
```bash
git clone https://github.com/Sviasus/DACF.git
cd DACF
```

### Paso 2: Crear y activar un entorno virtual
* **Windows (PowerShell):**
  ```powershell
  python -m venv venv
  .\venv\Scripts\Activate.ps1
  ```
* **Linux / macOS:**
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```

### Paso 3: Instalar dependencias
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Paso 4: Lanzar la Interfaz Web Clínica
```bash
streamlit run app.py
```
La aplicación se abrirá en `http://localhost:8501`.

---

## 🖥️ 4. Plataforma Web (`app.py`) e Inferencia Unificada

La aplicación Streamlit delega toda evaluación en `DiagnosticoArritmiaFetalPipeline` (`src/pipeline_inference.py`), garantizando paridad matemática exacta entre entrenamiento e inferencia en vivo:

1. **Ventaneo Homogéneo Sin Truncamiento ($60\text{ s}$ / paso $30\text{ s}$):**
   * Al evaluar pacientes de **NIFEA DB** (`NR_01`..`NR_12`, `ARR_01`..`ARR_12`) o archivos largos subidos por el usuario (`.dat`+`.hea` o `.csv`), el sistema procesa la **grabación completa** mediante ventanas deslizantes de $60\text{ s}$ con paso de $30\text{ s}$ ($50\%$ de solapamiento), capturando arritmias paroxísticas tardías y preservando la escala real de `Signal_Energy`.
   * La probabilidad a nivel paciente se agrega ponderando por calidad de señal: $P_{\text{paciente}} = 0.65 \cdot \text{Media}_{\text{ponderada SQI}} + 0.35 \cdot P_{75}$.
2. **Bloqueo Diagnóstico Estricto ante Ruido (`bSQI < 0.45`):**
   * Si la calidad bioeléctrica global cae por debajo del umbral de seguridad (`bSQI < 0.45`), la interfaz **bloquea la emisión de un veredicto patológico/normal** y declara explícitamente **`"Señal No Concluyente — Reposicionar Electrodos"`**, previniendo falsos diagnósticos inducidos por artefactos EMG o pérdida de contacto.
3. **Explicabilidad Clínica XAI (SHAP sobre el Ensamble Completo):**
   * Calcula valores SHAP mediante `shap.Explainer` directamente sobre la función `predict_proba` del **ensamble completo** (`VotingClassifier` / `Pipeline` con fondo representativo de NIFEA DB), cuantificando el aporte conjunto de los cuatro estimadores (`RF`, `ET`, `GB`, `LR`) en gráficos de cascada (*Waterfall*).
4. **Transparencia Out-Of-Fold (OOF) para NIFEA DB:**
   * Como el binario de producción (`models/detector_arritmias_fetal.pkl`) se ajusta sobre los 24 pacientes de NIFEA DB (*Full-Fit*), al seleccionar un registro de NIFEA DB en la interfaz se consulta `data/oof_audit_predictions.csv` y se presenta de forma transparente su **predicción ciega Out-Of-Fold (Nested LOPO)** obtenida cuando dicho feto estuvo completamente excluido del entrenamiento.

---

## 📂 5. Estructura del Repositorio

```text
├── app.py                                # Interfaz clínica Streamlit conectada a DiagnosticoArritmiaFetalPipeline
├── requirements.txt                      # Dependencias de DSP, ML, WFDB, SHAP y visualización
├── README.md                             # Documentación general de arquitectura y gobernanza
├── fqrs_detector.md                      # Especificación técnica detallada del motor DSP fQRS y bSQI
├── SET_B_ETIQUETAS_CLINICAS.md           # Estudio ciego de factibilidad operativa y calidad bSQI en CinC Set-B
├── ROADMAP_ISSUES.md                     # Estado de issues e historial de remediación de auditoría (H-01 a H-16)
│
├── data/                                 # Datasets tabulares auditados y señales WFDB locales
│   ├── dataset_features.csv              # CSV maestro real: 578 ventanas de 60 s (525 NIFEA_DB + 53 CinC_2013)
│   ├── oof_audit_predictions.csv         # Predicciones ciegas Out-Of-Fold (Nested LOPO y SGKF) de NIFEA DB
│   ├── nifeadb/                          # Señales WFDB de NIFEA DB (canal torácico 'ECG' + Abdomen_1..5)
│   └── cinc2013_real/                    # Señales WFDB locales de Set-A (75 con .fqrs) y Set-B (b01..b100)
│
├── models/                               # Artefactos serializados de producción (Full-Fit sobre N=24 NIFEA)
│   ├── detector_arritmias_fetal.pkl      # Pipeline / VotingClassifier calibrado (RF + ET + GB + LR)
│   ├── scaler_fhrv.pkl                   # Escalador robusto de características
│   ├── feature_names.pkl                 # Lista exacta de los 26 biomarcadores predictores
│   └── decision_threshold.pkl            # Umbral clínico aprendido en validación cruzada anidada
│
├── resultados_caracterizacion/           # Gráficas y tablas estadísticas (Shapiro-Wilk, Mann-Whitney, Cohen's d)
├── resultados_preprocesamiento/          # Trazabilidad gráfica paso a paso del motor DSP
│
└── src/                                  # Núcleo algorítmico modular
    ├── data_loader.py                    # Carga WFDB, remuestreo polifásico Kaiser y separación de 'ECG' torácico
    ├── data_streamer.py                  # Envoltorio de carga local con respaldo en PhysioNet Cloud
    ├── preprocessing.py                  # Imputación NaN, doble mediana 100 Hz, Butterworth 3-45 Hz y Notch 50/60 Hz
    ├── fqrs_detector.py                  # mQRS (6-25 Hz), TS-SVD + Tukey, FastICA (8-40 Hz), selector 8 cand. bSQI
    ├── feature_extraction.py             # Tacograma RR protegido y 33 descriptores (Bradytachy ACOG/FIGO 110-160)
    ├── build_dataset.py                  # Construcción reproducible de dataset_features.csv (ventanas 60 s / 30 s)
    ├── build_dataset_full.py             # Banco externo FECGSYNDB (exclusivamente c3 arritmia vs c0 basal)
    ├── model_trainer.py                  # Pipeline ML, pesos 1:1 por paciente, Nested LOPO CV, Platt OOF y test Set-A
    ├── pipeline_inference.py             # Motor unificado de inferencia multiventana y agregación por paciente
    ├── procesar_set_b.py                 # Estudio ciego de factibilidad operativa y bSQI sobre CinC 2013 Set-B
    ├── visualizar_preprocesamiento.py    # Auditoría visual de etapas DSP sincronizada con fqrs_detector.py
    └── visualizar_caracterizacion.py     # Análisis estadístico agregado por paciente (N=24) y subtipos ACOG/FIGO
```

---

## 🔬 6. Pipeline Biomédico y de Machine Learning

```mermaid
flowchart TD
    A["Señal Multicanal (Abdominales + Ref. Torácica 'ECG' opcional, Fs=1000 Hz)"] --> B["Preprocesamiento: Imputación NaN + Doble Mediana (100 Hz) + Butterworth 3-45 Hz + Notch 50/60 Hz"]
    B --> C["Detección mQRS (6-25 Hz) + Sustracción Materna TS-SVD con Ventana Tukey (-200 a +400 ms)"]
    C --> D["FastICA (8-40 Hz) + Banco de 8 Candidatos (4 ICA + Canales post-SVD)"]
    D --> E["Selector Inteligente bSQI (SNR Morfológico + Consenso F1 + Rechazo Materno, sin castigar saltos RR)"]
    E --> F{"Guardia Calidad: bSQI >= 0.45?"}
    F -- "No (< 0.45)" --> G["Bloqueo Clínico: Señal No Concluyente — Reposicionar Electrodos"]
    F -- "Sí (>= 0.45)" --> H["Pan-Tompkins Fetal (10-38 Hz, 50 ms, Search-Back) + Tacograma RR Protegido (210-1050 ms)"]
    H --> I["Extracción de 33 Características fHRV -> Selección de 26 Biomarcadores Clínicos"]
    I --> J["Pipeline(SimpleImputer + RobustScaler + VotingClassifier[RF, ET, GB, LR]) + Calibración Sigmoidea Platt"]
    J --> K["Agregación Multiventana 60s/30s (0.65*Media_SQI + 0.35*P75) + Explicabilidad SHAP Ensamble Completo"]
```

### Desglose de las 33 Características Calculadas (`src/feature_extraction.py`)
De las **33 métricas** extraídas por ventana (32 biomarcadores fisiológicos + `Num_Latidos_Validos`, acompañadas del metadato `SQI`), **26 alimentan al clasificador ML** (`CLINICAL_FEATURES`):

* **Dominio Temporal (9 extraídas $\rightarrow$ 8 en ML):** `SDNN`, `RR_variance`, `RR_min`, `RR_max`, `RR_range`, `RMSSD`, `pNN50`, `pNN20` *(se excluye `BPM_mean` crudo en favor de `Bradytachy_Score` para evitar sesgo basal entre cohortes)*.
* **Forma y Energía (4 extraídas $\rightarrow$ 4 en ML):** `RR_skewness`, `RR_kurtosis`, `Signal_Energy`, `Signal_Power`.
* **Ectopia y Ritmo Clínico (6 extraídas $\rightarrow$ 6 en ML):** `Ectopic_Beat_Ratio`, `Prematurity_Index`, `Compensatory_Pause_Ratio`, `CV_RR_Robust`, `nRMSSD` y `Bradytachy_Score` *(penalización continua fuera de la banda normocárdica obstétrica **ACOG/FIGO de $110\text{–}160\text{ bpm}$** centralizada en `calcular_bradytachy_score`)*.
* **Dominio Espectral Welch (4 extraídas $\rightarrow$ 2 en ML):** `LF` ($0.04\text{–}0.20\text{ Hz}$) y `HF` ($0.20\text{–}1.00\text{ Hz}$) con `nfft >= 1024` *(se excluyen `VLF` por requerir ventanas $> 60\text{ s}$ y `LF_HF_ratio`)*.
* **Tiempo-Frecuencia STFT (4 extraídas $\rightarrow$ 4 en ML):** `STFT_Power_Mean`, `STFT_Power_Var`, `STFT_LF_HF_Mean`, `STFT_Spectral_Entropy` *(ventanas Hann de $16\text{ s}$ con $75\%$ de solapamiento)*.
* **Dinámica No Lineal y Control (6 extraídas $\rightarrow$ 2 en ML):** `SD2` y `SampEn` *(se excluyen `SD1` y `SD1_SD2_ratio` por colinealidad matemática exacta con `RMSSD`, `DFA_alpha1` y el control `Num_Latidos_Validos`)*.

### Protocolo de Entrenamiento y Calibración ML (`src/model_trainer.py`)
* **Encapsulamiento anti-fuga:** `Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", RobustScaler()), ("clf", VotingClassifier)])` ajustado estrictamente dentro de cada pliegue de entrenamiento.
* **Paridad 1:1 por paciente sin doble ponderación:** Los estimadores base (`RandomForest`, `ExtraTrees`, `GradientBoosting`, `LogisticRegression`, pesos `[1.2, 0.8, 1.8, 1.0]`) operan **sin `class_weight='balanced'`**, delegando el balanceo exclusivamente a `_calcular_pesos_clinicos()` ($\frac{1}{24}$ de peso acumulado por individuo modulado internamente por $\text{SQI}^{1.5}$).
* **Validación Cruzada Anidada y Calibración OOF:** Evaluación mediante **Nested LOPO CV (24 folds)** —donde cada bucle interno de 23 pacientes ajusta la **calibración sigmoidea de Platt** y selecciona el umbral óptimo antes de predecir al paciente 24— complementada por **SGKF 5-Fold**, exportando todas las probabilidades ciegas en `data/oof_audit_predictions.csv`.

---

## 👩‍💻 7. Comandos Frecuentes de Reproducibilidad

* **Reconstruir el dataset clínico maestro (`data/dataset_features.csv`):**
  ```bash
  python src/build_dataset.py
  ```
* **Entrenar, ejecutar Nested LOPO CV + SGKF 5-Fold y exportar `oof_audit_predictions.csv`:**
  ```bash
  python src/model_trainer.py
  ```
* **Ejecutar inferencia multiventana de prueba sobre registros clínicos:**
  ```bash
  python src/pipeline_inference.py
  ```
* **Ejecutar el estudio ciego de factibilidad operativa y calidad bSQI en CinC 2013 Set-B:**
  ```bash
  python src/procesar_set_b.py
  ```
* **Ejecutar el análisis estadístico por paciente (`N=24`) y regenerar figuras:**
  ```bash
  python src/visualizar_caracterizacion.py
  ```

---

## 👥 Equipo y Créditos
* **Autores:** Santiago Viasus & Juliana Bonilla
* **Bases de Datos de Referencia (PhysioNet):** *Non-Invasive Fetal ECG Arrhythmia Database (NIFEA DB)*, *Computing in Cardiology Challenge 2013 (Set-A & Set-B)* y *Fetal ECG Synthetic Database (FECGSYNDB)*.
