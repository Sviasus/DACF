# 📋 Plan de Trabajo, Gestión de Issues y Estado Post-Auditoría

Documento oficial de seguimiento de desarrollo y aseguramiento de calidad biomédica para el proyecto **DACF — CardioFetal AI** (**Santiago Viasus** & **Juliana Bonilla**).

---

## 1. Estado de Issues Funcionales del Proyecto

| Issue | Nombre de la Tarea | Responsable | Estado Actual |
| :---: | :--- | :---: | :---: |
| **#2** | Entrenamiento y Validación Sin Fuga (`Nested LOPO CV` + `SGKF 5-Fold` + Platt OOF) | **Santiago** | ✅ **Completado** |
| **#3** | Explicabilidad Clínica XAI con SHAP sobre el Ensamble Completo (`predict_proba`) | **Santiago** | ✅ **Completado** |
| **#5** | Caracterización Estadística Agregada por Paciente (`N=24`), Welch y STFT | **Juliana / Equipo** | ✅ **Completado** |
| **#6** | Benchmark Cuantitativo de Detección fQRS sobre CinC 2013 Set-A (75 registros `.fqrs`) | **Santiago** | ✅ **Completado** |
| **#11** | Índice de Calidad Bioeléctrica Fetal (`bSQI`) Desacoplado de Arritmias y Bloqueo `< 0.45` | **Juliana / Equipo** | ✅ **Completado** |
| **#4** | Exportación Directa de Reportes Médicos en PDF desde `app.py` | **Juliana** | ⏳ **Pendiente (Mejora UI)** |

---

## 2. Matriz de Remediación de la Auditoría Forense Integral (H-01 a H-16)

Tras la auditoría forense de ingeniería biomédica, datos y Machine Learning (27 de noviembre de 2026), se ejecutó el plan maestro de saneamiento sobre los **16 hallazgos detectados**:

### 🔴 Hallazgos Críticos (H-01 a H-04)
* **✅ [H-01] Eliminación de validación circular y corrección `b100` en CinC 2013 Set-B (`src/procesar_set_b.py`, `SET_B_ETIQUETAS_CLINICAS.md`):** Se erradicó `diagnosticar_reglas_cardiologicas()` (que inventaba etiquetas clínicas sobre ruido sin filtro SQI), se corrigió el rango `b01..b100` (`max_records=100`) y se transformó el reporte en un **Estudio Ciego de Factibilidad Operativa y Calidad bSQI** estratificado en trazos limpios (`bSQI >= 0.75`), marginales (`0.45 <= bSQI < 0.75`) y rechazados (`bSQI < 0.45`).
* **✅ [H-02] Unificación de `Bradytachy_Score` bajo criterio obstétrico ACOG/FIGO 110–160 bpm (`src/feature_extraction.py`, `src/model_trainer.py`):** Se centralizó `calcular_bradytachy_score(bpm, 110.0, 160.0)` eliminando la triple discrepancia entre entrenamiento, inferencia y evaluación externa CinC Set-A, y reportando la especificidad externa en Set-A por tramos de `SQI` (`>= 0.50`, `>= 0.65`, `>= 0.80`) sin alterar la fórmula en prueba.
* **✅ [H-03] Sincronización de `app.py` con `DiagnosticoArritmiaFetalPipeline` multiventana ($60\text{ s}$ / paso $30\text{ s}$):** Se eliminó el truncamiento a los primeros $60\text{ s}$ en NIFEA DB y la evaluación sin ventaneo en archivos largos subidos, conectando `app.py` al pipeline multiventana con agregación $0.65 \cdot \text{Media}_{\text{SQI}} + 0.35 \cdot P_{75}$ y visualización transparente de predicción ciega OOF desde `data/oof_audit_predictions.csv`.
* **✅ [H-04] Retiro de archivo huérfano contaminado (`data/dataset_features_splits.csv`):** Se eliminó del repositorio el archivo legado con clones `_aug` y fuga de los 24 pacientes entre particiones estáticas.

### 🟠 Hallazgos Altos (H-05 a H-09)
* **✅ [H-05] Corrección estadística sin pseudorreplicación (`src/visualizar_caracterizacion.py`, `src/prueba.py`):** Se eliminó `MAX_MUESTRAS=100`, se separó explícitamente `NIFEA_DB` de `CinC_2013`, se incorporaron las 6 métricas clínicas de ectopia, se agregaron las pruebas de hipótesis por paciente único (`N = 24`) y se corrigieron los subtipos bajo umbrales ACOG/FIGO (`< 110` Bradicardia, `110–160` Extrasístole/Arritmia Normocárdica, `> 160` Taquicardia).
* **✅ [H-06] Validación Cruzada Anidada (`Nested LOPO CV`) y trazabilidad OOF (`src/model_trainer.py`):** Se implementó `LeaveOneGroupOut` externo (24 pliegues) con `StratifiedGroupKFold` interno (sobre 23 pacientes) para selección sin sesgo del umbral de decisión y exportación auditable de `data/oof_audit_predictions.csv`.
* **✅ [H-07] Explicabilidad SHAP del ensamble completo (`app.py`):** Se reemplazó la explicación parcial sobre `estimators_[0]` (`RandomForest` aislado) por `shap.Explainer` evaluado sobre `predict_proba` del ensamble completo con fondo representativo de NIFEA DB.
* **✅ [H-08] Eliminación de doble ponderación de clases (`src/model_trainer.py`):** Se retiró `class_weight="balanced"` en `RF`, `ET` y `LR` para preservar la paridad exacta 1:1 por paciente ($12\text{ ARR vs }12\text{ NR}$) calculada en `_calcular_pesos_clinicos()` $\times \text{SQI}^{1.5}$.
* **✅ [H-09] Desacoplamiento entre calidad eléctrica `bSQI` e irregularidad RR arrítmica (`src/fqrs_detector.py`):** Se reformuló `calcular_sqi_senal_fetal()` basándolo en SNR morfológico QRS, consenso F1 inter-canal (`_calcular_bsqi_consenso`) y ausencia de sincronía materna, eliminando el castigo a saltos RR producidos por extrasístoles fetales genuinas.

### 🟡 Hallazgos Medios (H-10 a H-13)
* **✅ [H-10] Calibración sigmoidea de Platt Out-Of-Fold (`src/model_trainer.py`):** Integración efectiva de calibración probabilística sigmoidea de Platt dentro del flujo de validación por grupos y modelo de producción.
* **✅ [H-11] Guardia clínica estricta ante ruido severo en UI (`app.py`):** Bloqueo automático del veredicto diagnóstico cuando `bSQI < 0.45`, desplegando `"Señal No Concluyente — Reposicionar Electrodos"`.
* **✅ [H-12] Sincronización del visualizador DSP (`src/visualizar_preprocesamiento.py`):** Paso explícito de `picos_maternos` a `aislar_componente_fecg()` y actualización de constantes de Pan-Tompkins fetal ($10\text{–}38\text{ Hz}$, integración $50\text{ ms}$, ventanas $2.5\text{ s}$, refractario $235\text{ ms}$).
* **✅ [H-13] Corrección de etiquetado sintético en FECGSYNDB (`src/build_dataset_full.py`):** Asignación exclusiva de `Target=1` al escenario `c3` (arritmias/extrasístoles) frente a `Target=0` en `c0` (basal), descartando contracciones (`c1`) y gemelos (`c4`), y excluyendo `NR_13`/`NR_14`.

### 🟢 Hallazgos Bajos (H-14 a H-16)
* **✅ [H-14] Encapsulamiento en `sklearn.pipeline.Pipeline` sin efectos secundarios (`src/model_trainer.py`):** Sustitución de `fillna(median)` global y escritura colateral sobre `dataset_features.csv` por un `Pipeline(SimpleImputer + RobustScaler + Clasificador)` ajustado estrictamente por pliegue.
* **✅ [H-15] Actualización integral de documentación técnica (`README.md`, `fqrs_detector.md`, `ROADMAP_ISSUES.md`):** Sincronización completa con la arquitectura vigente post-auditoría y eliminación de toda referencia a iteraciones legadas.
* **✅ [H-16] Limpieza forense de directorios vacíos, duplicados y tablas legadas:** Eliminación de directorios residuales vacíos (`DACF/DACF`, `Detecci-...`, `data/adfecgdb_real`, `data/fecgsyndb`, raíz `data/`), retiro de la copia parcial duplicada `data/cinc2013/set-a/a01.*` y eliminación en `resultados_caracterizacion/` de los 4 CSVs obsoletos generados con la versión antigua de 13 variables.

---

## 3. Próximos Pasos Estratégicos (Evolución Clínica Futura)

1. **Validación Externa Multicéntrica con Arritmias Etiquetadas:** Incorporar una segunda cohorte clínica prospectiva o multicéntrica de ni-fECG con diagnóstico ecocardiográfico independiente para complementar los 24 pacientes únicos de NIFEA DB con un conjunto *Hold-Out* externo de arritmias reales (adicional al banco sintético controlado `c3` vs `c0` de FECGSYNDB).
2. **Generación de Reportes Clínicos Exportables (Issue #4):** Añadir exportación directa desde `app.py` a documento PDF hospitalario con trazabilidad de calidad `bSQI`, ventana representativa fECG, tacograma RR, tabla de los 26 biomarcadores predictores y gráfico de cascada SHAP.
