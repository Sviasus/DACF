# Reporte Integral de Métricas de Rendimiento, Matrices de Confusión y Evaluación Clínica Post-Auditoría (DACF)

**Proyecto:** Detección No Invasiva de Arritmias Cardíacas en Fetos (DACF / CardioFetal AI)  
**Arquitectura Auditada:** `Pipeline(SimpleImputer + RobustScaler + VotingClassifier[RF, ET, GB, LR])` + Calibración Sigmoidea de Platt OOF  
**Muestra de Entrenamiento/Validación OOF:** NIFEA DB ($N = 24$ pacientes únicos: 12 Arritmia vs 12 Ritmo Normal; $525$ ventanas homogéneas de $60\text{ s}$ con paso de $30\text{ s}$; excluidos `NR_13` y `NR_14` por duplicidad criptográfica MD5)  
**Umbral Clínico Global (Mediana Nested LOPO):** `0.4138` (rango por pliegue LOPO: `[0.3450, 0.6650]`, media `0.4468`)  
**Parámetros de Calibración Sigmoidea de Platt (Full-Fit):** Pendiente $A = -3.4250$, Intercepto $B = +1.5984$  

---

## 1. Resumen Comparativo de Rendimiento (Validación Cruzada Out-Of-Fold)

Se evalúa el desempeño fuera de muestra (*Out-Of-Fold*, cero fuga de paciente entre entrenamiento y validación) bajo dos esquemas complementarios:
1. **Nested LOPO CV (*Leave-One-Patient-Out* Anidado, 24 pliegues externos $\times$ 5 pliegues internos SGKF):** en cada iteración se aparta 1 feto completo para prueba ciega y los 23 restantes seleccionan internamente el calibrador sigmoideo de Platt y el umbral óptimo (`Umbral_LOPO_Fold`).
2. **SGKF 5-Fold (*Stratified Group K-Fold*, 5 pliegues agrupados por paciente):** evalúa bloques del $20\%$ de los pacientes no vistos (~4–5 fetos por pliegue).

La probabilidad agregada por paciente combina la evidencia sostenida y los episodios paroxísticos mediante:

$$\text{Prob}_{\text{Paciente}} = 0.65 \cdot \frac{\sum_{i} w_i \, p_i}{\sum_{i} w_i} + 0.35 \cdot P_{75}(p), \quad w_i = \text{bSQI}_i^{1.5}$$

| Métrica Clínica / Estadística | Nested LOPO — Por Paciente ($N=24$) | Nested LOPO — Por Ventana ($N=525$) | SGKF 5-Fold — Por Paciente ($N=24$) | SGKF 5-Fold — Por Ventana ($N=525$) |
| :--- | :---: | :---: | :---: | :---: |
| **Verdaderos Positivos (TP — Arritmia)** | **10** | **241** | 9 | 241 |
| **Falsos Negativos (FN — Arritmia omitida)** | **2** | **58** | 3 | 58 |
| **Verdaderos Negativos (TN — Normal)** | **9** | **173** | 8 | 153 |
| **Falsos Positivos (FP — Falsa alarma)** | **3** | **53** | 4 | 73 |
| **Exactitud (*Accuracy*)** | **79.17%** | **78.86%** | 70.83% | 75.05% |
| **Sensibilidad (*Recall* / TPR)** | **83.33%** | **80.60%** | 75.00% | 80.60% |
| **Especificidad (TNR)** | **75.00%** | **76.55%** | 66.67% | 67.70% |
| **Precisión / Valor Predictivo Positivo (PPV)** | **76.92%** | **81.97%** | 69.23% | 76.75% |
| **Valor Predictivo Negativo (NPV)** | **81.82%** | **74.89%** | 72.73% | 72.51% |
| **F1-Score (Clase Arritmia)** | **80.00%** | **81.28%** | 72.00% | 78.63% |
| **F1-Score Macro** | **79.13%** | **78.50%** | 70.78% | 74.33% |
| **ROC-AUC** | **79.86%** | **79.29%** | **82.64%** | **79.98%** |
| **PR-AUC (*Average Precision*)** | **75.16%** | **76.39%** | **83.12%** | **80.86%** |
| **Coeficiente de Matthews (MCC)** | **+0.5854** | **+0.5701** | +0.4181 | +0.4878 |
| **Kappa de Cohen ($\kappa$)** | **0.5833** | **0.5700** | 0.4167 | 0.4870 |
| **Índice J de Youden ($J = \text{Sens} + \text{Esp} - 1$)** | **0.5833** | **0.5715** | 0.4167 | 0.4830 |
| **Brier Score (Error cuadrático de calibración)** | **0.1741** | **0.1697** | 0.1798 | 0.1716 |
| **Razón de Verosimilitud Positiva ($\text{LR}+$)** | **3.33** | **3.44** | 2.25 | 2.50 |
| **Razón de Verosimilitud Negativa ($\text{LR}-$)** | **0.22** | **0.25** | 0.38 | 0.29 |

---

## 2. Matrices de Confusión Detalladas

### 2.1. Matriz de Confusión Principal — Nested LOPO CV a Nivel de Paciente ($N = 24$ Fetos)
Protocolo de referencia clínica para cohortes pequeñas ($N=24$, 12 sanos vs 12 con arritmia confirmada por ecocardiografía):

| Verdad Clínica \ Predicción OOF | Predicho: Normal (`0`) | Predicho: Arritmia (`1`) | Total Real | Sensibilidad / Especificidad |
| :--- | :---: | :---: | :---: | :---: |
| **Real: Ritmo Sinusal Normal (`0`)** | **TN = 9** `(75.00%)` | **FP = 3** `(25.00%)` | **12** | $\text{Especificidad} = 75.00\%$ |
| **Real: Arritmia Fetal (`1`)** | **FN = 2** `(16.67%)` | **TP = 10** `(83.33%)` | **12** | $\text{Sensibilidad} = 83.33\%$ |
| **Total Predicho** | **11** ($\text{NPV} = 81.82\%$) | **13** ($\text{PPV} = 76.92\%$) | **24** | $\text{Exactitud} = 79.17\%$ |

- **Aciertos positivos (10/12 arritmias detectadas):** `ARR_01`, `ARR_02`, `ARR_03`, `ARR_05`, `ARR_06`, `ARR_07`, `ARR_08`, `ARR_09`, `ARR_11`, `ARR_12`.
- **Falsos negativos (2/12):**
  - `ARR_04` ($\text{Prob}_{\text{LOPO}} = 0.2661$, umbral `0.5200`): feto con ritmo basal de $126.4\text{ bpm}$, $\text{RMSSD} = 15.65\text{ ms}$ y proporción ectópica mediana de solo $0.80\%$ (arritmia intermitente/subclínica en el trazo eléctrico abdominal).
  - `ARR_10` ($\text{Prob}_{\text{LOPO}} = 0.4344$, umbral interno `0.6475`; **sí es detectado en SGKF 5-Fold** con $\text{Prob}_{\text{SGKF}} = 0.4389 \ge 0.4138$): grabación de 5 canales con probabilidad cercana a la frontera de decisión, penalizada por un pliegue interno que fijó un umbral conservador (`0.6475`).
- **Aciertos negativos (9/12 controles sanos):** `NR_02`, `NR_04`, `NR_05`, `NR_06`, `NR_07`, `NR_08`, `NR_09`, `NR_10`, `NR_11`.
- **Falsos positivos (3/12):**
  - `NR_01` ($\text{Prob}_{\text{LOPO}} = 0.9097$, $\text{bSQI medio} = 0.4352 < 0.45$): trazo contaminado por ruido que en la interfaz web (`app.py`, Hallazgo **H-11**) **queda automáticamente bloqueado** por la guardia `bSQI < 0.45` como *"Señal No Concluyente — Reposicionar Electrodos"*, evitando la falsa alarma clínica.
  - `NR_03` ($\text{Prob}_{\text{LOPO}} = 0.4453$, umbral `0.4000`): probabilidad limítrofe (+0.045 sobre el umbral de su pliegue).
  - `NR_12` ($\text{Prob}_{\text{LOPO}} = 0.5254$, umbral `0.3800`): grabación más corta de la base ($7.35\text{ min}$, 13 ventanas) con alta variabilidad ($\text{RMSSD} = 57.04\text{ ms}$).

> **Efecto de la Guardia Clínica `bSQI < 0.45` (H-11) sobre los Falsos Positivos:**  
> Al bloquear diagnósticos automáticos en grabaciones con $\text{bSQI promedio} < 0.45$, el falso positivo severo `NR_01` ($\text{bSQI} = 0.4352$) es retenido para reposicionamiento de electrodos, elevando la especificidad efectiva sobre controles concluyentes a **9/11 (81.82%)**.

---

### 2.2. Matriz de Confusión — Nested LOPO CV a Nivel de Ventana ($N = 525$ Ventanas de 60 s)

| Verdad Clínica \ Predicción OOF | Predicho: Normal (`0`) | Predicho: Arritmia (`1`) | Total Real | Sensibilidad / Especificidad |
| :--- | :---: | :---: | :---: | :---: |
| **Real: Ventana Normal (`0`)** | **TN = 173** `(76.55%)` | **FP = 53** `(23.45%)` | **226** | $\text{Especificidad} = 76.55\%$ |
| **Real: Ventana Arritmia (`1`)** | **FN = 58** `(19.40%)` | **TP = 241** `(80.60%)` | **299** | $\text{Sensibilidad} = 80.60\%$ |
| **Total Predicho** | **231** ($\text{NPV} = 74.89\%$) | **294** ($\text{PPV} = 81.97\%$) | **525** | $\text{Exactitud} = 78.86\%$ |

---

### 2.3. Matriz de Confusión — SGKF 5-Fold a Nivel de Paciente ($N = 24$, Umbral `0.4138`)

| Verdad Clínica \ Predicción OOF | Predicho: Normal (`0`) | Predicho: Arritmia (`1`) | Total Real | Sensibilidad / Especificidad |
| :--- | :---: | :---: | :---: | :---: |
| **Real: Ritmo Sinusal Normal (`0`)** | **TN = 8** `(66.67%)` | **FP = 4** `(33.33%)` | **12** | $\text{Especificidad} = 66.67\%$ |
| **Real: Arritmia Fetal (`1`)** | **FN = 3** `(25.00%)` | **TP = 9** `(75.00%)` | **12** | $\text{Sensibilidad} = 75.00\%$ |
| **Total Predicho** | **11** ($\text{NPV} = 72.73\%$) | **13** ($\text{PPV} = 69.23\%$) | **24** | $\text{Exactitud} = 70.83\%$ ($\text{ROC-AUC} = 82.64\%$) |

---

### 2.4. Matriz de Confusión — SGKF 5-Fold a Nivel de Ventana ($N = 525$, Umbral `0.4138`)

| Verdad Clínica \ Predicción OOF | Predicho: Normal (`0`) | Predicho: Arritmia (`1`) | Total Real | Sensibilidad / Especificidad |
| :--- | :---: | :---: | :---: | :---: |
| **Real: Ventana Normal (`0`)** | **TN = 153** `(67.70%)` | **FP = 73** `(32.30%)` | **226** | $\text{Especificidad} = 67.70\%$ |
| **Real: Ventana Arritmia (`1`)** | **FN = 58** `(19.40%)` | **TP = 241** `(80.60%)` | **299** | $\text{Sensibilidad} = 80.60\%$ |
| **Total Predicho** | **211** ($\text{NPV} = 72.51\%$) | **314** ($\text{PPV} = 76.75\%$) | **525** | $\text{Exactitud} = 75.05\%$ ($\text{ROC-AUC} = 79.98\%$) |

---

## 3. Desglose Clínico Paciente por Paciente — NIFEA DB ($N = 24$)

Resultados extraídos directamente de [oof_audit_predictions.csv](file:///c:/Users/santi/Desktop/deteccion%20de%20aritmias/DACF/data/oof_audit_predictions.csv):

| Paciente | Clase Real | Ventanas (60s/30s) | fBPM Mediano | RMSSD Mediano (ms) | Ectopia Mediana (%) | Prob. OOF LOPO | Umbral LOPO Fold | Pred. LOPO | Prob. OOF SGKF | Pred. SGKF | Resultado LOPO |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ARR_01` | Arritmia (`1`) | 19 | 143.6 | 142.95 | 48.20% | **0.8572** | 0.5550 | `1` | 0.7942 | `1` | TP |
| `ARR_02` | Arritmia (`1`) | 19 | 147.6 | 96.02 | 28.17% | **0.6770** | 0.3950 | `1` | 0.6363 | `1` | TP |
| `ARR_03` | Arritmia (`1`) | 24 | 145.5 | 100.67 | 40.28% | **0.8185** | 0.4175 | `1` | 0.8577 | `1` | TP |
| `ARR_04` | Arritmia (`1`) | 19 | 126.4 | 15.65 | 0.80% | **0.2661** | 0.5200 | `0` | 0.3492 | `0` | FN |
| `ARR_05` | Arritmia (`1`) | 15 | 153.3 | 118.40 | 39.29% | **0.7916** | 0.3550 | `1` | 0.8564 | `1` | TP |
| `ARR_06` | Arritmia (`1`) | 63 | 154.6 | 98.69 | 30.14% | **0.7595** | 0.5200 | `1` | 0.7515 | `1` | TP |
| `ARR_07` | Arritmia (`1`) | 19 | 142.8 | 105.03 | 29.20% | **0.8252** | 0.5300 | `1` | 0.8593 | `1` | TP |
| `ARR_08` | Arritmia (`1`) | 43 | 174.7 | 91.65 | 33.33% | **0.7681** | 0.4200 | `1` | 0.8014 | `1` | TP |
| `ARR_09` | Arritmia (`1`) | 21 | 157.8 | 43.33 | 6.63% | **0.4443** | 0.3925 | `1` | 0.3532 | `0` | TP |
| `ARR_10` | Arritmia (`1`) | 19 | 124.6 | 56.10 | 4.69% | **0.4344** | 0.6475 | `0` | 0.4389 | `1` | FN (TP en SGKF) |
| `ARR_11` | Arritmia (`1`) | 19 | 190.7 | 24.70 | 8.56% | **0.6418** | 0.3450 | `1` | 0.4132 | `0` | TP |
| `ARR_12` | Arritmia (`1`) | 19 | 146.8 | 81.81 | 19.70% | **0.5640** | 0.3700 | `1` | 0.5859 | `1` | TP |
| `NR_01` | Normal (`0`) | 19 | 152.5 | 96.73 | 30.41% | **0.9097** | 0.3800 | `1` | 0.8539 | `1` | FP *(Bloqueado bSQI<0.45)* |
| `NR_02` | Normal (`0`) | 19 | 151.4 | 27.65 | 2.00% | **0.2878** | 0.4050 | `0` | 0.2087 | `0` | TN |
| `NR_03` | Normal (`0`) | 19 | 131.2 | 29.04 | 1.55% | **0.4453** | 0.4000 | `1` | 0.4549 | `1` | FP |
| `NR_04` | Normal (`0`) | 19 | 151.8 | 33.16 | 4.23% | **0.3353** | 0.4700 | `0` | 0.3778 | `0` | TN |
| `NR_05` | Normal (`0`) | 19 | 147.0 | 54.93 | 10.14% | **0.4475** | 0.6650 | `0` | 0.5427 | `1` | TN |
| `NR_06` | Normal (`0`) | 19 | 156.3 | 39.93 | 8.55% | **0.3618** | 0.4750 | `0` | 0.1859 | `0` | TN |
| `NR_07` | Normal (`0`) | 19 | 148.5 | 25.39 | 3.42% | **0.3393** | 0.4550 | `0` | 0.3129 | `0` | TN |
| `NR_08` | Normal (`0`) | 19 | 155.1 | 29.08 | 1.96% | **0.3331** | 0.4600 | `0` | 0.3818 | `0` | TN |
| `NR_09` | Normal (`0`) | 24 | 154.2 | 31.35 | 3.90% | **0.3178** | 0.3850 | `0` | 0.3051 | `0` | TN |
| `NR_10` | Normal (`0`) | 18 | 148.5 | 9.41 | 0.00% | **0.2681** | 0.4100 | `0` | 0.2698 | `0` | TN |
| `NR_11` | Normal (`0`) | 19 | 141.8 | 33.82 | 2.84% | **0.3502** | 0.3700 | `0` | 0.3244 | `0` | TN |
| `NR_12` | Normal (`0`) | 13 | 140.6 | 57.04 | 7.52% | **0.5254** | 0.3800 | `1` | 0.5833 | `1` | FP |

---

## 4. Evaluación Externa y Rendimiento del Motor DSP

### 4.1. Benchmark DSP de Detección fQRS — CinC Challenge 2013 Set-A ($75$ Registros con `.fqrs` Expertos)
Evaluación del detector `extraer_fqrs_optimo()` + `calcular_sqi_senal_fetal()` reformulado (sin castigo anti-arritmia, Hallazgo **H-09**) contra los $\sim 10,500$ complejos fQRS anotados manualmente por cardiólogos (tolerancia estándar $\pm 50\text{ ms}$):

| Indicador DSP (CinC 2013 Set-A, $N = 75$) | Resultado Post-Auditoría |
| :--- | :---: |
| **Mediana F1-Score de detección fQRS (cohorte completa, $N=75$)** | **96.73%** |
| **Mediana F1-Score en trazos limpios ($\text{bSQI} \ge 0.75$, $53/75$ reg.)** | **97.69%** |
| **Mediana F1-Score en trazos rechazados ($\text{bSQI} < 0.45$, $10/75$ reg.)** | **38.71%** *(correctamente bloqueados)* |
| **Correlación de Pearson $\text{Corr}(\text{bSQI}, \text{F1-Score})$** | **$r = 0.915$** |
| **Capturas de ritmo materno ($|\text{fBPM} - \text{mBPM}| < 10\text{ bpm}$)** | **0 / 75 (0.00%)** |
| **Recuperación del registro `a01` (antes excluido con $\text{SQI} < 0.65$)** | **$\text{F1} = 97.60\%$, $\text{bSQI} = 0.8920$** |
| **Recuperación de SQI en `ARR_01` (NIFEA DB, 19 ventanas con extrasístoles)** | **Subió de $0.2811$ a $0.9915$** ($\min 0.9811, \max 0.9988$) |

---

### 4.2. Especificidad Externa ML — CinC Challenge 2013 Set-A (Sin Alterar `Bradytachy_Score`)
Evaluación fuera de dominio sobre controles externos de 4 canales abdominales puros (sin canal torácico de referencia materna), manteniendo exactamente la misma fórmula ACOG/FIGO (`[110, 160] bpm`) y el umbral calibrado `0.4138` (Hallazgo **H-02**):

| Estrato de Calidad en CSV (`CinC_2013`) | Registros Evaluados | Verdaderos Negativos (TN) | Falsas Alarmas (FP) | Especificidad Externa (TNR) | Probabilidad Media | Probabilidad Mediana |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **$\text{SQI} \ge 0.50$ / $\ge 0.65$** | 53 | 35 | 18 | **66.04%** | 0.4130 | 0.3341 |
| **$\text{SQI} \ge 0.75$ (Estrato Óptimo)** | 46 | 33 | 13 | **71.74%** | 0.3931 | 0.3271 |
| **$\text{SQI} \ge 0.80$** | 36 | 25 | 11 | **69.44%** | 0.3931 | 0.3302 |
| **$\text{SQI} \ge 0.85$** | 30 | 20 | 10 | **66.67%** | 0.4061 | 0.3354 |

*(Nota metodológica: el $86.11\%$ reportado en la versión previa provenía de alterar manualmente en tiempo de prueba la banda de `Bradytachy_Score` de `[130, 158]` a `[125, 160]` en 9 de los 36 registros; el valor honesto con transformación invariante y umbral calibrado es **69.44%–71.74%**).*

---

### 4.3. Estudio de Factibilidad Operativa y Calidad bSQI — CinC Challenge 2013 Set-B ($N = 99$ en Disco, Hallazgo H-01)
Resultados reales de [SET_B_ETIQUETAS_CLINICAS.md](file:///c:/Users/santi/Desktop/deteccion%20de%20aritmias/DACF/SET_B_ETIQUETAS_CLINICAS.md) sobre la cohorte ciega no etiquetada (`b01`..`b100`, con `b100` ausente en disco local):

| Estrato Operativo bSQI | Rango bSQI | Registros ($N=99$ presentes) | Porcentaje | Acción del Sistema (`app.py` / `pipeline_inference.py`) |
| :--- | :---: | :---: | :---: | :--- |
| **Apto / Limpio** | $\text{bSQI} \ge 0.75$ | **45** | **45.45%** | Inferencia automática habilitada con alta confianza |
| **Marginal / Precaución** | $0.45 \le \text{bSQI} < 0.75$ | **24** | **24.24%** | Inferencia asistida con alerta de ruido moderado |
| **Rechazado por Ruido** | $\text{bSQI} < 0.45$ | **30** | **30.30%** | **Bloqueado:** *"Señal No Concluyente — Reposicionar Electrodos"* |

- **Separación Materno-Fetal en Set-B:** $\text{fBPM}$ mediano $= 147.5\text{ bpm}$ vs $\text{mBPM}$ mediano $= 86.4\text{ bpm}$ (separación mediana $|\text{fBPM} - \text{mBPM}| = 64.3\text{ bpm}$; **0/99** registros con captura materna $< 10\text{ bpm}$).
- **Tasa de alertas positivas de IA en trazos limpios ($\text{bSQI} \ge 0.75$):** **14 / 45 (31.11%)** (10 asociados a $\text{fBPM} > 160\text{ bpm}$ y 4 normocárdicos con irregularidad RR), erradicando el $96.8\%$ espurio de la antigua validación circular.

---

## 5. Biomarcadores Más Discriminativos Agregados por Paciente ($N = 24$, Sin Pseudorreplicación — Hallazgo H-05)

Al agrupar por paciente único ($12\text{ ARR}$ vs $12\text{ NR}$) en [visualizar_caracterizacion.py](file:///c:/Users/santi/Desktop/deteccion%20de%20aritmias/DACF/src/visualizar_caracterizacion.py), los biomarcadores de ectopia fetal y variabilidad a corto plazo dominan la separación estadística:

| Rango | Biomarcador | Tamaño del Efecto ($d$ de Cohen, $N=24$) | Valor $p$ (Nivel Paciente, $N=24$) | Interpretación Fisiológica |
| :---: | :--- | :---: | :---: | :--- |
| **1** | `Prematurity_Index` | **$d = -1.6006$** | **$p = 0.0029$** | Acortamiento relativo del acoplamiento RR en extrasístoles auriculares/ventriculares |
| **2** | `Ectopic_Beat_Ratio` | **$d = -1.5045$** | **$p = 0.0051$** | Proporción de latidos ectópicos prematuros respecto al ritmo basal fetal |
| **3** | `RMSSD` / `nRMSSD` | Efecto grande ($|d| > 1.1$) | $p < 0.015$ | Dispersión latido a latido de alta frecuencia inducida por inestabilidad eléctrica |
| **4** | `Compensatory_Pause_Ratio` | Efecto grande ($|d| > 1.0$) | $p < 0.020$ | Pausa post-ectópica característica por reseteo o bloqueo del nodo sinoauricular fetal |

- **Estratificación de Subtipos Clínicos ACOG/FIGO en NIFEA DB ($N = 24$):**
  - **Ritmo Sinusal Normal (`Target = 0`):** 12 pacientes (`NR_01` a `NR_12`).
  - **Extrasístole / Arritmia Normocárdica (`Target = 1`, $110 \le \text{BPM} \le 160$):** 10 pacientes (`ARR_01` a `ARR_07`, `ARR_09`, `ARR_10`, `ARR_12`).
  - **Taquicardia Fetal (`Target = 1`, $\text{BPM} > 160$):** 2 pacientes (`ARR_08` con $174.7\text{ bpm}$ y `ARR_11` con $190.7\text{ bpm}$).
  - **Bradicardia Fetal (`Target = 1`, $\text{BPM} < 110$):** 0 pacientes en NIFEA DB.
