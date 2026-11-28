# Estudio de Factibilidad Operativa y Calidad bSQI en Cohorte Ciega No Etiquetada (CinC 2013 Set-B)

**Proyecto:** Detección No Invasiva de Arritmias Cardíacas Fetales (ni-fECG & fHRV)  
**Cohorte Oficial Auditada:** PhysioNet / Computing in Cardiology Challenge 2013 Set-B (`b01` a `b100`, 100 registros abdominales de 4 canales, 1000 Hz, 60 s)  
**Módulo Generador:** `src/procesar_set_b.py` (Resolución Hallazgo H-01)  
**Fecha de Generación:** 2026-11-27 20:05:12  

> **DESCARGO METODOLÓGICO EXPLÍCITO (COHORTE CIEGA SIN ETIQUETAS CLÍNICAS):**  
> PhysioNet Computing in Cardiology Challenge 2013 **Set-B NO posee diagnósticos clínicos de arritmia fetal ni archivos públicos de anotaciones `.fqrs`**. Por rigor científico, este estudio **NO** genera pseudo-etiquetas médicas a partir de reglas sobre los picos detectados ni reporta exactitud, sensibilidad, especificidad o concordancia circular. Su objetivo exclusivo es auditar la factibilidad operativa del motor DSP (TS-SVD + FastICA + Pan-Tompkins fetal), la calidad bioeléctrica (`bSQI`), el rechazo efectivo del pulso materno (`fBPM` vs `mBPM`) y la tasa operativa de alertas positivas de IA únicamente sobre trazos limpios (`bSQI >= 0.75`).

---

## 1. Cobertura de Disco vs Cohorte Oficial (`b01`–`b100`)

| Indicador de Cobertura | Cantidad | Porcentaje sobre Cohorte Oficial | Detalle |
| :--- | :---: | :---: | :--- |
| **Cohorte oficial esperada (CinC 2013 Set-B)** | 100 | 100.0% | `b01` a `b100` (4 derivaciones abdominales sin canal torácico) |
| **Registros presentes en disco y procesados** | **99** | **99.0%** | Pares `.hea` + `.dat` verificados localmente |
| **Registros ausentes en disco** | **1** | **1.0%** | `b100` (registrado explícitamente sin omitir ni fallar) |

---

## 2. Distribución de Calidad de Señal Bioeléctrica (`bSQI`)

Cada registro presente en disco se evalúa con `extraer_fqrs_optimo()`, `detectar_picos_maternos()` y `calcular_sqi_senal_fetal()` (incorporando rechazo de frecuencia y sincronía de fase materna) y se estratifica bajo el protocolo clínico de guardia de calidad:

| Estrato de Calidad bSQI | Regla Clínica | Registros | % sobre Presentes (N=99) | % sobre Cohorte Oficial (N=100) | Política de Decisión IA |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Apto / Limpio** | `bSQI >= 0.75` | **45** | **45.5%** | 45.0% | Habilitado para tasa operativa de alertas IA |
| **Marginal / Precaución** | `0.45 <= bSQI < 0.75` | **24** | **24.2%** | 24.0% | Señal con precaución; excluido de la tasa limpia y sin veredicto autónomo |
| **Rechazado por ruido (Señal No Concluyente)** | `bSQI < 0.45` | **30** | **30.3%** | 30.0% | **Bloqueado** — NO se emite veredicto diagnóstico de arritmia |

- **Resumen `bSQI` (N=99 presentes):** Mediana = **0.708** (IQR: 0.290 – 0.880), Media ± DE = 0.615 ± 0.315, Rango = [0.092, 1.000].

---

## 3. Auditoría de Rechazo Materno (`fBPM` vs `mBPM`)

Para verificar que el motor TS-SVD + FastICA no captura el pulso cardíaco materno (error sistémico observado en la versión obsoleta del reporte), se compara la frecuencia fetal extraída (`fBPM`) frente a la frecuencia materna de referencia (`mBPM`) y la coincidencia temporal de picos dentro de ±20 ms:

| Métrica de Separación Materno-Fetal | Todos los Presentes (N=99) | Trazos Aptos / Limpios (`bSQI >= 0.75`, N=45) |
| :--- | :---: | :---: |
| **fBPM — Mediana (IQR)** | 147.5 bpm (142.0–162.8) | 146.0 bpm (139.4–154.8) |
| **fBPM — Media ± DE [Mín, Máx]** | 151.0 ± 12.8 [124.7, 182.7] | 147.8 ± 12.8 [124.7, 173.9] |
| **mBPM — Mediana (IQR)** | 86.4 bpm (78.4–93.8) | 88.4 bpm (83.0–94.2) |
| **Separación `abs(fBPM - mBPM)` — Mediana [Mín, Máx]** | **64.3 bpm** [12.7, 105.7] | **59.6 bpm** [12.7, 86.3] |
| **Registros con proximidad materna (`abs(fBPM - mBPM) < 10 bpm`)** | **0 / 99** | **0 / 45** |
| **Coincidencia de fase mQRS (±20 ms) — Mediana** | 9.0% (>35%: 2/99) | 7.1% (>35%: 0/45) |

---

## 4. Tasa Operativa de Alertas Positivas de IA en Trazos Limpios (`bSQI >= 0.75`)

- **Pipeline de Inferencia Activo:** `DiagnosticoArritmiaFetalPipeline` (`VotingClassifier`, umbral de decisión leído de `models/decision_threshold.pkl`: **0.480** / **48.0%**).
- **Trazos Aptos / Limpios Evaluados (`bSQI >= 0.75`):** **45** de 99 registros presentes en disco (45.5%).
- **Tasa de Alertas Positivas IA en Trazos Limpios:** **14 / 45 (31.1%)**.
- **Caracterización descriptiva de las 14 alertas en trazos limpios (sin constituir diagnóstico confirmado ni etiqueta de verdad):** 10 con `fBPM > 160 bpm`, 0 con `fBPM < 110 bpm`, y 4 en banda normocárdica `110–160 bpm`.
- **Guardia de Seguridad Clínica:** Los **30** trazos con `bSQI < 0.45` fueron bloqueados estrictamente como **Señal No Concluyente** (0 veredictos diagnósticos emitidos), y los **24** trazos marginales (`0.45 <= bSQI < 0.75`) permanecen segregados con etiqueta de precaución.

---

## 5. Detalle Registro a Registro de la Cohorte Oficial (`b01` a `b100`)

| Registro | Estado Disco | Latidos fQRS | fBPM (bpm) | mBPM (bpm) | ΔBPM (f−m) | SDNN (ms) | bSQI | Estrato Calidad | Prob. IA (%) | Salida Operativa IA |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :--- |
| **`b01`** | Presente | 150 | 150.0 | 95.5 | 54.5 | 24.0 | 0.962 | Apto / Limpio | **16.3%** | Sin Alerta IA (perfil basal) |
| **`b02`** | Presente | 144 | 147.1 | 73.3 | 73.8 | 66.6 | 0.588 | Marginal / Precaución | **92.4%** | Precaución — bSQI marginal (sin veredicto autónomo) |
| **`b03`** | Presente | 132 | 132.0 | 75.6 | 56.5 | 21.1 | 0.833 | Apto / Limpio | **17.6%** | Sin Alerta IA (perfil basal) |
| **`b04`** | Presente | 141 | 141.2 | 88.4 | 52.8 | 9.0 | 0.901 | Apto / Limpio | **10.0%** | Sin Alerta IA (perfil basal) |
| **`b05`** | Presente | 142 | 141.3 | 100.6 | 40.7 | 12.2 | 0.926 | Apto / Limpio | **15.7%** | Sin Alerta IA (perfil basal) |
| **`b06`** | Presente | 164 | 164.2 | 95.1 | 69.1 | 11.6 | 0.988 | Apto / Limpio | **87.6%** | Alerta Positiva IA (revisión clínica) |
| **`b07`** | Presente | 140 | 144.5 | 91.9 | 52.6 | 49.5 | 0.591 | Marginal / Precaución | **25.5%** | Precaución — bSQI marginal (sin veredicto autónomo) |
| **`b08`** | Presente | 141 | 142.0 | 75.2 | 66.7 | 18.5 | 0.938 | Apto / Limpio | **10.1%** | Sin Alerta IA (perfil basal) |
| **`b09`** | Presente | 138 | 153.4 | 76.9 | 76.5 | 99.4 | 0.123 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b10`** | Presente | 155 | 177.1 | 71.4 | 105.7 | 59.5 | 0.194 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b11`** | Presente | 144 | 144.6 | 72.4 | 72.3 | 40.3 | 0.773 | Apto / Limpio | **21.8%** | Sin Alerta IA (perfil basal) |
| **`b12`** | Presente | 144 | 149.8 | 83.9 | 65.9 | 71.8 | 0.510 | Marginal / Precaución | **87.3%** | Precaución — bSQI marginal (sin veredicto autónomo) |
| **`b13`** | Presente | 141 | 162.5 | 93.6 | 68.9 | 100.0 | 0.102 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b14`** | Presente | 168 | 170.1 | 89.8 | 80.3 | 12.6 | 0.919 | Apto / Limpio | **90.0%** | Alerta Positiva IA (revisión clínica) |
| **`b15`** | Presente | 145 | 146.8 | 76.3 | 70.5 | 25.0 | 0.767 | Apto / Limpio | **16.6%** | Sin Alerta IA (perfil basal) |
| **`b16`** | Presente | 154 | 154.5 | 87.6 | 66.9 | 22.1 | 0.821 | Apto / Limpio | **23.8%** | Sin Alerta IA (perfil basal) |
| **`b17`** | Presente | 139 | 145.8 | 78.5 | 67.3 | 36.4 | 0.727 | Marginal / Precaución | **64.2%** | Precaución — bSQI marginal (sin veredicto autónomo) |
| **`b18`** | Presente | 143 | 145.4 | 79.9 | 65.5 | 58.2 | 0.509 | Marginal / Precaución | **67.6%** | Precaución — bSQI marginal (sin veredicto autónomo) |
| **`b19`** | Presente | 145 | 161.6 | 95.0 | 66.6 | 104.7 | 0.125 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b20`** | Presente | 149 | 151.6 | 82.6 | 69.0 | 43.7 | 0.694 | Marginal / Precaución | **51.2%** | Precaución — bSQI marginal (sin veredicto autónomo) |
| **`b21`** | Presente | 146 | 154.7 | 95.7 | 59.0 | 54.2 | 0.490 | Marginal / Precaución | **76.9%** | Precaución — bSQI marginal (sin veredicto autónomo) |
| **`b22`** | Presente | 134 | 154.5 | 77.0 | 77.5 | 116.0 | 0.093 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b23`** | Presente | 144 | 146.9 | 80.4 | 66.5 | 52.4 | 0.717 | Marginal / Precaución | **28.3%** | Precaución — bSQI marginal (sin veredicto autónomo) |
| **`b24`** | Presente | 135 | 143.6 | 70.9 | 72.7 | 62.7 | 0.549 | Marginal / Precaución | **69.1%** | Precaución — bSQI marginal (sin veredicto autónomo) |
| **`b25`** | Presente | 144 | 145.7 | 81.6 | 64.1 | 47.4 | 0.661 | Marginal / Precaución | **59.9%** | Precaución — bSQI marginal (sin veredicto autónomo) |
| **`b26`** | Presente | 139 | 139.4 | 96.6 | 42.8 | 18.0 | 0.813 | Apto / Limpio | **15.6%** | Sin Alerta IA (perfil basal) |
| **`b27`** | Presente | 148 | 164.0 | 118.2 | 45.8 | 94.2 | 0.136 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b28`** | Presente | 146 | 146.7 | 87.9 | 58.8 | 32.2 | 0.821 | Apto / Limpio | **18.2%** | Sin Alerta IA (perfil basal) |
| **`b29`** | Presente | 149 | 153.5 | 83.2 | 70.2 | 51.5 | 0.545 | Marginal / Precaución | **77.0%** | Precaución — bSQI marginal (sin veredicto autónomo) |
| **`b30`** | Presente | 140 | 139.4 | 82.2 | 57.2 | 10.7 | 0.953 | Apto / Limpio | **11.3%** | Sin Alerta IA (perfil basal) |
| **`b31`** | Presente | 150 | 166.3 | 102.4 | 63.9 | 87.5 | 0.131 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b32`** | Presente | 145 | 167.3 | 77.9 | 89.3 | 97.4 | 0.104 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b33`** | Presente | 147 | 175.4 | 77.5 | 97.9 | 82.0 | 0.117 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b34`** | Presente | 150 | 169.0 | 98.2 | 70.8 | 96.8 | 0.127 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b35`** | Presente | 126 | 135.7 | 74.3 | 61.5 | 45.6 | 0.818 | Apto / Limpio | **29.5%** | Sin Alerta IA (perfil basal) |
| **`b36`** | Presente | 138 | 143.5 | 92.0 | 51.5 | 50.7 | 0.648 | Marginal / Precaución | **62.2%** | Precaución — bSQI marginal (sin veredicto autónomo) |
| **`b37`** | Presente | 145 | 149.0 | 84.7 | 64.3 | 67.8 | 0.569 | Marginal / Precaución | **83.6%** | Precaución — bSQI marginal (sin veredicto autónomo) |
| **`b38`** | Presente | 158 | 158.5 | 81.5 | 77.0 | 37.5 | 0.875 | Apto / Limpio | **85.9%** | Alerta Positiva IA (revisión clínica) |
| **`b39`** | Presente | 141 | 156.9 | 86.5 | 70.4 | 97.4 | 0.216 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b40`** | Presente | 142 | 143.2 | 103.6 | 39.5 | 46.9 | 0.720 | Marginal / Precaución | **24.6%** | Precaución — bSQI marginal (sin veredicto autónomo) |
| **`b41`** | Presente | 136 | 156.2 | 86.6 | 69.6 | 79.2 | 0.319 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b42`** | Presente | 167 | 168.3 | 92.3 | 75.9 | 14.7 | 0.976 | Apto / Limpio | **90.4%** | Alerta Positiva IA (revisión clínica) |
| **`b43`** | Presente | 150 | 154.8 | 89.6 | 65.2 | 17.0 | 0.878 | Apto / Limpio | **19.4%** | Sin Alerta IA (perfil basal) |
| **`b44`** | Presente | 136 | 138.5 | 89.7 | 48.9 | 53.4 | 0.637 | Marginal / Precaución | **83.2%** | Precaución — bSQI marginal (sin veredicto autónomo) |
| **`b45`** | Presente | 148 | 170.2 | 74.4 | 95.8 | 93.4 | 0.107 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b46`** | Presente | 134 | 136.8 | 70.7 | 66.1 | 50.3 | 0.700 | Marginal / Precaución | **36.7%** | Precaución — bSQI marginal (sin veredicto autónomo) |
| **`b47`** | Presente | 137 | 138.8 | 71.3 | 67.5 | 44.5 | 0.708 | Marginal / Precaución | **23.0%** | Precaución — bSQI marginal (sin veredicto autónomo) |
| **`b48`** | Presente | 130 | 143.4 | 79.9 | 63.5 | 99.9 | 0.245 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b49`** | Presente | 166 | 165.8 | 89.9 | 75.9 | 8.9 | 1.000 | Apto / Limpio | **87.5%** | Alerta Positiva IA (revisión clínica) |
| **`b50`** | Presente | 146 | 168.0 | 90.2 | 77.8 | 84.5 | 0.150 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b51`** | Presente | 132 | 133.7 | 121.0 | 12.7 | 42.8 | 0.923 | Apto / Limpio | **44.4%** | Sin Alerta IA (perfil basal) |
| **`b52`** | Presente | 125 | 150.1 | 91.0 | 59.1 | 120.2 | 0.094 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b53`** | Presente | 139 | 141.9 | 98.5 | 43.4 | 51.6 | 0.687 | Marginal / Precaución | **35.7%** | Precaución — bSQI marginal (sin veredicto autónomo) |
| **`b54`** | Presente | 140 | 169.2 | 113.2 | 55.9 | 72.4 | 0.195 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b55`** | Presente | 138 | 164.2 | 78.3 | 85.9 | 98.3 | 0.125 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b56`** | Presente | 135 | 146.7 | 74.7 | 72.0 | 76.0 | 0.482 | Marginal / Precaución | **94.8%** | Precaución — bSQI marginal (sin veredicto autónomo) |
| **`b57`** | Presente | 145 | 154.0 | 104.3 | 49.7 | 83.3 | 0.366 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b58`** | Presente | 135 | 157.5 | 78.7 | 78.7 | 94.2 | 0.092 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b59`** | Presente | 138 | 140.3 | 86.4 | 53.9 | 39.3 | 0.816 | Apto / Limpio | **31.3%** | Sin Alerta IA (perfil basal) |
| **`b60`** | Presente | 152 | 182.7 | 77.7 | 105.1 | 77.4 | 0.101 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b61`** | Presente | 147 | 147.5 | 88.4 | 59.2 | 35.6 | 0.845 | Apto / Limpio | **15.1%** | Sin Alerta IA (perfil basal) |
| **`b62`** | Presente | 143 | 143.6 | 84.0 | 59.6 | 28.3 | 0.882 | Apto / Limpio | **27.6%** | Sin Alerta IA (perfil basal) |
| **`b63`** | Presente | 122 | 124.7 | 98.7 | 26.0 | 36.2 | 0.912 | Apto / Limpio | **87.2%** | Alerta Positiva IA (revisión clínica) |
| **`b64`** | Presente | 145 | 146.1 | 98.2 | 47.9 | 26.8 | 0.866 | Apto / Limpio | **18.1%** | Sin Alerta IA (perfil basal) |
| **`b65`** | Presente | 153 | 168.7 | 115.8 | 52.9 | 91.0 | 0.133 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b66`** | Presente | 148 | 148.4 | 83.0 | 65.4 | 11.6 | 0.907 | Apto / Limpio | **16.5%** | Sin Alerta IA (perfil basal) |
| **`b67`** | Presente | 153 | 176.9 | 78.7 | 98.2 | 84.0 | 0.135 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b68`** | Presente | 146 | 146.4 | 83.5 | 62.9 | 31.3 | 0.831 | Apto / Limpio | **19.2%** | Sin Alerta IA (perfil basal) |
| **`b69`** | Presente | 174 | 173.9 | 87.6 | 86.3 | 9.0 | 0.994 | Apto / Limpio | **91.3%** | Alerta Positiva IA (revisión clínica) |
| **`b70`** | Presente | 143 | 142.5 | 77.9 | 64.6 | 10.5 | 0.906 | Apto / Limpio | **10.6%** | Sin Alerta IA (perfil basal) |
| **`b71`** | Presente | 130 | 133.5 | 94.8 | 38.8 | 58.3 | 0.792 | Apto / Limpio | **67.0%** | Alerta Positiva IA (revisión clínica) |
| **`b72`** | Presente | 148 | 148.6 | 85.1 | 63.5 | 26.3 | 0.865 | Apto / Limpio | **18.3%** | Sin Alerta IA (perfil basal) |
| **`b73`** | Presente | 146 | 170.0 | 118.3 | 51.7 | 85.8 | 0.178 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b74`** | Presente | 146 | 146.0 | 95.8 | 50.2 | 13.3 | 0.937 | Apto / Limpio | **13.3%** | Sin Alerta IA (perfil basal) |
| **`b75`** | Presente | 164 | 164.9 | 89.2 | 75.8 | 24.6 | 0.969 | Apto / Limpio | **91.8%** | Alerta Positiva IA (revisión clínica) |
| **`b76`** | Presente | 116 | 143.0 | 76.7 | 66.3 | 110.2 | 0.234 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b77`** | Presente | 132 | 137.9 | 94.0 | 43.9 | 56.5 | 0.642 | Marginal / Precaución | **66.8%** | Precaución — bSQI marginal (sin veredicto autónomo) |
| **`b78`** | Presente | 139 | 148.1 | 83.8 | 64.3 | 85.2 | 0.320 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b79`** | Presente | 136 | 138.1 | 95.5 | 42.5 | 45.3 | 0.782 | Apto / Limpio | **23.1%** | Sin Alerta IA (perfil basal) |
| **`b80`** | Presente | 138 | 143.6 | 86.2 | 57.4 | 83.0 | 0.444 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b81`** | Presente | 138 | 139.6 | 83.0 | 56.6 | 18.9 | 0.871 | Apto / Limpio | **16.3%** | Sin Alerta IA (perfil basal) |
| **`b82`** | Presente | 140 | 141.8 | 77.9 | 63.9 | 55.9 | 0.616 | Marginal / Precaución | **76.9%** | Precaución — bSQI marginal (sin veredicto autónomo) |
| **`b83`** | Presente | 137 | 137.8 | 85.2 | 52.7 | 37.8 | 0.933 | Apto / Limpio | **13.1%** | Sin Alerta IA (perfil basal) |
| **`b84`** | Presente | 153 | 152.9 | 91.8 | 61.1 | 14.8 | 0.835 | Apto / Limpio | **14.9%** | Sin Alerta IA (perfil basal) |
| **`b85`** | Presente | 142 | 163.0 | 113.2 | 49.8 | 68.7 | 0.432 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b86`** | Presente | 127 | 126.5 | 75.4 | 51.1 | 8.4 | 0.984 | Apto / Limpio | **82.7%** | Alerta Positiva IA (revisión clínica) |
| **`b87`** | Presente | 142 | 142.0 | 91.9 | 50.2 | 15.3 | 0.837 | Apto / Limpio | **17.9%** | Sin Alerta IA (perfil basal) |
| **`b88`** | Presente | 165 | 165.2 | 91.3 | 73.9 | 12.8 | 0.978 | Apto / Limpio | **88.5%** | Alerta Positiva IA (revisión clínica) |
| **`b89`** | Presente | 142 | 143.7 | 98.7 | 45.0 | 37.9 | 0.779 | Apto / Limpio | **24.7%** | Sin Alerta IA (perfil basal) |
| **`b90`** | Presente | 165 | 165.5 | 93.6 | 71.9 | 14.4 | 0.994 | Apto / Limpio | **90.5%** | Alerta Positiva IA (revisión clínica) |
| **`b91`** | Presente | 146 | 154.4 | 81.2 | 73.2 | 79.9 | 0.260 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b92`** | Presente | 133 | 137.7 | 72.8 | 64.9 | 64.7 | 0.669 | Marginal / Precaución | **46.6%** | Precaución — bSQI marginal (sin veredicto autónomo) |
| **`b93`** | Presente | 132 | 134.2 | 77.5 | 56.7 | 48.6 | 0.690 | Marginal / Precaución | **59.5%** | Precaución — bSQI marginal (sin veredicto autónomo) |
| **`b94`** | Presente | 170 | 170.0 | 93.2 | 76.8 | 5.2 | 1.000 | Apto / Limpio | **89.2%** | Alerta Positiva IA (revisión clínica) |
| **`b95`** | Presente | 128 | 131.8 | 79.4 | 52.4 | 29.1 | 0.952 | Apto / Limpio | **25.1%** | Sin Alerta IA (perfil basal) |
| **`b96`** | Presente | 138 | 153.3 | 87.5 | 65.8 | 95.3 | 0.182 | Rechazado por ruido | — (Bloqueado) | Señal No Concluyente (sin veredicto) |
| **`b97`** | Presente | 132 | 132.9 | 84.4 | 48.5 | 35.1 | 0.919 | Apto / Limpio | **15.6%** | Sin Alerta IA (perfil basal) |
| **`b98`** | Presente | 133 | 140.3 | 76.6 | 63.7 | 47.8 | 0.727 | Marginal / Precaución | **60.9%** | Precaución — bSQI marginal (sin veredicto autónomo) |
| **`b99`** | Presente | 168 | 168.6 | 94.2 | 74.4 | 12.3 | 0.982 | Apto / Limpio | **88.6%** | Alerta Positiva IA (revisión clínica) |
| **`b100`** | Ausente en disco | — | — | — | — | — | — | Ausente en disco | — | No evaluable (ausente en disco) |

---

*Estudio de factibilidad operativa generado automáticamente por `src/procesar_set_b.py` (CinC 2013 Set-B, cohorte ciega no etiquetada — sin validación circular).*  
