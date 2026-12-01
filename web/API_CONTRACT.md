# Contrato de Integración: CardioFetal Web (FastAPI + Editorial Clinical UI)

## Regla de Oro de Inmutabilidad
- **PROHIBIDO modificar** `c:\Users\santi\Desktop\deteccion de aritmias\app.py`, `c:\Users\santi\Desktop\deteccion de aritmias\DACF\app.py` ni ningún archivo dentro de `DACF/src/` o `DACF/models/`.
- Todo el nuevo sistema vive en `DACF/web/`, con lanzador en `DACF/run_web.py`, dependencias en `DACF/requirements-web.txt` y contenedor cloud en `DACF/Dockerfile`.

## Endpoints REST (`http://127.0.0.1:8000`)

### 1. `GET /api/health`
```json
{
  "status": "ok",
  "model_loaded": true,
  "shap_available": true,
  "default_threshold": 0.4138,
  "bsqi_thresholds": { "block": 0.45, "optimal": 0.75 },
  "feature_count": 26
}
```

### 2. `GET /api/catalog`
```json
{
  "default_threshold": 0.4138,
  "bsqi_thresholds": { "block": 0.45, "optimal": 0.75 },
  "datasets": {
    "nifea": {
      "id": "nifea",
      "label": "Cohorte Clínica NIFEA",
      "short_label": "NIFEA Clínica",
      "description": "24 grabaciones clínicas reales verificadas (12 controles sanos, 12 arritmias fetales)",
      "records": [
        { "id": "NR_01", "group": "control", "group_label": "Control Sano", "local": true },
        { "id": "ARR_01", "group": "arrhythmia", "group_label": "Arritmia Clínica", "local": true }
      ]
    },
    "cinc_a": {
      "id": "cinc_a",
      "label": "PhysioNet CinC 2013 · Set-A",
      "short_label": "CinC Set-A",
      "description": "75 registros abdominales multicanal (a01 – a75)",
      "records": [
        { "id": "a01", "group": "cinc_a", "group_label": "Set-A", "local": true }
      ]
    },
    "cinc_b": {
      "id": "cinc_b",
      "label": "PhysioNet CinC 2013 · Set-B",
      "short_label": "CinC Set-B",
      "description": "100 registros de validación clínica (b01 – b100)",
      "records": [
        { "id": "b01", "group": "cinc_b", "group_label": "Set-B", "local": true }
      ]
    }
  }
}
```

### 3. `POST /api/analyze/preset`
Body JSON:
```json
{
  "dataset": "nifea",
  "record_id": "ARR_02",
  "threshold": 0.4138
}
```
Retorna `AnalysisResponse`.

### 4. `POST /api/analyze/upload`
`multipart/form-data`:
- `files`: `List[UploadFile]` (un `.csv`, o par `.dat` + `.hea`)
- `fs`: `float` opcional (default `1000.0`, aplicable a CSV)
- `threshold`: `float` opcional

Retorna `AnalysisResponse`.

### 5. Esquema `AnalysisResponse`
```json
{
  "analysis_id": "string_hash",
  "sample_name": "NIFEA DB · ARR_02",
  "dataset": "nifea",
  "record_id": "ARR_02",
  "source": "Disco Local",
  "fs": 1000.0,
  "duration_s": 312.0,
  "error": null,
  "verdict": {
    "estado": "normal | limite | alerta | no_concluyente",
    "nivel_calidad": "optimo | marginal_precaucion | rechazado_ruido",
    "titulo": "Patología / Arritmia Fetal",
    "detalle": "Texto clínico explicativo",
    "advertencia_calidad": null,
    "bloqueado_por_sqi": false,
    "es_arritmia": 1,
    "prob_patologia": 0.842,
    "prob_media_ponderada": 0.821,
    "prob_p75": 0.881,
    "umbral_clinico": 0.4138,
    "default_threshold": 0.4138,
    "bsqi": 0.891
  },
  "summary": {
    "bpm_fetal": 154.3,
    "bpm_materno": 82.4,
    "sdnn_ms": 48.2,
    "rmssd_ms": 39.1,
    "ectopic_ratio_pct": 14.6,
    "bsqi": 0.891,
    "num_ventanas_validas": 9,
    "num_ventanas_totales": 10,
    "num_latidos_ventana_rep": 148
  },
  "oof_audit": {
    "available": true,
    "registro": "ARR_02",
    "prob_oof_lopo": 0.812,
    "pred_oof_lopo": 1,
    "umbral_lopo_fold": 0.46,
    "prob_oof_sgkf": 0.795,
    "target_real": 1,
    "n_ventanas_oof": 9
  },
  "representative_window": {
    "ventana": 4,
    "inicio_s": 90.0,
    "fin_s": 150.0,
    "duracion_s": 60.0,
    "bsqi": 0.94,
    "prob": 0.86
  },
  "waveforms": {
    "t_offset_s": 90.0,
    "duration_s": 60.0,
    "original_fs": 1000.0,
    "effective_points": 6000,
    "t": [90.0, 90.01],
    "abdominal_ch1": [0.12, -0.04],
    "fecg_isolated": [0.05, 1.84],
    "fqrs_peaks_t": [90.412],
    "fqrs_peaks_val": [1.84],
    "mqrs_peaks_t": [90.215]
  },
  "fhrv": {
    "rr_ms": [389.0, 392.0],
    "poincare_x": [389.0],
    "poincare_y": [392.0],
    "sd1_ms": 27.6,
    "sd2_ms": 62.4,
    "rr_mean_ms": 390.5
  },
  "windows": [
    {
      "ventana": 1,
      "inicio_s": 0.0,
      "fin_s": 60.0,
      "duracion_s": 60.0,
      "SQI": 0.88,
      "Prob": 0.81,
      "BPM_mean": 152.1,
      "BPM_Materno": 81.9,
      "SDNN": 45.0,
      "Ectopic_Beat_Ratio": 12.4,
      "num_latidos_validos": 145,
      "valida": true
    }
  ],
  "biomarkers": [
    {
      "key": "SDNN",
      "label": "SDNN (Variabilidad Global)",
      "group": "Dominio Temporal",
      "unit": "ms",
      "value": 48.2
    }
  ],
  "shap_meta": {
    "eligible": true,
    "ventana": 5,
    "inicio_s": 120.0,
    "fin_s": 180.0,
    "bsqi": 0.91,
    "prob_ventana": 0.845
  }
}
```

### 6. `GET /api/shap/{analysis_id}`
Carga diferida (lazy) de SHAP sobre el ensamble completo (H-07), respetando el bloqueo H-11 si `bsqi < 0.45`:
```json
{
  "analysis_id": "string_hash",
  "blocked_by_sqi": false,
  "reason": null,
  "base_value": 0.492,
  "prob_shap": 0.845,
  "sum_contributions": 0.353,
  "ventana_info": {
    "ventana": 5,
    "inicio_s": 120.0,
    "fin_s": 180.0,
    "bsqi": 0.91,
    "prob": 0.845
  },
  "contributions": [
    {
      "feature": "Ectopic_Beat_Ratio",
      "label": "Índice de Ectopia",
      "unit": "%",
      "raw_value": 14.6,
      "shap_value": 0.194
    }
  ]
}
```
