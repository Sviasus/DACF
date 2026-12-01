export type ClinicalState = 'normal' | 'limite' | 'alerta' | 'no_concluyente';
export type QualityLevel = 'optimo' | 'marginal_precaucion' | 'rechazado_ruido';

export interface BsqiThresholds {
  block: number;
  optimal: number;
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  shap_available: boolean;
  default_threshold: number;
  bsqi_thresholds: BsqiThresholds;
  feature_count: number;
}

export interface CatalogRecord {
  id: string;
  group: string;
  group_label: string;
  local: boolean;
}

export interface CatalogDataset {
  id: string;
  label: string;
  short_label: string;
  description: string;
  records: CatalogRecord[];
}

export interface CatalogResponse {
  default_threshold: number;
  bsqi_thresholds: BsqiThresholds;
  datasets: Record<string, CatalogDataset>;
}

export interface VerdictPayload {
  estado: ClinicalState;
  nivel_calidad: QualityLevel;
  titulo: string;
  detalle: string;
  advertencia_calidad: string | null;
  bloqueado_por_sqi: boolean;
  es_arritmia: number | null;
  prob_patologia: number;
  prob_media_ponderada: number;
  prob_p75: number;
  umbral_clinico: number;
  default_threshold: number;
  bsqi: number;
}

export interface SummaryPayload {
  bpm_fetal: number;
  bpm_materno: number;
  sdnn_ms: number;
  rmssd_ms: number;
  ectopic_ratio_pct: number;
  bsqi: number;
  num_ventanas_validas: number;
  num_ventanas_totales: number;
  num_latidos_ventana_rep: number;
}

export interface OofAuditPayload {
  available: boolean;
  registro?: string;
  prob_oof_lopo?: number | null;
  pred_oof_lopo?: number | null;
  umbral_lopo_fold?: number | null;
  prob_oof_sgkf?: number | null;
  target_real?: number | null;
  n_ventanas_oof?: number | null;
}

export interface RepresentativeWindowPayload {
  ventana: number;
  inicio_s: number;
  fin_s: number;
  duracion_s: number;
  bsqi: number;
  prob: number;
}

export interface WaveformsPayload {
  t_offset_s: number;
  duration_s: number;
  original_fs: number;
  effective_points: number;
  t: number[];
  abdominal_ch1: number[];
  fecg_isolated: number[];
  fqrs_peaks_t: number[];
  fqrs_peaks_val: number[];
  mqrs_peaks_t: number[];
}

export interface FhrvPayload {
  rr_ms: number[];
  poincare_x: number[];
  poincare_y: number[];
  sd1_ms: number;
  sd2_ms: number;
  rr_mean_ms: number;
}

export interface WindowDetailItem {
  ventana: number;
  inicio_s: number;
  fin_s: number;
  duracion_s: number;
  SQI: number;
  Prob: number;
  BPM_mean: number;
  BPM_Materno?: number;
  SDNN: number;
  Ectopic_Beat_Ratio: number;
  num_latidos_validos: number;
  valida: boolean;
}

export interface BiomarkerItem {
  key: string;
  label: string;
  group: string;
  unit: string;
  value: number | null;
}

export interface ShapMetaPayload {
  eligible: boolean;
  ventana?: number;
  inicio_s?: number;
  fin_s?: number;
  bsqi?: number;
  prob_ventana?: number;
}

export interface AnalysisResponse {
  analysis_id: string;
  sample_name: string;
  dataset: string;
  record_id: string;
  source: string;
  fs: number;
  duration_s: number;
  error: string | null;
  verdict: VerdictPayload;
  summary: SummaryPayload;
  oof_audit?: OofAuditPayload | null;
  representative_window?: RepresentativeWindowPayload | null;
  waveforms?: WaveformsPayload | null;
  fhrv?: FhrvPayload | null;
  windows?: WindowDetailItem[];
  biomarkers?: BiomarkerItem[];
  shap_meta?: ShapMetaPayload | null;
}

export interface ShapContribution {
  feature: string;
  label: string;
  unit: string;
  raw_value: number | null;
  shap_value: number;
}

export interface ShapWindowInfo {
  ventana: number;
  inicio_s: number;
  fin_s: number;
  bsqi: number;
  prob: number;
}

export interface ShapResponse {
  analysis_id: string;
  blocked_by_sqi: boolean;
  bloqueado_por_sqi?: boolean;
  reason: string | null;
  base_value: number;
  prob_shap: number;
  sum_contributions: number;
  ventana_info: ShapWindowInfo | null;
  contributions: ShapContribution[];
}
