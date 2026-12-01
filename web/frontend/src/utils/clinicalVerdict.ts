import type { BsqiThresholds, ClinicalState, QualityLevel } from '../types/api';

export interface EvaluatedVerdict {
  estado: ClinicalState;
  nivelCalidad: QualityLevel;
  kicker: string;
  titulo: string;
  resumenClinico: string;
  advertenciaCalidad: string | null;
  bloqueadoPorSqi: boolean;
  esArritmia: number | null;
  bsqi: number;
  probPatologia: number;
  umbralClinico: number;
}

const DEFAULT_BSQI_THRESHOLDS: BsqiThresholds = {
  block: 0.45,
  optimal: 0.75,
};

export function safeNumber(val: unknown, fallback = 0): number {
  const num = typeof val === 'number' ? val : Number(val);
  return Number.isFinite(num) ? num : fallback;
}

export function formatPct(ratio: unknown, decimals = 1): string {
  const val = safeNumber(ratio, 0) * 100;
  return `${val.toFixed(decimals)}%`;
}

export function formatFixed(val: unknown, decimals = 1, fallback = '—'): string {
  if (val === null || val === undefined) return fallback;
  const num = Number(val);
  if (!Number.isFinite(num)) return fallback;
  return num.toFixed(decimals);
}

export function formatDuration(seconds: unknown): string {
  const s = safeNumber(seconds, 0);
  if (s <= 0) return '0 s';
  if (s < 90) return `${s.toFixed(1)} s`;
  const mins = s / 60;
  return `${s.toFixed(0)} s (${mins.toFixed(1)} min)`;
}

export function classifyBsqiQuality(
  bsqi: number,
  thresholds: BsqiThresholds = DEFAULT_BSQI_THRESHOLDS
): QualityLevel {
  if (bsqi < thresholds.block) return 'rechazado_ruido';
  if (bsqi < thresholds.optimal) return 'marginal_precaucion';
  return 'optimo';
}

export function getBsqiBadgeLabel(nivel: QualityLevel): string {
  if (nivel === 'rechazado_ruido') return 'Guardia H-11 · Ruido';
  if (nivel === 'marginal_precaucion') return 'Calidad Moderada';
  return 'Calidad Óptima';
}

/**
 * Recalcula el veredicto clínico en 0 ms en el cliente al deslizar el umbral clínico,
 * respetando estrictamente la guardia dura H-11 (bSQI < 0.45) y las tres bandas de decisión:
 * - prob < umbral - 0.10 -> normal
 * - umbral - 0.10 <= prob < umbral -> limite
 * - prob >= umbral -> alerta
 */
export function evaluateClientVerdict(params: {
  probPatologia: number;
  umbralClinico: number;
  bsqi: number;
  thresholds?: BsqiThresholds;
}): EvaluatedVerdict {
  const thresholds = params.thresholds ?? DEFAULT_BSQI_THRESHOLDS;
  const bsqi = Math.max(0, Math.min(1, safeNumber(params.bsqi, 0)));
  const prob = Math.max(0, Math.min(1, safeNumber(params.probPatologia, 0)));
  const umbral = Math.max(0.05, Math.min(0.95, safeNumber(params.umbralClinico, 0.4138)));

  const nivelCalidad = classifyBsqiQuality(bsqi, thresholds);

  // Guardia dura H-11: bSQI < 0.45 retiene cualquier clasificación categórica
  if (nivelCalidad === 'rechazado_ruido') {
    return {
      estado: 'no_concluyente',
      nivelCalidad,
      kicker: 'GUARDIA BIOELÉCTRICA H-11 · CLASIFICACIÓN RETENIDA',
      titulo: 'Señal No Concluyente — Reposicionar Electrodos',
      resumenClinico: `La calidad bioeléctrica abdominal (bSQI ${formatPct(bsqi, 1)} < ${(thresholds.block * 100).toFixed(0)}%) es insuficiente para emitir un veredicto automático confiable. Se bloquea la inferencia categórica para evitar falsas alarmas por artefactos electromiográficos o pérdida de contacto; verifique el gel conductor y reposicione las derivaciones.`,
      advertenciaCalidad: `Relación señal-ruido insuficiente (bSQI = ${formatPct(bsqi, 1)} < ${(thresholds.block * 100).toFixed(0)}%). Diagnóstico automático retenido.`,
      bloqueadoPorSqi: true,
      esArritmia: null,
      bsqi,
      probPatologia: prob,
      umbralClinico: umbral,
    };
  }

  const advertenciaModerada =
    nivelCalidad === 'marginal_precaucion'
      ? `Calidad bioeléctrica moderada (${(thresholds.block * 100).toFixed(0)}% ≤ bSQI < ${(thresholds.optimal * 100).toFixed(0)}% — actual ${formatPct(bsqi, 1)}): se habilita la evaluación asistida, recomendándose interpretar los intervalos fHRV con cautela clínica.`
      : null;

  const sufijoCalidad =
    nivelCalidad === 'marginal_precaucion'
      ? `Calidad moderada bajo precaución (bSQI ${formatPct(bsqi, 1)}).`
      : `Aislamiento bioeléctrico óptimo (bSQI ${formatPct(bsqi, 1)}).`;

  const limiteInferior = Math.max(0, umbral - 0.10);

  if (prob < limiteInferior) {
    return {
      estado: 'normal',
      nivelCalidad,
      kicker: 'EVALUACIÓN CLÍNICA ASISTIDA · RITMO FISIOLÓGICO',
      titulo: 'Ritmo Fetal Normal (Control)',
      resumenClinico: `Probabilidad estimada de arritmia de ${formatPct(prob, 1)}, claramente por debajo del umbral clínico activo (${formatPct(umbral, 1)}) y de la franja de observación (${formatPct(limiteInferior, 1)}). Certeza de normalidad fisiológica: ${formatPct(1 - prob, 1)}. ${sufijoCalidad}`,
      advertenciaCalidad: advertenciaModerada,
      bloqueadoPorSqi: false,
      esArritmia: 0,
      bsqi,
      probPatologia: prob,
      umbralClinico: umbral,
    };
  }

  if (prob < umbral) {
    return {
      estado: 'limite',
      nivelCalidad,
      kicker: 'EVALUACIÓN CLÍNICA ASISTIDA · VIGILANCIA RECOMENDADA',
      titulo: 'Observación Clínica (Zona Límite)',
      resumenClinico: `Probabilidad estimada de arritmia de ${formatPct(prob, 1)}, situada dentro del margen de vigilancia previa al punto de corte clínico (${formatPct(limiteInferior, 1)} – ${formatPct(umbral, 1)}). Se sugiere seguimiento del tacograma RR y correlación ecocardiográfica si persiste irregularidad. ${sufijoCalidad}`,
      advertenciaCalidad: advertenciaModerada,
      bloqueadoPorSqi: false,
      esArritmia: 0,
      bsqi,
      probPatologia: prob,
      umbralClinico: umbral,
    };
  }

  return {
    estado: 'alerta',
    nivelCalidad,
    kicker: 'EVALUACIÓN CLÍNICA ASISTIDA · HALLAZGO PATOLÓGICO',
    titulo: 'Patología / Arritmia Fetal',
    resumenClinico: `Probabilidad agregada de arritmia de ${formatPct(prob, 1)}, superando el umbral clínico calibrado (${formatPct(umbral, 1)}). Los biomarcadores de variabilidad latido a latido e irregularidad ectópica sugieren alteración del ritmo fetal; se recomienda valoración cardiológica perinatal prioritaria. ${sufijoCalidad}`,
    advertenciaCalidad: advertenciaModerada,
    bloqueadoPorSqi: false,
    esArritmia: 1,
    bsqi,
    probPatologia: prob,
    umbralClinico: umbral,
  };
}
