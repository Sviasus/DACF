import React, { useRef } from 'react';
import type { AnalysisResponse } from '../types/api';
import {
  type EvaluatedVerdict,
  formatDuration,
  formatPct,
  safeNumber,
} from '../utils/clinicalVerdict';
import { useAnimatedNumber } from '../hooks/useAnimatedNumber';

interface VerdictHeroProps {
  analysis: AnalysisResponse;
  evaluated: EvaluatedVerdict;
  threshold: number;
  onChangeThreshold: (nextThreshold: number) => void;
}

export const VerdictHero: React.FC<VerdictHeroProps> = ({
  analysis,
  evaluated,
  threshold,
  onChangeThreshold,
}) => {
  const scaleTrackRef = useRef<HTMLDivElement>(null);

  const summary = analysis.summary;
  const verdictRaw = analysis.verdict;
  const repWin = analysis.representative_window;
  const oof = analysis.oof_audit;

  // Smooth spring/quintic animated numbers on patient transitions
  const animProbPct = useAnimatedNumber(evaluated.probPatologia * 100, 480);
  const animBpmFetal = useAnimatedNumber(safeNumber(summary?.bpm_fetal, 0), 480);
  const animBpmMat = useAnimatedNumber(safeNumber(summary?.bpm_materno, 0), 480);
  const animSdnn = useAnimatedNumber(safeNumber(summary?.sdnn_ms, 0), 480);
  const animRmssd = useAnimatedNumber(safeNumber(summary?.rmssd_ms, 0), 480);
  const animEctopic = useAnimatedNumber(safeNumber(summary?.ectopic_ratio_pct, 0), 480);
  const animBsqiPct = useAnimatedNumber(evaluated.bsqi * 100, 480);

  const validWins = safeNumber(summary?.num_ventanas_validas, 0);
  const totalWins = safeNumber(summary?.num_ventanas_totales, 0);
  const repBeats = safeNumber(summary?.num_latidos_ventana_rep, 0);

  const lowerBorderZone = Math.max(0, threshold - 0.10);
  const normalWidthPct = lowerBorderZone * 100;
  const borderWidthPct = (threshold - lowerBorderZone) * 100;
  const alertWidthPct = Math.max(0, (1 - threshold) * 100);

  // Interactive pointer dragging directly on the threshold needle
  const updateThresholdFromClientX = (clientX: number) => {
    const el = scaleTrackRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const ratio = (clientX - rect.left) / rect.width;
    const clamped = Math.min(0.8, Math.max(0.2, Math.round(ratio * 200) / 200));
    onChangeThreshold(clamped);
  };

  const handleThresholdPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    updateThresholdFromClientX(e.clientX);
  };

  const handleThresholdPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
    updateThresholdFromClientX(e.clientX);
  };

  const noiseQualifier = evaluated.bloqueadoPorSqi ? ' · no concluyente' : '';

  return (
    <section className="verdict-section editorial-container" aria-label="Síntesis diagnóstica">
      {/* Metadata Eyebrow */}
      <div className="record-eyebrow">
        <span className="mono" style={{ color: 'var(--ink-primary)', fontWeight: 500 }}>
          {analysis.sample_name}
        </span>
        <span className="eyebrow-sep">/</span>
        <span>{analysis.source}</span>
        <span className="eyebrow-sep">/</span>
        <span className="mono">{formatDuration(analysis.duration_s)}</span>
        <span className="eyebrow-sep">/</span>
        <span className="mono">{safeNumber(analysis.fs, 1000).toFixed(0)} Hz</span>
        {repWin && (
          <>
            <span className="eyebrow-sep">/</span>
            <span>
              Ventana representativa <span className="mono">#{repWin.ventana}</span> (
              <span className="mono">
                {safeNumber(repWin.inicio_s, 0).toFixed(0)}–
                {safeNumber(repWin.fin_s, 60).toFixed(0)} s
              </span>
              )
            </span>
          </>
        )}
      </div>

      {/* Main Verdict Headline + Linear Instrument Scale */}
      <div className="verdict-editorial-grid">
        <div>
          <div className={`verdict-kicker ${evaluated.estado}`}>
            <span className="verdict-kicker-dot" />
            <span>{evaluated.kicker}</span>
          </div>

          <h1 className="verdict-headline">{evaluated.titulo}</h1>

          <p className="verdict-prose">{evaluated.resumenClinico}</p>

          {!evaluated.bloqueadoPorSqi && validWins > 1 && (
            <p
              style={{
                margin: '0.65rem 0 0 0',
                fontSize: '0.78rem',
                color: 'var(--ink-tertiary)',
              }}
            >
              Agregación multiventana ({validWins} ventanas válidas de 60 s):{' '}
              <span className="mono">
                0.65 × Media_SQI ({formatPct(verdictRaw.prob_media_ponderada, 1)}) + 0.35 × P75 (
                {formatPct(verdictRaw.prob_p75, 1)})
              </span>
              .
            </p>
          )}
        </div>

        {/* Right: Precision Linear Probability & Threshold Scale */}
        <div className="prob-scale-block">
          <div className="prob-readout-row">
            <div>
              <div
                style={{
                  fontSize: '0.74rem',
                  fontWeight: 500,
                  color: 'var(--ink-tertiary)',
                  textTransform: 'uppercase',
                  letterSpacing: '0.05em',
                }}
              >
                {evaluated.bloqueadoPorSqi
                  ? 'Índice Retenido por Ruido (H-11)'
                  : 'Probabilidad de Arritmia'}
              </div>
              <div style={{ fontSize: '0.77rem', color: 'var(--ink-secondary)', marginTop: 2 }}>
                {evaluated.bloqueadoPorSqi
                  ? 'Clasificación automática suspendida (bSQI < 45%)'
                  : `Umbral activo ${formatPct(threshold, 1)} · arrastre la marca para calibrar`}
              </div>
            </div>

            <div className={`prob-big-figure ${evaluated.estado}`}>
              {evaluated.bloqueadoPorSqi ? '—' : `${animProbPct.toFixed(1)}%`}
            </div>
          </div>

          <div className="prob-scale-track-wrap">
            <div
              ref={scaleTrackRef}
              className="prob-scale-track"
              style={{ opacity: evaluated.bloqueadoPorSqi ? 0.38 : 1 }}
            >
              <div
                className="prob-zone-seg"
                style={{
                  width: `${normalWidthPct}%`,
                  background: 'rgba(40, 102, 75, 0.24)',
                }}
              />
              <div
                className="prob-zone-seg"
                style={{
                  width: `${borderWidthPct}%`,
                  background: 'rgba(168, 98, 18, 0.30)',
                }}
              />
              <div
                className="prob-zone-seg"
                style={{
                  width: `${alertWidthPct}%`,
                  background: 'rgba(178, 58, 58, 0.26)',
                }}
              />
            </div>

            {/* Draggable Clinical Threshold Marker */}
            <div
              className="prob-threshold-marker"
              style={{ left: `${threshold * 100}%` }}
              onPointerDown={handleThresholdPointerDown}
              onPointerMove={handleThresholdPointerMove}
              title="Arrastre horizontalmente para ajustar el umbral clínico"
              role="slider"
              aria-label="Marcador de umbral clínico"
              aria-valuemin={20}
              aria-valuemax={80}
              aria-valuenow={Math.round(threshold * 100)}
            >
              <div className="prob-threshold-line" />
              <span className="prob-threshold-tag">Corte {formatPct(threshold, 1)}</span>
            </div>

            {/* Patient Probability Needle */}
            {!evaluated.bloqueadoPorSqi && (
              <div
                className="prob-needle"
                style={{ left: `${Math.min(100, Math.max(0, evaluated.probPatologia * 100))}%` }}
                aria-hidden="true"
              >
                <div className="prob-needle-stem" />
              </div>
            )}
          </div>

          <div className="prob-scale-ticks">
            <span>0% Control</span>
            <span>Zona límite ({formatPct(lowerBorderZone, 0)})</span>
            <span>100% Arritmia</span>
          </div>
        </div>
      </div>

      {/* Transparent Out-Of-Fold (Nested LOPO) Editorial Note for NIFEA Patients */}
      {oof?.available && (
        <aside className="oof-editorial-note" aria-label="Auditoría ciega Out-Of-Fold">
          <div>
            <span className="oof-note-label">
              Auditoría Ciega Out-Of-Fold (Nested LOPO · {oof.registro ?? analysis.record_id})
            </span>
            <div style={{ fontSize: '0.76rem', color: 'var(--ink-tertiary)', marginTop: '0.15rem' }}>
              Transparencia metodológica: el modelo en producción es Full-Fit (24 pacientes NIFEA);
              esta métrica proviene de un pliegue que jamás vio a{' '}
              <span className="mono">{oof.registro ?? analysis.record_id}</span> en entrenamiento ni
              calibración.
            </div>
          </div>

          <div className="oof-metrics-inline">
            {oof.prob_oof_lopo !== null && oof.prob_oof_lopo !== undefined && (
              <span>
                P(LOPO):{' '}
                <strong className="mono" style={{ color: 'var(--ink-primary)' }}>
                  {formatPct(oof.prob_oof_lopo, 1)}
                </strong>
              </span>
            )}
            {oof.pred_oof_lopo !== null && oof.pred_oof_lopo !== undefined && (
              <span>
                Veredicto OOF:{' '}
                <strong style={{ color: 'var(--ink-primary)' }}>
                  {oof.pred_oof_lopo === 1 ? 'Arritmia (1)' : 'Control (0)'}
                </strong>
              </span>
            )}
            {oof.umbral_lopo_fold !== null && oof.umbral_lopo_fold !== undefined && (
              <span>
                Corte pliegue:{' '}
                <span className="mono" style={{ color: 'var(--ink-primary)' }}>
                  {formatPct(oof.umbral_lopo_fold, 1)}
                </span>
              </span>
            )}
            {oof.prob_oof_sgkf !== null && oof.prob_oof_sgkf !== undefined && (
              <span>
                P(SGKF):{' '}
                <span className="mono" style={{ color: 'var(--ink-primary)' }}>
                  {formatPct(oof.prob_oof_sgkf, 1)}
                </span>
              </span>
            )}
          </div>
        </aside>
      )}

      {/* Continuous Horizontal Vital Signs Ribbon (Hairline Divided — Zero Boxes) */}
      <div className="vitals-ribbon" role="region" aria-label="Cinta de signos vitales fetales">
        <div className="vital-cell">
          <span className="vital-label">FC Fetal Media{noiseQualifier}</span>
          <div className="vital-value-row">
            <span className="vital-number">
              {animBpmFetal > 0 ? animBpmFetal.toFixed(1) : '—'}
            </span>
            <span className="vital-unit">bpm</span>
          </div>
          <span className="vital-sub">
            Ref. materna{' '}
            <span className="mono">
              {animBpmMat > 0 ? `${animBpmMat.toFixed(0)} bpm` : 'N/D'}
            </span>
          </span>
        </div>

        <div className="vital-cell">
          <span className="vital-label">Variabilidad Global (SDNN){noiseQualifier}</span>
          <div className="vital-value-row">
            <span className="vital-number">{animSdnn > 0 ? animSdnn.toFixed(1) : '—'}</span>
            <span className="vital-unit">ms</span>
          </div>
          <span className="vital-sub">
            RMSSD corto plazo <span className="mono">{animRmssd.toFixed(1)} ms</span>
          </span>
        </div>

        <div className="vital-cell">
          <span className="vital-label">Índice de Ectopia{noiseQualifier}</span>
          <div className="vital-value-row">
            <span
              className="vital-number"
              style={{
                color:
                  !evaluated.bloqueadoPorSqi && animEctopic >= 10
                    ? 'var(--accent-alerta)'
                    : 'var(--ink-primary)',
              }}
            >
              {animEctopic.toFixed(1)}
            </span>
            <span className="vital-unit">%</span>
          </div>
          <span className="vital-sub">Saltos abruptos del intervalo RR</span>
        </div>

        <div className="vital-cell">
          <span className="vital-label">Calidad Bioeléctrica (bSQI)</span>
          <div className="vital-value-row">
            <span className="vital-number">{animBsqiPct.toFixed(1)}</span>
            <span className="vital-unit">%</span>
          </div>
          <span className="vital-sub">
            {evaluated.nivelCalidad === 'optimo'
              ? 'Óptima (≥ 75%)'
              : evaluated.nivelCalidad === 'marginal_precaucion'
                ? 'Moderada (45% – 75%)'
                : 'Insuficiente (< 45% · H-11)'}
          </span>
        </div>

        <div className="vital-cell">
          <span className="vital-label">Cobertura Multiventana (60 s)</span>
          <div className="vital-value-row">
            <span className="vital-number">
              {validWins} / {totalWins}
            </span>
            <span className="vital-unit">válidas</span>
          </div>
          <span className="vital-sub">
            <span className="mono">{repBeats}</span> complejos fQRS en ventana rep.
          </span>
        </div>
      </div>
    </section>
  );
};
