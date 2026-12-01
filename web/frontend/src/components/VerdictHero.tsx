import React, { useRef, useState } from 'react';
import { ChevronDown, ChevronUp, ShieldCheck } from 'lucide-react';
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
  const [oofOpen, setOofOpen] = useState<boolean>(false);

  const summary = analysis.summary;
  const verdictRaw = analysis.verdict;
  const repWin = analysis.representative_window;
  const oof = analysis.oof_audit;

  const animProbPct = useAnimatedNumber(evaluated.probPatologia * 100, 460);
  const animBpmFetal = useAnimatedNumber(safeNumber(summary?.bpm_fetal, 0), 460);
  const animBpmMat = useAnimatedNumber(safeNumber(summary?.bpm_materno, 0), 460);
  const animSdnn = useAnimatedNumber(safeNumber(summary?.sdnn_ms, 0), 460);
  const animRmssd = useAnimatedNumber(safeNumber(summary?.rmssd_ms, 0), 460);
  const animEctopic = useAnimatedNumber(safeNumber(summary?.ectopic_ratio_pct, 0), 460);
  const animBsqiPct = useAnimatedNumber(evaluated.bsqi * 100, 460);

  const validWins = safeNumber(summary?.num_ventanas_validas, 0);
  const totalWins = safeNumber(summary?.num_ventanas_totales, 0);
  const repBeats = safeNumber(summary?.num_latidos_ventana_rep, 0);

  const lowerBorderZone = Math.max(0, threshold - 0.1);
  const normalWidthPct = lowerBorderZone * 100;
  const borderWidthPct = (threshold - lowerBorderZone) * 100;
  const alertWidthPct = Math.max(0, (1 - threshold) * 100);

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

  const noiseQualifier = evaluated.bloqueadoPorSqi ? ' · retenido' : '';

  return (
    <section
      className="clinical-sheet verdict-sheet"
      aria-label="Síntesis clínica y signos vitales"
    >
      {/* Semantic Top Accent Stripe */}
      <div className={`verdict-sheet-top-bar ${evaluated.estado}`} />

      <div className="verdict-sheet-body">
        {/* Top Metadata Breadcrumb + Optional OOF LOPO Progressive Disclosure */}
        <div className="record-eyebrow">
          <div className="record-eyebrow-meta">
            <span className="sample-badge">{analysis.sample_name}</span>
            <span>{analysis.source}</span>
            <span className="eyebrow-sep">·</span>
            <span className="mono">{formatDuration(analysis.duration_s)}</span>
            <span className="eyebrow-sep">·</span>
            <span className="mono">{safeNumber(analysis.fs, 1000).toFixed(0)} Hz</span>
            {repWin && (
              <>
                <span className="eyebrow-sep">·</span>
                <span>
                  Ventana rep. <span className="mono">#{repWin.ventana}</span> (
                  <span className="mono">
                    {safeNumber(repWin.inicio_s, 0).toFixed(0)}–
                    {safeNumber(repWin.fin_s, 60).toFixed(0)} s
                  </span>
                  )
                </span>
              </>
            )}
          </div>

          {oof?.available && (
            <button
              type="button"
              className="oof-disclosure-btn"
              onClick={() => setOofOpen((prev) => !prev)}
              aria-expanded={oofOpen}
              title="Mostrar u ocultar validación ciega Out-Of-Fold (Nested LOPO)"
            >
              <ShieldCheck size={13.5} strokeWidth={1.7} />
              <span>
                Auditoría LOPO:{' '}
                <strong className="mono">
                  {oof.prob_oof_lopo !== null && oof.prob_oof_lopo !== undefined
                    ? formatPct(oof.prob_oof_lopo, 1)
                    : 'N/D'}
                </strong>
              </span>
              {oofOpen ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
            </button>
          )}
        </div>

        {/* Main Verdict Split: Narrative Diagnosis (Left) + Probability Gauge (Right) */}
        <div className="verdict-editorial-grid">
          <div>
            <div className={`verdict-status-badge ${evaluated.estado}`}>
              <span className="verdict-kicker-dot" />
              <span>{evaluated.kicker}</span>
            </div>

            <h1 className="verdict-headline">{evaluated.titulo}</h1>

            <p className="verdict-prose">{evaluated.resumenClinico}</p>

            {!evaluated.bloqueadoPorSqi && validWins > 1 && (
              <div className="verdict-meta-actions">
                <span style={{ fontSize: '0.77rem', color: 'var(--ink-tertiary)' }}>
                  Agregación multiventana ({validWins} ventanas válidas):{' '}
                  <span className="mono" style={{ color: 'var(--ink-secondary)' }}>
                    0.65 × Media_SQI ({formatPct(verdictRaw.prob_media_ponderada, 1)}) + 0.35 × P75 (
                    {formatPct(verdictRaw.prob_p75, 1)})
                  </span>
                </span>
              </div>
            )}
          </div>

          {/* Soft Pastel-Blue Instrument Probability Scale */}
          <div className="prob-scale-block">
            <div className="prob-readout-row">
              <div>
                <div
                  style={{
                    fontSize: '0.72rem',
                    fontWeight: 600,
                    color: 'var(--blue-deep)',
                    textTransform: 'uppercase',
                    letterSpacing: '0.05em',
                  }}
                >
                  {evaluated.bloqueadoPorSqi
                    ? 'Probabilidad Retenida (H-11)'
                    : 'Probabilidad de Arritmia'}
                </div>
                <div style={{ fontSize: '0.76rem', color: 'var(--ink-secondary)', marginTop: 2 }}>
                  {evaluated.bloqueadoPorSqi
                    ? 'Veredicto suspendido por ruido (bSQI < 45%)'
                    : `Punto de corte ${formatPct(threshold, 1)} · arrastre para calibrar`}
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
                    background: 'rgba(38, 115, 85, 0.28)',
                  }}
                />
                <div
                  className="prob-zone-seg"
                  style={{
                    width: `${borderWidthPct}%`,
                    background: 'rgba(173, 104, 23, 0.34)',
                  }}
                />
                <div
                  className="prob-zone-seg"
                  style={{
                    width: `${alertWidthPct}%`,
                    background: 'rgba(190, 70, 70, 0.28)',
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
                  style={{
                    left: `${Math.min(100, Math.max(0, evaluated.probPatologia * 100))}%`,
                  }}
                  aria-hidden="true"
                >
                  <div className="prob-needle-stem" />
                </div>
              )}
            </div>

            <div className="prob-scale-ticks">
              <span>0% Control</span>
              <span>Límite ({formatPct(lowerBorderZone, 0)})</span>
              <span>100% Arritmia</span>
            </div>
          </div>
        </div>

        {/* Collapsible Out-Of-Fold (Nested LOPO) Transparency Drawer */}
        {oof?.available && oofOpen && (
          <aside className="oof-editorial-note" aria-label="Auditoría ciega Out-Of-Fold">
            <div>
              <span className="oof-note-label">
                Validación Ciega Out-Of-Fold (Nested LOPO · {oof.registro ?? analysis.record_id})
              </span>
              <div style={{ fontSize: '0.76rem', color: 'var(--ink-secondary)', marginTop: 2 }}>
                El modelo en producción es Full-Fit (24 pacientes NIFEA); este resultado proviene de
                un pliegue que nunca vio a{' '}
                <span className="mono">{oof.registro ?? analysis.record_id}</span> en entrenamiento.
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
      </div>

      {/* Integrated 4-Column Pastel Blue Vital Signs Band (Miller's Law) */}
      <div className="vitals-ribbon" role="region" aria-label="Resumen de signos vitales fetales">
        <div className="vital-cell">
          <span className="vital-label">Frecuencia Cardíaca Fetal{noiseQualifier}</span>
          <div className="vital-value-row">
            <span className="vital-number">
              {animBpmFetal > 0 ? animBpmFetal.toFixed(1) : '—'}
            </span>
            <span className="vital-unit">bpm</span>
          </div>
          <span className="vital-sub">
            Referencia materna:{' '}
            <span className="mono">
              {animBpmMat > 0 ? `${animBpmMat.toFixed(0)} bpm` : 'N/D'}
            </span>
          </span>
        </div>

        <div className="vital-cell">
          <span className="vital-label">Variabilidad del Ritmo (SDNN){noiseQualifier}</span>
          <div className="vital-value-row">
            <span className="vital-number">{animSdnn > 0 ? animSdnn.toFixed(1) : '—'}</span>
            <span className="vital-unit">ms</span>
          </div>
          <span className="vital-sub">
            RMSSD corto plazo: <span className="mono">{animRmssd.toFixed(1)} ms</span>
          </span>
        </div>

        <div className="vital-cell">
          <span className="vital-label">Irregularidad / Ectopia{noiseQualifier}</span>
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
          <span className="vital-sub">Saltos abruptos entre latidos RR</span>
        </div>

        <div className="vital-cell">
          <span className="vital-label">Calidad y Cobertura (bSQI)</span>
          <div className="vital-value-row">
            <span className="vital-number">{animBsqiPct.toFixed(1)}</span>
            <span className="vital-unit">%</span>
            <span
              className="mono"
              style={{
                marginLeft: 'auto',
                fontSize: '0.76rem',
                color: 'var(--blue-deep)',
                background: 'var(--blue-soft)',
                padding: '0.1rem 0.5rem',
                borderRadius: 999,
              }}
            >
              {validWins}/{totalWins} vent.
            </span>
          </div>
          <span className="vital-sub">
            {evaluated.nivelCalidad === 'optimo'
              ? `Señal óptima · ${repBeats} latidos rep.`
              : evaluated.nivelCalidad === 'marginal_precaucion'
                ? `Calidad moderada · ${repBeats} latidos rep.`
                : 'Ruido severo (< 45% · bloqueo H-11)'}
          </span>
        </div>
      </div>
    </section>
  );
};
