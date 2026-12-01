import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Search } from 'lucide-react';
import type {
  BiomarkerItem,
  RepresentativeWindowPayload,
  WindowDetailItem,
} from '../types/api';
import { formatFixed, formatPct, safeNumber } from '../utils/clinicalVerdict';

interface WindowsBiomarkersSectionProps {
  windows: WindowDetailItem[];
  biomarkers: BiomarkerItem[];
  representativeWindow?: RepresentativeWindowPayload | null;
  threshold: number;
  bsqiBlockThreshold: number;
}

export const WindowsBiomarkersSection: React.FC<WindowsBiomarkersSectionProps> = ({
  windows,
  biomarkers,
  representativeWindow,
  threshold,
  bsqiBlockThreshold,
}) => {
  const [selectedWinNum, setSelectedWinNum] = useState<number | null>(null);
  const [bmFilter, setBmFilter] = useState<string>('');

  const timelineWrapRef = useRef<HTMLDivElement>(null);
  const timelineCanvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    if (representativeWindow?.ventana) {
      setSelectedWinNum(representativeWindow.ventana);
    } else if (windows.length > 0) {
      setSelectedWinNum(windows[0].ventana);
    } else {
      setSelectedWinNum(null);
    }
  }, [representativeWindow, windows]);

  const activeWindow = useMemo(() => {
    if (windows.length === 0) return null;
    return windows.find((w) => w.ventana === selectedWinNum) ?? windows[0];
  }, [selectedWinNum, windows]);

  // High-DPI Longitudinal Multi-Window Sequence Canvas (Prob & SQI over recording duration)
  useEffect(() => {
    const wrap = timelineWrapRef.current;
    const canvas = timelineCanvasRef.current;
    if (!wrap || !canvas || windows.length === 0) return;

    const draw = () => {
      const dpr = Math.min(2.5, window.devicePixelRatio || 1);
      const w = wrap.clientWidth || 860;
      const h = wrap.clientHeight || 190;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);

      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.save();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const padL = 44;
      const padR = 18;
      const padT = 18;
      const padB = 34;
      const pw = Math.max(80, w - padL - padR);
      const ph = Math.max(60, h - padT - padB);

      const n = windows.length;
      const colW = pw / n;
      const idxToCenterX = (i: number) => padL + colW * (i + 0.5);
      const ratioToY = (r: number) => padT + ph - Math.min(1, Math.max(0, r)) * ph;

      // Subtle horizontal grid (0%, 50%, 100%)
      ctx.strokeStyle = 'rgba(27, 30, 29, 0.075)';
      ctx.lineWidth = 1;
      ctx.font = '400 10px "JetBrains Mono", monospace';
      ctx.fillStyle = '#858B87';
      ctx.textAlign = 'right';

      [0, 0.5, 1].forEach((r) => {
        const gy = ratioToY(r);
        ctx.beginPath();
        ctx.moveTo(padL, gy);
        ctx.lineTo(padL + pw, gy);
        ctx.stroke();
        ctx.fillText(`${Math.round(r * 100)}%`, padL - 8, gy + 3.5);
      });

      // Active Clinical Threshold Line (updates in 0ms as user slides threshold!)
      const thrY = ratioToY(threshold);
      ctx.save();
      ctx.strokeStyle = 'rgba(178, 58, 58, 0.55)';
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.moveTo(padL, thrY);
      ctx.lineTo(padL + pw, thrY);
      ctx.stroke();
      ctx.restore();

      ctx.font = '400 9.5px "JetBrains Mono", monospace';
      ctx.fillStyle = '#B23A3A';
      ctx.textAlign = 'right';
      ctx.fillText(`Corte ${(threshold * 100).toFixed(1)}%`, padL + pw - 4, Math.max(padT + 10, thrY - 5));

      // Draw each window column: subtle SQI background bar + active highlight
      windows.forEach((win, i) => {
        const cx = idxToCenterX(i);
        const sqi = safeNumber(win.SQI, 0);
        const isSelected = activeWindow?.ventana === win.ventana;
        const isRep = representativeWindow?.ventana === win.ventana;

        if (isSelected) {
          ctx.fillStyle = 'rgba(27, 30, 29, 0.048)';
          ctx.fillRect(padL + colW * i + 2, padT - 6, Math.max(8, colW - 4), ph + 12);
        }

        // Subtle SQI vertical bar
        const barW = Math.min(24, Math.max(8, colW * 0.36));
        const sqiY = ratioToY(sqi);
        const sqiH = padT + ph - sqiY;
        ctx.fillStyle =
          sqi < bsqiBlockThreshold
            ? 'rgba(79, 93, 107, 0.16)'
            : 'rgba(40, 102, 75, 0.13)';
        ctx.fillRect(cx - barW / 2, sqiY, barW, sqiH);

        // X-axis label
        ctx.font = isSelected
          ? '500 10px "JetBrains Mono", monospace'
          : '400 9.8px "JetBrains Mono", monospace';
        ctx.fillStyle = isSelected ? '#1B1E1D' : '#858B87';
        ctx.textAlign = 'center';
        const labelTxt =
          n <= 14 ? `${win.inicio_s.toFixed(0)}–${win.fin_s.toFixed(0)}s` : `#${win.ventana}`;
        if (n <= 24 || i % Math.ceil(n / 16) === 0 || isSelected) {
          ctx.fillText(labelTxt, cx, h - 10);
        }

        if (isRep) {
          ctx.font = '500 8.5px "Plus Jakarta Sans", sans-serif';
          ctx.fillStyle = '#7A3B53';
          ctx.fillText('REP', cx, padT - 4);
        }
      });

      // Connect valid windows' P(Arritmia) trajectory
      ctx.strokeStyle = '#1B1E1D';
      ctx.lineWidth = 1.45;
      ctx.beginPath();
      let started = false;
      windows.forEach((win, i) => {
        const sqi = safeNumber(win.SQI, 0);
        const valid = Boolean(win.valida) && sqi >= bsqiBlockThreshold;
        if (!valid) {
          started = false;
          return;
        }
        const cx = idxToCenterX(i);
        const py = ratioToY(safeNumber(win.Prob, 0));
        if (!started) {
          ctx.moveTo(cx, py);
          started = true;
        } else {
          ctx.lineTo(cx, py);
        }
      });
      ctx.stroke();

      // Probability markers per window
      windows.forEach((win, i) => {
        const cx = idxToCenterX(i);
        const sqi = safeNumber(win.SQI, 0);
        const prob = safeNumber(win.Prob, 0);
        const valid = Boolean(win.valida) && sqi >= bsqiBlockThreshold;
        const py = ratioToY(valid ? prob : sqi);
        const isSelected = activeWindow?.ventana === win.ventana;

        ctx.beginPath();
        ctx.arc(cx, py, isSelected ? 5.2 : 3.8, 0, Math.PI * 2);

        if (!valid) {
          ctx.fillStyle = '#FAF8F4';
          ctx.strokeStyle = '#4F5D6B';
          ctx.lineWidth = 1.6;
          ctx.fill();
          ctx.stroke();
        } else {
          let dotColor = '#28664B';
          if (prob >= threshold) dotColor = '#B23A3A';
          else if (prob >= Math.max(0, threshold - 0.1)) dotColor = '#A86212';

          ctx.fillStyle = dotColor;
          ctx.fill();
          if (isSelected) {
            ctx.strokeStyle = '#FAF8F4';
            ctx.lineWidth = 1.75;
            ctx.stroke();
          }
        }
      });

      ctx.restore();
    };

    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(wrap);
    return () => ro.disconnect();
  }, [activeWindow, bsqiBlockThreshold, representativeWindow, threshold, windows]);

  // Group biomarkers cleanly by clinical domain
  const groupedBiomarkers = useMemo(() => {
    const q = bmFilter.trim().toLowerCase();
    const groups = new Map<string, BiomarkerItem[]>();
    for (const bm of biomarkers) {
      if (
        q &&
        !bm.label.toLowerCase().includes(q) &&
        !bm.key.toLowerCase().includes(q) &&
        !bm.group.toLowerCase().includes(q)
      ) {
        continue;
      }
      const gName = bm.group || 'Otros Parámetros';
      const arr = groups.get(gName) ?? [];
      arr.push(bm);
      groups.set(gName, arr);
    }
    return Array.from(groups.entries());
  }, [biomarkers, bmFilter]);

  return (
    <div style={{ animation: 'gentleReveal 0.35s var(--ease-editorial)' }}>
      {/* Part A: 60s Multi-Window Longitudinal Strip */}
      {windows.length > 0 && (
        <div style={{ marginBottom: '2.4rem' }}>
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'flex-end',
              flexWrap: 'wrap',
              gap: '0.8rem',
              marginBottom: '0.75rem',
            }}
          >
            <div>
              <h3 className="pane-title" style={{ fontSize: '1.22rem' }}>
                Secuencia Homogénea Multiventana (60 s · paso 30 s)
              </h3>
              <p className="pane-subtitle" style={{ margin: 0 }}>
                Trayectoria longitudinal de probabilidad de arritmia (puntos) y calidad bSQI (barras
                de fondo) a lo largo de la grabación. Haga clic en una ventana para inspeccionarla.
              </p>
            </div>

            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: '1.1rem',
                fontSize: '0.74rem',
                color: 'var(--ink-secondary)',
              }}
            >
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.38rem' }}>
                <span
                  style={{
                    width: 7,
                    height: 7,
                    borderRadius: '50%',
                    background: 'var(--ink-primary)',
                    display: 'inline-block',
                  }}
                />
                P(Arritmia) ventana
              </span>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.38rem' }}>
                <span
                  style={{
                    width: 8,
                    height: 11,
                    borderRadius: 2,
                    background: 'rgba(40, 102, 75, 0.28)',
                    display: 'inline-block',
                  }}
                />
                Calidad bSQI
              </span>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.38rem' }}>
                <span
                  style={{
                    width: 7,
                    height: 7,
                    borderRadius: '50%',
                    border: '1.5px solid var(--accent-inconclusive)',
                    display: 'inline-block',
                  }}
                />
                Retenida (&lt;45%)
              </span>
            </div>
          </div>

          <div
            ref={timelineWrapRef}
            style={{
              width: '100%',
              height: 192,
              borderTop: '1px solid var(--hairline)',
              borderBottom: '1px solid var(--hairline)',
              background: '#FCFBF8',
              cursor: 'pointer',
            }}
            onClick={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const padL = 44;
              const padR = 18;
              const pw = Math.max(80, rect.width - padL - padR);
              const ratio = (e.clientX - rect.left - padL) / pw;
              if (ratio >= 0 && ratio <= 1 && windows.length > 0) {
                const idx = Math.min(windows.length - 1, Math.max(0, Math.floor(ratio * windows.length)));
                setSelectedWinNum(windows[idx].ventana);
              }
            }}
          >
            <canvas ref={timelineCanvasRef} className="ecg-canvas" />
          </div>

          {/* Selected Window Inline Readout Strip */}
          {activeWindow && (
            <div
              style={{
                display: 'flex',
                flexWrap: 'wrap',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: '0.6rem 1.4rem',
                padding: '0.75rem 0',
                borderBottom: '1px solid var(--hairline)',
                fontSize: '0.8rem',
                color: 'var(--ink-secondary)',
              }}
            >
              <div>
                <strong style={{ color: 'var(--ink-primary)' }}>
                  Ventana #{activeWindow.ventana}
                </strong>{' '}
                <span className="mono">
                  ({activeWindow.inicio_s.toFixed(0)}–{activeWindow.fin_s.toFixed(0)} s)
                </span>
                {representativeWindow?.ventana === activeWindow.ventana && (
                  <span
                    style={{
                      marginLeft: '0.5rem',
                      fontSize: '0.72rem',
                      color: 'var(--trace-fecg)',
                      fontWeight: 500,
                    }}
                  >
                    · Ventana Representativa
                  </span>
                )}
              </div>

              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.5rem 1.35rem' }}>
                <span>
                  Estado:{' '}
                  <strong style={{ color: 'var(--ink-primary)' }}>
                    {activeWindow.valida && safeNumber(activeWindow.SQI) >= bsqiBlockThreshold
                      ? 'Válida'
                      : 'Rechazada por ruido'}
                  </strong>
                </span>
                <span>
                  bSQI:{' '}
                  <strong className="mono" style={{ color: 'var(--ink-primary)' }}>
                    {formatPct(activeWindow.SQI, 1)}
                  </strong>
                </span>
                <span>
                  P(Arritmia):{' '}
                  <strong className="mono" style={{ color: 'var(--ink-primary)' }}>
                    {activeWindow.valida && safeNumber(activeWindow.SQI) >= bsqiBlockThreshold
                      ? formatPct(activeWindow.Prob, 1)
                      : '—'}
                  </strong>
                </span>
                <span>
                  FC Fetal:{' '}
                  <span className="mono" style={{ color: 'var(--ink-primary)' }}>
                    {formatFixed(activeWindow.BPM_mean, 1)} bpm
                  </span>
                </span>
                <span>
                  SDNN:{' '}
                  <span className="mono" style={{ color: 'var(--ink-primary)' }}>
                    {formatFixed(activeWindow.SDNN, 1)} ms
                  </span>
                </span>
                <span>
                  Ectopia:{' '}
                  <span className="mono" style={{ color: 'var(--ink-primary)' }}>
                    {formatFixed(activeWindow.Ectopic_Beat_Ratio, 1)}%
                  </span>
                </span>
                <span>
                  Latidos fQRS:{' '}
                  <span className="mono" style={{ color: 'var(--ink-primary)' }}>
                    {activeWindow.num_latidos_validos}
                  </span>
                </span>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Part B: Clean Editorial Typography Biomarker Table Grouped by Physiological Domain */}
      <div>
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            flexWrap: 'wrap',
            gap: '1rem',
          }}
        >
          <div>
            <h3 className="pane-title" style={{ fontSize: '1.22rem' }}>
              Panel Completo de Biomarcadores Fisiológicos ({biomarkers.length})
            </h3>
            <p className="pane-subtitle" style={{ margin: 0 }}>
              Síntesis agregada ponderada por calidad bioeléctrica a través de los dominios temporal,
              no lineal, complejidad y morfológico
            </p>
          </div>

          {biomarkers.length > 6 && (
            <div
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: '0.45rem',
                borderBottom: '1px solid var(--hairline-strong)',
                padding: '0.25rem 0.2rem',
              }}
            >
              <Search size={14} strokeWidth={1.6} style={{ color: 'var(--ink-tertiary)' }} />
              <input
                type="text"
                value={bmFilter}
                onChange={(e) => setBmFilter(e.target.value)}
                placeholder="Filtrar biomarcador..."
                style={{
                  border: 'none',
                  outline: 'none',
                  background: 'transparent',
                  fontSize: '0.82rem',
                  width: 175,
                }}
              />
            </div>
          )}
        </div>

        {groupedBiomarkers.length === 0 ? (
          <p style={{ color: 'var(--ink-tertiary)', fontSize: '0.85rem', marginTop: '1.2rem' }}>
            Ningún biomarcador coincide con «{bmFilter}».
          </p>
        ) : (
          <div className="biomarker-domains-grid">
            {groupedBiomarkers.map(([domainName, items]) => (
              <div key={domainName}>
                <h4 className="domain-group-title">{domainName}</h4>
                <table className="biomarker-table">
                  <tbody>
                    {items.map((bm) => {
                      const val = bm.value;
                      let decimals = 2;
                      if (val !== null && Number.isFinite(val)) {
                        const abs = Math.abs(val);
                        if (abs >= 100) decimals = 1;
                        else if (abs > 0 && abs < 0.1) decimals = 4;
                        else if (abs < 1) decimals = 3;
                      }
                      return (
                        <tr key={bm.key}>
                          <td>
                            <span className="bm-name">{bm.label}</span>
                            <span className="bm-key">{bm.key}</span>
                          </td>
                          <td className="bm-val">{formatFixed(val, decimals)}</td>
                          <td className="bm-unit">{bm.unit || '—'}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
