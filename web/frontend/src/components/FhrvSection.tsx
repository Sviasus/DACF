import React, { useEffect, useMemo, useRef, useState } from 'react';
import type { FhrvPayload } from '../types/api';
import { safeNumber } from '../utils/clinicalVerdict';

interface FhrvSectionProps {
  fhrv: FhrvPayload | null | undefined;
  blockedBySqi: boolean;
}

function computeMedian(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) * 0.5 : sorted[mid];
}

export const FhrvSection: React.FC<FhrvSectionProps> = ({ fhrv, blockedBySqi }) => {
  const tachoWrapRef = useRef<HTMLDivElement>(null);
  const tachoCanvasRef = useRef<HTMLCanvasElement>(null);

  const poincareWrapRef = useRef<HTMLDivElement>(null);
  const poincareCanvasRef = useRef<HTMLCanvasElement>(null);

  const histWrapRef = useRef<HTMLDivElement>(null);
  const histCanvasRef = useRef<HTMLCanvasElement>(null);

  const [hoveredBeatIdx, setHoveredBeatIdx] = useState<number | null>(null);
  const [hoveredPairIdx, setHoveredPairIdx] = useState<number | null>(null);

  const rr = useMemo(
    () => (fhrv?.rr_ms ?? []).filter((v) => Number.isFinite(v) && v > 120 && v < 1600),
    [fhrv]
  );

  const pxArr = useMemo(() => {
    if (fhrv?.poincare_x && fhrv?.poincare_y && fhrv.poincare_x.length > 0) {
      return fhrv.poincare_x;
    }
    return rr.length > 1 ? rr.slice(0, -1) : [];
  }, [fhrv, rr]);

  const pyArr = useMemo(() => {
    if (fhrv?.poincare_x && fhrv?.poincare_y && fhrv.poincare_y.length > 0) {
      return fhrv.poincare_y;
    }
    return rr.length > 1 ? rr.slice(1) : [];
  }, [fhrv, rr]);

  const rrMean = safeNumber(
    fhrv?.rr_mean_ms,
    rr.length > 0 ? rr.reduce((a, b) => a + b, 0) / rr.length : 0
  );
  const rrMedian = useMemo(() => computeMedian(rr), [rr]);
  const sd1 = safeNumber(fhrv?.sd1_ms, 0);
  const sd2 = safeNumber(fhrv?.sd2_ms, 0);

  // Flag ectopic/premature beats (>12% jump relative to median or previous beat)
  const ectopicFlags = useMemo(() => {
    return rr.map((val, idx) => {
      const relMed = rrMedian > 0 ? Math.abs(val - rrMedian) / rrMedian : 0;
      const relPrev = idx > 0 && rr[idx - 1] > 0 ? Math.abs(val - rr[idx - 1]) / rr[idx - 1] : 0;
      return relMed > 0.12 || relPrev > 0.12;
    });
  }, [rr, rrMedian]);

  const ectopicCount = useMemo(() => ectopicFlags.filter(Boolean).length, [ectopicFlags]);

  // --------- 1. RR TACHOGRAM CANVAS ---------
  useEffect(() => {
    const wrap = tachoWrapRef.current;
    const canvas = tachoCanvasRef.current;
    if (!wrap || !canvas || rr.length < 2) return;

    const draw = () => {
      const dpr = Math.min(2.5, window.devicePixelRatio || 1);
      const w = wrap.clientWidth || 360;
      const h = wrap.clientHeight || 285;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);

      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.save();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const padL = 42;
      const padR = 12;
      const padT = 16;
      const padB = 28;
      const pw = Math.max(40, w - padL - padR);
      const ph = Math.max(40, h - padT - padB);

      let minRR = Math.min(...rr, rrMean * 0.88);
      let maxRR = Math.max(...rr, rrMean * 1.12);
      const padVal = Math.max(18, (maxRR - minRR) * 0.14);
      minRR = Math.max(150, minRR - padVal);
      maxRR = maxRR + padVal;

      const idxToX = (i: number) => padL + (i / Math.max(1, rr.length - 1)) * pw;
      const valToY = (v: number) => padT + ph - ((v - minRR) / Math.max(1, maxRR - minRR)) * ph;

      // Subtle ±10% physiological stability band around median/mean
      const bandHi = valToY(rrMedian * 1.1);
      const bandLo = valToY(rrMedian * 0.9);
      ctx.fillStyle = 'rgba(40, 102, 75, 0.055)';
      ctx.fillRect(padL, Math.max(padT, bandHi), pw, Math.min(padT + ph, bandLo) - Math.max(padT, bandHi));

      // Horizontal Y gridlines (4 ticks)
      ctx.strokeStyle = 'rgba(27, 30, 29, 0.075)';
      ctx.lineWidth = 1;
      ctx.font = '400 10px "JetBrains Mono", monospace';
      ctx.fillStyle = '#858B87';
      ctx.textAlign = 'right';

      for (let k = 0; k <= 4; k++) {
        const val = minRR + ((maxRR - minRR) * k) / 4;
        const y = valToY(val);
        ctx.beginPath();
        ctx.moveTo(padL, y);
        ctx.lineTo(padL + pw, y);
        ctx.stroke();
        ctx.fillText(`${Math.round(val)}`, padL - 6, y + 3.5);
      }

      // Mean RR dashed reference
      const meanY = valToY(rrMean);
      ctx.save();
      ctx.strokeStyle = 'rgba(40, 102, 75, 0.45)';
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(padL, meanY);
      ctx.lineTo(padL + pw, meanY);
      ctx.stroke();
      ctx.restore();

      // Tachogram polyline
      ctx.strokeStyle = '#2D4F6C';
      ctx.lineWidth = 1.4;
      ctx.lineJoin = 'round';
      ctx.beginPath();
      rr.forEach((v, i) => {
        const x = idxToX(i);
        const y = valToY(v);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();

      // Beat dots (highlighting ectopic jumps in Terracotta)
      const drawRegularDots = rr.length <= 180;
      rr.forEach((v, i) => {
        const isEct = ectopicFlags[i];
        if (!drawRegularDots && !isEct && hoveredBeatIdx !== i) return;
        const x = idxToX(i);
        const y = valToY(v);
        ctx.beginPath();
        ctx.arc(x, y, isEct ? 3.5 : 2.1, 0, Math.PI * 2);
        ctx.fillStyle = isEct ? '#C44536' : '#2D4F6C';
        ctx.fill();
      });

      // Hovered beat crosshair & tooltip
      if (hoveredBeatIdx !== null && hoveredBeatIdx >= 0 && hoveredBeatIdx < rr.length) {
        const hx = idxToX(hoveredBeatIdx);
        const hv = rr[hoveredBeatIdx];
        const hy = valToY(hv);

        ctx.strokeStyle = 'rgba(27, 30, 29, 0.28)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(hx, padT);
        ctx.lineTo(hx, padT + ph);
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(hx, hy, 4.8, 0, Math.PI * 2);
        ctx.fillStyle = ectopicFlags[hoveredBeatIdx] ? '#C44536' : '#1B1E1D';
        ctx.fill();

        const bpm = hv > 0 ? 60000 / hv : 0;
        const txt = `#${hoveredBeatIdx + 1} · ${hv.toFixed(0)} ms (${bpm.toFixed(0)} bpm)`;
        ctx.font = '400 10px "JetBrains Mono", monospace';
        const tw = ctx.measureText(txt).width + 12;
        const bx = Math.min(w - tw - 4, Math.max(padL, hx - tw / 2));
        ctx.fillStyle = 'rgba(250, 248, 244, 0.95)';
        ctx.strokeStyle = 'rgba(27, 30, 29, 0.16)';
        ctx.beginPath();
        ctx.roundRect(bx, padT + 2, tw, 19, 4);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = '#1B1E1D';
        ctx.textAlign = 'left';
        ctx.fillText(txt, bx + 6, padT + 14.5);
      }

      // X-axis beat index labels
      ctx.fillStyle = '#858B87';
      ctx.font = '400 10px "JetBrains Mono", monospace';
      ctx.textAlign = 'left';
      ctx.fillText('Latido #1', padL, h - 7);
      ctx.textAlign = 'right';
      ctx.fillText(`#${rr.length}`, padL + pw, h - 7);

      ctx.restore();
    };

    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(wrap);
    return () => ro.disconnect();
  }, [ectopicFlags, hoveredBeatIdx, rr, rrMean, rrMedian]);

  // --------- 2. POINCARÉ GEOMETRY CANVAS (WITH TRUE 45° SD1/SD2 ELLIPSE) ---------
  useEffect(() => {
    const wrap = poincareWrapRef.current;
    const canvas = poincareCanvasRef.current;
    if (!wrap || !canvas || pxArr.length < 2) return;

    const draw = () => {
      const dpr = Math.min(2.5, window.devicePixelRatio || 1);
      const w = wrap.clientWidth || 360;
      const h = wrap.clientHeight || 285;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);

      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.save();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const padL = 42;
      const padR = 14;
      const padT = 12;
      const padB = 28;
      // Square plot region so 45° angle in data space = exact 45° in pixel space
      const side = Math.max(80, Math.min(w - padL - padR, h - padT - padB));
      const ox = padL + (w - padL - padR - side) * 0.5;
      const oy = padT + (h - padT - padB - side) * 0.5;

      const allPts = [...pxArr, ...pyArr];
      let dMin = Math.min(...allPts, rrMean - Math.max(sd2 * 1.6, 45));
      let dMax = Math.max(...allPts, rrMean + Math.max(sd2 * 1.6, 45));
      const margin = Math.max(15, (dMax - dMin) * 0.12);
      dMin = Math.max(140, dMin - margin);
      dMax = dMax + margin;
      const dSpan = Math.max(10, dMax - dMin);

      const toX = (v: number) => ox + ((v - dMin) / dSpan) * side;
      const toY = (v: number) => oy + side - ((v - dMin) / dSpan) * side;
      const msToPx = (ms: number) => (ms / dSpan) * side;

      // Subtle square grid
      ctx.strokeStyle = 'rgba(27, 30, 29, 0.075)';
      ctx.lineWidth = 1;
      ctx.font = '400 9.8px "JetBrains Mono", monospace';
      ctx.fillStyle = '#858B87';

      for (let k = 0; k <= 3; k++) {
        const v = dMin + (dSpan * k) / 3;
        const gx = toX(v);
        const gy = toY(v);

        ctx.beginPath();
        ctx.moveTo(gx, oy);
        ctx.lineTo(gx, oy + side);
        ctx.moveTo(ox, gy);
        ctx.lineTo(ox + side, gy);
        ctx.stroke();

        ctx.textAlign = 'right';
        ctx.fillText(`${Math.round(v)}`, ox - 5, gy + 3);
        ctx.textAlign = 'center';
        ctx.fillText(`${Math.round(v)}`, gx, oy + side + 14);
      }

      // Clip to Poincaré square
      ctx.save();
      ctx.beginPath();
      ctx.rect(ox, oy, side, side);
      ctx.clip();

      // Identity line RR_{n+1} = RR_n
      ctx.save();
      ctx.strokeStyle = 'rgba(27, 30, 29, 0.22)';
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(ox, oy + side);
      ctx.lineTo(ox + side, oy);
      ctx.stroke();
      ctx.restore();

      // True Geometric SD1 / SD2 Ellipse rotated along y = x (-45° in screen Y-down coords)
      if (sd1 > 0.2 && sd2 > 0.2 && rrMean > 0) {
        const cx = toX(rrMean);
        const cy = toY(rrMean);
        const rSd2 = Math.max(2, msToPx(sd2));
        const rSd1 = Math.max(2, msToPx(sd1));

        ctx.fillStyle = 'rgba(122, 59, 83, 0.085)';
        ctx.strokeStyle = '#7A3B53';
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.ellipse(cx, cy, rSd2, rSd1, -Math.PI / 4, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        // Orthogonal SD2 (along y=x) and SD1 (perpendicular) semi-axis vectors
        const invSqrt2 = Math.SQRT1_2;
        // SD2 vector (+1, -1 in screen space)
        ctx.strokeStyle = '#2D4F6C';
        ctx.lineWidth = 1.35;
        ctx.beginPath();
        ctx.moveTo(cx - rSd2 * invSqrt2, cy + rSd2 * invSqrt2);
        ctx.lineTo(cx + rSd2 * invSqrt2, cy - rSd2 * invSqrt2);
        ctx.stroke();

        // SD1 vector (+1, +1 in screen space)
        ctx.strokeStyle = '#C44536';
        ctx.lineWidth = 1.35;
        ctx.beginPath();
        ctx.moveTo(cx - rSd1 * invSqrt2, cy - rSd1 * invSqrt2);
        ctx.lineTo(cx + rSd1 * invSqrt2, cy + rSd1 * invSqrt2);
        ctx.stroke();
      }

      // Scatter points (RR_n, RR_{n+1})
      const nPts = Math.min(pxArr.length, pyArr.length);
      for (let i = 0; i < nPts; i++) {
        const vx = pxArr[i];
        const vy = pyArr[i];
        if (!Number.isFinite(vx) || !Number.isFinite(vy)) continue;
        const sx = toX(vx);
        const sy = toY(vy);
        const diffRatio = vx > 0 ? Math.abs(vy - vx) / vx : 0;
        const isOutlier = diffRatio > 0.12;

        ctx.beginPath();
        ctx.arc(sx, sy, hoveredPairIdx === i ? 4.6 : isOutlier ? 3.1 : 2.5, 0, Math.PI * 2);
        ctx.fillStyle = isOutlier
          ? 'rgba(196, 69, 54, 0.78)'
          : 'rgba(45, 79, 108, 0.62)';
        ctx.fill();
      }

      ctx.restore();

      // Hovered Poincaré point readout
      if (hoveredPairIdx !== null && hoveredPairIdx >= 0 && hoveredPairIdx < pxArr.length) {
        const vx = pxArr[hoveredPairIdx];
        const vy = pyArr[hoveredPairIdx];
        const txt = `(${vx.toFixed(0)}, ${vy.toFixed(0)} ms)`;
        ctx.font = '400 10px "JetBrains Mono", monospace';
        const tw = ctx.measureText(txt).width + 12;
        ctx.fillStyle = 'rgba(250, 248, 244, 0.95)';
        ctx.strokeStyle = 'rgba(27, 30, 29, 0.16)';
        ctx.beginPath();
        ctx.roundRect(ox + 6, oy + 6, tw, 19, 4);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = '#1B1E1D';
        ctx.textAlign = 'left';
        ctx.fillText(txt, ox + 12, oy + 18.5);
      }

      ctx.fillStyle = '#858B87';
      ctx.font = '400 9.5px "Plus Jakarta Sans", sans-serif';
      ctx.textAlign = 'right';
      ctx.fillText('RRₙ (ms)', ox + side, h - 3);

      ctx.restore();
    };

    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(wrap);
    return () => ro.disconnect();
  }, [hoveredPairIdx, pxArr, pyArr, rrMean, sd1, sd2]);

  // --------- 3. RR HISTOGRAM + SMOOTH KDE CANVAS ---------
  useEffect(() => {
    const wrap = histWrapRef.current;
    const canvas = histCanvasRef.current;
    if (!wrap || !canvas || rr.length < 3) return;

    const draw = () => {
      const dpr = Math.min(2.5, window.devicePixelRatio || 1);
      const w = wrap.clientWidth || 360;
      const h = wrap.clientHeight || 285;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);

      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.save();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const padL = 32;
      const padR = 12;
      const padT = 16;
      const padB = 28;
      const pw = Math.max(40, w - padL - padR);
      const ph = Math.max(40, h - padT - padB);

      const minV = Math.min(...rr);
      const maxV = Math.max(...rr);
      const spread = Math.max(30, maxV - minV);
      const xMin = Math.max(150, minV - spread * 0.18);
      const xMax = maxV + spread * 0.18;
      const xSpan = Math.max(20, xMax - xMin);

      const numBins = Math.min(22, Math.max(10, Math.round(Math.sqrt(rr.length) * 1.5)));
      const binW = xSpan / numBins;
      const counts = new Array<number>(numBins).fill(0);
      for (const v of rr) {
        const b = Math.min(numBins - 1, Math.max(0, Math.floor((v - xMin) / binW)));
        counts[b]++;
      }

      // Normalize to density so histogram & Gaussian KDE share exact scale
      const densities = counts.map((c) => c / (rr.length * binW));

      // Compute Silverman bandwidth KDE
      const variance =
        rr.reduce((acc, v) => acc + (v - rrMean) * (v - rrMean), 0) / Math.max(1, rr.length - 1);
      const std = Math.max(4, Math.sqrt(variance));
      const bw = Math.max(4.5, 1.06 * std * Math.pow(rr.length, -0.2));

      const kdeSteps = 90;
      const kdePts: Array<{ x: number; d: number }> = [];
      const invSqrt2Pi = 1 / Math.sqrt(2 * Math.PI);
      for (let s = 0; s <= kdeSteps; s++) {
        const xv = xMin + (xSpan * s) / kdeSteps;
        let sum = 0;
        for (let i = 0; i < rr.length; i++) {
          const u = (xv - rr[i]) / bw;
          sum += Math.exp(-0.5 * u * u);
        }
        const dens = (sum * invSqrt2Pi) / (rr.length * bw);
        kdePts.push({ x: xv, d: dens });
      }

      const maxDens = Math.max(...densities, ...kdePts.map((p) => p.d), 1e-4) * 1.14;
      const valToX = (v: number) => padL + ((v - xMin) / xSpan) * pw;
      const densToY = (d: number) => padT + ph - (d / maxDens) * ph;

      // Subtle normocardia reference zone (375 - 545 ms <=> 110 - 160 bpm)
      const normL = Math.max(padL, valToX(375));
      const normR = Math.min(padL + pw, valToX(545));
      if (normR > normL) {
        ctx.fillStyle = 'rgba(40, 102, 75, 0.055)';
        ctx.fillRect(normL, padT, normR - normL, ph);
      }

      // Baseline & horizontal guides
      ctx.strokeStyle = 'rgba(27, 30, 29, 0.075)';
      ctx.lineWidth = 1;
      for (let g = 0; g <= 3; g++) {
        const gy = padT + (ph * g) / 3;
        ctx.beginPath();
        ctx.moveTo(padL, gy);
        ctx.lineTo(padL + pw, gy);
        ctx.stroke();
      }

      // Histogram bars
      for (let b = 0; b < numBins; b++) {
        if (counts[b] === 0) continue;
        const bx0 = valToX(xMin + b * binW) + 1;
        const bx1 = valToX(xMin + (b + 1) * binW) - 1;
        const bwPx = Math.max(2, bx1 - bx0);
        const by = densToY(densities[b]);
        const bh = padT + ph - by;

        ctx.fillStyle = 'rgba(45, 79, 108, 0.17)';
        ctx.fillRect(bx0, by, bwPx, bh);
        ctx.fillStyle = 'rgba(45, 79, 108, 0.55)';
        ctx.fillRect(bx0, by, bwPx, 1.5);
      }

      // Smooth KDE curve
      ctx.strokeStyle = '#7A3B53';
      ctx.lineWidth = 1.75;
      ctx.beginPath();
      kdePts.forEach((pt, idx) => {
        const sx = valToX(pt.x);
        const sy = densToY(pt.d);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();

      // Mean RR vertical hairline
      const mx = valToX(rrMean);
      if (mx >= padL && mx <= padL + pw) {
        ctx.save();
        ctx.strokeStyle = '#1F5E59';
        ctx.setLineDash([3, 3]);
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(mx, padT);
        ctx.lineTo(mx, padT + ph);
        ctx.stroke();
        ctx.restore();
      }

      // X-axis ticks (ms)
      ctx.font = '400 10px "JetBrains Mono", monospace';
      ctx.fillStyle = '#858B87';
      for (let k = 0; k <= 3; k++) {
        const xv = xMin + (xSpan * k) / 3;
        const sx = valToX(xv);
        ctx.textAlign = k === 0 ? 'left' : k === 3 ? 'right' : 'center';
        ctx.fillText(`${Math.round(xv)} ms`, sx, h - 7);
      }

      ctx.restore();
    };

    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(wrap);
    return () => ro.disconnect();
  }, [rr, rrMean]);

  if (rr.length < 3) {
    return (
      <div className="editorial-callout">
        No se detectaron suficientes intervalos RR consecutivos válidos para trazar la geometría de
        variabilidad fetal (fHRV).
      </div>
    );
  }

  const sdRatio = sd2 > 0 ? sd1 / sd2 : 0;

  return (
    <div>
      {blockedBySqi && (
        <div className="editorial-callout" style={{ marginBottom: '1.6rem' }}>
          <strong>Nota de precaución H-11:</strong> El registro presenta{' '}
          <span className="mono">bSQI &lt; 45%</span>. Las dispersiones del tacograma y la elipse de
          Poincaré reflejan artefactos de detección y no deben interpretarse como variabilidad
          autonómica genuina.
        </div>
      )}

      <div className="fhrv-triptych">
        {/* Pane 1: RR Tachogram */}
        <div className="fhrv-pane">
          <h3 className="pane-title">Tacograma RR Fetal</h3>
          <p className="pane-subtitle">
            Evolución latido a latido y detección de transiciones ectópicas o pausas
          </p>
          <div
            ref={tachoWrapRef}
            className="fhrv-canvas-box"
            onPointerMove={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const padL = 42;
              const pw = Math.max(40, rect.width - 54);
              const ratio = (e.clientX - rect.left - padL) / pw;
              if (ratio < 0 || ratio > 1) {
                setHoveredBeatIdx(null);
              } else {
                setHoveredBeatIdx(Math.round(ratio * (rr.length - 1)));
              }
            }}
            onPointerLeave={() => setHoveredBeatIdx(null)}
          >
            <canvas ref={tachoCanvasRef} className="ecg-canvas" />
          </div>
          <div className="pane-footnote">
            <span>
              Media RR: <strong className="mono">{rrMean.toFixed(1)} ms</strong>
            </span>
            <span>
              Saltos ectópicos:{' '}
              <strong
                className="mono"
                style={{ color: ectopicCount > 0 ? 'var(--trace-rpeak)' : 'inherit' }}
              >
                {ectopicCount} ({((ectopicCount / rr.length) * 100).toFixed(1)}%)
              </strong>
            </span>
          </div>
        </div>

        {/* Pane 2: Poincaré Plot with True SD1/SD2 Ellipse */}
        <div className="fhrv-pane">
          <h3 className="pane-title">Geometría de Poincaré</h3>
          <p className="pane-subtitle">
            Retrato de fase RRₙ vs RRₙ₊₁ con elipse geométrica ortogonal SD1 / SD2
          </p>
          <div
            ref={poincareWrapRef}
            className="fhrv-canvas-box"
            onPointerMove={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const padL = 42;
              const padR = 14;
              const padT = 12;
              const padB = 28;
              const side = Math.max(80, Math.min(rect.width - padL - padR, rect.height - padT - padB));
              const ox = padL + (rect.width - padL - padR - side) * 0.5;
              const oy = padT + (rect.height - padT - padB - side) * 0.5;

              const allPts = [...pxArr, ...pyArr];
              let dMin = Math.min(...allPts, rrMean - Math.max(sd2 * 1.6, 45));
              let dMax = Math.max(...allPts, rrMean + Math.max(sd2 * 1.6, 45));
              const margin = Math.max(15, (dMax - dMin) * 0.12);
              dMin = Math.max(140, dMin - margin);
              dMax = dMax + margin;
              const dSpan = Math.max(10, dMax - dMin);

              const mx = e.clientX - rect.left;
              const my = e.clientY - rect.top;
              let bestIdx: number | null = null;
              let bestDist = 144; // 12px radius squared
              for (let i = 0; i < pxArr.length; i++) {
                const sx = ox + ((pxArr[i] - dMin) / dSpan) * side;
                const sy = oy + side - ((pyArr[i] - dMin) / dSpan) * side;
                const d2 = (mx - sx) * (mx - sx) + (my - sy) * (my - sy);
                if (d2 < bestDist) {
                  bestDist = d2;
                  bestIdx = i;
                }
              }
              setHoveredPairIdx(bestIdx);
            }}
            onPointerLeave={() => setHoveredPairIdx(null)}
          >
            <canvas ref={poincareCanvasRef} className="ecg-canvas" />
          </div>
          <div className="pane-footnote">
            <span>
              SD1: <strong className="mono">{sd1.toFixed(1)} ms</strong> · SD2:{' '}
              <strong className="mono">{sd2.toFixed(1)} ms</strong>
            </span>
            <span>
              Razón SD1/SD2: <strong className="mono">{sdRatio.toFixed(2)}</strong>
            </span>
          </div>
        </div>

        {/* Pane 3: Smooth RR Density Histogram */}
        <div className="fhrv-pane">
          <h3 className="pane-title">Densidad de Intervalos RR</h3>
          <p className="pane-subtitle">
            Distribución empírica y estimación suave de densidad frente a franja normocárdica
          </p>
          <div ref={histWrapRef} className="fhrv-canvas-box">
            <canvas ref={histCanvasRef} className="ecg-canvas" />
          </div>
          <div className="pane-footnote">
            <span>
              Mediana: <strong className="mono">{rrMedian.toFixed(1)} ms</strong>
            </span>
            <span>
              Normocardia ref.: <span className="mono">375–545 ms</span>
            </span>
          </div>
        </div>
      </div>
    </div>
  );
};
