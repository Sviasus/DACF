import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Pause, Play, RotateCcw } from 'lucide-react';
import type { RepresentativeWindowPayload, WaveformsPayload } from '../types/api';
import { formatPct } from '../utils/clinicalVerdict';

interface FecgCanvasStudioProps {
  waveforms: WaveformsPayload | null | undefined;
  representativeWindow?: RepresentativeWindowPayload | null;
  blockedBySqi: boolean;
}

const TIME_SCALES = [4, 8, 12, 20, 60];

/** Binary search: first index i where arr[i] >= target */
function lowerBound(arr: number[], target: number): number {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (arr[mid] < target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

interface TrackRange {
  min: number;
  max: number;
}

function computeRobustRange(arr: number[]): TrackRange {
  if (!arr || arr.length === 0) return { min: -1, max: 1 };
  let min = Infinity;
  let max = -Infinity;
  const step = Math.max(1, Math.floor(arr.length / 2500));
  for (let i = 0; i < arr.length; i += step) {
    const v = arr[i];
    if (Number.isFinite(v)) {
      if (v < min) min = v;
      if (v > max) max = v;
    }
  }
  if (!Number.isFinite(min) || !Number.isFinite(max) || Math.abs(max - min) < 1e-6) {
    return { min: -1, max: 1 };
  }
  const pad = (max - min) * 0.14;
  return { min: min - pad, max: max + pad };
}

export const FecgCanvasStudio: React.FC<FecgCanvasStudioProps> = ({
  waveforms,
  representativeWindow,
  blockedBySqi,
}) => {
  const mainWrapRef = useRef<HTMLDivElement>(null);
  const mainCanvasRef = useRef<HTMLCanvasElement>(null);
  const miniWrapRef = useRef<HTMLDivElement>(null);
  const miniCanvasRef = useRef<HTMLCanvasElement>(null);

  const tArr = waveforms?.t ?? [];
  const fecgArr = waveforms?.fecg_isolated ?? [];
  const abdArr =
    waveforms?.abdominal_ch1 && waveforms.abdominal_ch1.length > 0
      ? waveforms.abdominal_ch1
      : fecgArr;
  const fqrsT = waveforms?.fqrs_peaks_t ?? [];
  const fqrsVal = waveforms?.fqrs_peaks_val ?? [];
  const mqrsT = waveforms?.mqrs_peaks_t ?? [];

  const hasSignal = tArr.length > 2 && fecgArr.length > 2;
  const tMin = hasSignal ? tArr[0] : waveforms?.t_offset_s ?? 0;
  const tMax = hasSignal
    ? tArr[tArr.length - 1]
    : tMin + (waveforms?.duration_s ?? 60);
  const totalDuration = Math.max(1, tMax - tMin);

  const [selectedPresetSpan, setSelectedPresetSpan] = useState<number>(8);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [sweepSpeed, setSweepSpeed] = useState<1 | 0.5>(1);
  const [showMqrs, setShowMqrs] = useState<boolean>(true);
  const [beatFlash, setBeatFlash] = useState<boolean>(false);

  // Mutable viewport & sweep refs for 60 FPS canvas loop without React re-render overhead
  const viewRef = useRef<{
    start: number;
    span: number;
    targetStart: number | null;
    targetSpan: number | null;
    sweepT: number;
    hoverXRatio: number | null;
    hoverY: number | null;
  }>({
    start: tMin,
    span: Math.min(8, totalDuration),
    targetStart: null,
    targetSpan: null,
    sweepT: tMin,
    hoverXRatio: null,
    hoverY: null,
  });

  const dragRef = useRef<{
    active: boolean;
    mode: 'main' | 'mini';
    startX: number;
    initialViewStart: number;
  }>({
    active: false,
    mode: 'main',
    startX: 0,
    initialViewStart: tMin,
  });

  const sizeRef = useRef<{
    mainW: number;
    mainH: number;
    miniW: number;
    miniH: number;
    dpr: number;
  }>({
    mainW: 900,
    mainH: 440,
    miniW: 900,
    miniH: 46,
    dpr: typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1,
  });

  // Precompute robust vertical ranges per track so panning stays vertically stable
  const ranges = useMemo(() => {
    const abdRange = computeRobustRange(abdArr);
    const fecgBase = computeRobustRange(fecgArr);
    // Ensure fqrsVal peaks also fit comfortably in Track 3
    let fqMin = fecgBase.min;
    let fqMax = fecgBase.max;
    for (let i = 0; i < fqrsVal.length; i++) {
      const v = fqrsVal[i];
      if (Number.isFinite(v)) {
        if (v - 0.2 < fqMin) fqMin = v - 0.2;
        if (v + 0.25 > fqMax) fqMax = v + 0.25;
      }
    }
    return {
      abd: abdRange,
      fecg: fecgBase,
      fqrs: { min: fqMin, max: fqMax },
    };
  }, [abdArr, fecgArr, fqrsVal]);

  // Reset viewport cleanly whenever a new recording loads
  useEffect(() => {
    const initialSpan = Math.min(8, totalDuration);
    viewRef.current = {
      start: tMin,
      span: initialSpan,
      targetStart: null,
      targetSpan: null,
      sweepT: tMin,
      hoverXRatio: null,
      hoverY: null,
    };
    setSelectedPresetSpan(8);
    setIsPlaying(false);
  }, [tMin, totalDuration, waveforms]);

  const clampStart = useCallback(
    (start: number, span: number) => {
      const maxStart = Math.max(tMin, tMax - span);
      return Math.min(maxStart, Math.max(tMin, start));
    },
    [tMin, tMax]
  );

  // Core High-DPI Canvas Render Routine (Main 3 Tracks + 60s Scrubber)
  const renderCanvases = useCallback(() => {
    const mainCanvas = mainCanvasRef.current;
    const miniCanvas = miniCanvasRef.current;
    if (!mainCanvas || !miniCanvas || !hasSignal) return;

    const { mainW, mainH, miniW, miniH, dpr } = sizeRef.current;
    const ctx = mainCanvas.getContext('2d');
    const mctx = miniCanvas.getContext('2d');
    if (!ctx || !mctx) return;

    const vStart = viewRef.current.start;
    const vSpan = viewRef.current.span;
    const vEnd = vStart + vSpan;

    // ------------ 1. MAIN 3-TRACK ECG CANVAS ------------
    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Warm ECG Paper Background
    ctx.fillStyle = '#FCFBF8';
    ctx.fillRect(0, 0, mainW, mainH);

    const padLeft = 14;
    const padRight = 14;
    const bottomAxisH = 26;
    const plotW = Math.max(60, mainW - padLeft - padRight);
    const usableH = mainH - bottomAxisH;
    const trackH = usableH / 3;

    // Adaptive millimeter grid intervals based on span
    let minorStep = 0.2;
    let majorStep = 1.0;
    let microStep: number | null = vSpan <= 5.2 ? 0.04 : null;
    if (vSpan > 30) {
      minorStep = 1.0;
      majorStep = 5.0;
      microStep = null;
    } else if (vSpan > 14) {
      minorStep = 0.5;
      majorStep = 2.0;
      microStep = null;
    }

    const timeToX = (t: number) => padLeft + ((t - vStart) / vSpan) * plotW;

    // Fine 40ms 1mm grid when zoomed closely
    if (microStep) {
      ctx.strokeStyle = 'rgba(196, 138, 114, 0.065)';
      ctx.lineWidth = 0.75;
      ctx.beginPath();
      const firstMicro = Math.ceil(vStart / microStep) * microStep;
      for (let t = firstMicro; t <= vEnd; t += microStep) {
        const x = timeToX(t);
        ctx.moveTo(x, 0);
        ctx.lineTo(x, usableH);
      }
      ctx.stroke();
    }

    // Minor vertical grid
    ctx.strokeStyle = 'rgba(196, 138, 114, 0.13)';
    ctx.lineWidth = 0.85;
    ctx.beginPath();
    const firstMinor = Math.ceil(vStart / minorStep) * minorStep;
    for (let t = firstMinor; t <= vEnd + 1e-6; t += minorStep) {
      const x = timeToX(t);
      ctx.moveTo(x, 0);
      ctx.lineTo(x, usableH);
    }
    // Horizontal minor grid lines across usableH (~18px spacing)
    const hGridPx = 18;
    for (let y = hGridPx; y < usableH; y += hGridPx) {
      ctx.moveTo(padLeft, y);
      ctx.lineTo(padLeft + plotW, y);
    }
    ctx.stroke();

    // Major vertical grid + timestamps
    ctx.strokeStyle = 'rgba(180, 112, 88, 0.24)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    const firstMajor = Math.ceil(vStart / majorStep) * majorStep;
    for (let t = firstMajor; t <= vEnd + 1e-6; t += majorStep) {
      const x = timeToX(t);
      ctx.moveTo(x, 0);
      ctx.lineTo(x, usableH);
    }
    ctx.stroke();

    // Track horizontal separator hairlines
    ctx.strokeStyle = 'rgba(27, 30, 29, 0.11)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, trackH);
    ctx.lineTo(mainW, trackH);
    ctx.moveTo(0, trackH * 2);
    ctx.lineTo(mainW, trackH * 2);
    ctx.moveTo(0, usableH);
    ctx.lineTo(mainW, usableH);
    ctx.stroke();

    // Slice visible sample indices via binary search
    const idxStart = Math.max(0, lowerBound(tArr, vStart) - 1);
    const idxEnd = Math.min(tArr.length - 1, lowerBound(tArr, vEnd) + 1);
    const visibleCount = Math.max(0, idxEnd - idxStart + 1);

    const drawWaveformTrack = (
      signal: number[],
      trackIdx: 0 | 1 | 2,
      range: TrackRange,
      strokeColor: string,
      lineWidth: number
    ) => {
      const topY = trackIdx * trackH + 24;
      const botY = (trackIdx + 1) * trackH - 12;
      const innerH = Math.max(20, botY - topY);
      const valSpan = Math.max(1e-6, range.max - range.min);

      const valToY = (v: number) => botY - ((v - range.min) / valSpan) * innerH;

      // Zero baseline subtle dashed line if 0 is within range
      if (range.min < 0 && range.max > 0) {
        const zeroY = valToY(0);
        ctx.save();
        ctx.strokeStyle = 'rgba(27, 30, 29, 0.09)';
        ctx.setLineDash([3, 4]);
        ctx.lineWidth = 0.9;
        ctx.beginPath();
        ctx.moveTo(padLeft, zeroY);
        ctx.lineTo(padLeft + plotW, zeroY);
        ctx.stroke();
        ctx.restore();
      }

      if (visibleCount < 2) return valToY;

      ctx.save();
      ctx.beginPath();
      ctx.rect(padLeft, trackIdx * trackH, plotW, trackH);
      ctx.clip();

      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = lineWidth;
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      ctx.beginPath();

      // Adaptive decimation: min-max pixel buckets when dense, exact polyline when zoomed in
      const maxDirectPoints = Math.floor(plotW * 2.4);
      if (visibleCount <= maxDirectPoints) {
        let started = false;
        for (let i = idxStart; i <= idxEnd; i++) {
          const tv = tArr[i];
          const yv = signal[i];
          if (!Number.isFinite(yv)) continue;
          const x = timeToX(tv);
          const y = valToY(yv);
          if (!started) {
            ctx.moveTo(x, y);
            started = true;
          } else {
            ctx.lineTo(x, y);
          }
        }
      } else {
        const buckets = Math.floor(plotW * 1.25);
        const ptsPerBucket = visibleCount / buckets;
        let started = false;
        for (let b = 0; b < buckets; b++) {
          const s0 = idxStart + Math.floor(b * ptsPerBucket);
          const s1 = Math.min(idxEnd, idxStart + Math.floor((b + 1) * ptsPerBucket));
          let minV = Infinity;
          let maxV = -Infinity;
          let minT = tArr[s0];
          let maxT = tArr[s0];
          for (let i = s0; i <= s1; i++) {
            const v = signal[i];
            if (!Number.isFinite(v)) continue;
            if (v < minV) {
              minV = v;
              minT = tArr[i];
            }
            if (v > maxV) {
              maxV = v;
              maxT = tArr[i];
            }
          }
          if (!Number.isFinite(minV)) continue;
          const firstPt = minT <= maxT ? [minT, minV] : [maxT, maxV];
          const secondPt = minT <= maxT ? [maxT, maxV] : [minT, minV];
          const x1 = timeToX(firstPt[0]);
          const y1 = valToY(firstPt[1]);
          const x2 = timeToX(secondPt[0]);
          const y2 = valToY(secondPt[1]);
          if (!started) {
            ctx.moveTo(x1, y1);
            started = true;
          } else {
            ctx.lineTo(x1, y1);
          }
          if (Math.abs(y2 - y1) > 0.3 || Math.abs(x2 - x1) > 0.3) {
            ctx.lineTo(x2, y2);
          }
        }
      }

      ctx.stroke();
      ctx.restore();
      return valToY;
    };

    // Maternal QRS subtle ticks on Track 1 when enabled
    if (showMqrs && mqrsT.length > 0) {
      const mStart = lowerBound(mqrsT, vStart);
      ctx.save();
      ctx.strokeStyle = 'rgba(87, 92, 89, 0.36)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let k = mStart; k < mqrsT.length && mqrsT[k] <= vEnd; k++) {
        const mx = timeToX(mqrsT[k]);
        if (mx < padLeft || mx > padLeft + plotW) continue;
        ctx.moveTo(mx, 22);
        ctx.lineTo(mx, 31);
      }
      ctx.stroke();
      ctx.restore();
    }

    // Draw the 3 synchronized clinical tracks
    drawWaveformTrack(abdArr, 0, ranges.abd, '#2D4F6C', 1.35);
    drawWaveformTrack(fecgArr, 1, ranges.fecg, '#7A3B53', 1.4);
    const track3ValToY = drawWaveformTrack(fecgArr, 2, ranges.fqrs, '#1F5E59', 1.35);

    // Draw circular Terracotta R-Peak markers on Track 3 + RR intervals at close zoom
    if (track3ValToY && fqrsT.length > 0) {
      const pStart = Math.max(0, lowerBound(fqrsT, vStart) - 1);
      ctx.save();
      ctx.beginPath();
      ctx.rect(padLeft, trackH * 2, plotW, trackH);
      ctx.clip();

      const showRrLabels = vSpan <= 10.5;
      ctx.font = '400 10px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';

      for (let k = pStart; k < fqrsT.length && fqrsT[k] <= vEnd + 0.5; k++) {
        const pt = fqrsT[k];
        const pv = fqrsVal[k] ?? 0;
        const px = timeToX(pt);
        const py = track3ValToY(pv);

        if (px >= padLeft - 8 && px <= padLeft + plotW + 8) {
          // Subtle vertical alignment guide inside Track 3
          ctx.strokeStyle = 'rgba(196, 69, 54, 0.16)';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(px, py + 5);
          ctx.lineTo(px, trackH * 3 - 8);
          ctx.stroke();

          // Precision Terracotta R-Peak circle
          ctx.fillStyle = 'rgba(196, 69, 54, 0.18)';
          ctx.strokeStyle = '#C44536';
          ctx.lineWidth = 1.75;
          ctx.beginPath();
          ctx.arc(px, py, 4.2, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }

        // Instantaneous RR interval micro-annotation when zoomed <= 10.5 s
        if (showRrLabels && k > 0) {
          const prevT = fqrsT[k - 1];
          const rrMs = (pt - prevT) * 1000;
          if (rrMs > 180 && rrMs < 1200) {
            const midX = (timeToX(prevT) + px) * 0.5;
            if (midX > padLeft + 24 && midX < padLeft + plotW - 24) {
              // Flag irregular jump compared to prior RR
              let isIrregular = false;
              if (k > 1) {
                const prevRr = (prevT - fqrsT[k - 2]) * 1000;
                if (prevRr > 180 && Math.abs(rrMs - prevRr) / prevRr > 0.12) {
                  isIrregular = true;
                }
              }
              ctx.fillStyle = isIrregular ? '#B23A3A' : 'rgba(87, 92, 89, 0.78)';
              ctx.fillText(`${Math.round(rrMs)} ms`, midX, trackH * 3 - 6);
            }
          }
        }
      }
      ctx.restore();
    }

    // Track Titles (Clean Editorial Labels in Top-Left of Each Track)
    const trackLabels = [
      {
        num: '01',
        title: 'Derivación Abdominal Ch1 · Señal Preprocesada',
        color: '#2D4F6C',
      },
      {
        num: '02',
        title: 'fECG Aislado · Sustracción Materna TS-SVD + FastICA',
        color: '#7A3B53',
      },
      {
        num: '03',
        title: 'Complejos fQRS Detectados · Pan-Tompkins Fetal Adaptativo',
        color: '#1F5E59',
      },
    ];

    trackLabels.forEach((lbl, idx) => {
      const ly = idx * trackH + 15;
      // Subtle translucent paper backing behind label for crisp legibility
      ctx.fillStyle = 'rgba(252, 251, 248, 0.84)';
      ctx.fillRect(padLeft + 2, ly - 11, 370, 15);

      ctx.font = '500 10.5px "JetBrains Mono", monospace';
      ctx.fillStyle = lbl.color;
      ctx.textAlign = 'left';
      ctx.fillText(lbl.num, padLeft + 6, ly);

      ctx.font = '500 11.5px "Plus Jakarta Sans", sans-serif';
      ctx.fillStyle = '#575C59';
      ctx.fillText(lbl.title, padLeft + 28, ly);
    });

    // Live Sweep Playhead (Barrido Clínico)
    const sweepT = viewRef.current.sweepT;
    if (sweepT >= vStart && sweepT <= vEnd && (isPlaying || sweepT > tMin + 0.02)) {
      const sx = timeToX(sweepT);
      // Soft monitor wiper gap ahead of playhead when actively sweeping
      if (isPlaying) {
        const wipeW = Math.min(36, Math.max(14, (0.24 / vSpan) * plotW));
        const grad = ctx.createLinearGradient(sx, 0, sx + wipeW, 0);
        grad.addColorStop(0, 'rgba(252, 251, 248, 0.88)');
        grad.addColorStop(1, 'rgba(252, 251, 248, 0)');
        ctx.fillStyle = grad;
        ctx.fillRect(sx, 0, Math.min(wipeW, padLeft + plotW - sx), usableH);
      }

      ctx.strokeStyle = '#7A3B53';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(sx, 0);
      ctx.lineTo(sx, usableH);
      ctx.stroke();

      ctx.fillStyle = '#7A3B53';
      ctx.beginPath();
      ctx.arc(sx, 4, 3, 0, Math.PI * 2);
      ctx.fill();
    }

    // Bottom Time Axis Labels
    ctx.fillStyle = '#F7F4EE';
    ctx.fillRect(0, usableH + 1, mainW, bottomAxisH - 1);
    ctx.font = '400 10.5px "JetBrains Mono", monospace';
    ctx.fillStyle = '#575C59';
    ctx.textAlign = 'center';
    for (let t = firstMajor; t <= vEnd + 1e-6; t += majorStep) {
      const x = timeToX(t);
      if (x < padLeft + 18 || x > padLeft + plotW - 18) continue;
      ctx.fillText(`${t.toFixed(vSpan <= 12 ? 1 : 0)} s`, x, usableH + 17);
    }

    // Interactive Hover Crosshair & Physiological Readout
    const hoverRatio = viewRef.current.hoverXRatio;
    if (hoverRatio !== null && hoverRatio >= 0 && hoverRatio <= 1) {
      const hx = padLeft + hoverRatio * plotW;
      const ht = vStart + hoverRatio * vSpan;
      const sampleIdx = Math.min(tArr.length - 1, Math.max(0, lowerBound(tArr, ht)));
      const abdVal = abdArr[sampleIdx] ?? 0;
      const fecgVal = fecgArr[sampleIdx] ?? 0;

      // Local fetal BPM around cursor
      let localBpmTxt = '';
      if (fqrsT.length >= 2) {
        const pkIdx = lowerBound(fqrsT, ht);
        if (pkIdx > 0 && pkIdx < fqrsT.length) {
          const dt = fqrsT[pkIdx] - fqrsT[pkIdx - 1];
          if (dt > 0.18 && dt < 1.2) {
            localBpmTxt = ` · ${(60 / dt).toFixed(0)} bpm`;
          }
        }
      }

      ctx.save();
      ctx.strokeStyle = 'rgba(27, 30, 29, 0.35)';
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hx, 0);
      ctx.lineTo(hx, usableH);
      ctx.stroke();
      ctx.restore();

      // Floating readout pill in top-right
      const readout = `t ${ht.toFixed(3)} s  |  Abd ${abdVal >= 0 ? '+' : ''}${abdVal.toFixed(2)}  |  fECG ${fecgVal >= 0 ? '+' : ''}${fecgVal.toFixed(2)}${localBpmTxt}`;
      ctx.font = '400 10.8px "JetBrains Mono", monospace';
      const tw = ctx.measureText(readout).width + 18;
      const rx = mainW - padRight - tw;
      const ry = 8;

      ctx.fillStyle = 'rgba(250, 248, 244, 0.94)';
      ctx.strokeStyle = 'rgba(27, 30, 29, 0.16)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(rx, ry, tw, 22, 5);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = '#1B1E1D';
      ctx.textAlign = 'left';
      ctx.fillText(readout, rx + 9, ry + 14.5);
    }

    ctx.restore();

    // ------------ 2. 60-SECOND MINIMAP SCRUBBER ------------
    mctx.save();
    mctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    mctx.fillStyle = '#F5F2EB';
    mctx.fillRect(0, 0, miniW, miniH);

    const mPad = 14;
    const mW = Math.max(60, miniW - mPad * 2);

    // Draw full 60s fECG envelope
    const buckets = Math.min(fecgArr.length, Math.floor(mW));
    const ptsPerB = fecgArr.length / Math.max(1, buckets);
    const fMin = ranges.fecg.min;
    const fSpan = Math.max(1e-6, ranges.fecg.max - fMin);

    mctx.strokeStyle = 'rgba(122, 59, 83, 0.52)';
    mctx.lineWidth = 1;
    mctx.beginPath();
    for (let b = 0; b < buckets; b++) {
      const s0 = Math.floor(b * ptsPerB);
      const s1 = Math.min(fecgArr.length - 1, Math.floor((b + 1) * ptsPerB));
      let mn = Infinity;
      let mx = -Infinity;
      for (let i = s0; i <= s1; i++) {
        const v = fecgArr[i];
        if (Number.isFinite(v)) {
          if (v < mn) mn = v;
          if (v > mx) mx = v;
        }
      }
      if (!Number.isFinite(mn)) continue;
      const x = mPad + (b / buckets) * mW;
      const y1 = miniH - 9 - ((mx - fMin) / fSpan) * (miniH - 16);
      const y2 = miniH - 9 - ((mn - fMin) / fSpan) * (miniH - 16);
      mctx.moveTo(x, y1);
      mctx.lineTo(x, Math.max(y1 + 1, y2));
    }
    mctx.stroke();

    // R-Peak density ticks along bottom of minimap
    mctx.strokeStyle = 'rgba(196, 69, 54, 0.65)';
    mctx.lineWidth = 1;
    mctx.beginPath();
    for (let k = 0; k < fqrsT.length; k++) {
      const rx = mPad + ((fqrsT[k] - tMin) / totalDuration) * mW;
      if (rx >= mPad && rx <= mPad + mW) {
        mctx.moveTo(rx, miniH - 6);
        mctx.lineTo(rx, miniH - 1);
      }
    }
    mctx.stroke();

    // Dim non-visible regions & frame active viewport window
    const winX = mPad + ((vStart - tMin) / totalDuration) * mW;
    const winW = Math.max(10, (vSpan / totalDuration) * mW);

    mctx.fillStyle = 'rgba(27, 30, 29, 0.065)';
    if (winX > mPad) {
      mctx.fillRect(mPad, 0, winX - mPad, miniH);
    }
    if (winX + winW < mPad + mW) {
      mctx.fillRect(winX + winW, 0, mPad + mW - (winX + winW), miniH);
    }

    mctx.fillStyle = 'rgba(255, 255, 255, 0.35)';
    mctx.fillRect(winX, 2, winW, miniH - 4);

    mctx.strokeStyle = 'rgba(27, 30, 29, 0.45)';
    mctx.lineWidth = 1.25;
    mctx.strokeRect(winX, 2, winW, miniH - 4);

    // Minimap start/end labels
    mctx.font = '400 9.5px "JetBrains Mono", monospace';
    mctx.fillStyle = '#858B87';
    mctx.textAlign = 'left';
    mctx.fillText(`${tMin.toFixed(0)}s`, mPad + 3, 11);
    mctx.textAlign = 'right';
    mctx.fillText(`${tMax.toFixed(0)}s`, mPad + mW - 3, 11);

    mctx.restore();
  }, [
    abdArr,
    fecgArr,
    fqrsT,
    fqrsVal,
    hasSignal,
    isPlaying,
    mqrsT,
    ranges,
    showMqrs,
    tArr,
    tMax,
    tMin,
    totalDuration,
  ]);

  // High-DPI ResizeObserver
  useEffect(() => {
    const mainWrap = mainWrapRef.current;
    const miniWrap = miniWrapRef.current;
    const mainCanvas = mainCanvasRef.current;
    const miniCanvas = miniCanvasRef.current;
    if (!mainWrap || !miniWrap || !mainCanvas || !miniCanvas) return;

    const syncSizes = () => {
      const dpr = Math.min(2.5, window.devicePixelRatio || 1);
      const mw = mainWrap.clientWidth || 900;
      const mh = mainWrap.clientHeight || 440;
      const sw = miniWrap.clientWidth || 900;
      const sh = miniWrap.clientHeight || 46;

      sizeRef.current = { mainW: mw, mainH: mh, miniW: sw, miniH: sh, dpr };

      mainCanvas.width = Math.round(mw * dpr);
      mainCanvas.height = Math.round(mh * dpr);
      miniCanvas.width = Math.round(sw * dpr);
      miniCanvas.height = Math.round(sh * dpr);

      renderCanvases();
    };

    syncSizes();
    const ro = new ResizeObserver(syncSizes);
    ro.observe(mainWrap);
    ro.observe(miniWrap);
    return () => ro.disconnect();
  }, [renderCanvases]);

  // Smooth Zoom / Pan Animation + Live 60 FPS Physiological Sweep Loop
  useEffect(() => {
    if (!hasSignal) return;
    let rafId = 0;
    let prevTime = performance.now();
    let flashTimeout: number | undefined;

    const tick = (now: number) => {
      const dt = Math.min(0.08, Math.max(0, (now - prevTime) / 1000));
      prevTime = now;

      let needsDraw = false;
      const v = viewRef.current;

      // Smooth interpolation when clicking scale presets
      if (v.targetSpan !== null && v.targetStart !== null) {
        const lerp = 1 - Math.pow(0.0015, dt);
        v.span += (v.targetSpan - v.span) * lerp;
        v.start += (v.targetStart - v.start) * lerp;
        needsDraw = true;
        if (
          Math.abs(v.targetSpan - v.span) < 0.015 &&
          Math.abs(v.targetStart - v.start) < 0.015
        ) {
          v.span = v.targetSpan;
          v.start = v.targetStart;
          v.targetSpan = null;
          v.targetStart = null;
        }
      }

      // Live Clinical Sweep Playhead
      if (isPlaying) {
        const prevSweep = v.sweepT;
        let nextSweep = prevSweep + dt * sweepSpeed;

        // Detect crossing of an fQRS peak to pulse heartbeat indicator
        if (fqrsT.length > 0) {
          const pkIdx = lowerBound(fqrsT, prevSweep);
          if (pkIdx < fqrsT.length && fqrsT[pkIdx] <= nextSweep) {
            setBeatFlash(true);
            window.clearTimeout(flashTimeout);
            flashTimeout = window.setTimeout(() => setBeatFlash(false), 110);
          }
        }

        if (nextSweep > tMax) {
          nextSweep = tMin;
          v.start = tMin;
        } else if (nextSweep > v.start + v.span) {
          // Advance window page smoothly like a clinical monitor
          v.start = clampStart(nextSweep - v.span * 0.08, v.span);
        }
        v.sweepT = nextSweep;
        needsDraw = true;
      }

      if (needsDraw) {
        renderCanvases();
      }

      if (isPlaying || v.targetSpan !== null) {
        rafId = requestAnimationFrame(tick);
      }
    };

    renderCanvases();
    if (isPlaying || viewRef.current.targetSpan !== null) {
      rafId = requestAnimationFrame(tick);
    }

    return () => {
      cancelAnimationFrame(rafId);
      window.clearTimeout(flashTimeout);
    };
  }, [clampStart, fqrsT, hasSignal, isPlaying, renderCanvases, sweepSpeed, tMax, tMin]);

  // Non-passive Wheel Listener on Main Canvas for Smooth Cursor-Anchored Zoom
  useEffect(() => {
    const wrap = mainWrapRef.current;
    if (!wrap || !hasSignal) return;

    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = wrap.getBoundingClientRect();
      const padLeft = 14;
      const plotW = Math.max(60, rect.width - 28);
      const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left - padLeft) / plotW));

      const v = viewRef.current;
      v.targetSpan = null;
      v.targetStart = null;

      // Horizontal trackpad scroll pans; vertical wheel zooms anchored at cursor
      if (Math.abs(e.deltaX) > Math.abs(e.deltaY) * 1.1) {
        const panSec = (e.deltaX / plotW) * v.span;
        v.start = clampStart(v.start + panSec, v.span);
      } else {
        const anchorT = v.start + ratio * v.span;
        const zoomFactor = e.deltaY > 0 ? 1.14 : 1 / 1.14;
        const nextSpan = Math.min(totalDuration, Math.max(2.0, v.span * zoomFactor));
        const nextStart = clampStart(anchorT - ratio * nextSpan, nextSpan);
        v.span = nextSpan;
        v.start = nextStart;
        setSelectedPresetSpan(-1);
      }
      renderCanvases();
    };

    wrap.addEventListener('wheel', onWheel, { passive: false });
    return () => wrap.removeEventListener('wheel', onWheel);
  }, [clampStart, hasSignal, renderCanvases, totalDuration]);

  const handleSelectTimeScale = (sec: number) => {
    const nextSpan = Math.min(totalDuration, sec);
    const v = viewRef.current;
    const centerT = v.start + v.span * 0.5;
    const nextStart = clampStart(centerT - nextSpan * 0.5, nextSpan);
    v.targetSpan = nextSpan;
    v.targetStart = nextStart;
    setSelectedPresetSpan(sec);

    // Kick animation loop
    let raf = 0;
    let last = performance.now();
    const stepAnim = (now: number) => {
      const dt = Math.min(0.06, (now - last) / 1000);
      last = now;
      if (v.targetSpan === null || v.targetStart === null) return;
      const lerp = 1 - Math.pow(0.0008, dt);
      v.span += (v.targetSpan - v.span) * lerp;
      v.start += (v.targetStart - v.start) * lerp;
      if (Math.abs(v.targetSpan - v.span) < 0.015) {
        v.span = v.targetSpan;
        v.start = v.targetStart;
        v.targetSpan = null;
        v.targetStart = null;
        renderCanvases();
        return;
      }
      renderCanvases();
      raf = requestAnimationFrame(stepAnim);
    };
    raf = requestAnimationFrame(stepAnim);
    return () => cancelAnimationFrame(raf);
  };

  const handleTogglePlay = () => {
    const v = viewRef.current;
    if (!isPlaying && (v.sweepT < v.start || v.sweepT >= v.start + v.span - 0.1)) {
      v.sweepT = v.start;
    }
    setIsPlaying((prev) => !prev);
  };

  const handleResetStudio = () => {
    setIsPlaying(false);
    const span = Math.min(8, totalDuration);
    viewRef.current.targetSpan = span;
    viewRef.current.targetStart = tMin;
    viewRef.current.sweepT = tMin;
    setSelectedPresetSpan(8);
    handleSelectTimeScale(8);
  };

  // Pointer Pan & Hover on Main Canvas
  const onMainPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    viewRef.current.targetSpan = null;
    viewRef.current.targetStart = null;
    dragRef.current = {
      active: true,
      mode: 'main',
      startX: e.clientX,
      initialViewStart: viewRef.current.start,
    };
  };

  const onMainPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const padLeft = 14;
    const plotW = Math.max(60, rect.width - 28);
    const ratio = (e.clientX - rect.left - padLeft) / plotW;

    viewRef.current.hoverXRatio = ratio >= 0 && ratio <= 1 ? ratio : null;
    viewRef.current.hoverY = e.clientY - rect.top;

    if (dragRef.current.active && dragRef.current.mode === 'main') {
      const dx = e.clientX - dragRef.current.startX;
      const dtSec = (dx / plotW) * viewRef.current.span;
      viewRef.current.start = clampStart(
        dragRef.current.initialViewStart - dtSec,
        viewRef.current.span
      );
    }
    renderCanvases();
  };

  const onMainPointerUpOrLeave = (e: React.PointerEvent<HTMLDivElement>) => {
    if (dragRef.current.active) {
      dragRef.current.active = false;
      try {
        e.currentTarget.releasePointerCapture(e.pointerId);
      } catch {
        // Ignore if not captured
      }
    }
    if (e.type === 'pointerleave') {
      viewRef.current.hoverXRatio = null;
      renderCanvases();
    }
  };

  // Pointer Scrub on 60s Minimap
  const scrubMinimapAt = (clientX: number) => {
    const wrap = miniWrapRef.current;
    if (!wrap) return;
    const rect = wrap.getBoundingClientRect();
    const mPad = 14;
    const mW = Math.max(60, rect.width - mPad * 2);
    const ratio = Math.min(1, Math.max(0, (clientX - rect.left - mPad) / mW));
    const centerT = tMin + ratio * totalDuration;
    viewRef.current.targetSpan = null;
    viewRef.current.targetStart = null;
    viewRef.current.start = clampStart(
      centerT - viewRef.current.span * 0.5,
      viewRef.current.span
    );
    if (isPlaying) {
      viewRef.current.sweepT = viewRef.current.start;
    }
    renderCanvases();
  };

  if (!hasSignal) {
    return (
      <section className="ecg-studio-section editorial-container">
        <div className="editorial-callout">
          No hay trazados electrocardiográficos reconstruidos disponibles para este registro.
        </div>
      </section>
    );
  }

  return (
    <section className="ecg-studio-section" aria-label="Estudio electrocardiográfico fetal">
      <div className="editorial-container">
        <div className="ecg-studio-header">
          <div>
            <h2 className="section-heading">
              Estudio Electrocardiográfico Fetal y Separación de Fuentes
            </h2>
            <p className="section-subcaption">
              {representativeWindow ? (
                <>
                  Ventana clínica representativa{' '}
                  <span className="mono">#{representativeWindow.ventana}</span> (
                  <span className="mono">
                    {representativeWindow.inicio_s.toFixed(0)}–
                    {representativeWindow.fin_s.toFixed(0)} s
                  </span>{' '}
                  · bSQI <span className="mono">{formatPct(representativeWindow.bsqi, 1)}</span>)
                </>
              ) : (
                <>Trazado sincronizado de 3 canales sobre papel milimetrado clínico</>
              )}
              {blockedBySqi && (
                <span style={{ color: 'var(--accent-inconclusive)', marginLeft: '0.5rem' }}>
                  · Precaución: segmento contaminado por ruido (bSQI &lt; 45%)
                </span>
              )}
            </p>
          </div>

          {/* Fluid Studio Controls */}
          <div className="ecg-toolbar">
            <button
              type="button"
              className={`sweep-btn ${isPlaying ? 'playing' : ''}`}
              onClick={handleTogglePlay}
            >
              {isPlaying ? (
                <Pause size={13.5} strokeWidth={1.8} />
              ) : (
                <Play size={13.5} strokeWidth={1.8} />
              )}
              <span>{isPlaying ? 'Pausar Barrido' : 'Barrido Clínico'}</span>
              <span className={`beat-flash-dot ${beatFlash ? 'pulse' : ''}`} />
            </button>

            <div className="segmented-scales" aria-label="Velocidad de barrido">
              {([1, 0.5] as const).map((spd) => (
                <button
                  key={spd}
                  type="button"
                  className={`scale-chip ${sweepSpeed === spd ? 'active' : ''}`}
                  onClick={() => setSweepSpeed(spd)}
                  title={`Velocidad fisiológica ${spd}×`}
                >
                  {spd}×
                </button>
              ))}
            </div>

            <div className="segmented-scales" role="group" aria-label="Escala temporal">
              {TIME_SCALES.map((sec) => (
                <button
                  key={sec}
                  type="button"
                  className={`scale-chip ${selectedPresetSpan === sec ? 'active' : ''}`}
                  onClick={() => handleSelectTimeScale(sec)}
                >
                  {sec} s
                </button>
              ))}
            </div>

            <button
              type="button"
              className="icon-step-btn"
              onClick={handleResetStudio}
              title="Restablecer vista inicial (8 s)"
              aria-label="Restablecer vista"
            >
              <RotateCcw size={14.5} strokeWidth={1.6} />
            </button>
          </div>
        </div>
      </div>

      {/* Full-Width Editorial Paper Sheet within Container */}
      <div className="editorial-container">
        <div className="ecg-paper-frame">
          <div
            ref={mainWrapRef}
            className="ecg-main-canvas-wrap"
            onPointerDown={onMainPointerDown}
            onPointerMove={onMainPointerMove}
            onPointerUp={onMainPointerUpOrLeave}
            onPointerCancel={onMainPointerUpOrLeave}
            onPointerLeave={onMainPointerUpOrLeave}
          >
            <canvas ref={mainCanvasRef} className="ecg-canvas" />
          </div>

          {/* 60s Scrubber Minimap */}
          <div
            ref={miniWrapRef}
            className="ecg-scrubber-wrap"
            title="Minimapa de 60 s — haga clic o arrastre para desplazarse"
            onPointerDown={(e) => {
              e.currentTarget.setPointerCapture(e.pointerId);
              dragRef.current = {
                active: true,
                mode: 'mini',
                startX: e.clientX,
                initialViewStart: viewRef.current.start,
              };
              scrubMinimapAt(e.clientX);
            }}
            onPointerMove={(e) => {
              if (dragRef.current.active && dragRef.current.mode === 'mini') {
                scrubMinimapAt(e.clientX);
              }
            }}
            onPointerUp={(e) => {
              if (dragRef.current.active) {
                dragRef.current.active = false;
                try {
                  e.currentTarget.releasePointerCapture(e.pointerId);
                } catch {
                  // Ignore
                }
              }
            }}
          >
            <canvas ref={miniCanvasRef} className="ecg-canvas" />
          </div>
        </div>

        {/* Minimalist Legend & Interaction Guide */}
        <div className="ecg-legend-footer">
          <div className="legend-items">
            <span className="legend-swatch-item">
              <span className="legend-line" style={{ background: 'var(--trace-abd)' }} />
              <span>Abdominal Ch1</span>
            </span>
            <span className="legend-swatch-item">
              <span className="legend-line" style={{ background: 'var(--trace-fecg)' }} />
              <span>fECG Aislado (TS-SVD + FastICA)</span>
            </span>
            <span className="legend-swatch-item">
              <span className="legend-line" style={{ background: 'var(--trace-fqrs)' }} />
              <span>Señal fQRS</span>
            </span>
            <span className="legend-swatch-item">
              <span className="legend-rpeak-circle" />
              <span>Picos R Fetales ({fqrsT.length})</span>
            </span>
            {mqrsT.length > 0 && (
              <button
                type="button"
                onClick={() => setShowMqrs((v) => !v)}
                style={{
                  border: 'none',
                  background: 'transparent',
                  padding: 0,
                  cursor: 'pointer',
                  fontSize: '0.75rem',
                  color: showMqrs ? 'var(--ink-primary)' : 'var(--ink-tertiary)',
                  textDecoration: 'underline',
                  textUnderlineOffset: 3,
                }}
              >
                {showMqrs ? 'Ocultar marcas mQRS maternas' : 'Mostrar marcas mQRS maternas'}
              </button>
            )}
          </div>

          <span style={{ color: 'var(--ink-tertiary)', fontSize: '0.73rem' }}>
            Arrastre para desplazar · Rueda para zoom preciso · Pase el cursor para medir amplitud
          </span>
        </div>
      </div>
    </section>
  );
};
