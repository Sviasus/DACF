import React, { useEffect, useMemo, useState } from 'react';
import { fetchShapExplanation } from '../api/client';
import type { ShapMetaPayload, ShapResponse } from '../types/api';
import { formatFixed, formatPct, safeNumber } from '../utils/clinicalVerdict';

interface ShapSectionProps {
  analysisId: string;
  shapMeta?: ShapMetaPayload | null;
  blockedBySqiClient: boolean;
  bsqi: number;
  shapCache: React.MutableRefObject<Map<string, ShapResponse>>;
}

export const ShapSection: React.FC<ShapSectionProps> = ({
  analysisId,
  shapMeta,
  blockedBySqiClient,
  bsqi,
  shapCache,
}) => {
  const [data, setData] = useState<ShapResponse | null>(() => {
    return shapCache.current.get(analysisId) ?? null;
  });
  const [loading, setLoading] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [showAll, setShowAll] = useState<boolean>(false);
  const [barsMounted, setBarsMounted] = useState<boolean>(false);

  useEffect(() => {
    setBarsMounted(false);
    setErrorMsg(null);

    if (blockedBySqiClient) {
      setData(null);
      setLoading(false);
      return;
    }

    const cached = shapCache.current.get(analysisId);
    if (cached) {
      setData(cached);
      setLoading(false);
      const id = requestAnimationFrame(() => setBarsMounted(true));
      return () => cancelAnimationFrame(id);
    }

    const controller = new AbortController();
    setLoading(true);

    fetchShapExplanation(analysisId, controller.signal)
      .then((res) => {
        shapCache.current.set(analysisId, res);
        setData(res);
        setLoading(false);
        requestAnimationFrame(() => setBarsMounted(true));
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setLoading(false);
        setErrorMsg(
          err instanceof Error
            ? err.message
            : 'No fue posible calcular la atribución SHAP para este registro.'
        );
      });

    return () => controller.abort();
  }, [analysisId, blockedBySqiClient, shapCache]);

  const isBlocked = Boolean(
    blockedBySqiClient || data?.blocked_by_sqi || data?.bloqueado_por_sqi
  );

  const sortedContributions = useMemo(() => {
    if (!data?.contributions) return [];
    return [...data.contributions].sort(
      (a, b) => Math.abs(b.shap_value) - Math.abs(a.shap_value)
    );
  }, [data]);

  const visibleContributions = useMemo(() => {
    return showAll ? sortedContributions : sortedContributions.slice(0, 12);
  }, [showAll, sortedContributions]);

  const maxAbsShap = useMemo(() => {
    if (sortedContributions.length === 0) return 0.1;
    return Math.max(0.02, ...sortedContributions.map((c) => Math.abs(c.shap_value)));
  }, [sortedContributions]);

  // H-11 Guard Retention State
  if (isBlocked) {
    return (
      <div className="shap-container">
        <div className="editorial-callout">
          <div
            className="serif"
            style={{ fontSize: '1.16rem', fontWeight: 500, marginBottom: '0.35rem' }}
          >
            Explicabilidad Diagnóstica Retenida — Guardia H-11 (bSQI = {formatPct(bsqi, 1)} &lt; 45%)
          </div>
          <p style={{ margin: 0, fontSize: '0.86rem', color: 'var(--ink-secondary)', maxWidth: '72ch' }}>
            {data?.reason ||
              'Dado que el registro fue clasificado como «Señal No Concluyente — Reposicionar Electrodos», se retiene el desglose aditivo de probabilidad patológica para evitar interpretar intervalos RR contaminados por artefactos electromiográficos o pérdida de contacto.'}
          </p>
        </div>
      </div>
    );
  }

  // Elegant Warm Skeleton Loading State
  if (loading) {
    return (
      <div className="shap-container" aria-busy="true">
        <div style={{ marginBottom: '1.25rem' }}>
          <div className="serif" style={{ fontSize: '1.12rem', color: 'var(--ink-primary)' }}>
            Calculando contribuciones aditivas sobre el ensamble completo...
          </div>
          <p style={{ margin: '0.2rem 0 0 0', fontSize: '0.8rem', color: 'var(--ink-tertiary)' }}>
            Evaluando <span className="mono">predict_proba</span> frente al fondo clínico balanceado
            de 24 pacientes de referencia (NIFEA DB).
          </p>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
          {Array.from({ length: 8 }).map((_, idx) => (
            <div
              key={idx}
              style={{
                display: 'grid',
                gridTemplateColumns: '200px 90px 1fr 70px',
                gap: '1rem',
                alignItems: 'center',
              }}
            >
              <div className="shimmer-line" style={{ height: 14, width: `${78 - (idx % 3) * 12}%` }} />
              <div className="shimmer-line" style={{ height: 13, width: '65%', justifySelf: 'end' }} />
              <div className="shimmer-line" style={{ height: 12, width: `${85 - idx * 7}%` }} />
              <div className="shimmer-line" style={{ height: 13, width: '70%', justifySelf: 'end' }} />
            </div>
          ))}
        </div>
      </div>
    );
  }

  if (errorMsg) {
    return (
      <div className="shap-container">
        <div className="editorial-callout alerta">
          <strong>Explicabilidad SHAP no disponible:</strong> {errorMsg}
        </div>
      </div>
    );
  }

  if (!data || sortedContributions.length === 0) {
    return (
      <div className="shap-container">
        <div className="editorial-callout">
          No se encontraron contribuciones SHAP para la ventana seleccionada.
        </div>
      </div>
    );
  }

  const baseVal = safeNumber(data.base_value, 0);
  const sumPhi = safeNumber(data.sum_contributions, 0);
  const probShap = safeNumber(data.prob_shap, baseVal + sumPhi);
  const winInfo = data.ventana_info ?? (shapMeta?.ventana ? {
    ventana: shapMeta.ventana,
    inicio_s: shapMeta.inicio_s ?? 0,
    fin_s: shapMeta.fin_s ?? 60,
    bsqi: shapMeta.bsqi ?? bsqi,
    prob: shapMeta.prob_ventana ?? probShap,
  } : null);

  return (
    <div className="shap-container">
      {/* Editorial Intro & Additive Verification Equation */}
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'flex-end',
          flexWrap: 'wrap',
          gap: '1rem',
          marginBottom: '1rem',
        }}
      >
        <div>
          <h3 className="pane-title" style={{ fontSize: '1.22rem' }}>
            Descomposición Aditiva del Ensamble Clínico (SHAP H-07)
          </h3>
          <p className="pane-subtitle" style={{ margin: 0 }}>
            Impacto individual de cada biomarcador sobre la probabilidad calibrada de arritmia
            respecto al valor esperado poblacional
          </p>
        </div>

        {winInfo && (
          <div style={{ fontSize: '0.78rem', color: 'var(--ink-secondary)' }}>
            Perfil explicado: Ventana <span className="mono">#{winInfo.ventana}</span> (
            <span className="mono">
              {winInfo.inicio_s.toFixed(0)}–{winInfo.fin_s.toFixed(0)} s
            </span>{' '}
            · bSQI <span className="mono">{formatPct(winInfo.bsqi, 1)}</span>)
          </div>
        )}
      </div>

      {/* Additive Equation Verification Bar */}
      <div className="shap-equation-strip">
        <div
          className="mono"
          style={{ fontSize: '0.82rem', color: 'var(--ink-primary)', display: 'flex', flexWrap: 'wrap', gap: '0.6rem' }}
        >
          <span>
            <span style={{ color: 'var(--ink-tertiary)' }}>Valor base E[f(X)] = </span>
            <strong>{baseVal.toFixed(3)}</strong> ({formatPct(baseVal, 1)})
          </span>
          <span style={{ color: 'var(--ink-tertiary)' }}>+</span>
          <span>
            <span style={{ color: 'var(--ink-tertiary)' }}>Σ φᵢ = </span>
            <strong
              style={{
                color: sumPhi >= 0 ? 'var(--accent-alerta)' : 'var(--accent-normal)',
              }}
            >
              {sumPhi >= 0 ? '+' : ''}
              {sumPhi.toFixed(3)}
            </strong>
          </span>
          <span style={{ color: 'var(--ink-tertiary)' }}>=</span>
          <span>
            <span style={{ color: 'var(--ink-tertiary)' }}>P(Arritmia) ventana = </span>
            <strong>
              {probShap.toFixed(3)} ({formatPct(probShap, 1)})
            </strong>
          </span>
        </div>

        <div style={{ display: 'flex', gap: '1.1rem', fontSize: '0.75rem', color: 'var(--ink-secondary)' }}>
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.38rem' }}>
            <span
              style={{
                width: 10,
                height: 10,
                borderRadius: 2,
                background: 'var(--accent-normal)',
                display: 'inline-block',
              }}
            />
            Hacia Control Sano (−φ)
          </span>
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.38rem' }}>
            <span
              style={{
                width: 10,
                height: 10,
                borderRadius: 2,
                background: 'var(--accent-alerta)',
                display: 'inline-block',
              }}
            />
            Hacia Arritmia (+φ)
          </span>
        </div>
      </div>

      {/* Diverging Contribution Bars */}
      <div className="shap-rows" role="list">
        {visibleContributions.map((item) => {
          const phi = safeNumber(item.shap_value, 0);
          const isPos = phi >= 0;
          // Each half-track represents up to maxAbsShap (50% of container width)
          const halfPct = Math.min(49, (Math.abs(phi) / maxAbsShap) * 48);
          const displayWidth = barsMounted ? `${Math.max(0.8, halfPct)}%` : '0%';

          return (
            <div key={item.feature} className="shap-row" role="listitem">
              <div className="shap-feature-name" title={item.feature}>
                {item.label || item.feature}
              </div>

              <div className="shap-raw-val">
                {item.raw_value !== null && item.raw_value !== undefined
                  ? `${formatFixed(item.raw_value, Math.abs(item.raw_value) < 10 ? 2 : 1)}${
                      item.unit ? ` ${item.unit}` : ''
                    }`
                  : '—'}
              </div>

              <div className="shap-diverging-track" aria-hidden="true">
                <div className="shap-zero-axis" />
                <div
                  className={`shap-bar ${isPos ? 'positive' : 'negative'}`}
                  style={{ width: displayWidth }}
                />
              </div>

              <div className={`shap-delta-val ${isPos ? 'positive' : 'negative'}`}>
                {isPos ? '+' : '−'}
                {Math.abs(phi).toFixed(3)}
              </div>
            </div>
          );
        })}
      </div>

      {sortedContributions.length > 12 && (
        <div style={{ marginTop: '1rem' }}>
          <button
            type="button"
            className="ghost-text-btn"
            onClick={() => setShowAll((prev) => !prev)}
          >
            {showAll
              ? 'Mostrar únicamente los 12 biomarcadores principales'
              : `Ver los ${sortedContributions.length} biomarcadores del ensamble`}
          </button>
        </div>
      )}
    </div>
  );
};
