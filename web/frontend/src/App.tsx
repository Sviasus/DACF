import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import {
  analyzePreset,
  analyzeUpload,
  fetchCatalog,
  fetchHealth,
} from './api/client';
import { FecgCanvasStudio } from './components/FecgCanvasStudio';
import { FhrvSection } from './components/FhrvSection';
import { InstrumentHeader, type SourceMode } from './components/InstrumentHeader';
import { ShapSection } from './components/ShapSection';
import { UploadSheet } from './components/UploadSheet';
import { VerdictHero } from './components/VerdictHero';
import { WindowsBiomarkersSection } from './components/WindowsBiomarkersSection';
import type {
  AnalysisResponse,
  BsqiThresholds,
  CatalogDataset,
  ShapResponse,
} from './types/api';
import { evaluateClientVerdict, safeNumber } from './utils/clinicalVerdict';

type AnalyticalTab = 'fhrv' | 'shap' | 'windows';

const ANALYTICAL_TABS: Array<{ id: AnalyticalTab; label: string }> = [
  { id: 'fhrv', label: 'Dinámica del Ritmo (fHRV)' },
  { id: 'shap', label: 'Explicabilidad Clínica (SHAP)' },
  { id: 'windows', label: 'Secuencia Multiventana y Biomarcadores' },
];

export const App: React.FC = () => {
  const [modelLoaded, setModelLoaded] = useState<boolean>(false);
  const [datasets, setDatasets] = useState<Record<string, CatalogDataset>>({});
  const [defaultThreshold, setDefaultThreshold] = useState<number>(0.4138);
  const [threshold, setThreshold] = useState<number>(0.4138);
  const [bsqiThresholds, setBsqiThresholds] = useState<BsqiThresholds>({
    block: 0.45,
    optimal: 0.75,
  });

  const [activeSource, setActiveSource] = useState<SourceMode>('nifea');
  const [lastPresetSource, setLastPresetSource] = useState<'nifea' | 'cinc_a' | 'cinc_b'>('nifea');
  const [activeRecordId, setActiveRecordId] = useState<string>('');

  const [analysis, setAnalysis] = useState<AnalysisResponse | null>(null);
  const [isBooting, setIsBooting] = useState<boolean>(true);
  const [isAnalyzing, setIsAnalyzing] = useState<boolean>(false);
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [analysisError, setAnalysisError] = useState<string | null>(null);

  const [activeTab, setActiveTab] = useState<AnalyticalTab>('fhrv');
  const [underlineStyle, setUnderlineStyle] = useState<{ left: number; width: number }>({
    left: 0,
    width: 0,
  });

  const tabRefs = useRef<Record<AnalyticalTab, HTMLButtonElement | null>>({
    fhrv: null,
    shap: null,
    windows: null,
  });

  const activeRequestAbort = useRef<AbortController | null>(null);
  const shapCacheRef = useRef<Map<string, ShapResponse>>(new Map());
  const thresholdRef = useRef<number>(threshold);
  thresholdRef.current = threshold;

  const runPresetAnalysis = useCallback(async (datasetId: string, recordId: string) => {
    activeRequestAbort.current?.abort();
    const controller = new AbortController();
    activeRequestAbort.current = controller;

    setIsAnalyzing(true);
    setAnalysisError(null);

    try {
      const res = await analyzePreset(
        {
          dataset: datasetId,
          record_id: recordId,
          threshold: thresholdRef.current,
        },
        controller.signal
      );
      if (controller.signal.aborted) return;
      setAnalysis(res);
      if (res.error) {
        setAnalysisError(res.error);
      }
    } catch (err: unknown) {
      if (controller.signal.aborted) return;
      setAnalysisError(
        err instanceof Error
          ? err.message
          : 'Error al procesar el registro clínico seleccionado.'
      );
    } finally {
      if (!controller.signal.aborted) {
        setIsAnalyzing(false);
      }
    }
  }, []);

  const initializeSystem = useCallback(async () => {
    setIsBooting(true);
    setConnectionError(null);
    try {
      const [healthRes, catalogRes] = await Promise.all([
        fetchHealth().catch(() => null),
        fetchCatalog(),
      ]);

      if (healthRes) {
        setModelLoaded(Boolean(healthRes.model_loaded));
      } else {
        setModelLoaded(true);
      }

      const defThr = safeNumber(
        catalogRes.default_threshold ?? healthRes?.default_threshold,
        0.4138
      );
      setDefaultThreshold(defThr);
      setThreshold(defThr);
      thresholdRef.current = defThr;

      if (catalogRes.bsqi_thresholds) {
        setBsqiThresholds(catalogRes.bsqi_thresholds);
      }

      const dsMap = catalogRes.datasets ?? {};
      setDatasets(dsMap);

      // Select initial clinical preset
      const initialDsKey: 'nifea' | 'cinc_a' | 'cinc_b' = dsMap.nifea
        ? 'nifea'
        : dsMap.cinc_a
          ? 'cinc_a'
          : 'cinc_b';
      const initialRecords = dsMap[initialDsKey]?.records ?? [];

      setIsBooting(false);

      if (initialRecords.length > 0) {
        const preferred = initialRecords.find((r) => r.id === 'NR_02') ?? initialRecords[0];
        const firstId = preferred.id;
        setActiveSource(initialDsKey);
        setLastPresetSource(initialDsKey);
        setActiveRecordId(firstId);
        await runPresetAnalysis(initialDsKey, firstId);
      }
    } catch (err: unknown) {
      setIsBooting(false);
      setConnectionError(
        err instanceof Error
          ? err.message
          : 'No fue posible establecer comunicación con el servidor clínico (/api).'
      );
    }
  }, [runPresetAnalysis]);

  useEffect(() => {
    void initializeSystem();
    return () => {
      activeRequestAbort.current?.abort();
    };
  }, [initializeSystem]);

  // Measure sliding underline for lower analytical tabs
  const syncTabUnderline = useCallback(() => {
    const el = tabRefs.current[activeTab];
    if (!el) return;
    setUnderlineStyle({
      left: el.offsetLeft,
      width: el.offsetWidth,
    });
  }, [activeTab]);

  useEffect(() => {
    syncTabUnderline();
    window.addEventListener('resize', syncTabUnderline);
    return () => window.removeEventListener('resize', syncTabUnderline);
  }, [syncTabUnderline, analysis]);

  const handleSelectSource = (source: SourceMode) => {
    setActiveSource(source);
    if (source === 'upload') return;

    setLastPresetSource(source);
    const ds = datasets[source];
    const recs = ds?.records ?? [];
    if (recs.length > 0) {
      const targetRec = recs.some((r) => r.id === activeRecordId)
        ? activeRecordId
        : recs[0].id;
      setActiveRecordId(targetRec);
      void runPresetAnalysis(source, targetRec);
    }
  };

  const handleSelectRecord = (datasetId: string, recordId: string) => {
    setActiveRecordId(recordId);
    void runPresetAnalysis(datasetId, recordId);
  };

  const handleUploadSubmit = async (files: File[], fs: number) => {
    activeRequestAbort.current?.abort();
    const controller = new AbortController();
    activeRequestAbort.current = controller;

    setIsAnalyzing(true);
    setAnalysisError(null);

    try {
      const res = await analyzeUpload(
        {
          files,
          fs,
          threshold: thresholdRef.current,
        },
        controller.signal
      );
      if (controller.signal.aborted) return;
      setAnalysis(res);
      if (res.error) {
        setAnalysisError(res.error);
      }
    } catch (err: unknown) {
      if (controller.signal.aborted) return;
      setAnalysisError(
        err instanceof Error ? err.message : 'Error al procesar el archivo subido.'
      );
    } finally {
      if (!controller.signal.aborted) {
        setIsAnalyzing(false);
      }
    }
  };

  // Real-time 0 ms client verdict evaluation respecting H-11 and clinical threshold
  const evaluatedVerdict = useMemo(() => {
    if (!analysis?.verdict) return null;
    const rawBsqi = safeNumber(analysis.verdict.bsqi ?? analysis.summary?.bsqi, 0);
    const rawProb = safeNumber(analysis.verdict.prob_patologia, 0);
    return evaluateClientVerdict({
      probPatologia: rawProb,
      umbralClinico: threshold,
      bsqi: rawBsqi,
      thresholds: bsqiThresholds,
    });
  }, [analysis, bsqiThresholds, threshold]);

  return (
    <div className="app-shell">
      {/* Subtle Top Progress Hairline During Signal Inference */}
      {isAnalyzing && (
        <div
          style={{
            position: 'fixed',
            top: 0,
            left: 0,
            right: 0,
            height: 2,
            zIndex: 100,
            background:
              'linear-gradient(90deg, transparent 0%, var(--trace-fecg) 50%, transparent 100%)',
            backgroundSize: '200% 100%',
            animation: 'warmShimmer 1.1s linear infinite',
          }}
        />
      )}

      {/* Calm Instrument Header */}
      <InstrumentHeader
        modelLoaded={modelLoaded}
        datasets={datasets}
        activeSource={activeSource}
        onSelectSource={handleSelectSource}
        activeRecordId={activeRecordId}
        onSelectRecord={handleSelectRecord}
        threshold={threshold}
        defaultThreshold={defaultThreshold}
        onChangeThreshold={setThreshold}
        bsqi={evaluatedVerdict ? evaluatedVerdict.bsqi : null}
        qualityLevel={evaluatedVerdict ? evaluatedVerdict.nivelCalidad : null}
        isLoading={isAnalyzing}
      />

      {/* External File Upload Band */}
      {activeSource === 'upload' && (
        <UploadSheet
          isUploading={isAnalyzing}
          onSubmitUpload={handleUploadSubmit}
          hasExistingAnalysis={Boolean(analysis)}
          onClose={() => setActiveSource(lastPresetSource)}
        />
      )}

      {/* Main Clinical Workspace */}
      <main style={{ flex: 1 }}>
        {connectionError ? (
          <div className="editorial-container" style={{ paddingTop: '4rem', paddingBottom: '4rem' }}>
            <div style={{ maxWidth: 560 }}>
              <div
                className="serif"
                style={{ fontSize: '1.85rem', marginBottom: '0.6rem', color: 'var(--ink-primary)' }}
              >
                Servicio Clínico en Espera de Conexión
              </div>
              <p style={{ color: 'var(--ink-secondary)', fontSize: '0.92rem', marginBottom: '1.4rem' }}>
                {connectionError}. Verifique que el servidor FastAPI se encuentre activo en{' '}
                <span className="mono">http://127.0.0.1:8000</span>.
              </p>
              <button
                type="button"
                className="upload-primary-btn"
                onClick={() => void initializeSystem()}
              >
                <RefreshCw size={14} strokeWidth={1.7} />
                Reintentar conexión
              </button>
            </div>
          </div>
        ) : isBooting || (!analysis && isAnalyzing) ? (
          /* Warm Alabaster Editorial Skeleton */
          <div className="editorial-container" style={{ paddingTop: '2.6rem' }} aria-busy="true">
            <div className="shimmer-line" style={{ width: 290, height: 14, marginBottom: '1.4rem' }} />
            <div className="shimmer-line" style={{ width: '52%', height: 42, marginBottom: '1rem' }} />
            <div className="shimmer-line" style={{ width: '68%', height: 16, marginBottom: '0.5rem' }} />
            <div className="shimmer-line" style={{ width: '58%', height: 16, marginBottom: '2.4rem' }} />
            <div
              style={{
                borderTop: '1px solid var(--hairline)',
                borderBottom: '1px solid var(--hairline)',
                padding: '1.3rem 0',
                display: 'grid',
                gridTemplateColumns: 'repeat(5, 1fr)',
                gap: '1.5rem',
                marginBottom: '2.6rem',
              }}
            >
              {Array.from({ length: 5 }).map((_, i) => (
                <div key={i}>
                  <div className="shimmer-line" style={{ width: '65%', height: 12, marginBottom: 10 }} />
                  <div className="shimmer-line" style={{ width: '48%', height: 26 }} />
                </div>
              ))}
            </div>
            <div className="shimmer-line" style={{ width: '100%', height: 440, borderRadius: 6 }} />
          </div>
        ) : (
          <>
            {analysisError && (
              <div className="editorial-container" style={{ paddingTop: '1.5rem' }}>
                <div className="editorial-callout alerta">
                  <strong>Aviso de procesamiento:</strong> {analysisError}
                </div>
              </div>
            )}

            {analysis && evaluatedVerdict && (
              <div
                style={{
                  opacity: isAnalyzing ? 0.68 : 1,
                  transition: 'opacity 0.25s var(--ease-editorial)',
                }}
              >
                {/* 1. Editorial Verdict & Continuous Vital Signs Ribbon */}
                <VerdictHero
                  analysis={analysis}
                  evaluated={evaluatedVerdict}
                  threshold={threshold}
                  onChangeThreshold={setThreshold}
                />

                {/* 2. 60 FPS High-DPI Fetal ECG Studio */}
                <FecgCanvasStudio
                  waveforms={analysis.waveforms}
                  representativeWindow={analysis.representative_window}
                  blockedBySqi={evaluatedVerdict.bloqueadoPorSqi}
                />

                {/* 3. Lower Analytical Sections with Sliding Underline */}
                <section
                  className="analytical-section editorial-container"
                  aria-label="Análisis multiparamétrico y explicabilidad"
                >
                  <div className="editorial-tabs-bar" role="tablist">
                    {ANALYTICAL_TABS.map((tab) => {
                      const isActive = activeTab === tab.id;
                      return (
                        <button
                          key={tab.id}
                          ref={(el) => {
                            tabRefs.current[tab.id] = el;
                          }}
                          type="button"
                          role="tab"
                          aria-selected={isActive}
                          className={`editorial-tab-btn ${isActive ? 'active' : ''}`}
                          onClick={() => setActiveTab(tab.id)}
                        >
                          {tab.label}
                        </button>
                      );
                    })}
                    <div
                      className="tab-sliding-underline"
                      style={{
                        transform: `translateX(${underlineStyle.left}px)`,
                        width: `${underlineStyle.width}px`,
                      }}
                    />
                  </div>

                  {activeTab === 'fhrv' && (
                    <FhrvSection
                      fhrv={analysis.fhrv}
                      blockedBySqi={evaluatedVerdict.bloqueadoPorSqi}
                    />
                  )}

                  {activeTab === 'shap' && (
                    <ShapSection
                      analysisId={analysis.analysis_id}
                      shapMeta={analysis.shap_meta}
                      blockedBySqiClient={evaluatedVerdict.bloqueadoPorSqi}
                      bsqi={evaluatedVerdict.bsqi}
                      shapCache={shapCacheRef}
                    />
                  )}

                  {activeTab === 'windows' && (
                    <WindowsBiomarkersSection
                      windows={analysis.windows ?? []}
                      biomarkers={analysis.biomarkers ?? []}
                      representativeWindow={analysis.representative_window}
                      threshold={threshold}
                      bsqiBlockThreshold={bsqiThresholds.block}
                    />
                  )}
                </section>
              </div>
            )}
          </>
        )}
      </main>

      {/* Quiet Editorial Colophon */}
      <footer className="editorial-footer">
        <div className="editorial-container editorial-footer-inner">
          <span>
            CardioFetal · Procesamiento bioeléctrico abdominal no invasivo (TS-SVD + FastICA +
            Guardia bSQI H-11)
          </span>
          <span>
            Instrumento de apoyo a la decisión clínica perinatal · No sustituye el criterio
            cardiológico especializado
          </span>
        </div>
      </footer>
    </div>
  );
};
