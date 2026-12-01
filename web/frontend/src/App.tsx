import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Activity, BarChart3, Layers, type LucideIcon, RefreshCw, Sparkles } from 'lucide-react';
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

type WorkspaceTab = 'ecg' | 'fhrv' | 'shap' | 'windows';

const WORKSPACE_TABS: Array<{
  id: WorkspaceTab;
  label: string;
  hint: string;
  Icon: LucideIcon;
}> = [
  {
    id: 'ecg',
    label: 'Monitor ECG Fetal',
    hint: 'Señal abdominal, fECG aislado y complejos fQRS',
    Icon: Activity,
  },
  {
    id: 'fhrv',
    label: 'Variabilidad (fHRV)',
    hint: 'Tacograma RR, geometría de Poincaré y densidad',
    Icon: BarChart3,
  },
  {
    id: 'shap',
    label: 'Explicabilidad (SHAP)',
    hint: 'Contribución de cada biomarcador al veredicto',
    Icon: Sparkles,
  },
  {
    id: 'windows',
    label: 'Ventanas y Biomarcadores',
    hint: 'Secuencia de 60 s y tabla fisiológica completa',
    Icon: Layers,
  },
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

  const [activeTab, setActiveTab] = useState<WorkspaceTab>('ecg');
  const [underlineStyle, setUnderlineStyle] = useState<{ left: number; width: number }>({
    left: 0,
    width: 0,
  });

  const tabRefs = useRef<Record<WorkspaceTab, HTMLButtonElement | null>>({
    ecg: null,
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

  const currentTabMeta = WORKSPACE_TABS.find((t) => t.id === activeTab);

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
            height: 2.5,
            zIndex: 100,
            background:
              'linear-gradient(90deg, transparent 0%, var(--blue-pastel) 50%, transparent 100%)',
            backgroundSize: '200% 100%',
            animation: 'warmShimmer 1.05s linear infinite',
          }}
        />
      )}

      {/* Calm Pastel-Blue Instrument Header */}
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

      {/* Main Clinical Workspace (2 Clear Gestalt Regions) */}
      <main style={{ flex: 1 }}>
        {connectionError ? (
          <div className="editorial-container" style={{ paddingTop: '3.5rem', paddingBottom: '3.5rem' }}>
            <div className="clinical-sheet" style={{ padding: '2rem', maxWidth: 580 }}>
              <div
                className="serif"
                style={{ fontSize: '1.75rem', marginBottom: '0.55rem', color: 'var(--ink-primary)' }}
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
          <div className="editorial-container main-workspace-stack" aria-busy="true">
            <div className="clinical-sheet" style={{ padding: '1.85rem' }}>
              <div className="shimmer-line" style={{ width: 260, height: 14, marginBottom: '1.2rem' }} />
              <div className="shimmer-line" style={{ width: '50%', height: 38, marginBottom: '0.9rem' }} />
              <div className="shimmer-line" style={{ width: '65%', height: 15, marginBottom: '1.8rem' }} />
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '1.2rem' }}>
                {Array.from({ length: 4 }).map((_, i) => (
                  <div key={i}>
                    <div className="shimmer-line" style={{ width: '70%', height: 12, marginBottom: 8 }} />
                    <div className="shimmer-line" style={{ width: '48%', height: 24 }} />
                  </div>
                ))}
              </div>
            </div>
            <div className="clinical-sheet" style={{ padding: '1.85rem' }}>
              <div className="shimmer-line" style={{ width: '100%', height: 420 }} />
            </div>
          </div>
        ) : (
          <div
            className="editorial-container main-workspace-stack"
            style={{
              opacity: isAnalyzing ? 0.72 : 1,
              transition: 'opacity 0.25s var(--ease-editorial)',
            }}
          >
            {analysisError && (
              <div className="editorial-callout alerta">
                <strong>Aviso de procesamiento:</strong> {analysisError}
              </div>
            )}

            {analysis && evaluatedVerdict && (
              <>
                {/* TIER 1: Síntesis Clínica (Veredicto + 4 Signos Vitales) */}
                <VerdictHero
                  analysis={analysis}
                  evaluated={evaluatedVerdict}
                  threshold={threshold}
                  onChangeThreshold={setThreshold}
                />

                {/* TIER 2: Área de Exploración Focalizada (Divulgación Progresiva) */}
                <section
                  className="workspace-sheet"
                  aria-label="Exploración detallada de señal y biomarcadores"
                >
                  <div className="workspace-tabs-header">
                    <div className="editorial-tabs-bar" role="tablist">
                      {WORKSPACE_TABS.map(({ id, label, Icon }) => {
                        const isActive = activeTab === id;
                        return (
                          <button
                            key={id}
                            ref={(el) => {
                              tabRefs.current[id] = el;
                            }}
                            type="button"
                            role="tab"
                            aria-selected={isActive}
                            className={`editorial-tab-btn ${isActive ? 'active' : ''}`}
                            onClick={() => setActiveTab(id)}
                          >
                            <Icon size={15} strokeWidth={isActive ? 2 : 1.7} />
                            <span>{label}</span>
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

                    {currentTabMeta && (
                      <span className="workspace-tab-hint">{currentTabMeta.hint}</span>
                    )}
                  </div>

                  <div className="workspace-panel-body" role="tabpanel">
                    {activeTab === 'ecg' && (
                      <FecgCanvasStudio
                        waveforms={analysis.waveforms}
                        representativeWindow={analysis.representative_window}
                        blockedBySqi={evaluatedVerdict.bloqueadoPorSqi}
                      />
                    )}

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
                  </div>
                </section>
              </>
            )}
          </div>
        )}
      </main>

      {/* Calm Colophon Footer */}
      <footer className="editorial-footer">
        <div className="editorial-container editorial-footer-inner">
          <span>
            CardioFetal · Procesamiento no invasivo ni-fECG (TS-SVD + FastICA + Selector bSQI)
          </span>
          <span>
            Sistema de apoyo clínico asistido · Guardia de calidad H-11 (bSQI &lt; 45%) y
            explicabilidad H-07
          </span>
        </div>
      </footer>
    </div>
  );
};

export default App;
