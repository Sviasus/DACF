import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Search,
  SlidersHorizontal,
  Upload,
} from 'lucide-react';
import type { CatalogDataset, CatalogRecord, QualityLevel } from '../types/api';
import { formatPct, getBsqiBadgeLabel } from '../utils/clinicalVerdict';

export type SourceMode = 'nifea' | 'cinc_a' | 'cinc_b' | 'upload';

interface InstrumentHeaderProps {
  modelLoaded: boolean;
  datasets: Record<string, CatalogDataset>;
  activeSource: SourceMode;
  onSelectSource: (source: SourceMode) => void;
  activeRecordId: string;
  onSelectRecord: (datasetId: string, recordId: string) => void;
  threshold: number;
  defaultThreshold: number;
  onChangeThreshold: (nextThreshold: number) => void;
  bsqi: number | null;
  qualityLevel: QualityLevel | null;
  isLoading: boolean;
}

const PRESET_ORDER: Array<{ id: 'nifea' | 'cinc_a' | 'cinc_b'; fallbackLabel: string }> = [
  { id: 'nifea', fallbackLabel: 'NIFEA Clínica' },
  { id: 'cinc_a', fallbackLabel: 'CinC Set-A' },
  { id: 'cinc_b', fallbackLabel: 'CinC Set-B' },
];

function getGroupTagClass(group: string): string {
  const g = group.toLowerCase();
  if (g.includes('arr')) return 'arrhythmia';
  if (g.includes('control') || g.includes('norm')) return 'control';
  return 'neutral';
}

export const InstrumentHeader: React.FC<InstrumentHeaderProps> = ({
  modelLoaded,
  datasets,
  activeSource,
  onSelectSource,
  activeRecordId,
  onSelectRecord,
  threshold,
  defaultThreshold,
  onChangeThreshold,
  bsqi,
  qualityLevel,
  isLoading,
}) => {
  const [recordMenuOpen, setRecordMenuOpen] = useState(false);
  const [thresholdMenuOpen, setThresholdMenuOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');

  const recordPopoverRef = useRef<HTMLDivElement>(null);
  const thresholdPopoverRef = useRef<HTMLDivElement>(null);
  const searchInputRef = useRef<HTMLInputElement>(null);

  const currentDataset: CatalogDataset | undefined =
    activeSource !== 'upload' ? datasets[activeSource] : undefined;

  const records: CatalogRecord[] = useMemo(
    () => currentDataset?.records ?? [],
    [currentDataset]
  );

  const currentIndex = useMemo(
    () => records.findIndex((r) => r.id === activeRecordId),
    [records, activeRecordId]
  );

  const currentRecord: CatalogRecord | undefined =
    currentIndex >= 0 ? records[currentIndex] : records[0];

  const filteredRecords = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return records;
    return records.filter(
      (r) =>
        r.id.toLowerCase().includes(q) ||
        r.group_label.toLowerCase().includes(q)
    );
  }, [records, searchQuery]);

  useEffect(() => {
    const handlePointerDown = (ev: MouseEvent) => {
      const target = ev.target as Node;
      if (recordPopoverRef.current && !recordPopoverRef.current.contains(target)) {
        setRecordMenuOpen(false);
      }
      if (thresholdPopoverRef.current && !thresholdPopoverRef.current.contains(target)) {
        setThresholdMenuOpen(false);
      }
    };

    const handleKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === 'Escape') {
        setRecordMenuOpen(false);
        setThresholdMenuOpen(false);
      }
    };

    document.addEventListener('mousedown', handlePointerDown);
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('mousedown', handlePointerDown);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, []);

  useEffect(() => {
    if (recordMenuOpen) {
      setSearchQuery('');
      requestAnimationFrame(() => searchInputRef.current?.focus());
    }
  }, [recordMenuOpen]);

  const handleStepRecord = (delta: -1 | 1) => {
    if (!currentDataset || records.length === 0) return;
    const baseIdx = currentIndex >= 0 ? currentIndex : 0;
    const nextIdx = (baseIdx + delta + records.length) % records.length;
    onSelectRecord(currentDataset.id, records[nextIdx].id);
  };

  const isThresholdModified = Math.abs(threshold - defaultThreshold) >= 0.002;

  return (
    <header className="instrument-header">
      <div className="instrument-header-inner">
        {/* Cluster 1: Identity & System Status (Nielsen #1) */}
        <div className="brand-cluster">
          <div className="brand-emblem" aria-hidden="true">
            <Activity size={16} strokeWidth={1.85} />
          </div>
          <div className="brand-text-stack">
            <span className="brand-mark">
              CardioFetal
              <span
                className={`brand-pulse-dot ${isLoading ? 'busy' : modelLoaded ? 'ready' : ''}`}
                title={
                  isLoading
                    ? 'Procesando señal fetal...'
                    : modelLoaded
                      ? 'Motor clínico activo'
                      : 'Conectando con motor clínico'
                }
              />
            </span>
            <span className="brand-sub">Monitor ni-fECG · TS-SVD</span>
          </div>
        </div>

        {/* Cluster 2: Data Source Selector */}
        <nav className="source-switcher" aria-label="Fuente de señal electrocardiográfica">
          {PRESET_ORDER.map(({ id, fallbackLabel }) => {
            const ds = datasets[id];
            const label = ds?.short_label || fallbackLabel;
            const isActive = activeSource === id;
            return (
              <button
                key={id}
                type="button"
                className={`source-btn ${isActive ? 'active' : ''}`}
                onClick={() => onSelectSource(id)}
              >
                {label}
              </button>
            );
          })}
          <button
            type="button"
            className={`source-btn ${activeSource === 'upload' ? 'active' : ''}`}
            onClick={() => onSelectSource('upload')}
          >
            <Upload size={13.5} strokeWidth={1.7} />
            Subir Archivo
          </button>
        </nav>

        {/* Cluster 3: Patient Navigation + Threshold + Signal Quality */}
        <div className="instrument-controls">
          {activeSource !== 'upload' && records.length > 0 && (
            <div className="patient-nav-group" ref={recordPopoverRef}>
              <button
                type="button"
                className="icon-step-btn"
                onClick={() => handleStepRecord(-1)}
                disabled={records.length <= 1 || isLoading}
                title="Paciente anterior"
                aria-label="Paciente anterior"
              >
                <ChevronLeft size={16} strokeWidth={1.7} />
              </button>

              <button
                type="button"
                className="patient-trigger-btn"
                onClick={() => setRecordMenuOpen((prev) => !prev)}
                aria-expanded={recordMenuOpen}
                title="Seleccionar o buscar registro clínico"
              >
                <span className="patient-trigger-id">
                  {currentRecord?.id ?? activeRecordId}
                </span>
                {currentRecord?.group_label && (
                  <span className="patient-trigger-group">
                    {currentRecord.group_label}
                  </span>
                )}
                <ChevronDown size={14} strokeWidth={1.6} style={{ opacity: 0.65 }} />
              </button>

              <button
                type="button"
                className="icon-step-btn"
                onClick={() => handleStepRecord(1)}
                disabled={records.length <= 1 || isLoading}
                title="Siguiente paciente"
                aria-label="Siguiente paciente"
              >
                <ChevronRight size={16} strokeWidth={1.7} />
              </button>

              {recordMenuOpen && currentDataset && (
                <div className="floating-popover" role="listbox" aria-label="Registros disponibles">
                  <div className="popover-search-wrap">
                    <Search size={14} strokeWidth={1.6} />
                    <input
                      ref={searchInputRef}
                      type="text"
                      className="popover-search-input"
                      placeholder={`Buscar en ${currentDataset.short_label} (${records.length})...`}
                      value={searchQuery}
                      onChange={(e) => setSearchQuery(e.target.value)}
                    />
                  </div>
                  <div className="record-list-scroll">
                    {filteredRecords.length === 0 ? (
                      <div
                        style={{
                          padding: '0.75rem 0.6rem',
                          fontSize: '0.8rem',
                          color: 'var(--ink-tertiary)',
                        }}
                      >
                        Sin coincidencias para «{searchQuery}»
                      </div>
                    ) : (
                      filteredRecords.map((rec) => {
                        const isSelected = rec.id === activeRecordId;
                        return (
                          <button
                            key={rec.id}
                            type="button"
                            className={`record-option-btn ${isSelected ? 'selected' : ''}`}
                            onClick={() => {
                              onSelectRecord(currentDataset.id, rec.id);
                              setRecordMenuOpen(false);
                            }}
                          >
                            <span className="mono" style={{ fontSize: '0.83rem' }}>
                              {rec.id}
                            </span>
                            <span className={`record-group-tag ${getGroupTagClass(rec.group)}`}>
                              {rec.group_label}
                            </span>
                          </button>
                        );
                      })
                    )}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Real-Time Clinical Threshold Calibration */}
          <div style={{ position: 'relative' }} ref={thresholdPopoverRef}>
            <button
              type="button"
              className={`threshold-trigger-btn ${thresholdMenuOpen ? 'open' : ''}`}
              onClick={() => setThresholdMenuOpen((prev) => !prev)}
              aria-expanded={thresholdMenuOpen}
              title="Calibrar punto de corte diagnóstico en tiempo real"
            >
              <SlidersHorizontal size={13.5} strokeWidth={1.7} />
              <span>Corte</span>
              <span className="mono" style={{ color: 'var(--blue-deep)', fontWeight: 600 }}>
                {formatPct(threshold, 1)}
              </span>
            </button>

            {thresholdMenuOpen && (
              <div className="floating-popover align-right threshold-popover">
                <div className="threshold-popover-head">
                  <span className="threshold-popover-title">Umbral de Decisión Clínica</span>
                  {isThresholdModified && (
                    <button
                      type="button"
                      className="threshold-reset-link"
                      onClick={() => onChangeThreshold(defaultThreshold)}
                    >
                      Restaurar {formatPct(defaultThreshold, 1)}
                    </button>
                  )}
                </div>

                <div
                  style={{
                    display: 'flex',
                    alignItems: 'baseline',
                    justifyContent: 'space-between',
                    marginBottom: '0.2rem',
                  }}
                >
                  <span style={{ fontSize: '0.76rem', color: 'var(--ink-secondary)' }}>
                    Punto de corte P(Arritmia)
                  </span>
                  <span
                    className="mono"
                    style={{ fontSize: '1.05rem', fontWeight: 600, color: 'var(--blue-deep)' }}
                  >
                    {formatPct(threshold, 1)}
                  </span>
                </div>

                <input
                  type="range"
                  className="clinical-range"
                  min={0.2}
                  max={0.8}
                  step={0.005}
                  value={threshold}
                  onChange={(e) => onChangeThreshold(parseFloat(e.target.value))}
                  aria-label="Umbral clínico de probabilidad"
                />

                <div
                  className="mono"
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    fontSize: '0.68rem',
                    color: 'var(--ink-tertiary)',
                    marginBottom: '0.6rem',
                  }}
                >
                  <span>20% Sensible</span>
                  <span>Óptimo {formatPct(defaultThreshold, 1)}</span>
                  <span>80% Específico</span>
                </div>

                <p
                  style={{
                    margin: 0,
                    fontSize: '0.74rem',
                    lineHeight: 1.5,
                    color: 'var(--ink-secondary)',
                  }}
                >
                  Recalcula el veredicto al instante sobre la probabilidad del paciente (activo
                  cuando <span className="mono">bSQI ≥ 45%</span>).
                </p>
              </div>
            )}
          </div>

          {/* Signal Quality Indicator (bSQI) */}
          {bsqi !== null && qualityLevel !== null && (
            <div
              className={`bsqi-pill ${qualityLevel}`}
              title="Índice de calidad bioeléctrica de señal abdominal (bSQI)"
            >
              <span className="bsqi-pill-dot" />
              <span className="mono">bSQI {formatPct(bsqi, 1)}</span>
              <span style={{ opacity: 0.8 }}>· {getBsqiBadgeLabel(qualityLevel)}</span>
            </div>
          )}
        </div>
      </div>
    </header>
  );
};
