import React, { useRef, useState } from 'react';
import { Activity, FileSpreadsheet, Upload, X } from 'lucide-react';

interface UploadSheetProps {
  isUploading: boolean;
  onSubmitUpload: (files: File[], fs: number) => void;
  onClose?: () => void;
  hasExistingAnalysis: boolean;
}

const FS_PRESETS = [250, 500, 1000];

export const UploadSheet: React.FC<UploadSheetProps> = ({
  isUploading,
  onSubmitUpload,
  onClose,
  hasExistingAnalysis,
}) => {
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [fsValue, setFsValue] = useState<number>(1000);
  const [isDragging, setIsDragging] = useState(false);
  const [localHint, setLocalHint] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);

  const mergeIncomingFiles = (incoming: FileList | File[]) => {
    const arr = Array.from(incoming);
    if (arr.length === 0) return;

    const validExt = arr.filter((f) => {
      const lower = f.name.toLowerCase();
      return lower.endsWith('.csv') || lower.endsWith('.dat') || lower.endsWith('.hea');
    });

    if (validExt.length === 0) {
      setLocalHint('Formato no admitido. Seleccione un archivo .csv o un par WFDB (.dat + .hea).');
      return;
    }

    setLocalHint(null);

    const csvCandidate = validExt.find((f) => f.name.toLowerCase().endsWith('.csv'));
    if (csvCandidate) {
      setSelectedFiles([csvCandidate]);
      return;
    }

    // Merge WFDB .dat and .hea files by replacing same extension
    setSelectedFiles((prev) => {
      const prevWfdb = prev.filter((f) => !f.name.toLowerCase().endsWith('.csv'));
      const mapByExt = new Map<string, File>();
      for (const f of prevWfdb) {
        const ext = f.name.split('.').pop()?.toLowerCase() ?? '';
        mapByExt.set(ext, f);
      }
      for (const f of validExt) {
        const ext = f.name.split('.').pop()?.toLowerCase() ?? '';
        mapByExt.set(ext, f);
      }
      return Array.from(mapByExt.values());
    });
  };

  const csvFile = selectedFiles.find((f) => f.name.toLowerCase().endsWith('.csv'));
  const datFile = selectedFiles.find((f) => f.name.toLowerCase().endsWith('.dat'));
  const heaFile = selectedFiles.find((f) => f.name.toLowerCase().endsWith('.hea'));

  const isWfdbComplete = Boolean(datFile && heaFile);
  const isWfdbPartial = Boolean((datFile && !heaFile) || (!datFile && heaFile));
  const canSubmit = !isUploading && (Boolean(csvFile) || isWfdbComplete);

  const handleAnalyze = (e: React.FormEvent) => {
    e.preventDefault();
    if (!canSubmit) return;
    const cleanFs = Number.isFinite(fsValue) ? Math.min(4000, Math.max(100, fsValue)) : 1000;
    if (csvFile) {
      onSubmitUpload([csvFile], cleanFs);
    } else if (datFile && heaFile) {
      onSubmitUpload([datFile, heaFile], cleanFs);
    }
  };

  return (
    <section className="upload-band" aria-label="Carga de registros externos">
      <form className="upload-band-inner" onSubmit={handleAnalyze}>
        {/* Dropzone */}
        <div
          className={`upload-dropzone ${isDragging ? 'dragging' : ''}`}
          onClick={() => fileInputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setIsDragging(false);
            if (e.dataTransfer.files) {
              mergeIncomingFiles(e.dataTransfer.files);
            }
          }}
        >
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".dat,.hea,.csv"
            style={{ display: 'none' }}
            onChange={(e) => {
              if (e.target.files) {
                mergeIncomingFiles(e.target.files);
              }
              e.target.value = '';
            }}
          />

          <div style={{ display: 'flex', alignItems: 'flex-start', gap: '1rem' }}>
            <div
              style={{
                width: 40,
                height: 40,
                borderRadius: '50%',
                background: 'var(--blue-soft)',
                border: '1px solid var(--hairline)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                flexShrink: 0,
                color: 'var(--blue-deep)',
              }}
            >
              <Upload size={17} strokeWidth={1.6} />
            </div>

            <div style={{ flex: 1 }}>
              <div style={{ fontWeight: 500, fontSize: '0.92rem', color: 'var(--ink-primary)' }}>
                Arrastre sus archivos clínicos aquí o haga clic para explorar
              </div>
              <p
                style={{
                  margin: '0.25rem 0 0 0',
                  fontSize: '0.8rem',
                  color: 'var(--ink-secondary)',
                }}
              >
                Admite par PhysioNet WFDB (<span className="mono">.dat</span> +{' '}
                <span className="mono">.hea</span> simultáneos) o matriz multicanal{' '}
                <span className="mono">.csv</span>.
              </p>

              {selectedFiles.length > 0 && (
                <div
                  style={{
                    display: 'flex',
                    flexWrap: 'wrap',
                    gap: '0.5rem',
                    marginTop: '0.85rem',
                  }}
                  onClick={(e) => e.stopPropagation()}
                >
                  {selectedFiles.map((f) => (
                    <span
                      key={f.name}
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: '0.4rem',
                        padding: '0.25rem 0.65rem',
                        borderRadius: '999px',
                        background: 'var(--bg-elevated)',
                        border: '1px solid var(--hairline-strong)',
                        fontSize: '0.78rem',
                      }}
                    >
                      {f.name.toLowerCase().endsWith('.csv') ? (
                        <FileSpreadsheet size={13} strokeWidth={1.6} />
                      ) : (
                        <Activity size={13} strokeWidth={1.6} />
                      )}
                      <span className="mono">{f.name}</span>
                      <span style={{ color: 'var(--ink-tertiary)', fontSize: '0.7rem' }}>
                        ({(f.size / 1024).toFixed(0)} KB)
                      </span>
                      <button
                        type="button"
                        onClick={() =>
                          setSelectedFiles((prev) => prev.filter((item) => item.name !== f.name))
                        }
                        style={{
                          border: 'none',
                          background: 'transparent',
                          padding: 0,
                          cursor: 'pointer',
                          display: 'inline-flex',
                          color: 'var(--ink-tertiary)',
                        }}
                        aria-label={`Quitar ${f.name}`}
                      >
                        <X size={13} strokeWidth={1.6} />
                      </button>
                    </span>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Right Column: Sampling Frequency & Action */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.9rem' }}>
          <div>
            <div
              className="serif"
              style={{ fontSize: '1.18rem', color: 'var(--ink-primary)', marginBottom: '0.2rem' }}
            >
              Evaluación de Grabación Externa
            </div>
            <p style={{ margin: 0, fontSize: '0.81rem', color: 'var(--ink-secondary)' }}>
              El pipeline aplica automáticamente remuestreo polifásico a 1000 Hz, sustracción
              materna TS-SVD, separación FastICA y guardia de calidad bSQI.
            </p>
          </div>

          {csvFile && (
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                flexWrap: 'wrap',
                gap: '0.65rem',
                paddingTop: '0.35rem',
                borderTop: '1px solid var(--hairline)',
              }}
            >
              <label
                htmlFor="csv-fs-input"
                style={{ fontSize: '0.79rem', color: 'var(--ink-secondary)', fontWeight: 500 }}
              >
                Frecuencia de muestreo (Hz):
              </label>
              <input
                id="csv-fs-input"
                type="number"
                min={100}
                max={4000}
                step={1}
                value={fsValue}
                onChange={(e) => setFsValue(Number(e.target.value))}
                className="mono"
                style={{
                  width: 88,
                  padding: '0.28rem 0.5rem',
                  borderRadius: 6,
                  border: '1px solid var(--hairline-strong)',
                  background: 'var(--bg-elevated)',
                  fontSize: '0.82rem',
                }}
              />
              <div className="segmented-scales">
                {FS_PRESETS.map((hz) => (
                  <button
                    key={hz}
                    type="button"
                    className={`scale-chip ${fsValue === hz ? 'active' : ''}`}
                    onClick={() => setFsValue(hz)}
                  >
                    {hz} Hz
                  </button>
                ))}
              </div>
            </div>
          )}

          {isWfdbPartial && (
            <div style={{ fontSize: '0.79rem', color: 'var(--accent-limite)' }}>
              Falta el archivo complementario{' '}
              <span className="mono">{datFile ? '.hea' : '.dat'}</span> para completar el registro
              WFDB.
            </div>
          )}

          {localHint && (
            <div style={{ fontSize: '0.79rem', color: 'var(--accent-alerta)' }}>{localHint}</div>
          )}

          <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
            <button type="submit" className="upload-primary-btn" disabled={!canSubmit}>
              {isUploading
                ? 'Procesando señal bioeléctrica...'
                : csvFile
                  ? 'Procesar Matriz CSV'
                  : 'Procesar Registro WFDB'}
            </button>

            {hasExistingAnalysis && onClose && (
              <button type="button" className="ghost-text-btn" onClick={onClose}>
                Volver al registro activo
              </button>
            )}
          </div>
        </div>
      </form>
    </section>
  );
};
