import type {
  AnalysisResponse,
  CatalogResponse,
  HealthResponse,
  ShapResponse,
} from '../types/api';

class ApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

async function parseJsonOrThrow<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let detail = `Error HTTP ${response.status}`;
    try {
      const body = await response.json();
      if (typeof body?.detail === 'string') {
        detail = body.detail;
      } else if (typeof body?.error === 'string') {
        detail = body.error;
      }
    } catch {
      // Ignore JSON parse error on non-JSON error responses
    }
    throw new ApiError(detail, response.status);
  }
  return (await response.json()) as T;
}

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const res = await fetch('/api/health', { signal });
  return parseJsonOrThrow<HealthResponse>(res);
}

export async function fetchCatalog(signal?: AbortSignal): Promise<CatalogResponse> {
  const res = await fetch('/api/catalog', { signal });
  return parseJsonOrThrow<CatalogResponse>(res);
}

export async function analyzePreset(
  params: { dataset: string; record_id: string; threshold: number },
  signal?: AbortSignal
): Promise<AnalysisResponse> {
  const res = await fetch('/api/analyze/preset', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
    signal,
  });
  return parseJsonOrThrow<AnalysisResponse>(res);
}

export async function analyzeUpload(
  params: { files: File[]; fs?: number; threshold?: number },
  signal?: AbortSignal
): Promise<AnalysisResponse> {
  const formData = new FormData();
  for (const file of params.files) {
    formData.append('files', file);
  }
  if (params.fs !== undefined && Number.isFinite(params.fs)) {
    formData.append('fs', String(params.fs));
  }
  if (params.threshold !== undefined && Number.isFinite(params.threshold)) {
    formData.append('threshold', String(params.threshold));
  }

  const res = await fetch('/api/analyze/upload', {
    method: 'POST',
    body: formData,
    signal,
  });
  return parseJsonOrThrow<AnalysisResponse>(res);
}

export async function fetchShapExplanation(
  analysisId: string,
  signal?: AbortSignal
): Promise<ShapResponse> {
  const res = await fetch(`/api/shap/${encodeURIComponent(analysisId)}`, { signal });
  return parseJsonOrThrow<ShapResponse>(res);
}
