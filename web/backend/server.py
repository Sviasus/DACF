"""
Servidor ASGI FastAPI para CardioFetal Web.

Implementa estrictamente `DACF/web/API_CONTRACT.md` con compresión GZip (`minimum_size=1000`),
CORS habilitado para desarrollo local / despliegue cloud y servicio resiliente de activos
estáticos compilados en `DACF/web/dist`.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import sys
import threading
from typing import Any, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BACKEND_DIR = Path(__file__).resolve().parent
WEB_DIR = BACKEND_DIR.parent
DACF_ROOT = WEB_DIR.parent
DIST_DIR = WEB_DIR / "dist"

if str(DACF_ROOT) not in sys.path:
    sys.path.insert(0, str(DACF_ROOT))

from web.backend.clinical_service import (  # noqa: E402
    AnalysisNotFoundError,
    ClinicalInputError,
    get_clinical_service,
)

MAX_UPLOAD_TOTAL_BYTES = 96 * 1024 * 1024  # Guardia de memoria: máx. 96 MB por petición


class PresetAnalyzeRequest(BaseModel):
    dataset: str = Field(..., description="Identificador del dataset: nifea | cinc_a | cinc_b")
    record_id: str = Field(..., description="Identificador del registro (ej. ARR_02, NR_02, a01, b01)")
    threshold: Optional[float] = Field(
        default=None,
        description="Umbral clínico de decisión opcional en [0.01, 0.99]",
    )


import os


def _background_warmup() -> None:
    """Pre-calienta en segundo plano registros representativos para carga instantánea (<100 ms)."""
    try:
        svc = get_clinical_service()
        for ds_id, rec_id in (("nifea", "NR_02"), ("cinc_a", "a01"), ("nifea", "ARR_11")):
            try:
                svc.analyze_preset(dataset=ds_id, record_id=rec_id, threshold=None)
            except Exception:
                pass
    except Exception:
        pass


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    if os.environ.get("CARDIOFETAL_WARMUP", "1").strip() not in ("0", "false", "no"):
        threading.Thread(target=_background_warmup, name="cardiofetal-warmup", daemon=True).start()
    yield


app = FastAPI(
    title="CardioFetal Web API",
    description=(
        "Backend biomédico para procesamiento no invasivo de ECG fetal (TS-SVD + FastICA + bSQI), "
        "inferencia multiventana calibrada, auditoría OOF LOPO y explicabilidad SHAP (H-07 / H-11)."
    ),
    version="1.0.0",
    lifespan=_lifespan,
)

app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    service = get_clinical_service()
    return service.get_health()


@app.get("/api/catalog")
def api_catalog() -> dict[str, Any]:
    service = get_clinical_service()
    return service.get_catalog()


@app.post("/api/analyze/preset")
def api_analyze_preset(payload: PresetAnalyzeRequest) -> dict[str, Any]:
    service = get_clinical_service()
    try:
        return service.analyze_preset(
            dataset=payload.dataset,
            record_id=payload.record_id,
            threshold=payload.threshold,
        )
    except ClinicalInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Error ejecutando diagnóstico sobre `{payload.record_id}`: {exc}",
        ) from exc


@app.post("/api/analyze/upload")
async def api_analyze_upload(
    files: List[UploadFile] = File(...),
    fs: Optional[float] = Form(default=1000.0),
    threshold: Optional[float] = Form(default=None),
) -> dict[str, Any]:
    if not files:
        raise HTTPException(
            status_code=400,
            detail="Debe adjuntar al menos un archivo (`.csv`, o el par `.dat` + `.hea`).",
        )

    collected_files: list[tuple[str, bytes]] = []
    total_bytes = 0
    for up_file in files:
        fname = up_file.filename or "upload.bin"
        chunk = await up_file.read(MAX_UPLOAD_TOTAL_BYTES + 1 - total_bytes)
        total_bytes += len(chunk)
        if total_bytes > MAX_UPLOAD_TOTAL_BYTES:
            raise HTTPException(
                status_code=413,
                detail="El tamaño total de los archivos supera el límite permitido (96 MB).",
            )
        collected_files.append((fname, chunk))

    service = get_clinical_service()
    try:
        return await run_in_threadpool(
            service.analyze_upload,
            collected_files,
            fs,
            threshold,
        )
    except ClinicalInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Error procesando archivos subidos: {exc}",
        ) from exc


@app.get("/api/shap/{analysis_id}")
def api_shap_explanation(analysis_id: str) -> dict[str, Any]:
    service = get_clinical_service()
    try:
        return service.get_shap_explanation(analysis_id=analysis_id)
    except ClinicalInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except AnalysisNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Error calculando explicabilidad SHAP: {exc}",
        ) from exc


# Montaje estático directo si `DACF/web/dist/assets` ya existe al iniciar el proceso
if (DIST_DIR / "assets").is_dir():
    app.mount(
        "/assets",
        StaticFiles(directory=str(DIST_DIR / "assets")),
        name="frontend-assets",
    )


def _resolver_archivo_dist(rel_path: str) -> Optional[Path]:
    """Resuelve de forma segura un archivo dentro de `DIST_DIR` previniendo path traversal."""
    if not DIST_DIR.is_dir():
        return None
    dist_resolved = DIST_DIR.resolve()
    candidate = (dist_resolved / rel_path.lstrip("/")).resolve()
    try:
        candidate.relative_to(dist_resolved)
    except ValueError:
        return None
    if candidate.is_file():
        return candidate
    return None


@app.get("/", include_in_schema=False)
def serve_root():
    index_file = DIST_DIR / "index.html"
    if index_file.is_file():
        return FileResponse(str(index_file))
    return JSONResponse(
        {
            "service": "CardioFetal Web API",
            "status": "ok",
            "frontend_built": False,
            "message": "API activa. Compile el frontend en `DACF/web/dist` para servir la interfaz clínica.",
            "health": "/api/health",
            "docs": "/docs",
        }
    )


@app.get("/{full_path:path}", include_in_schema=False)
def serve_spa_fallback(full_path: str):
    if full_path == "api" or full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail=f"Ruta API no encontrada: `/{full_path}`")

    asset_file = _resolver_archivo_dist(full_path)
    if asset_file is not None:
        return FileResponse(str(asset_file))

    index_file = DIST_DIR / "index.html"
    if index_file.is_file():
        return FileResponse(str(index_file))

    raise HTTPException(
        status_code=404,
        detail="Recurso no encontrado (el bundle frontend `DACF/web/dist` aún no está compilado).",
    )
