# ==============================================================================
# CardioFetal Web — Multi-Stage Cloud Dockerfile
# Compatible con Hugging Face Spaces (UID 1000, puerto 7860), Render, Railway y AWS/GCP
# ==============================================================================

# ------------------------------------------------------------------------------
# Etapa 1: Compilación del Frontend Editorial Clínico (Node 22)
# ------------------------------------------------------------------------------
FROM node:22-slim AS frontend-builder

WORKDIR /build/web/frontend

COPY web/frontend/package*.json ./
RUN if [ -f package-lock.json ]; then \
        npm ci --no-audit --no-fund; \
    else \
        npm install --no-audit --no-fund; \
    fi

COPY web/frontend/ ./
RUN npm run build && \
    mkdir -p /out/dist && \
    if [ -d /build/web/dist ] && [ "$(ls -A /build/web/dist 2>/dev/null)" ]; then \
        cp -r /build/web/dist/* /out/dist/; \
    elif [ -d /build/web/frontend/dist ]; then \
        cp -r /build/web/frontend/dist/* /out/dist/; \
    fi

# ------------------------------------------------------------------------------
# Etapa 2: Runtime Científico Ligero (Python 3.11 + libgomp1 para XGBoost)
# ------------------------------------------------------------------------------
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    DOCKER_CONTAINER=1 \
    HOST=0.0.0.0 \
    PORT=7860

RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/* && \
    useradd -m -u 1000 user

WORKDIR /app

COPY requirements-web.txt /app/requirements-web.txt
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements-web.txt && \
    mkdir -p /tmp/matplotlib /tmp/numba_cache && \
    chown -R user:user /app /tmp/matplotlib /tmp/numba_cache

# Copiar código científico, artefactos serializados, datos clínicos esenciales y backend web
COPY --chown=user:user src/ /app/src/
COPY --chown=user:user models/ /app/models/
COPY --chown=user:user data/dataset_features.csv /app/data/dataset_features.csv
COPY --chown=user:user data/oof_audit_predictions.csv /app/data/oof_audit_predictions.csv
COPY --chown=user:user data/nifeadb/ /app/data/nifeadb/
COPY --chown=user:user data/cinc2013_real/ /app/data/cinc2013_real/
COPY --chown=user:user web/__init__.py /app/web/__init__.py
COPY --chown=user:user web/API_CONTRACT.md /app/web/API_CONTRACT.md
COPY --chown=user:user web/backend/ /app/web/backend/
COPY --chown=user:user --from=frontend-builder /out/dist /app/web/dist
COPY --chown=user:user run_web.py /app/run_web.py

USER user
ENV HOME=/home/user \
    PATH="/home/user/.local/bin:${PATH}"

EXPOSE 7860

CMD ["python", "run_web.py"]
