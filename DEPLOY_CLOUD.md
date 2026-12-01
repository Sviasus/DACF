# Guía de Despliegue Local y Cloud — CardioFetal Web

Esta guía explica cómo ejecutar **CardioFetal Web (FastAPI + UI Clínica)** en local con un solo comando, cómo desplegarla gratis con **16 GB de RAM y 2 vCPUs** en **Hugging Face Spaces (Docker)** (y en Railway / Render / Fly.io), y cómo seguir usando la versión clásica en **Streamlit** que permanece intacta.

---

## 1. Ejecución Local con un Comando

La interfaz frontend ya está compilada en `DACF/web/dist/` y se sirve directamente desde FastAPI sin requerir Node.js en tiempo de ejecución.

Desde la raíz del proyecto:

```bash
python DACF/run_web.py
```

O desde la carpeta `DACF/`:

```bash
cd DACF
python run_web.py
```

- **URL local:** `http://127.0.0.1:8000`
- **Documentación OpenAPI / Swagger:** `http://127.0.0.1:8000/docs`
- **Healthcheck:** `http://127.0.0.1:8000/api/health`

### Requisitos previos locales (solo si es un entorno nuevo)

```bash
pip install -r DACF/requirements-web.txt
```

### Modo desarrollo (opcional)

- Recarga automática del backend FastAPI:
  ```bash
  RELOAD=1 python DACF/run_web.py
  ```
- Si deseas editar el frontend React/TypeScript (`DACF/web/frontend/`) con HMR de Vite en `:5173`:
  ```bash
  cd DACF/web/frontend
  npm install
  npm run dev
  ```
  Para recompilar el bundle de producción hacia `DACF/web/dist/`:
  ```bash
  npm run build
  ```

---

## 2. Despliegue Gratis en Hugging Face Spaces (16 GB RAM · 2 vCPUs)

Streamlit Cloud impone un límite estricto de **1 GB de RAM**, insuficiente cuando se procesan grabaciones ni-fECG extensas junto con FastICA + TS-SVD + SHAP. **Hugging Face Spaces (SDK Docker, CPU Basic)** ofrece **16 GB de RAM y 2 vCPUs gratis**, y el contenedor `DACF/Dockerfile` ya está preconfigurado para arrancar a la primera:

- Build multi-etapa: `node:22-slim` compila `web/frontend` y `python:3.11-slim` + `libgomp1` (requerido por XGBoost) ejecuta el backend.
- Usuario no-root `UID 1000` (`USER user`), requerido por el sandbox de Hugging Face Spaces.
- Variables de entorno listas (`MPLBACKEND=Agg`, `MPLCONFIGDIR=/tmp/matplotlib`, `NUMBA_CACHE_DIR=/tmp/numba_cache`, `PORT=7860`).
- Exclusión de artefactos pesados no productivos mediante `DACF/.dockerignore` (`data/fecgsyndb/`, `resultados_caracterizacion/`, `resultados_preprocesamiento/`, `node_modules/`, `*.pdf`).

### Paso a paso en Hugging Face Spaces

1. **Crear el Space:**
   - Entra a [huggingface.co/new-space](https://huggingface.co/new-space).
   - Selecciona **Space SDK: Docker** (plantilla *Blank*).
   - Hardware: **CPU basic · 2 vCPU · 16 GB RAM (Free)**.

2. **Clonar el Space y copiar el contenido de `DACF/`:**
   ```bash
   git clone https://huggingface.co/spaces/<TU_USUARIO>/<TU_SPACE>
   cd <TU_SPACE>
   ```
   Copia el contenido de `DACF/` dentro de la raíz de `<TU_SPACE>` (de modo que `Dockerfile`, `requirements-web.txt`, `run_web.py`, `src/`, `models/`, `data/` y `web/` queden en el nivel superior del Space).

3. **Configurar Git LFS (obligatorio para archivos > 10 MB):**
   El registro `data/nifeadb/ARR_06.dat` pesa **11 MB** (supera el límite de 10 MiB por archivo normal en Hugging Face). Antes de hacer `git add`, habilita Git LFS para binarios `.dat` y `.joblib`:
   ```bash
   git lfs install
   git lfs track "*.dat"
   git lfs track "*.joblib"
   git add .gitattributes
   ```

4. **Agregar cabecera YAML en `README.md` del Space:**
   Asegúrate de que las primeras líneas del `README.md` en la raíz del Space tengan el bloque YAML que indica el puerto `7860`:
   ```yaml
   ---
   title: CardioFetal Web
   emoji: 🫀
   colorFrom: blue
   colorTo: teal
   sdk: docker
   app_port: 7860
   pinned: false
   ---
   ```

5. **Publicar:**
   ```bash
   git add .
   git commit -m "Deploy CardioFetal Web (FastAPI + Editorial Clinical UI)"
   git push
   ```
   Hugging Face construirá la imagen Docker automáticamente y expondrá la aplicación en `https://huggingface.co/spaces/<TU_USUARIO>/<TU_SPACE>`.

---

## 3. Despliegue en Railway, Render o Fly.io (Docker)

`DACF/Dockerfile` también funciona en cualquier plataforma compatible con Docker tomando `DACF/` como **Root Directory / Build Context**:

- **Prueba local con Docker:**
  ```bash
  cd DACF
  docker build -t cardiofetal-web .
  docker run --rm -p 7860:7860 cardiofetal-web
  ```
  Abrir `http://127.0.0.1:7860`.

- **Render (Web Service -> Docker):**
  - **Root Directory:** `DACF`
  - **Environment Variable:** `PORT=7860` (recomendado, o sobrescribir Docker Command con `python run_web.py` para escuchar dinámicamente el `$PORT` inyectado por Render).
  - **Health Check Path:** `/api/health`

- **Railway:**
  - Conecta el repositorio apuntando **Root Directory** a `DACF`.
  - Railway detecta `DACF/Dockerfile` automáticamente. Define `PORT=7860` en *Variables* (o *Start Command*: `python run_web.py`).

- **Fly.io:**
  - Desde `DACF/`, ejecuta `fly launch --no-deploy`, configura `internal_port = 7860` en `fly.toml` y escala memoria a `>= 1024 MB` (`2048 MB` recomendado para picos de SHAP + señales multicanal), luego `fly deploy`.

---

## 4. Cómo Seguir Ejecutando la Versión Clásica en Streamlit

Los archivos originales (`app.py`, `DACF/app.py`, `DACF/src/*` y `DACF/models/*`) permanecen **100% intactos**. Puedes seguir ejecutando la interfaz Streamlit en cualquier momento:

Desde la raíz del proyecto:
```bash
streamlit run app.py
```

O directamente desde `DACF/`:
```bash
cd DACF
streamlit run app.py
```
