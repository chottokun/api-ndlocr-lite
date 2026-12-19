FROM python:3.13-slim

# Install system dependencies for OpenCV and other libs
# apt-get upgrade applies Debian security fixes not yet included in the base image
# (e.g. libzstd1 CVE-2026-124851 detected by Trivy).
RUN apt-get update && apt-get upgrade -y --no-install-recommends && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip uninstall -y setuptools pip || true \
    && rm -rf /usr/local/lib/python3.13/ensurepip \
    && find / -iname "*setuptools*" 2>/dev/null || true

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Create a non-root user and set up work directory
RUN useradd -m -u 1000 appuser
WORKDIR /home/appuser/app
RUN chown appuser:appuser /home/appuser/app

USER appuser

# Copy only the dependency files first for better caching
COPY --chown=appuser:appuser pyproject.toml uv.lock ./
# Optional: also copy submodule's dependency file if needed, 
# although normally top-level handles it.

# Install dependencies strictly into /home/appuser/app/.venv (production only, no cache)
RUN uv sync --frozen --no-dev --no-cache --no-install-project

# Copy the rest of the project files
COPY --chown=appuser:appuser . .

# Final sync to install the project itself
RUN uv sync --frozen --no-dev --no-cache

# Expose port
EXPOSE 8000

# Set PYTHONPATH and CPU thread defaults to avoid oversubscription
ENV PYTHONPATH="/home/appuser/app:/home/appuser/app/extern/ndlocr-lite/src" \
    OPENCV_NUM_THREADS="1" \
    OMP_NUM_THREADS="1" \
    OPENBLAS_NUM_THREADS="1" \
    OCR_MAX_CONCURRENT_REQUESTS="1"

# Run the application
CMD ["/home/appuser/app/.venv/bin/uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
