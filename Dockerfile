FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8501

WORKDIR /app

# Install runtime dependencies before copying source files for cleaner layer caching
COPY requirements.txt ./
RUN python -m pip install --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements.txt

# Run the dashboard as an unprivileged system user with a home directory for Streamlit state
RUN groupadd --system appgroup \
    && useradd --system --gid appgroup --create-home --home-dir /home/appuser --shell /usr/sbin/nologin appuser

# Copy only the runtime files needed by the Streamlit dashboard
COPY --chown=appuser:appgroup app.py ./
COPY --chown=appuser:appgroup src/ ./src/
COPY --chown=appuser:appgroup experiments/ ./experiments/
COPY --chown=appuser:appgroup .streamlit/ ./.streamlit/
RUN chown appuser:appgroup /app

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '8501'); urllib.request.urlopen(f'http://127.0.0.1:{port}/_stcore/health', timeout=4).close()"

# `exec` replaces the shell so Streamlit runs as PID 1 and handles SIGTERM while still honoring $PORT
CMD ["sh", "-c", "exec python -m streamlit run app.py --server.address=0.0.0.0 --server.port=\"${PORT:-8501}\" --server.headless=true"]
