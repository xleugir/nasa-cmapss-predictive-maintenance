FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" PYTHONPATH="/app/src" \
    UV_PYTHON_DOWNLOADS=never OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --create-home inference
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-cache
COPY src/cmapss/ ./src/cmapss/
USER inference
EXPOSE 8000
CMD ["uvicorn", "cmapss.api:app", "--host", "0.0.0.0", "--port", "8000"]
