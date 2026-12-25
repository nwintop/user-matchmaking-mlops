FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Create non-root user early so COPY --chown can use it directly
RUN useradd --create-home appuser

# Install dependencies first for optimal layer caching
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install -r requirements.txt

# Copy code and model with proper ownership in a single layer
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser models/matchmaking_model.pkl ./models/matchmaking_model.pkl
RUN mkdir -p /app/data \
    && chown -R appuser:appuser /app/data
USER appuser

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
