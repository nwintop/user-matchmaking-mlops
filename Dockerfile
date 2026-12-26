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
RUN mkdir -p /app/data/processed /app/models \
    && chown -R appuser:appuser /app/data /app/models

COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser models/matchmaking_model.pkl ./models/matchmaking_model.pkl
COPY --chown=appuser:appuser data/processed/training_data.csv ./data/processed/training_data.csv
USER appuser

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
