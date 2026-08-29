FROM python:3.11-slim

WORKDIR /app

# Layer the dependency install so code changes don't re-resolve wheels
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY scripts/ scripts/
COPY dbt/seeds/ dbt/seeds/

EXPOSE 8000 8501

# Compose overrides the command per service (api / dashboard)
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
