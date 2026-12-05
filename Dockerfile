FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir ".[parser]"

COPY app ./app
COPY monitoring ./monitoring

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

