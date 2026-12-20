# ARM64 Edge BFF container (AWS Lambda Response Streaming via Lambda Web Adapter, or ECS Fargate).
# Build context is backend/ so shared paper_core is included cleanly.
FROM --platform=linux/arm64 ghcr.io/astral-sh/uv:latest AS uv_bin
FROM --platform=linux/arm64 public.ecr.aws/awsguru/aws-lambda-adapter:0.9.1 AS lambda_adapter
FROM --platform=linux/arm64 python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PORT=8080 \
    PYTHONPATH=/app \
    UV_HTTP_TIMEOUT=120

WORKDIR /app

COPY --from=lambda_adapter /lambda-adapter /opt/extensions/lambda-adapter
COPY --from=uv_bin /uv /usr/local/bin/uv
COPY bff/requirements.txt .
RUN uv pip install --system --no-cache --compile-bytecode -r requirements.txt

COPY shared/paper_core ./paper_core
COPY bff/app ./app
RUN python -m compileall -q /app/paper_core /app/app

RUN useradd --create-home --uid 10001 bffuser
USER bffuser

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/ping')" || exit 1

CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]
