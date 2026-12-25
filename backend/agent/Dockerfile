# Amazon Bedrock AgentCore Runtime requires linux/arm64 containers listening on port 8080.
# Build context is backend/ so shared paper_core is included cleanly.
FROM --platform=linux/arm64 ghcr.io/astral-sh/uv:latest AS uv_bin
FROM --platform=linux/arm64 python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYC_INVALIDATION_MODE=UNCHECKED_HASH \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    PYTHONPATH=/app \
    UV_HTTP_TIMEOUT=120 \
    STASH_STORAGE_PREFIX=/tmp/paper-stash

WORKDIR /app

COPY --from=uv_bin /uv /usr/local/bin/uv
COPY agent/requirements.txt .
# Ship compiled bytecode for everything (the base image strips the stdlib's). Without it every new
# session recompiles all imports, once for the agent and again for the paper-search MCP server.
RUN uv pip install --system --no-cache --compile-bytecode -r requirements.txt \
    && python -m compileall -q -j 0 --invalidation-mode unchecked-hash -x site-packages "$(python -c 'import os; print(os.path.dirname(os.__file__))')"

COPY shared/paper_core ./paper_core
COPY agent/app ./app
COPY agent/skills ./skills

RUN python -m compileall -q --invalidation-mode unchecked-hash /app/paper_core /app/app

# Lets the paper-search server list its tools before it has loaded.
RUN python -P app/paper_search_server.py --save-answers

RUN useradd --create-home --uid 10001 agentuser \
    && mkdir -p /app/data /tmp/paper-stash \
    && chown -R agentuser:agentuser /app /tmp/paper-stash
USER agentuser

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/ping')" || exit 1

CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]
