FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
WORKDIR /app
# Dependencies first: this layer is cached until pyproject.toml / uv.lock change.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev
COPY alembic.ini ./
COPY migrations ./migrations
# Bake the tokenizer vocabulary in, so containers start without downloading it.
ENV TIKTOKEN_CACHE_DIR=/app/tiktoken
RUN .venv/bin/python -c "import tiktoken; tiktoken.get_encoding('o200k_base')"

FROM python:3.12-slim
WORKDIR /app
COPY --from=build /app /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 TIKTOKEN_CACHE_DIR=/app/tiktoken
RUN useradd --create-home appuser
USER appuser
EXPOSE 8080
CMD ["uvicorn", "infermesh.main:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8080", "--loop", "uvloop"]
