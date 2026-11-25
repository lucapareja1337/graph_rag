# Imagem única para a API e o frontend (muda só o comando de cada serviço no compose).
ARG PYTHON_VERSION=3.15
FROM python:${PYTHON_VERSION}-slim

# uv oficial (fixe uma versão, ex.: ghcr.io/astral-sh/uv:0.11.3, para builds reprodutíveis)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# 1) Só as dependências: esta camada fica em cache enquanto pyproject.toml/uv.lock não mudarem.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-install-project --no-dev

# 2) O código do projeto (o .dockerignore deixa de fora .venv, data, .env...).
COPY . /app
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev

# Usuário sem privilégios de administrador
RUN useradd --create-home app
USER app

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000 8501

CMD ["fastapi", "run", "src/graphrag_api/api/main.py", "--host", "0.0.0.0", "--port", "8000"]