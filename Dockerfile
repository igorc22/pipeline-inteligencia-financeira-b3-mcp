# syntax=docker/dockerfile:1
# Servidor A2A (comando padrão) numa imagem enxuta. Uso: make docker-a2a. As chaves vêm do .env em
# tempo de execução, nunca da imagem.

ARG PYTHON_VERSION=3.12

# --- builder: monta o .venv com o uv --------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.11.12 /uv /bin/uv

# Bytecode compilado no build (o primeiro start fica mais rápido), cópia em vez de link (o cache
# é um mount e não existe no estágio final) e o Python da imagem, sem baixar outro.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

# Só as dependências, antes do código: mexer no código não reinstala nada. O grupo dev
# (pytest, deepeval) fica de fora. O cache mount guarda os pacotes baixados entre builds,
# então mudar o uv.lock só baixa o que mudou.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    uv sync --frozen --no-install-project --no-default-groups

# --- runtime: o .venv e o código, sem o uv --------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS runtime

# Usuário sem privilégio, com home (bibliotecas que guardam cache em ~/.cache precisam dela)
RUN groupadd --system app && useradd --system --gid app --create-home app

WORKDIR /app

# O pacote não é instalado no .venv: o PYTHONPATH aponta para /app, então os módulos do projeto
# são importados direto da pasta copiada.
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH=/app \
    PYTHONUNBUFFERED=1

COPY --from=builder --chown=app:app /app/.venv /app/.venv
COPY --chown=app:app fluxo_financeiro ./fluxo_financeiro
COPY --chown=app:app servidor_a2a ./servidor_a2a

USER app

EXPOSE 10001

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:10001/.well-known/agent-card.json', timeout=4)"]

CMD ["uvicorn", "servidor_a2a.servidor:app", "--host", "0.0.0.0", "--port", "10001"]
