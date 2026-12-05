from functools import lru_cache

import httpx
from langchain_openai import ChatOpenAI

from fluxo_financeiro.shared.config import (
    LITELLM_API_KEY,
    LITELLM_BASE_URL,
    LLM_ALIAS,
    LLM_METODO_SAIDA,
    SANITIZACAO_MODELO,
)
from fluxo_financeiro.shared.custo import registrar_resposta
from fluxo_financeiro.shared.rastreio import cabecalhos_de_rastreio
from fluxo_financeiro.shared.utils import logger

# Os agentes são criados na importação e o ChatOpenAI exige chave já na criação. Sem o placeholder, importar
# sem o .env quebraria os testes e o `make check`; com ele, o erro só aparece na primeira chamada.
CHAVE_AUSENTE = "LITELLM_API_KEY-nao-configurada"

METODOS_SAIDA = ("function_calling", "json_schema")

# Os padrões do SDK da OpenAI, repetidos aqui porque um http_client próprio substitui os do SDK.
_TIMEOUT_OPENAI = httpx.Timeout(600.0, connect=5.0)


def _aplicar_rastreio_sincrono(requisicao: httpx.Request) -> None:
    """Acrescenta a sessão e o agente da análise à requisição."""
    requisicao.headers.update(cabecalhos_de_rastreio())


async def _aplicar_rastreio_assincrono(requisicao: httpx.Request) -> None:
    """Versão assíncrona de `_aplicar_rastreio_sincrono`."""
    requisicao.headers.update(cabecalhos_de_rastreio())


def _registrar_custo_sincrono(resposta: httpx.Response) -> None:
    """Soma o custo da resposta na conta da análise, se houver uma aberta."""
    registrar_resposta(resposta)


async def _registrar_custo_assincrono(resposta: httpx.Response) -> None:
    """Versão assíncrona de `_registrar_custo_sincrono`."""
    registrar_resposta(resposta)


def _criar_clientes_http() -> tuple[httpx.Client, httpx.AsyncClient]:
    """Par de clientes httpx (síncrono e assíncrono) que mandam os cabeçalhos de rastreio a cada requisição.

    Os LLMs ficam em cache desde a importação, então a sessão da análise não cabe em `default_headers`.
    O hook de resposta lê `x-litellm-response-cost` e registra o custo da chamada na conta da análise.
    """
    cliente_sincrono = httpx.Client(
        follow_redirects=True,
        timeout=_TIMEOUT_OPENAI,
        event_hooks={"request": [_aplicar_rastreio_sincrono], "response": [_registrar_custo_sincrono]},
    )
    cliente_assincrono = httpx.AsyncClient(
        follow_redirects=True,
        timeout=_TIMEOUT_OPENAI,
        event_hooks={"request": [_aplicar_rastreio_assincrono], "response": [_registrar_custo_assincrono]},
    )
    return cliente_sincrono, cliente_assincrono


@lru_cache(maxsize=1)
def criar_llm() -> ChatOpenAI:
    """Único ponto do projeto que instancia o LLM: o gateway LiteLLM responde pelo alias de LLM_ALIAS.

    Trocar de modelo é trocar o alias no gateway, sem mexer aqui. O LLM não guarda estado entre
    chamadas, então uma instância é compartilhada por todos os agentes.
    """
    if not LITELLM_API_KEY:
        logger.warning("[llm] LITELLM_API_KEY não configurada no .env: as chamadas ao gateway vão falhar")
    cliente_sincrono, cliente_assincrono = _criar_clientes_http()
    return ChatOpenAI(
        model=LLM_ALIAS,
        base_url=f"{LITELLM_BASE_URL}/v1",
        api_key=LITELLM_API_KEY or CHAVE_AUSENTE,
        # O gateway é dono do retry do modelo; repetir aqui multiplicaria tentativas e cota. O retry dos nós fica em shared/retry.py.
        max_retries=0,
        # None = padrão do modelo: o gateway e o Google recomendam não mexer na temperatura.
        temperature=None,
        http_client=cliente_sincrono,
        http_async_client=cliente_assincrono,
    )


@lru_cache(maxsize=1)
def criar_llm_sanitizador() -> ChatOpenAI:
    """LLM do classificador de injeção (shared/sanitizacao.py), com o alias de SANITIZACAO_MODELO.

    Instância separada da dos agentes para o alias poder ser outro (mais leve) sem mexer neles.
    Criá-la não faz chamada: com a flag desligada, ela existe mas nunca é usada.
    """
    cliente_sincrono, cliente_assincrono = _criar_clientes_http()
    return ChatOpenAI(
        model=SANITIZACAO_MODELO,
        base_url=f"{LITELLM_BASE_URL}/v1",
        api_key=LITELLM_API_KEY or CHAVE_AUSENTE,
        max_retries=0,
        temperature=None,
        http_client=cliente_sincrono,
        http_async_client=cliente_assincrono,
    )


def saida_estruturada(llm: ChatOpenAI, schema):
    """Pede ao modelo uma resposta no formato de `schema`, pelo método de LLM_METODO_SAIDA.

    Todas as saídas estruturadas do projeto passam por aqui, para o método ser escolhido num lugar
    só. Um valor desconhecido em LLM_METODO_SAIDA cai em function_calling com um aviso: o padrão
    é o método que o gateway atende, e a análise não deve parar por causa de uma grafia.
    """
    metodo = (LLM_METODO_SAIDA or "").strip().lower()
    if metodo not in METODOS_SAIDA:
        logger.warning(f"[llm] LLM_METODO_SAIDA={LLM_METODO_SAIDA!r} desconhecido, usando function_calling")
        metodo = "function_calling"
    return llm.with_structured_output(schema, method=metodo)
