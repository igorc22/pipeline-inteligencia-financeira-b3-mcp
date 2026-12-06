"""Cliente do servidor MCP da B3, falado pelo gateway LiteLLM.

Ponte síncrona: os nós e as tools do grafo são síncronos, mas o SDK do MCP é assíncrono. Cada
`chamar` roda a sessão inteira (abrir, inicializar, chamar a tool) com `asyncio.run` numa thread de
apoio. A thread tem o próprio laço de eventos, então o cliente serve tanto a uma thread de nó (sem
laço) quanto a quem já está dentro de um laço rodando (o servidor A2A), sem conflito entre os dois.

Os avisos de fonte parcial do servidor (um dado que faltou, com o resto da resposta boa) não
interrompem a chamada: são guardados numa coleta ativa, que o grafo lê para virar limitação no relatório.
"""
import asyncio
import json
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from functools import lru_cache
from typing import Any, AsyncIterator, Iterator, Optional

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import McpError
from mcp.types import CallToolResult, TextContent

from fluxo_financeiro.shared.config import LITELLM_API_KEY, LITELLM_BASE_URL, MCP_PREFIXO, MCP_TIMEOUT
from fluxo_financeiro.shared.rastreio import cabecalhos_de_rastreio
from fluxo_financeiro.shared.retry import ErroMCP

# Lista da coleta de avisos da chamada em curso. Um ContextVar com lista mutável: quem registra vê a
# mesma lista de quem abriu a coleta, inclusive numa thread que copiou o contexto (as tools rodam em threads).
_coleta_de_avisos: ContextVar[Optional[list[str]]] = ContextVar("coleta_de_avisos_mcp", default=None)


def formatar_aviso(aviso: dict) -> str:
    """A frase do aviso como vai para a limitação do relatório (ex: 'Fonte parcial: Banco Central (SGS) (timeout, SELIC).')."""
    detalhe = aviso.get("detalhe")
    complemento = f"{aviso['causa']}, {detalhe}" if detalhe else aviso["causa"]
    return f"Fonte parcial: {aviso['fonte']} ({complemento})."


def registrar_aviso(aviso: dict) -> None:
    """Guarda o aviso na coleta ativa. Fora de `coletar_avisos` não faz nada."""
    lista = _coleta_de_avisos.get()
    if lista is not None:
        lista.append(formatar_aviso(aviso))


def registrar_avisos_do_resultado(resultado: Any) -> None:
    """Registra os avisos de uma resposta do MCP, se ela for um dicionário com a lista `avisos` preenchida."""
    if isinstance(resultado, dict) and isinstance(resultado.get("avisos"), list):
        for aviso in resultado["avisos"]:
            registrar_aviso(aviso)


@contextmanager
def coletar_avisos() -> Iterator[list[str]]:
    """Abre uma coleta de avisos: entrega a lista onde os avisos formatados se acumulam, até o bloco terminar."""
    lista: list[str] = []
    token = _coleta_de_avisos.set(lista)
    try:
        yield lista
    finally:
        _coleta_de_avisos.reset(token)


def _textos(resultado: CallToolResult) -> list[str]:
    """Os textos do conteúdo do resultado, na ordem, sem os blocos que não são texto."""
    return [bloco.text for bloco in resultado.content if isinstance(bloco, TextContent)]


# O FastMCP põe "Error executing tool <nome>: " na frente da mensagem que a tool escreveu; quem lê o erro quer só a frase.
_PREFIXO_DO_FASTMCP = re.compile(r"^Error executing tool [^:\s]+: ")


def _montar_erro(texto: str, ferramenta: str) -> ErroMCP:
    """O ErroMCP de uma mensagem do servidor, sem o prefixo do FastMCP. As marcas de retry e de ticker vêm do texto."""
    texto = _PREFIXO_DO_FASTMCP.sub("", texto.strip())
    return ErroMCP(
        texto,
        retryable="Vale tentar de novo" in texto,
        ticker_nao_encontrado="não encontrado" in texto and "icker" in texto,
        ferramenta=ferramenta,
    )


def _erro_do_resultado(resultado: CallToolResult, ferramenta: str) -> ErroMCP:
    """O ErroMCP da resposta com isError."""
    return _montar_erro(" ".join(_textos(resultado)), ferramenta)


def _folhas(erro: BaseException) -> list[BaseException]:
    """As exceções de dentro de um grupo (recursivo), sem o CancelledError que o grupo usa para cancelar irmãs."""
    if not isinstance(erro, BaseExceptionGroup):
        return [] if isinstance(erro, asyncio.CancelledError) else [erro]
    folhas: list[BaseException] = []
    for sub in erro.exceptions:
        folhas.extend(_folhas(sub))
    return folhas


def _erro_de_dentro(grupo: BaseExceptionGroup) -> BaseException:
    """A exceção real de um grupo do anyio. O transporte do SDK põe o ConnectError dentro de um TaskGroup;
    sem desembrulhar, a classificação de retry (shared/retry.py) não o reconhece e o erro vira permanente.
    """
    folhas = _folhas(grupo)
    return folhas[0] if folhas else grupo


def _dados_do_resultado(resultado: CallToolResult) -> Any:
    """O JSON da resposta: o structuredContent quando existe.

    Sem ele, um texto só vira o JSON dele (ou o texto puro); vários textos viram a lista de todos, porque
    o FastMCP serializa uma lista como um bloco por item.
    """
    if resultado.structuredContent is not None:
        return resultado.structuredContent
    textos = _textos(resultado)
    if len(textos) > 1:
        return [_json_ou_texto(texto) for texto in textos]
    return _json_ou_texto(textos[0] if textos else "")


def _json_ou_texto(texto: str) -> Any:
    """O JSON do texto, ou o próprio texto quando ele não for JSON."""
    try:
        return json.loads(texto)
    except json.JSONDecodeError:
        return texto


def _desembrulhar(dados: Any) -> Any:
    """Tira o {"result": [...]} que o FastMCP põe em torno de uma lista (ex: o histórico de preços)."""
    if isinstance(dados, dict) and set(dados) == {"result"} and isinstance(dados["result"], list):
        return dados["result"]
    return dados


class ClienteMCP:
    """Chama as tools do MCP da B3 pelo gateway: uma chamada síncrona por tool, com timeout total."""

    def __init__(self, url: str, chave: Optional[str], prefixo: str, timeout: float):
        self.url = url
        self.chave = chave
        self.prefixo = prefixo
        self.timeout = timeout

    @asynccontextmanager
    async def _sessao(self, cabecalhos_extra: Optional[dict[str, str]] = None) -> AsyncIterator[ClientSession]:
        """Abre o transporte HTTP do gateway e a sessão MCP, e entrega a sessão já inicializada.

        O cabeçalho de autorização só vai quando há chave, e os de rastreio entram junto. O httpx
        fica com o timeout padrão do SDK (30 s para conectar e
        escrever, 300 s para ler, porque o gateway mantém o stream aberto); o limite de cada chamada é o
        `timeout` do cliente, aplicado por `chamar`.
        """
        cabecalhos = dict(cabecalhos_extra or {})
        if self.chave:
            cabecalhos["Authorization"] = f"Bearer {self.chave}"
        async with httpx.AsyncClient(headers=cabecalhos, timeout=httpx.Timeout(30.0, read=300.0)) as http:
            async with streamable_http_client(self.url, http_client=http) as (leitura, escrita, _):
                async with ClientSession(leitura, escrita) as sessao:
                    await sessao.initialize()
                    yield sessao

    async def _chamar(
        self,
        ferramenta: str,
        argumentos: Optional[dict],
        cabecalhos_extra: Optional[dict[str, str]] = None,
    ) -> CallToolResult:
        """Uma chamada de tool numa sessão nova, com o nome já prefixado pelo gateway."""
        async with self._sessao(cabecalhos_extra) as sessao:
            return await sessao.call_tool(self.prefixo + ferramenta, argumentos or {})

    def chamar(self, ferramenta: str, argumentos: Optional[dict] = None) -> Any:
        """Chama a tool `ferramenta` (sem o prefixo) e devolve o JSON da resposta já desembrulhado.

        Levanta ErroMCP quando o servidor marca o resultado com isError ou o gateway devolve o erro como
        erro JSON-RPC (McpError, com as mesmas marcas de texto). Erro de transporte (httpx) e
        TimeoutError sobem como vieram: quem chama (a tool ou o nó) decide o que dizer ao agente.
        """
        # Lido antes do submit porque asyncio.run na thread de apoio não herda ContextVar.
        cabecalhos_extra = cabecalhos_de_rastreio()

        async def executar() -> CallToolResult:
            return await asyncio.wait_for(
                self._chamar(ferramenta, argumentos, cabecalhos_extra),
                self.timeout,
            )

        # Thread de apoio com o próprio laço: funciona mesmo quando o chamador já está dentro de um laço.
        with ThreadPoolExecutor(max_workers=1) as pool:
            futuro = pool.submit(asyncio.run, executar())
            try:
                resultado = futuro.result()
            except BaseExceptionGroup as grupo:
                erro = _erro_de_dentro(grupo)
                if isinstance(erro, McpError):
                    raise _montar_erro(erro.error.message, ferramenta) from grupo
                raise erro from grupo
            except McpError as erro:
                raise _montar_erro(erro.error.message, ferramenta) from erro
        if resultado.isError:
            raise _erro_do_resultado(resultado, ferramenta)
        dados = _dados_do_resultado(resultado)
        # Os avisos são lidos antes de desembrulhar: são a chave irmã dos dados no dicionário.
        registrar_avisos_do_resultado(dados)
        return _desembrulhar(dados)


@lru_cache(maxsize=1)
def cliente_mcp() -> ClienteMCP:
    """O cliente compartilhado pelas tools, montado com as configurações do gateway (shared/config)."""
    return ClienteMCP(
        url=f"{LITELLM_BASE_URL}/mcp/",
        chave=LITELLM_API_KEY,
        prefixo=MCP_PREFIXO,
        timeout=MCP_TIMEOUT,
    )
