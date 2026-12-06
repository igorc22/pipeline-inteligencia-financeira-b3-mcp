"""Testes do cliente MCP: prefixo, desembrulho do resultado, erros, avisos e a ponte síncrona.

A sessão do SDK é trocada por uma falsa (`_sessao` no lugar do transporte HTTP): nenhum teste abre rede.
"""
import asyncio
import contextvars
import json
import threading
from contextlib import asynccontextmanager
from unittest.mock import patch

import httpx
import pytest
import pytest_socket
from mcp.shared.exceptions import McpError
from mcp.types import CallToolResult, ErrorData, TextContent

from fluxo_financeiro.mcp_b3 import cliente as modulo_cliente
from fluxo_financeiro.mcp_b3.cliente import (
    ClienteMCP,
    coletar_avisos,
    formatar_aviso,
    registrar_aviso,
    registrar_avisos_do_resultado,
)
from fluxo_financeiro.shared.rastreio import agente_ativo, sessao_de_analise
from fluxo_financeiro.shared.retry import TRANSITORIO, ErroMCP, classificar_erro
from tests.mcp_b3.falso import ClienteMCPFalso

AVISO_SELIC = {"fonte": "Banco Central (SGS)", "causa": "timeout", "retryable": True, "detalhe": "SELIC"}


@pytest.fixture(autouse=True)
def _socket_so_no_localhost():
    """O laço de eventos do asyncio, no Windows, abre um socketpair local (o `asyncio.run` das chamadas).

    Libera o socket só para o localhost, como em tests/servidor_a2a: o resto segue bloqueado.
    """
    pytest_socket.enable_socket()
    pytest_socket.socket_allow_hosts(["127.0.0.1", "::1"])
    yield
    pytest_socket.disable_socket()


class SessaoFalsa:
    """Sessão do MCP com call_tool assíncrono: devolve o resultado pronto, depois de esperar se pedido."""

    def __init__(self, resultado=None, espera=0.0):
        self.resultado = resultado
        self.espera = espera
        self.chamadas = []

    async def call_tool(self, name, arguments=None, *args, **kwargs):
        self.chamadas.append((name, arguments))
        if self.espera:
            await asyncio.sleep(self.espera)
        return self.resultado


@asynccontextmanager
async def _entrega(sessao):
    yield sessao


def cliente_com_sessao(sessao, timeout=5.0):
    """Cliente cujo `_sessao` entrega a sessão falsa, no lugar do transporte HTTP do gateway."""
    cliente = ClienteMCP(url="http://gateway.teste/mcp/", chave="chave-teste", prefixo="b3_finance-", timeout=timeout)
    cliente._sessao = lambda *_args, **_kwargs: _entrega(sessao)
    return cliente


def resultado_texto(texto, erro=False):
    """Resultado do MCP só com texto, como a tool devolve quando não há structuredContent."""
    return CallToolResult(content=[TextContent(type="text", text=texto)], isError=erro)


def resultado_estruturado(dados):
    """Resultado do MCP com structuredContent e o JSON também no texto, como o FastMCP monta."""
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(dados))],
        structuredContent=dados,
        isError=False,
    )


@asynccontextmanager
async def _transporte_que_cai(*_args, **_kwargs):
    """O transporte do SDK com a conexão recusada: o erro chega dentro de um grupo do anyio (TaskGroup)."""
    raise ExceptionGroup(
        "unhandled errors in a TaskGroup",
        [httpx.ConnectError("All connection attempts failed")],
    )
    yield  # nunca chega aqui: o contexto levanta na entrada


def test_erro_de_transporte_dentro_de_grupo_sobe_como_o_erro_real():
    """Confere que um httpx.ConnectError dentro do grupo do anyio sobe como ConnectError e segue transitório."""
    cliente = ClienteMCP(url="http://gateway.teste/mcp/", chave=None, prefixo="b3_finance-", timeout=5.0)
    cliente._sessao = _transporte_que_cai
    with pytest.raises(httpx.ConnectError) as info:
        cliente.chamar("get_stock_quote")
    assert classificar_erro(info.value) == TRANSITORIO


def test_chamar_aplica_o_prefixo_ao_nome_da_tool():
    """Confere que chamar() manda o nome da tool com o prefixo do gateway (b3_finance-) para a sessão."""
    sessao = SessaoFalsa(resultado_estruturado({"preco": 1.0}))
    cliente_com_sessao(sessao).chamar("get_stock_quote", {"ticker": "VALE3"})
    assert sessao.chamadas == [("b3_finance-get_stock_quote", {"ticker": "VALE3"})]


def test_chamar_devolve_o_structured_content_quando_ha():
    """Confere que chamar() devolve o structuredContent já como dicionário quando a resposta traz esse campo."""
    sessao = SessaoFalsa(resultado_estruturado({"ticker": "VALE3", "preco": 62.5}))
    assert cliente_com_sessao(sessao).chamar("get_stock_quote") == {"ticker": "VALE3", "preco": 62.5}


def test_chamar_desembrulha_result_de_lista():
    """Confere que a lista embrulhada em {"result": [...]} (histórico de preços) sai como lista."""
    sessao = SessaoFalsa(resultado_estruturado({"result": [1, 2]}))
    assert cliente_com_sessao(sessao).chamar("get_history") == [1, 2]


def test_chamar_le_o_json_do_texto_sem_structured_content():
    """Confere que, sem structuredContent, chamar() lê o JSON do primeiro texto da resposta."""
    sessao = SessaoFalsa(resultado_texto('{"preco": 10.5}'))
    assert cliente_com_sessao(sessao).chamar("get_stock_quote") == {"preco": 10.5}


def test_chamar_devolve_o_texto_quando_nao_e_json():
    """Confere que um texto que não é JSON volta como string, sem levantar."""
    sessao = SessaoFalsa(resultado_texto("Resumo sem estrutura."))
    assert cliente_com_sessao(sessao).chamar("get_summary") == "Resumo sem estrutura."


def test_resultado_com_erro_vira_erro_mcp_retryable():
    """Confere que um resultado com isError vira ErroMCP com retryable=True quando o texto manda tentar de novo."""
    texto = "A fonte 'Banco Central (SGS)' está indisponível (timeout). Vale tentar de novo."
    sessao = SessaoFalsa(resultado_texto(texto, erro=True))
    with pytest.raises(ErroMCP) as info:
        cliente_com_sessao(sessao).chamar("get_macro")
    assert info.value.retryable is True
    assert info.value.ferramenta == "get_macro"
    assert str(info.value) == texto


def test_resultado_com_erro_nao_retryable():
    """Confere que um erro cujo texto diz que tentar de novo não adianta vira ErroMCP com retryable=False."""
    sessao = SessaoFalsa(resultado_texto("Parâmetro recusado. Tentar de novo não adianta.", erro=True))
    with pytest.raises(ErroMCP) as info:
        cliente_com_sessao(sessao).chamar("get_stock_quote")
    assert info.value.retryable is False


def test_ticker_inexistente_marca_ticker_nao_encontrado():
    """Confere que a mensagem de ticker não encontrado liga a marca ticker_nao_encontrado do ErroMCP."""
    sessao = SessaoFalsa(resultado_texto("Ticker 'ABCD3' não encontrado. Confira o código.", erro=True))
    with pytest.raises(ErroMCP) as info:
        cliente_com_sessao(sessao).chamar("get_stock_quote", {"ticker": "ABCD3"})
    assert info.value.ticker_nao_encontrado is True
    assert info.value.retryable is False


def test_erro_sem_marca_de_retry_e_permanente():
    """Confere que um erro sem nenhuma das marcas do texto fica permanente e sem marca de ticker."""
    sessao = SessaoFalsa(resultado_texto("Parâmetro inválido.", erro=True))
    with pytest.raises(ErroMCP) as info:
        cliente_com_sessao(sessao).chamar("get_stock_quote")
    assert info.value.retryable is False
    assert info.value.ticker_nao_encontrado is False


def test_avisos_do_resultado_vao_para_a_coleta():
    """Confere que os avisos de uma resposta boa entram na coleta ativa, formatados, e a resposta segue."""
    sessao = SessaoFalsa(resultado_estruturado({"dados": {"preco": 1.0}, "avisos": [AVISO_SELIC]}))
    with coletar_avisos() as avisos:
        resposta = cliente_com_sessao(sessao).chamar("get_stock_quote")
    assert resposta == {"dados": {"preco": 1.0}, "avisos": [AVISO_SELIC]}
    assert avisos == ["Fonte parcial: Banco Central (SGS) (timeout, SELIC)."]


def test_aviso_fora_da_coleta_e_ignorado():
    """Confere que registrar_aviso fora de coletar_avisos não levanta nem guarda nada."""
    registrar_aviso(AVISO_SELIC)
    registrar_avisos_do_resultado({"avisos": [AVISO_SELIC]})
    with coletar_avisos() as avisos:
        pass
    assert avisos == []


def test_formatar_aviso():
    """Confere a frase do aviso com detalhe e sem detalhe."""
    assert formatar_aviso(AVISO_SELIC) == "Fonte parcial: Banco Central (SGS) (timeout, SELIC)."
    sem_detalhe = {"fonte": "Banco Central (SGS)", "causa": "timeout", "retryable": True}
    assert formatar_aviso(sem_detalhe) == "Fonte parcial: Banco Central (SGS) (timeout)."


def test_estouro_do_tempo_levanta_timeout_error():
    """Confere que a sessão que demora mais que o timeout levanta TimeoutError para quem chamou."""
    sessao = SessaoFalsa(resultado_texto("tarde demais"), espera=5.0)
    with pytest.raises(TimeoutError):
        cliente_com_sessao(sessao, timeout=0.05).chamar("get_stock_quote")


def test_chamar_funciona_dentro_de_um_laco_de_eventos_rodando():
    """Confere que chamar() funciona de dentro de uma corrotina (laço já rodando), como no servidor A2A."""
    sessao = SessaoFalsa(resultado_estruturado({"ok": True}))
    cliente = cliente_com_sessao(sessao)

    async def dentro_do_laco():
        return cliente.chamar("get_stock_quote")

    assert asyncio.run(dentro_do_laco()) == {"ok": True}


def test_aviso_registrado_em_outra_thread_chega_a_coleta():
    """Confere que um aviso registrado numa thread de tool, com o contexto copiado, cai na coleta de quem chamou."""
    with coletar_avisos() as avisos:
        contexto = contextvars.copy_context()
        thread = threading.Thread(target=contexto.run, args=(registrar_aviso, AVISO_SELIC))
        thread.start()
        thread.join()
    assert avisos == ["Fonte parcial: Banco Central (SGS) (timeout, SELIC)."]


def _transporte_e_sessao_de_mentira(capturado):
    """Monta transporte e sessão falsos para inspecionar o `httpx.AsyncClient` criado pelo cliente."""

    class SessaoDeMentira:
        def __init__(self, leitura, escrita):
            self.inicializada = False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def initialize(self):
            self.inicializada = True

        async def call_tool(self, name, arguments=None):
            return resultado_estruturado({"ok": True})

    @asynccontextmanager
    async def transporte_falso(url, *, http_client):
        capturado["http"] = http_client
        yield ("leitura", "escrita", None)

    return transporte_falso, SessaoDeMentira


def test_cabecalho_de_autorizacao_so_com_chave():
    """Confere que o cabeçalho Authorization vai ao gateway só quando há chave virtual."""
    capturado = {}
    transporte_falso, sessao_falsa = _transporte_e_sessao_de_mentira(capturado)

    async def abrir(cliente):
        async with cliente._sessao() as sessao:
            return sessao.inicializada

    with patch.object(modulo_cliente, "streamable_http_client", transporte_falso), patch.object(
        modulo_cliente, "ClientSession", sessao_falsa
    ):
        assert asyncio.run(abrir(ClienteMCP("http://gw/mcp/", "chave-x", "b3_finance-", 5.0))) is True
        assert capturado["http"].headers["Authorization"] == "Bearer chave-x"
        assert asyncio.run(abrir(ClienteMCP("http://gw/mcp/", None, "b3_finance-", 5.0))) is True
        assert "authorization" not in capturado["http"].headers


def test_chamar_envia_cabecalhos_de_rastreio_com_sessao_aberta():
    """Confere que chamar() repassa x-litellm-session-id e x-litellm-tags junto com Authorization quando há sessão."""
    capturado = {}
    transporte_falso, sessao_falsa = _transporte_e_sessao_de_mentira(capturado)
    cliente = ClienteMCP("http://gw/mcp/", "chave-x", "b3_finance-", 5.0)

    with patch.object(modulo_cliente, "streamable_http_client", transporte_falso), patch.object(
        modulo_cliente, "ClientSession", sessao_falsa
    ):
        with sessao_de_analise("analise-123"), agente_ativo("YFinance"):
            assert cliente.chamar("get_stock_quote", {"ticker": "VALE3"}) == {"ok": True}

    assert capturado["http"].headers["Authorization"] == "Bearer chave-x"
    assert capturado["http"].headers["x-litellm-session-id"] == "analise-123"
    assert capturado["http"].headers["x-litellm-tags"] == "yfinance"


def test_cliente_mcp_monta_a_url_do_gateway():
    """Confere que cliente_mcp() aponta para {LITELLM_BASE_URL}/mcp/ e usa o prefixo e o timeout do config."""
    modulo_cliente.cliente_mcp.cache_clear()
    with patch.object(modulo_cliente, "LITELLM_BASE_URL", "http://gw.teste:4000"), patch.object(
        modulo_cliente, "LITELLM_API_KEY", "chave-virtual"
    ), patch.object(modulo_cliente, "MCP_PREFIXO", "b3_finance-"), patch.object(modulo_cliente, "MCP_TIMEOUT", 42.0):
        cliente = modulo_cliente.cliente_mcp()
    modulo_cliente.cliente_mcp.cache_clear()
    assert cliente.url == "http://gw.teste:4000/mcp/"
    assert cliente.chave == "chave-virtual"
    assert cliente.prefixo == "b3_finance-"
    assert cliente.timeout == 42.0


def test_falso_devolve_a_resposta_registra_a_chamada_e_levanta_a_excecao():
    """Confere que o ClienteMCPFalso devolve a resposta da tabela, guarda a chamada e levanta exceções da tabela."""
    falso = ClienteMCPFalso({
        "get_stock_quote": {"preco": 1.0},
        "get_macro": ValueError("falha simulada"),
    })
    assert falso.chamar("get_stock_quote", {"ticker": "VALE3"}) == {"preco": 1.0}
    with pytest.raises(ValueError):
        falso.chamar("get_macro")
    assert falso.chamadas == [("get_stock_quote", {"ticker": "VALE3"}), ("get_macro", {})]


def test_falso_registra_avisos_do_resultado_na_coleta():
    """Confere que o ClienteMCPFalso passa cada resposta por registrar_avisos_do_resultado, como o cliente real."""
    falso = ClienteMCPFalso({"get_stock_quote": {"dados": {}, "avisos": [AVISO_SELIC]}})
    with coletar_avisos() as avisos:
        falso.chamar("get_stock_quote")
    assert avisos == ["Fonte parcial: Banco Central (SGS) (timeout, SELIC)."]


def test_varios_blocos_de_texto_sem_structured_content_viram_lista():
    """Confere que, sem structuredContent, um bloco de texto por item vira a lista dos JSON, e texto solto entra como texto."""
    resultado = CallToolResult(
        content=[
            TextContent(type="text", text='{"data": "2026-11-10", "fechamento": 70.0}'),
            TextContent(type="text", text='{"data": "2026-11-11", "fechamento": 71.0}'),
            TextContent(type="text", text="sem json"),
        ],
        isError=False,
    )
    dados = cliente_com_sessao(SessaoFalsa(resultado)).chamar("get_historical_prices")
    assert dados == [
        {"data": "2026-11-10", "fechamento": 70.0},
        {"data": "2026-11-11", "fechamento": 71.0},
        "sem json",
    ]


def test_prefixo_do_fastmcp_sai_da_mensagem_do_erro():
    """Confere que 'Error executing tool <nome>: ' sai da mensagem e as marcas continuam valendo."""
    texto = "Error executing tool get_company_profile: Ticker 'WEGE4' não encontrado. Você quis dizer WEGE3?"
    with pytest.raises(ErroMCP) as info:
        cliente_com_sessao(SessaoFalsa(resultado_texto(texto, erro=True))).chamar("get_company_profile")
    assert str(info.value) == "Ticker 'WEGE4' não encontrado. Você quis dizer WEGE3?"
    assert info.value.ticker_nao_encontrado is True


class SessaoQueLevantaMcpError(SessaoFalsa):
    """Sessão cujo call_tool devolve erro JSON-RPC, como um gateway que não repassa o isError."""

    def __init__(self, mensagem):
        super().__init__()
        self.mensagem = mensagem

    async def call_tool(self, name, arguments=None, *args, **kwargs):
        raise McpError(ErrorData(code=-32603, message=self.mensagem))


def test_mcp_error_vira_erro_mcp_com_as_mesmas_marcas():
    """Confere que um McpError do gateway vira ErroMCP sem o prefixo e com as marcas de retry e de ticker."""
    sessao = SessaoQueLevantaMcpError("Error executing tool x: Ticker 'ABCD3' não encontrado.")
    with pytest.raises(ErroMCP) as info:
        cliente_com_sessao(sessao).chamar("get_stock_quote")
    assert str(info.value) == "Ticker 'ABCD3' não encontrado."
    assert info.value.ticker_nao_encontrado is True

    sessao = SessaoQueLevantaMcpError("A fonte caiu. Vale tentar de novo.")
    with pytest.raises(ErroMCP) as info:
        cliente_com_sessao(sessao).chamar("get_stock_quote")
    assert info.value.retryable is True
