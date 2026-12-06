"""Contrato com o servidor MCP: as respostas REAIS do FastMCP passam pelo cliente e pelas ferramentas do clone.

`contrato/respostas_mcp.json` guarda um CallToolResult por tool, gravado do servidor de verdade (as 11 tools
registradas num FastMCP com serviços falsos). O teste monta o `ClienteMCP` com `_chamar` devolvendo esses
resultados, então o desembrulho do cliente e o envelope `{"dados", "avisos"}` das tools são exercitados como
no ar. Os outros testes de `mcp_b3` montam as respostas à mão e só provam que o código lê o que ele mesmo espera.
"""
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import pytest_socket
from mcp.types import CallToolResult

from fluxo_financeiro.mcp_b3 import ferramentas
from fluxo_financeiro.mcp_b3.cliente import ClienteMCP

GRAVADAS = json.loads((Path(__file__).parent / "contrato" / "respostas_mcp.json").read_text(encoding="utf-8"))
ALVO = "fluxo_financeiro.mcp_b3.ferramentas.cliente_mcp"


class ClienteGravado(ClienteMCP):
    """O ClienteMCP real, com a chamada de rede trocada pelo resultado gravado da tool (e sem o structuredContent, se pedido)."""

    def __init__(self, respostas: dict, sem_structured: bool = False):
        super().__init__("http://gateway.teste/mcp/", None, "b3_finance-", 5)
        self.respostas = respostas
        self.sem_structured = sem_structured

    async def _chamar(self, ferramenta, argumentos, cabecalhos_extra=None):
        bruto = dict(self.respostas[ferramenta.removeprefix(self.prefixo)])
        if self.sem_structured:
            bruto.pop("structuredContent", None)
        return CallToolResult.model_validate(bruto)


@pytest.fixture(autouse=True)
def _socket_so_no_localhost():
    """O laço do asyncio, no Windows, abre um socketpair local (o `asyncio.run` de cada chamada): libera só o localhost."""
    pytest_socket.enable_socket()
    pytest_socket.socket_allow_hosts(["127.0.0.1", "::1"])
    yield
    pytest_socket.disable_socket()


@pytest.fixture(params=[False, True], ids=["com_structured", "sem_structured"])
def gravado(request):
    """Liga as ferramentas ao cliente gravado, com e sem structuredContent (o gateway pode não repassá-lo)."""
    respostas = json.loads(json.dumps(GRAVADAS))
    cliente = ClienteGravado(respostas, sem_structured=request.param)
    with patch(ALVO, return_value=cliente):
        yield cliente


def test_buscar_dados_acao_traz_setor_valor_de_mercado_e_pares(gravado):
    """Confere que, com o perfil real (envelope dados/avisos), a ação sai com Setor, Subsetor, valor de mercado e os maiores do setor."""
    texto = ferramentas.buscar_dados_acao_b3.invoke("VALE3")

    assert "Setor: " in texto
    assert "Subsetor" in texto
    assert "Valor de mercado: R$ 300,0 bi" in texto
    assert "Maiores do setor" in texto
    assert "Sumario de Negócio:" in texto and "Mineradora." in texto


def test_buscar_dados_acao_le_o_historico_em_varios_blocos_de_texto(gravado):
    """Confere que os 5 fechamentos chegam, com ou sem structuredContent (sem ele, a lista vem em um bloco de texto por dia)."""
    texto = ferramentas.buscar_dados_acao_b3.invoke("VALE3")

    assert "Histórico Recente" in texto
    assert "R$ 74,00" in texto and "R$ 70,00" in texto
    assert not texto.startswith("Erro")


def test_buscar_noticias_traz_o_titulo_gravado(gravado):
    """Confere que a notícia real (dentro do envelope) vira texto com o título e a linha Fontes."""
    texto = ferramentas.buscar_noticias.invoke("Vale")

    assert "Vale paga dividendos" in texto
    assert not texto.startswith("Erro")


def test_indicadores_traz_o_bloco_e_a_selic(gravado):
    """Confere que o bloco do Banco Central sai com o título e a Selic, em vez do '' do formato errado."""
    texto = ferramentas.indicadores_economicos_em_texto()

    assert texto.startswith("INDICADORES ECONÔMICOS (Banco Central, buscados em código):")
    assert "SELIC" in texto and "14,75" in texto


def test_pesquisar_pergunta_traz_achado_com_fontes_por_ultimo(gravado):
    """Confere que a busca real não vem vazia e termina com a linha Fontes antes do fechamento da tag."""
    texto = ferramentas.pesquisar_pergunta("por que caiu", "VALE3")

    assert texto
    linhas = [linha for linha in texto.splitlines() if linha.strip()]
    assert linhas[linhas.index("</conteudo_externo>") - 1].startswith("Fontes:")


def test_detectar_sinais_devolve_queda_lucro(gravado):
    """Confere que a resposta real do detector vira o sinal queda_lucro."""
    sinais = ferramentas.detectar_sinais_anomalia("VALE3")

    assert [sinal.tipo for sinal in sinais] == ["queda_lucro"]


def test_historico_trimestral_traz_as_tres_linhas_de_metrica(gravado):
    """Confere que o histórico real traz Net Income, Total Revenue e Gross Profit."""
    texto = ferramentas.buscar_historico_trimestral("VALE3")

    assert "Net Income" in texto and "Total Revenue" in texto and "Gross Profit" in texto


def test_conferir_ticker_inexistente_devolve_a_mensagem_sem_o_prefixo_do_fastmcp(gravado):
    """Confere que a recusa real de WEGE4 chega exatamente como a frase em português, sem 'Error executing tool'."""
    gravado.respostas["get_stock_quote"] = GRAVADAS["erro_ticker"]
    gravado.respostas["get_company_profile"] = GRAVADAS["erro_ticker"]

    assert ferramentas.conferir_ticker("WEGE4") == "Ticker 'WEGE4' não encontrado. Você quis dizer WEGE3?"


def test_conferir_ticker_existente_devolve_none(gravado):
    """Confere que a cotação real de um ticker que existe não gera recusa."""
    assert ferramentas.conferir_ticker("VALE3") is None
