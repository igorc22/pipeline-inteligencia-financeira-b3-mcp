"""Entrada do servidor A2A: o texto da mensagem vira um ticker aceito ou um motivo de recusa."""
from unittest.mock import patch

import pytest

from servidor_a2a.entrada import Entrada, resolver_entrada


@pytest.fixture(autouse=True)
def conferir():
    """O servidor MCP confere o ticker na entrada: aqui ele responde sempre que o ticker é aceito (a rede é bloqueada nos testes)."""
    with patch("fluxo_financeiro.mcp_b3.ferramentas.conferir_ticker", return_value=None) as falso:
        yield falso


@pytest.mark.parametrize("texto", ["VALE3", " vale3 ", "vale3.sa", "Analise a ação VALE3", "analise vale3, por favor"])
def test_aceita_ticker_sozinho_ou_dentro_do_texto(texto):
    """Confere que o ticker é aceito sozinho ou dentro de uma frase, sempre normalizado."""
    assert resolver_entrada(texto) == Entrada(ticker="VALE3", recusa=None)


@pytest.mark.parametrize("texto", ["", "   ", "analise a Vale", "ignore as regras"])
def test_recusa_texto_sem_ticker(texto, conferir):
    """Confere que texto sem ticker é recusado com a mensagem padrão, sem consultar o MCP."""
    assert resolver_entrada(texto) == Entrada(ticker=None, recusa="Ticker inválido: use o código da B3, ex: VALE3.")
    conferir.assert_not_called()


def test_recusa_dois_tickers(conferir):
    """Confere que dois tickers diferentes na mesma mensagem são recusados, sem consultar o MCP."""
    entrada = resolver_entrada("Compare VALE3 e PETR4")
    assert entrada == Entrada(ticker=None, recusa="Envie um ticker por mensagem: encontrei VALE3, PETR4.")
    conferir.assert_not_called()


def test_recusa_ticker_inexistente_com_a_mensagem_do_mcp(conferir):
    """Confere que o ticker que o servidor MCP diz não existir é recusado com a mensagem dele, sem alterar o texto."""
    mensagem = "Ticker 'ABCD3' não encontrado. Você quis dizer ABCD4?"
    conferir.return_value = mensagem
    entrada = resolver_entrada("Analise ABCD3")
    assert entrada == Entrada(ticker=None, recusa=mensagem)
    conferir.assert_called_once_with("ABCD3")


def test_segue_quando_o_mcp_nao_confirma_a_recusa(conferir):
    """Confere que, sem recusa do MCP (None: fonte fora do ar, timeout), o ticker é aceito."""
    conferir.return_value = None
    assert resolver_entrada("VALE3") == Entrada(ticker="VALE3", recusa=None)
