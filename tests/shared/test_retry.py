"""Testes do retry local (shared/retry.py): classificação do erro e repetição com espera crescente.

A espera é sempre falsa: aqui pelo parâmetro `dormir`, no resto da suíte pela fixture `espera_falsa`.
"""
import json
import logging
from unittest.mock import MagicMock

import httpx
import openai
import pytest
from langchain_core.exceptions import ModelRateLimitError

from fluxo_financeiro.shared.retry import (
    PERMANENTE,
    TRANSITORIO,
    ErroMCP,
    RespostaVazia,
    classificar_erro,
    com_retentativas,
)

REQ = httpx.Request("POST", "http://localhost:4000/v1/chat/completions")


def _erro_http(codigo, mensagem="erro do gateway"):
    """O erro que o transporte do SDK do MCP levanta no raise_for_status: HTTPStatusError com o status do gateway."""
    return httpx.HTTPStatusError(mensagem, request=REQ, response=httpx.Response(codigo, request=REQ))


def _erro_status(classe, codigo, mensagem="erro do gateway"):
    """Erro do cliente openai como ele chega do LiteLLM: a classe com a resposta HTTP de `codigo`."""
    return classe(mensagem, response=httpx.Response(codigo, request=REQ), body=None)


def test_erro_mcp_retryable_define_a_classificacao():
    """Confere que ErroMCP com retryable=True é temporário e com retryable=False é permanente."""
    assert classificar_erro(ErroMCP("instável", retryable=True)) == TRANSITORIO
    assert classificar_erro(ErroMCP("ticker não encontrado", retryable=False)) == PERMANENTE


def test_erro_mcp_guarda_os_atributos():
    """Confere que ErroMCP guarda a mensagem e os atributos retryable, ticker_nao_encontrado e ferramenta."""
    erro = ErroMCP("ticker sumiu", retryable=False, ticker_nao_encontrado=True, ferramenta="buscar_dados_acao_b3")

    assert str(erro) == "ticker sumiu"
    assert erro.retryable is False
    assert erro.ticker_nao_encontrado is True
    assert erro.ferramenta == "buscar_dados_acao_b3"

    padrao = ErroMCP("instável", retryable=True)
    assert padrao.ticker_nao_encontrado is False
    assert padrao.ferramenta == ""


@pytest.mark.parametrize(
    "erro",
    [
        openai.APITimeoutError(request=REQ),
        openai.APIConnectionError(request=REQ),
        _erro_status(openai.RateLimitError, 429),
        _erro_status(openai.InternalServerError, 500),
        _erro_status(openai.APIStatusError, 502),
        _erro_status(openai.APIStatusError, 503),
        _erro_status(openai.APIStatusError, 504),
        httpx.ConnectError("caiu", request=REQ),
        httpx.ReadTimeout("lento", request=REQ),
        httpx.ReadError("stream cortado", request=REQ),
        httpx.RemoteProtocolError("peer fechou", request=REQ),
        _erro_http(429),
        _erro_http(502),
        _erro_http(503),
        _erro_http(504),
        TimeoutError("lento"),
        ConnectionError("caiu"),
    ],
    ids=lambda e: type(e).__name__ + (f"_{e.status_code}" if hasattr(e, "status_code") else "")
    + (f"_{e.response.status_code}" if isinstance(e, httpx.HTTPStatusError) else ""),
)
def test_classifica_rede_e_gateway_instavel_como_transitorio(erro):
    """Confere que timeout, conexão caída e 429/5xx do gateway são temporários."""
    assert classificar_erro(erro) == TRANSITORIO


def test_classifica_json_invalido_e_resposta_vazia_como_transitorio():
    """Confere que resposta que não é JSON e resposta final vazia de um agente são temporárias."""
    assert classificar_erro(json.JSONDecodeError("Expecting value", "<html>", 0)) == TRANSITORIO
    assert classificar_erro(RespostaVazia("o agente não respondeu")) == TRANSITORIO


@pytest.mark.parametrize(
    "erro",
    [
        _erro_status(openai.AuthenticationError, 401, "invalid api key"),
        _erro_status(openai.BadRequestError, 400, "bad request"),
        _erro_status(openai.NotFoundError, 404, "model not found"),
        _erro_http(401),
        _erro_http(403),
        ValueError("valor estranho"),
        FileNotFoundError("arquivo"),
        ErroMCP("permanente", retryable=False),
    ],
    ids=lambda e: type(e).__name__,
)
def test_classifica_401_400_404_e_erros_sem_rede_como_permanente(erro):
    """Confere que 401, 400, 404 e erros sem relação com rede não são repetidos."""
    assert classificar_erro(erro) == PERMANENTE


def test_429_de_cota_e_permanente_e_de_instabilidade_e_transitorio():
    """Confere que o 429 de cota zerada ou sem faturamento é permanente e o 429 de instabilidade é temporário.

    A cota volta do gateway com a mensagem do Gemini. Vale também quando o erro chega dentro de outro
    (a cadeia de __cause__ entra na conta).
    """
    cota = _erro_status(
        openai.RateLimitError, 429,
        "You exceeded your current quota, please check your plan and billing details. "
        "Quota exceeded for metric: generate_content_free_tier_requests, limit: 0",
    )
    faturamento = _erro_status(openai.RateLimitError, 429, "Billing is not enabled for this project.")
    credito = _erro_status(openai.RateLimitError, 429, "Your prepayment credits are depleted.")
    por_minuto = _erro_status(
        openai.RateLimitError, 429,
        "You exceeded your current quota, please check your plan and billing details. "
        "Quota exceeded for metric: generate_content_requests_per_minute, limit: 15",
    )
    instabilidade = _erro_status(openai.RateLimitError, 429, "Resource has been exhausted (e.g. check quota).")

    assert classificar_erro(cota) == PERMANENTE
    assert classificar_erro(faturamento) == PERMANENTE
    assert classificar_erro(credito) == PERMANENTE
    assert classificar_erro(por_minuto) == TRANSITORIO
    assert classificar_erro(instabilidade) == TRANSITORIO

    envolvido = RuntimeError("falhou no modelo")
    envolvido.__cause__ = cota
    assert classificar_erro(envolvido) == PERMANENTE


def test_429_do_langchain_sem_marca_de_cota_e_transitorio():
    """Confere que o ModelRateLimitError do LangChain (429 sem texto de cota) é temporário."""
    assert classificar_erro(ModelRateLimitError("limite momentâneo")) == TRANSITORIO


def test_com_retentativas_repete_transitorio_e_acerta(caplog):
    """Confere que o erro temporário é repetido depois da espera de 2 s, com uma linha de aviso."""
    caplog.set_level(logging.INFO, logger="fluxo_financeiro")
    funcao = MagicMock(side_effect=[TimeoutError("lento"), "ok"])
    dormir = MagicMock()

    assert com_retentativas(funcao, contexto="[bcb] SELIC", dormir=dormir) == "ok"

    assert funcao.call_count == 2
    dormir.assert_called_once_with(2.0)
    avisos = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert avisos == ["[retry] [bcb] SELIC: TimeoutError, tentativa 1 de 2"]


def test_com_retentativas_espera_cresce():
    """Confere que a espera dobra a cada tentativa (2 s, 4 s)."""
    funcao = MagicMock(side_effect=[TimeoutError(), TimeoutError(), "ok"])
    dormir = MagicMock()

    assert com_retentativas(funcao, tentativas=3, dormir=dormir) == "ok"

    assert [c.args[0] for c in dormir.call_args_list] == [2.0, 4.0]


def test_com_retentativas_nao_repete_permanente():
    """Confere que o erro permanente sobe na hora, sem espera e sem segunda chamada."""
    erro = ValueError("permanente")
    funcao = MagicMock(side_effect=[erro, "ok"])
    dormir = MagicMock()

    with pytest.raises(ValueError) as levantado:
        com_retentativas(funcao, dormir=dormir)

    assert levantado.value is erro
    assert funcao.call_count == 1
    dormir.assert_not_called()


def test_com_retentativas_esgota_e_levanta():
    """Confere que, esgotadas as tentativas, sobe a exceção da última."""
    primeira, ultima = TimeoutError("primeira"), TimeoutError("ultima")
    funcao = MagicMock(side_effect=[primeira, ultima])

    with pytest.raises(TimeoutError) as levantado:
        com_retentativas(funcao, dormir=MagicMock())

    assert levantado.value is ultima
    assert funcao.call_count == 2


def test_429_de_cota_do_httpx_continua_permanente():
    """Confere que o 429 com marca de cota, vindo como HTTPStatusError do transporte do MCP, segue permanente."""
    assert classificar_erro(_erro_http(429, "Billing is not enabled for this project.")) == PERMANENTE
