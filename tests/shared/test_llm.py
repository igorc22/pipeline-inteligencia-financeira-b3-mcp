import asyncio
from unittest.mock import MagicMock, patch

import httpx
import pytest
import pytest_socket
from langchain_openai import ChatOpenAI

from fluxo_financeiro.shared import llm as llm_module
from fluxo_financeiro.shared.config import flag_ligada
from fluxo_financeiro.shared.custo import contar_custo
from fluxo_financeiro.shared.rastreio import agente_ativo, sessao_de_analise


@pytest.fixture(autouse=True)
def _sem_sondagem_de_socket(monkeypatch):
    """Desliga a sondagem de opções de TCP que o ChatOpenAI faz ao ser criado.

    Ela abre um socket local só para testar setsockopt, sem conectar. O pytest-socket a confunde
    com acesso à rede e reprova o teste. A variável só existe no ambiente deste teste: a produção
    segue com os valores padrão da biblioteca.
    """
    monkeypatch.setenv("LANGCHAIN_OPENAI_TCP_KEEPALIVE", "0")


@pytest.fixture
def _socket_so_no_localhost():
    """Libera o socket apenas para o localhost porque o asyncio no Windows abre um socketpair local."""
    pytest_socket.enable_socket()
    pytest_socket.socket_allow_hosts(["127.0.0.1", "::1"])
    yield
    pytest_socket.disable_socket()


def _criar_sem_cache(**patches):
    """Chama criar_llm ignorando o lru_cache, para testar cenários de configuração diferentes."""
    with patch.multiple(llm_module, **patches):
        return llm_module.criar_llm.__wrapped__()


def _enviar_sincrono_com_mock(cliente_base: httpx.Client) -> httpx.Headers:
    """Dispara uma requisição síncrona em MockTransport com os hooks do cliente e devolve os headers enviados."""
    recebidos: list[httpx.Headers] = []

    def responder(requisicao: httpx.Request) -> httpx.Response:
        recebidos.append(requisicao.headers)
        return httpx.Response(200, json={})

    with httpx.Client(
        transport=httpx.MockTransport(responder),
        event_hooks=cliente_base.event_hooks,
    ) as cliente_teste:
        cliente_teste.post("http://gateway.teste/v1/chat/completions")

    return recebidos[0]


async def _enviar_assincrono_com_mock(cliente_base: httpx.AsyncClient) -> httpx.Headers:
    """Dispara uma requisição assíncrona em MockTransport com os hooks do cliente e devolve os headers enviados."""
    recebidos: list[httpx.Headers] = []

    def responder(requisicao: httpx.Request) -> httpx.Response:
        recebidos.append(requisicao.headers)
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(responder),
        event_hooks=cliente_base.event_hooks,
    ) as cliente_teste:
        await cliente_teste.post("http://gateway.teste/v1/chat/completions")

    return recebidos[0]


def test_criar_llm_aponta_para_o_gateway_com_o_alias():
    """Confere que o LLM é o ChatOpenAI do gateway, com o alias como modelo, /v1 na URL e sem retry próprio."""
    llm = _criar_sem_cache(
        LITELLM_BASE_URL="http://gateway.teste:4000",
        LLM_ALIAS="alias-teste",
        LITELLM_API_KEY="chave-de-teste",
    )

    assert isinstance(llm, ChatOpenAI)
    assert llm.model_name == "alias-teste"
    assert llm.openai_api_base == "http://gateway.teste:4000/v1"
    assert llm.max_retries == 0


def test_criar_llm_sem_chave_usa_o_placeholder_e_avisa():
    """Confere que, sem LITELLM_API_KEY, o LLM é criado com o placeholder e um warning é logado."""
    with patch.object(llm_module.logger, "warning") as aviso:
        llm = _criar_sem_cache(LITELLM_API_KEY=None)

    assert llm.openai_api_key.get_secret_value() == llm_module.CHAVE_AUSENTE
    aviso.assert_called_once()


def test_criar_llm_nao_envia_temperatura():
    """Confere que a temperatura não é enviada: o modelo usa o padrão dele."""
    llm = _criar_sem_cache(LITELLM_API_KEY="chave-de-teste")

    assert llm.temperature is None


def test_criar_llm_reaproveita_a_instancia():
    """Confere que chamadas seguidas de criar_llm devolvem o mesmo objeto (lru_cache)."""
    assert llm_module.criar_llm() is llm_module.criar_llm()


def test_sanitizador_usa_o_modelo_de_sanitizacao():
    """Confere que o LLM do sanitizador usa SANITIZACAO_MODELO, é outra instância e não envia temperatura."""
    with patch.multiple(llm_module, SANITIZACAO_MODELO="modelo-x", LITELLM_API_KEY="chave-de-teste"):
        sanitizador = llm_module.criar_llm_sanitizador.__wrapped__()

    assert isinstance(sanitizador, ChatOpenAI)
    assert sanitizador.model_name == "modelo-x"
    assert sanitizador.temperature is None
    assert sanitizador is not llm_module.criar_llm()


@pytest.mark.parametrize("metodo", ["function_calling", "json_schema"])
def test_saida_estruturada_repassa_o_metodo(metodo):
    """Confere que saida_estruturada chama with_structured_output com o método de LLM_METODO_SAIDA e devolve o retorno."""
    llm = MagicMock()
    esquema = object()

    with patch.object(llm_module, "LLM_METODO_SAIDA", metodo):
        resultado = llm_module.saida_estruturada(llm, esquema)

    llm.with_structured_output.assert_called_once_with(esquema, method=metodo)
    assert resultado is llm.with_structured_output.return_value


def test_saida_estruturada_metodo_invalido_volta_ao_function_calling():
    """Confere que um LLM_METODO_SAIDA desconhecido cai em function_calling, com um warning, em vez de quebrar."""
    llm = MagicMock()

    with patch.object(llm_module, "LLM_METODO_SAIDA", "xpto"), \
            patch.object(llm_module.logger, "warning") as aviso:
        llm_module.saida_estruturada(llm, object())

    llm.with_structured_output.assert_called_once()
    assert llm.with_structured_output.call_args.kwargs["method"] == "function_calling"
    aviso.assert_called_once()


@pytest.mark.parametrize("valor,esperado", [
    ("true", True), (" sim ", True), ("YES", True),
    ("", False), (None, False), ("talvez", False),
])
def test_flag_ligada_aceita_variacoes(valor, esperado):
    """Confere que a flag aceita os jeitos comuns de escrever 'ligado' e trata o resto como desligado."""
    assert flag_ligada(valor) is esperado


def test_clientes_http_preservam_padroes_openai():
    """Confere que criar_llm e criar_llm_sanitizador configuram clientes httpx com os padrões do SDK da OpenAI."""
    llm = _criar_sem_cache(LITELLM_API_KEY="chave-de-teste")
    with patch.multiple(llm_module, LITELLM_API_KEY="chave-de-teste"):
        sanitizador = llm_module.criar_llm_sanitizador.__wrapped__()

    timeout_esperado = httpx.Timeout(600.0, connect=5.0)
    for instancia in (llm, sanitizador):
        assert isinstance(instancia.http_client, httpx.Client)
        assert isinstance(instancia.http_async_client, httpx.AsyncClient)
        assert instancia.http_client.follow_redirects is True
        assert instancia.http_async_client.follow_redirects is True
        assert instancia.http_client.timeout == timeout_esperado
        assert instancia.http_async_client.timeout == timeout_esperado
        assert instancia.http_client.event_hooks["request"]
        assert instancia.http_async_client.event_hooks["request"]
        assert instancia.http_client.event_hooks["response"]
        assert instancia.http_async_client.event_hooks["response"]


def test_hook_sincrono_envia_rastreio_apenas_com_sessao():
    """Confere que o hook síncrono do LLM envia session_id e tags apenas quando há sessão aberta."""
    llm = _criar_sem_cache(LITELLM_API_KEY="chave-de-teste")

    sem_sessao = _enviar_sincrono_com_mock(llm.http_client)
    assert "x-litellm-session-id" not in sem_sessao
    assert "x-litellm-tags" not in sem_sessao

    with sessao_de_analise("analise-vale3-001"):
        with agente_ativo("Supervisor"):
            com_sessao = _enviar_sincrono_com_mock(llm.http_client)

    assert com_sessao["x-litellm-session-id"] == "analise-vale3-001"
    assert com_sessao["x-litellm-tags"] == "supervisor"


def test_hook_de_resposta_registra_custo():
    """Confere que o hook de resposta do LLM soma o custo do header na conta do agente ativo."""
    llm = _criar_sem_cache(LITELLM_API_KEY="chave-de-teste")

    with contar_custo() as conta:
        with agente_ativo("Analyzer"):
            with httpx.Client(
                transport=httpx.MockTransport(
                    lambda requisicao: httpx.Response(200, json={}, headers={"x-litellm-response-cost": "0.002"})
                ),
                event_hooks=llm.http_client.event_hooks,
            ) as cliente_teste:
                cliente_teste.post("http://gateway.teste/v1/chat/completions")

    assert conta.por_agente() == {"analyzer": (1, pytest.approx(0.002))}


def test_hook_assincrono_envia_rastreio_apenas_com_sessao(_socket_so_no_localhost):
    """Confere que o hook assíncrono do LLM envia session_id e tags apenas quando há sessão aberta."""
    llm = _criar_sem_cache(LITELLM_API_KEY="chave-de-teste")

    async def executar():
        sem_sessao = await _enviar_assincrono_com_mock(llm.http_async_client)
        with sessao_de_analise("analise-wege3-002"):
            with agente_ativo("Analyzer"):
                com_sessao = await _enviar_assincrono_com_mock(llm.http_async_client)
        return sem_sessao, com_sessao

    sem_sessao, com_sessao = asyncio.run(executar())

    assert "x-litellm-session-id" not in sem_sessao
    assert "x-litellm-tags" not in sem_sessao
    assert com_sessao["x-litellm-session-id"] == "analise-wege3-002"
    assert com_sessao["x-litellm-tags"] == "analyzer"
