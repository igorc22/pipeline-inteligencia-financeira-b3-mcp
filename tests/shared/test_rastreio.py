"""Testes do contexto de rastreio por sessão de análise e agente ativo."""
import asyncio

import pytest
import pytest_socket

from fluxo_financeiro.shared.rastreio import (
    agente_atual,
    agente_ativo,
    cabecalhos_de_rastreio,
    metadados_de_analise,
    sessao_de_analise,
)


@pytest.fixture
def _socket_so_no_localhost():
    """Libera o socket apenas para o localhost porque o asyncio no Windows abre um socketpair local."""
    pytest_socket.enable_socket()
    pytest_socket.socket_allow_hosts(["127.0.0.1", "::1"])
    yield
    pytest_socket.disable_socket()


def test_fora_da_sessao_nao_devolve_cabecalho_mesmo_com_agente():
    """Confere que fora de uma sessão de análise nenhum cabeçalho é devolvido, mesmo com agente ativo."""
    with agente_ativo("Supervisor"):
        assert cabecalhos_de_rastreio() == {}


def test_sessao_sem_agente_envia_so_o_session_id():
    """Confere que uma sessão sem agente ativo devolve só o x-litellm-session-id."""
    with sessao_de_analise("analise-vale3-001"):
        assert cabecalhos_de_rastreio() == {"x-litellm-session-id": "analise-vale3-001"}


def test_agente_vira_tag_em_minusculas():
    """Confere que o agente ativo vira o x-litellm-tags, em minúsculas."""
    with sessao_de_analise("sessao-123"), agente_ativo("YFinance"):
        assert cabecalhos_de_rastreio() == {"x-litellm-session-id": "sessao-123", "x-litellm-tags": "yfinance"}


def test_identificador_so_mantem_caracteres_do_proxy_e_corta_em_100():
    """Confere que caracteres fora de [A-Za-z0-9_-] viram hífen e o identificador é cortado em 100 caracteres."""
    with sessao_de_analise("e2e/vale3: análise #1" + "x" * 120):
        sessao = cabecalhos_de_rastreio()["x-litellm-session-id"]
    assert sessao.startswith("e2e-vale3--an-lise--1x")
    assert len(sessao) == 100


def test_identificador_vazio_nao_abre_sessao():
    """Confere que um identificador vazio não abre sessão."""
    with sessao_de_analise(""):
        assert cabecalhos_de_rastreio() == {}


def test_sessao_e_agente_voltam_ao_valor_anterior_ao_sair_mesmo_com_erro():
    """Confere que sessão e agente aninhados voltam ao valor anterior ao sair do bloco, inclusive quando ele levanta."""
    with sessao_de_analise("externa"), agente_ativo("Supervisor"):
        with pytest.raises(RuntimeError):
            with sessao_de_analise("interna"), agente_ativo("Analyzer"):
                raise RuntimeError("falha simulada")
        assert cabecalhos_de_rastreio() == {"x-litellm-session-id": "externa", "x-litellm-tags": "supervisor"}
    assert cabecalhos_de_rastreio() == {}


def test_tarefas_asyncio_concorrentes_nao_misturam_a_sessao(_socket_so_no_localhost):
    """Confere que duas tarefas asyncio concorrentes mantêm cada uma a sua sessão e o seu agente."""
    async def analisar(sessao: str, agente: str, atraso: float) -> dict[str, str]:
        with sessao_de_analise(sessao), agente_ativo(agente):
            await asyncio.sleep(atraso)
            return cabecalhos_de_rastreio()

    async def rodar():
        return await asyncio.gather(analisar("sessao-a", "YFinance", 0.02), analisar("sessao-b", "Analyzer", 0.0))

    assert asyncio.run(rodar()) == [
        {"x-litellm-session-id": "sessao-a", "x-litellm-tags": "yfinance"},
        {"x-litellm-session-id": "sessao-b", "x-litellm-tags": "analyzer"},
    ]


def test_agente_atual_devolve_o_agente_ativo_em_minusculas():
    """Confere que agente_atual devolve o agente ativo em minúsculas e None fora de um agente."""
    assert agente_atual() is None
    with agente_ativo("Analyzer"):
        assert agente_atual() == "analyzer"
    assert agente_atual() is None


def test_metadados_viram_cabecalho_json():
    """Confere que os metadados aninhados se mesclam em JSON ordenado e o bloco interno devolve só o externo ao sair."""
    with sessao_de_analise("s"), metadados_de_analise(ticker="VALE3"):
        with metadados_de_analise(loop=2):
            dentro = cabecalhos_de_rastreio()["x-litellm-spend-logs-metadata"]
        depois = cabecalhos_de_rastreio()["x-litellm-spend-logs-metadata"]

    assert dentro == '{"loop":2,"ticker":"VALE3"}'
    assert depois == '{"ticker":"VALE3"}'


def test_metadados_fora_da_sessao_nao_saem():
    """Confere que metadados sem sessão aberta não geram cabeçalho nenhum."""
    with metadados_de_analise(ticker="VALE3"):
        assert cabecalhos_de_rastreio() == {}


def test_metadados_com_acento_saem_em_ascii():
    """Confere que o valor com acento sai escapado no JSON, para o cabeçalho HTTP ser só ASCII."""
    with sessao_de_analise("s"), metadados_de_analise(etapa="ação"):
        cabecalho = cabecalhos_de_rastreio()["x-litellm-spend-logs-metadata"]

    assert "\\u00e7" in cabecalho
    assert cabecalho.isascii()
