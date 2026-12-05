"""Testes da conta de custo por análise, alimentada pelo header de custo do gateway."""
import contextvars
import threading

import httpx
import pytest

from fluxo_financeiro.shared.custo import contar_custo, registrar_resposta
from fluxo_financeiro.shared.rastreio import agente_ativo

CABECALHO = "x-litellm-response-cost"


def _resposta(custo: str | None) -> httpx.Response:
    return httpx.Response(200, headers={CABECALHO: custo} if custo is not None else {})


def test_fora_da_conta_registrar_resposta_nao_faz_nada():
    """Confere que registrar uma resposta fora de contar_custo() não levanta erro."""
    registrar_resposta(_resposta("0.001"))


def test_soma_custo_por_agente():
    """Confere que a conta soma chamadas e custo por agente, em minúsculas, e o total geral."""
    with contar_custo() as conta:
        with agente_ativo("Analyzer"):
            registrar_resposta(_resposta("0.0012"))
            registrar_resposta(_resposta("0.0012"))
        with agente_ativo("YFinance"):
            registrar_resposta(_resposta("0.003"))

    assert conta.por_agente() == {"analyzer": (2, pytest.approx(0.0024)), "yfinance": (1, pytest.approx(0.003))}
    assert conta.total() == pytest.approx(0.0054)
    assert conta.chamadas() == 3


def test_resposta_sem_header_ou_invalida_conta_sem_custo():
    """Confere que resposta sem o header ou com valor que não é número conta como chamada sem custo informado."""
    with contar_custo() as conta:
        registrar_resposta(_resposta(None))
        registrar_resposta(_resposta("abc"))

    assert conta.chamadas() == 2
    assert conta.sem_custo() == 2
    assert conta.total() == 0


def test_agente_ausente_vira_sem_agente():
    """Confere que a chamada sem agente ativo entra no grupo sem-agente."""
    with contar_custo() as conta:
        registrar_resposta(_resposta("0.001"))

    assert conta.por_agente() == {"sem-agente": (1, pytest.approx(0.001))}


def test_conta_anterior_volta_ao_sair():
    """Confere que contas aninhadas não se misturam e a anterior é restaurada ao sair da interna."""
    with contar_custo() as externa:
        with contar_custo() as interna:
            registrar_resposta(_resposta("0.001"))
        registrar_resposta(_resposta("0.002"))

    assert interna.chamadas() == 1
    assert externa.chamadas() == 1
    assert externa.total() == pytest.approx(0.002)


def test_threads_concorrentes_nao_perdem_registro():
    """Confere que 8 threads registrando 100 respostas cada na mesma conta não perdem nenhum registro."""
    def trabalhar():
        with agente_ativo("Analyzer"):
            for _ in range(100):
                registrar_resposta(_resposta("0.001"))

    with contar_custo() as conta:
        threads = [
            threading.Thread(target=contextvars.copy_context().run, args=(trabalhar,))
            for _ in range(8)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    assert conta.chamadas() == 800
    assert conta.total() == pytest.approx(0.8)
