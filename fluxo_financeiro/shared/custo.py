"""Conta de custo de uma análise, somada a partir do header `x-litellm-response-cost` de cada resposta do gateway."""
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Optional

import httpx

from fluxo_financeiro.shared.rastreio import agente_atual

CABECALHO_CUSTO = "x-litellm-response-cost"
_SEM_AGENTE = "sem-agente"


class ContaDeCusto:
    """Soma chamadas e custo por agente. A trava existe porque nós paralelos do grafo escrevem na mesma conta."""

    def __init__(self) -> None:
        self._trava = threading.Lock()
        self._por_agente: dict[str, list] = {}
        self._sem_custo = 0

    def registrar(self, agente: Optional[str], custo: Optional[float]) -> None:
        """Registra uma chamada. Custo `None` conta a chamada, mas não soma valor."""
        with self._trava:
            entrada = self._por_agente.setdefault(agente or _SEM_AGENTE, [0, 0.0])
            entrada[0] += 1
            if custo is None:
                self._sem_custo += 1
            else:
                entrada[1] += custo

    def total(self) -> float:
        with self._trava:
            return sum(custo for _, custo in self._por_agente.values())

    def chamadas(self) -> int:
        with self._trava:
            return sum(n for n, _ in self._por_agente.values())

    def sem_custo(self) -> int:
        with self._trava:
            return self._sem_custo

    def por_agente(self) -> dict[str, tuple[int, float]]:
        with self._trava:
            return {agente: (n, custo) for agente, (n, custo) in self._por_agente.items()}


_conta_atual: ContextVar[Optional[ContaDeCusto]] = ContextVar("conta_de_custo", default=None)


@contextmanager
def contar_custo() -> Iterator[ContaDeCusto]:
    """Abre uma conta no contexto atual e restaura a anterior ao sair."""
    conta = ContaDeCusto()
    token = _conta_atual.set(conta)
    try:
        yield conta
    finally:
        _conta_atual.reset(token)


def _ler_custo(resposta: httpx.Response) -> Optional[float]:
    """Custo do header, ou None quando falta ou não é um número finito (erro do gateway, cache)."""
    bruto = resposta.headers.get(CABECALHO_CUSTO)
    if bruto is None:
        return None
    try:
        custo = float(bruto)
    except ValueError:
        return None
    return custo if custo == custo and abs(custo) != float("inf") else None


def registrar_resposta(resposta: httpx.Response) -> None:
    """Registra o custo da resposta na conta ativa. Fora de uma conta, não faz nada."""
    conta = _conta_atual.get()
    if conta is None:
        return
    conta.registrar(agente_atual(), _ler_custo(resposta))
