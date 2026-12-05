"""Sessão, agente ativo e metadados da análise em `ContextVar`, para os clientes de LLM e MCP mandarem
`x-litellm-session-id`, `x-litellm-tags` e `x-litellm-spend-logs-metadata` em cada chamada ao gateway."""
import json
import re
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Optional, Union

_MAX_SESSAO = 100
_CARACTERE_INVALIDO = re.compile(r"[^A-Za-z0-9_-]")

_sessao_atual: ContextVar[Optional[str]] = ContextVar("sessao_de_analise", default=None)
_agente_atual: ContextVar[Optional[str]] = ContextVar("agente_ativo", default=None)
_metadados_atuais: ContextVar[dict[str, Union[str, int]]] = ContextVar("metadados_de_analise", default={})


def _normalizar_identificador(identificador: str) -> str:
    """Deixa só [A-Za-z0-9_-], que é o que o proxy aceita num session_id, e corta em 100 caracteres."""
    return _CARACTERE_INVALIDO.sub("-", identificador or "")[:_MAX_SESSAO]


@contextmanager
def sessao_de_analise(identificador: str) -> Iterator[None]:
    """Define a sessão da análise no contexto atual e restaura a anterior ao sair."""
    sessao = _normalizar_identificador(identificador)
    if not sessao:
        yield
        return
    token = _sessao_atual.set(sessao)
    try:
        yield
    finally:
        _sessao_atual.reset(token)


@contextmanager
def agente_ativo(nome: str) -> Iterator[None]:
    """Define o agente ativo no contexto atual e restaura o anterior ao sair."""
    agente = (nome or "").strip()
    token = _agente_atual.set(agente or None)
    try:
        yield
    finally:
        _agente_atual.reset(token)


@contextmanager
def metadados_de_analise(**campos: Union[str, int]) -> Iterator[None]:
    """Mescla os campos aos metadados do contexto atual e restaura os anteriores ao sair.

    Grava sempre um dicionário novo: o do contexto anterior pode estar em uso por outra thread.
    """
    token = _metadados_atuais.set({**_metadados_atuais.get(), **campos})
    try:
        yield
    finally:
        _metadados_atuais.reset(token)


def agente_atual() -> Optional[str]:
    """Devolve o agente ativo em minúsculas, a mesma forma da tag enviada ao gateway."""
    agente = _agente_atual.get()
    return agente.lower() if agente else None


def cabecalhos_de_rastreio() -> dict[str, str]:
    """Devolve os cabeçalhos de sessão, tag e metadata do gateway para o contexto atual."""
    sessao = _sessao_atual.get()
    if not sessao:
        return {}
    cabecalhos = {"x-litellm-session-id": sessao}
    agente = _agente_atual.get()
    if agente:
        cabecalhos["x-litellm-tags"] = agente.lower()
    metadados = _metadados_atuais.get()
    if metadados:
        # ensure_ascii: o valor de um cabeçalho HTTP precisa caber em ASCII
        cabecalhos["x-litellm-spend-logs-metadata"] = json.dumps(
            metadados, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        )
    return cabecalhos
