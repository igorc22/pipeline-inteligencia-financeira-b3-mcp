"""Entrada do servidor A2A: o texto da mensagem vira um ticker aceito ou um motivo de recusa.

Mesma conferência do e2e e do gerador de fixture: ticker no formato da B3 e, se o servidor MCP disser que o
ticker não existe, recusa com a mensagem dele. Esses dois exigem o texto inteiro como ticker; aqui a mensagem
é texto livre de outro agente, então um ticker dentro de uma frase também serve, e dois tickers são recusados.
"""
from dataclasses import dataclass

from fluxo_financeiro.shared.utils import TICKER_INVALIDO, extrair_tickers, validar_ticker

VARIOS_TICKERS = "Envie um ticker por mensagem: encontrei {tickers}."


@dataclass(frozen=True)
class Entrada:
    """Resultado da leitura: ou um ticker aceito, ou o motivo da recusa (nunca os dois)."""

    ticker: str | None
    recusa: str | None


def resolver_entrada(texto: str) -> Entrada:
    """Ticker normalizado (sem .SA) do texto da mensagem, ou a recusa que o agente devolve ao cliente."""
    # Importado aqui para o patch no módulo de origem valer nos testes.
    from fluxo_financeiro.mcp_b3.ferramentas import conferir_ticker

    ticker = validar_ticker(texto)
    if ticker is None:
        tickers = extrair_tickers(texto or "")
        if not tickers:
            return Entrada(ticker=None, recusa=TICKER_INVALIDO)
        if len(tickers) > 1:
            return Entrada(ticker=None, recusa=VARIOS_TICKERS.format(tickers=", ".join(tickers)))
        ticker = tickers[0]

    # A recusa vem pronta do servidor MCP. None (fonte fora do ar, timeout) segue: a análise aguenta a falta.
    recusa = conferir_ticker(ticker)
    if recusa is not None:
        return Entrada(ticker=None, recusa=recusa)
    return Entrada(ticker=ticker, recusa=None)
