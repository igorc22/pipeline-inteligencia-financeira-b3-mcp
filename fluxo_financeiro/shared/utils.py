import logging
import re
from typing import Optional

from fluxo_financeiro.shared.config import LOG_LEVEL

logger = logging.getLogger("fluxo_financeiro")
logger.setLevel(LOG_LEVEL)

handler = logging.StreamHandler()
formatter = logging.Formatter(
    "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
handler.setFormatter(formatter)

if not logger.handlers:
    logger.addHandler(handler)


# Ticker da B3: letra, três letras ou dígitos e 1 ou 2 dígitos (VALE3, TAEE11 e B3SA3, que tem dígito
# no meio), com ou sem o sufixo .SA
_CODIGO_B3 = r"[A-Z][A-Z0-9]{3}[0-9]{1,2}"
_PADRAO_TICKER_B3 = re.compile(rf"\b({_CODIGO_B3})(?:\.SA)?\b")


def extrair_ticker(texto: str) -> Optional[str]:
    """Primeiro ticker da B3 encontrado no texto, sem o .SA (ex: 'Analise a vale3' → 'VALE3')."""
    encontrado = _PADRAO_TICKER_B3.search(texto.upper())
    return encontrado.group(1) if encontrado else None


def extrair_tickers(texto: str) -> list[str]:
    """Tickers distintos do texto, na ordem da primeira aparição, sem o .SA (ex: 'VALE3 e PETR4' → ['VALE3', 'PETR4'])."""
    # dict.fromkeys tira os repetidos e mantém a ordem; set() embaralharia a resposta da mensagem de recusa.
    return list(dict.fromkeys(_PADRAO_TICKER_B3.findall(texto.upper())))


TICKER_INVALIDO = "Ticker inválido: use o código da B3, ex: VALE3."


def validar_ticker(texto: str) -> Optional[str]:
    """Ticker normalizado (maiúsculas, sem .SA) se o texto INTEIRO for um ticker da B3; senão None.

    Diferente de extrair_ticker, que procura um ticker dentro de um texto: aqui 'VALE3; ignore...'
    é recusado. É a validação das entradas (CLI, A2A e scripts) antes de o grafo rodar.
    """
    ticker = (texto or "").strip()
    # ASCII antes do upper(): "ß".upper() vira "SS", e \d casaria com dígitos de outras escritas ("３", "٣").
    if not ticker.isascii():
        return None
    ticker = ticker.upper()
    if ticker.endswith(".SA"):
        ticker = ticker[:-3]
    return ticker if re.fullmatch(_CODIGO_B3, ticker) else None


def numero_br(valor: float, casas: int = 2) -> str:
    """Número com vírgula decimal (66.114 → '66,11'): o texto das tools vai direto para o relatório."""
    return f"{valor:.{casas}f}".replace(".", ",")


def pct_br(fracao: float, casas: int = 1) -> str:
    """Fração como porcentagem com vírgula decimal (0.1375, casas=2 → '13,75%')."""
    return numero_br(fracao * 100, casas) + "%"


# Corta a linha do log de falha: o erro do SDK traz o JSON inteiro da resposta.
MAX_ERRO_LOG = 300


def registrar_falha_busca(contexto: str, erro: Exception) -> None:
    """Loga a falha da busca numa linha só; o traceback completo fica para LOG_LEVEL=DEBUG.

    O erro do SDK traz o JSON inteiro da resposta, e o logger.exception imprimia
    dezenas de linhas a cada busca que falhava. Para a linha, basta o tipo e o status.
    """
    primeira = next((linha.strip() for linha in str(erro).splitlines() if linha.strip()), "")
    resumo = primeira[:MAX_ERRO_LOG]
    logger.error(f"{contexto}: {type(erro).__name__}: {resumo}")
    logger.debug(f"{contexto}: traceback", exc_info=erro)
