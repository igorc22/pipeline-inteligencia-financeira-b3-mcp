"""Retry local: cada parte resolve a falha temporária antes de escalar para o coordenador.

Três camadas, de baixo para cima:
1. O gateway LiteLLM repete as chamadas ao modelo em 429 e 5xx (configurado no gateway, não aqui).
2. Local: as chamadas que o código faz sozinho (o servidor MCP da B3 pelo gateway, o Banco Central,
   o detector de anomalias, as buscas do subgrafo de pesquisa) passam por `com_retentativas`, que repete
   só o erro temporário, com espera crescente. Os nós dos workers (graph/graph.py) repetem o agente
   inteiro do mesmo jeito e, se não conseguem, devolvem um erro estruturado no state em vez de levantar.
   As tools que o LLM chama continuam devolvendo "Erro ao ..." para o agente decidir.
3. Coordenador: recebe o erro que sobrou e decide se manda o agente de novo ou segue sem ele
   (`desistiu`, com o limite `MAX_TENTATIVAS`; o Consolidador lê a mesma regra para as limitações).

`classificar_erro` separa o erro temporário (repetir pode dar certo) do permanente (repetir só gasta):
timeout, conexão caída, resposta que não é JSON, 429 e 5xx do gateway são temporários. A cota zerada
por falta de faturamento chega como 429, igual a uma instabilidade, mas é permanente: por isso o 429
com texto de cota ou faturamento conta como permanente. O `ErroMCP` diz por conta própria se a
falha da tool é temporária, porque só a tool sabe o que o servidor respondeu.

Sem dependência interna além do logger: o módulo fica em shared/ e importa só bibliotecas.
"""
import json
import time
from typing import Callable, Mapping, Optional, TypeVar

import httpx
import openai
from langchain_core.exceptions import ModelConnectionError, ModelRateLimitError, ModelTimeoutError

from fluxo_financeiro.shared.utils import logger

TRANSITORIO = "transitorio"
PERMANENTE = "permanente"

T = TypeVar("T")


class ErroMCP(Exception):
    """Falha de uma tool do servidor MCP da B3, com a classificação que a tool já sabe dar.

    `retryable` diz se repetir pode dar certo (queda do servidor, timeout) ou não (ticker inexistente,
    parâmetro recusado). `ticker_nao_encontrado` e `ferramenta` ajudam quem chama a montar a mensagem.
    """

    def __init__(self, mensagem: str, *, retryable: bool, ticker_nao_encontrado: bool = False, ferramenta: str = ""):
        super().__init__(mensagem)
        self.retryable = retryable
        self.ticker_nao_encontrado = ticker_nao_encontrado
        self.ferramenta = ferramenta


# Falha de transporte do httpx (timeout, conexão, stream cortado; o cliente do MCP e o do openai usam httpx) e as
# nativas. O APITimeoutError do openai herda de APIConnectionError, então uma entrada cobre os dois.
ERROS_DE_REDE = (
    httpx.TransportError,
    openai.APIConnectionError,
    TimeoutError,
    ConnectionError,
    ModelTimeoutError,
    ModelConnectionError,
)
CODIGOS_TEMPORARIOS = {429, 500, 502, 503, 504}
# 429 que repetir não resolve: cota zero, faturamento desligado, crédito no fim. "quota" sozinho não serve:
# o limite por minuto também traz a palavra, e esse passa em segundos.
MARCAS_DE_COTA = ("limit: 0", "billing is not enabled", "credits", "prepay")


class RespostaVazia(Exception):
    """O agente terminou sem resposta final (nem a saída das tools serviu). Temporária: repetir pode dar certo."""


def _cadeia(e: BaseException) -> list[BaseException]:
    """A exceção e as que vieram antes dela (__cause__ e __context__), sem repetir."""
    vistas: list[BaseException] = []
    atual: Optional[BaseException] = e
    while atual is not None and atual not in vistas:
        vistas.append(atual)
        atual = atual.__cause__ or atual.__context__
    return vistas


def _codigo_http(cadeia: list[BaseException]) -> Optional[int]:
    """O código HTTP da resposta do gateway (erro do openai ou do httpx, que trazem o status) na cadeia de exceções."""
    for erro in cadeia:
        if isinstance(erro, openai.APIStatusError) and isinstance(erro.status_code, int):
            return erro.status_code
        # O transporte do SDK do MCP faz raise_for_status: o status do gateway chega como HTTPStatusError.
        if isinstance(erro, httpx.HTTPStatusError):
            return erro.response.status_code
    if any(isinstance(erro, ModelRateLimitError) for erro in cadeia):
        return 429
    return None


def classificar_erro(e: BaseException) -> str:
    """TRANSITORIO se repetir pode dar certo, PERMANENTE se não."""
    if isinstance(e, ErroMCP):
        return TRANSITORIO if e.retryable else PERMANENTE
    if isinstance(e, RespostaVazia):
        return TRANSITORIO
    if isinstance(e, json.JSONDecodeError):
        return TRANSITORIO
    if isinstance(e, ERROS_DE_REDE):
        return TRANSITORIO
    cadeia = _cadeia(e)
    codigo = _codigo_http(cadeia)
    if codigo not in CODIGOS_TEMPORARIOS:
        return PERMANENTE
    if codigo == 429:
        texto = " ".join(str(erro) for erro in cadeia).lower()
        if any(marca in texto for marca in MARCAS_DE_COTA):
            return PERMANENTE
    return TRANSITORIO


# Camada 3 (coordenador): rodadas do nó por etapa, a local mais 1 mandada pelo coordenador.
# A regra fica aqui, e não no supervisor, porque o Consolidador (agents/) também a lê e não pode importar graph/.
MAX_TENTATIVAS = 2


def desistiu(state: Mapping, agente: str) -> bool:
    """O agente falhou e o coordenador não manda de novo: erro permanente ou limite de rodadas atingido.

    `state` é o MessagesState (lido como dicionário: aqui não se importa types.py). Erro limpo
    (`None`, a última rodada deu certo) ou ausente não é desistência.
    """
    erro = (state.get("erros") or {}).get(agente)
    if erro is None:
        return False
    return erro.tipo == PERMANENTE or (state.get("tentativas") or {}).get(agente, 0) >= MAX_TENTATIVAS


def prefixo_de_erro(agente: str) -> str:
    """Começo da mensagem que o nó deixa no histórico quando o agente falha de vez (graph/graph.py)."""
    return f"Erro: {agente} falhou depois de "


def e_mensagem_de_erro(mensagem, agente: str) -> bool:
    """A mensagem é o "Erro: ..." que o nó do `agente` deixou no histórico depois do retry local."""
    texto = getattr(mensagem, "text", "")
    return getattr(mensagem, "name", None) == agente and isinstance(texto, str) and texto.startswith(prefixo_de_erro(agente))


def _esperar(segundos: float) -> None:
    """A espera entre tentativas. Os testes trocam esta função (tests/conftest.py): nenhum teste dorme."""
    time.sleep(segundos)


def com_retentativas(
    funcao: Callable[[], T],
    *,
    tentativas: int = 2,
    espera: float = 2.0,
    contexto: str = "",
    dormir: Optional[Callable[[float], None]] = None,
) -> T:
    """Chama `funcao()` e repete no erro temporário, com espera crescente (espera, 2x espera, ...).

    Erro permanente ou última tentativa: levanta a mesma exceção, para quem chama tratar.
    `dormir` troca a espera (sem ele, usa _esperar, procurada na hora da chamada).
    """
    if tentativas < 1:
        raise ValueError("tentativas precisa ser pelo menos 1")
    tentativa = 1
    while True:
        try:
            return funcao()
        except Exception as e:
            if tentativa >= tentativas or classificar_erro(e) == PERMANENTE:
                raise
            logger.warning(f"[retry] {contexto}: {type(e).__name__}, tentativa {tentativa} de {tentativas}")
            (dormir or _esperar)(espera * 2 ** (tentativa - 1))
            tentativa += 1
