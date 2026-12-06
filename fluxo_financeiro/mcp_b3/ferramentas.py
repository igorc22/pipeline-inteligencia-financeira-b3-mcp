"""Ferramentas do LLM e funções de dado do pipeline, todas sobre o servidor MCP da B3 pelo gateway.

Quatro são `@tool` (o LLM escolhe): as que os agentes chamam. As outras são funções comuns que o código
do grafo chama em pontos fixos do fluxo (indicadores, anomalias, histórico trimestral, pesquisa e a
conferência do ticker). O nome de cada tool MCP é o do servidor; o prefixo que o gateway põe é tirado pelo cliente.

Erros: a tool que o LLM chama não repete (o agente decide o que fazer) e nunca levanta. As funções do
código repetem o erro temporário com `com_retentativas` e, se a falha for final, devolvem o vazio do
contrato de cada uma. Fonte opcional que falha vira aviso (`registrar_aviso`), e a análise segue.
"""
from langchain_core.tools import tool

from fluxo_financeiro.mcp_b3.cliente import cliente_mcp, registrar_aviso
from fluxo_financeiro.mcp_b3.formatacao import (
    sinais_de_anomalia,
    texto_busca,
    texto_dados_acao,
    texto_historico_trimestral,
    texto_indicadores_economicos,
    texto_noticias,
    texto_piotroski,
    texto_risco,
)
from fluxo_financeiro.shared.retry import ErroMCP, TRANSITORIO, classificar_erro, com_retentativas
from fluxo_financeiro.shared.sanitizacao import tratar_conteudo_externo
from fluxo_financeiro.shared.types import SinalAnomalia
from fluxo_financeiro.shared.utils import logger, registrar_falha_busca

# Origem da tag <conteudo_externo> do texto que vem do servidor MCP (notícias e busca na web).
ORIGEM_MCP = "mcp"


def _base(ticker: str) -> str:
    """O código sem .SA e em maiúsculas: a forma que o servidor MCP recebe e que os textos mostram."""
    return ticker.strip().upper().removesuffix(".SA")


def _dados(resposta):
    """O conteúdo de uma resposta `{"dados": ..., "avisos": [...]}` (None se a resposta não tiver esse envelope)."""
    return resposta.get("dados") if isinstance(resposta, dict) else None


def _registrar_falha(ferramenta: str, erro: Exception) -> None:
    """Registra na coleta o aviso de uma fonte que falhou de vez, para o relatório dizer que ela ficou de fora."""
    retryable = erro.retryable if isinstance(erro, ErroMCP) else classificar_erro(erro) == TRANSITORIO
    registrar_aviso({
        "fonte": f"MCP B3 ({ferramenta})",
        "causa": "indisponivel",
        "retryable": retryable,
        "detalhe": None,
    })


def _falha_obrigatoria(base: str, acao: str, erro: Exception, ferramenta: str = "") -> str:
    """Texto de erro de uma fonte obrigatória: a recusa para ticker inexistente, senão 'Erro ao ...' com a mensagem.

    A mensagem do erro vai para o agente, que decide o que fazer com ela. Falha que não é de ticker
    inexistente também vira aviso na coleta.
    """
    if isinstance(erro, ErroMCP) and erro.ticker_nao_encontrado:
        logger.warning(f"[mcp] ticker {base} não encontrado")
        return f"Erro: o ticker {base} não foi encontrado."
    logger.exception(f"[mcp] falha ao {acao} de {base}")
    _registrar_falha(ferramenta or acao, erro)
    return f"Erro ao {acao} de {base}: {erro}"


def _opcional(cliente, ferramenta: str, argumentos: dict, base: str):
    """Chama uma fonte que a análise aguenta perder. Se falhar, devolve None e registra o aviso da fonte."""
    try:
        return cliente.chamar(ferramenta, argumentos)
    except Exception as erro:
        logger.warning(f"[mcp] {ferramenta} indisponível para {base}: {type(erro).__name__}")
        registrar_aviso({
            "fonte": f"MCP B3 ({ferramenta})",
            "causa": "indisponivel",
            "retryable": classificar_erro(erro) == TRANSITORIO,
            "detalhe": None,
        })
        return None


@tool
def buscar_dados_acao_b3(ticker: str) -> str:
    """Dados de uma ação da B3: cotação atual, variação do dia, faixa de 52 semanas, valor de mercado, LPA,
    P/L, ROE, DY, setor e subsetor, os maiores do setor, o sumário do negócio e os últimos 5 fechamentos.
    Use para a visão geral de preço e fundamentos de uma empresa. Aceita o ticker com ou sem .SA.
    Devolve texto; se a cotação não puder ser buscada, devolve uma linha começando com 'Erro'.
    """
    base = _base(ticker)
    logger.info(f"[tool] buscar_dados_acao_b3: ticker={base}")
    try:
        cliente = cliente_mcp()
        cotacao = cliente.chamar("get_stock_quote", {"ticker": base})
    except Exception as erro:
        return _falha_obrigatoria(base, "buscar dados", erro, "get_stock_quote")

    multiplos = _opcional(cliente, "get_fundamental_data", {"ticker": base}, base)
    historico = _opcional(cliente, "get_historical_prices", {"ticker": base, "periodo": "5d"}, base)
    perfil = _dados(_opcional(cliente, "get_company_profile", {"ticker": base}, base))
    try:
        return texto_dados_acao(base, cotacao, multiplos, historico, perfil)
    except Exception as erro:
        return _falha_obrigatoria(base, "montar os dados", erro, "get_stock_quote")


@tool
def calcular_metricas_risco(ticker: str) -> str:
    """Risco e retorno de uma ação da B3 contra o IBOV no último ano: Sharpe, Sortino, drawdown máximo, VaR 95%
    diário, beta e alpha, com a Selic como referência. Use para perguntas sobre quanto a ação é arriscada,
    volátil ou defensiva. Aceita o ticker com ou sem .SA. Devolve texto; em falha, uma linha começando com 'Erro'.
    """
    base = _base(ticker)
    logger.info(f"[tool] calcular_metricas_risco: ticker={base}")
    try:
        resposta = cliente_mcp().chamar("get_risk_metrics", {"ticker": base})
        return texto_risco(base, resposta["dados"])
    except Exception as erro:
        return _falha_obrigatoria(base, "calcular métricas de risco", erro, "get_risk_metrics")


@tool
def calcular_piotroski_score(ticker: str) -> str:
    """Piotroski F-Score de uma ação da B3 (de 0 a 9), com cada critério de lucratividade, alavancagem e
    eficiência marcado como OK, NAO ou SEM DADO. Use para perguntas sobre a solidez financeira e os
    fundamentos da empresa. Aceita o ticker com ou sem .SA. Devolve texto; em falha, uma linha começando com 'Erro'.
    """
    base = _base(ticker)
    logger.info(f"[tool] calcular_piotroski_score: ticker={base}")
    try:
        resultado = cliente_mcp().chamar("get_piotroski_score", {"ticker": base})
        return texto_piotroski(base, resultado)
    except Exception as erro:
        return _falha_obrigatoria(base, "calcular o Piotroski", erro, "get_piotroski_score")


@tool
def buscar_noticias(query: str) -> str:
    """Notícias recentes sobre uma empresa ou um tema da B3, de fontes financeiras (até 5), com data, fonte,
    título e resumo. Use para saber o que aconteceu com a empresa ou o setor nas últimas semanas.
    Devolve texto com as fontes na última linha; em falha, uma linha começando com 'Erro'.
    """
    logger.info(f"[tool] buscar_noticias: query={query}")
    try:
        resposta = cliente_mcp().chamar("search_financial_news", {"query": query, "limite": 5})
        noticias = _dados(resposta)
        # O texto inteiro, com a linha Fontes, vai na tag: o subgrafo de pesquisa lê essa linha dentro dela.
        return tratar_conteudo_externo(texto_noticias(query, noticias), ORIGEM_MCP)
    except Exception as erro:
        logger.exception(f"[tool] buscar_noticias: falha para {query}")
        _registrar_falha("search_financial_news", erro)
        return f"Erro ao buscar notícias: {erro}"


def indicadores_economicos_em_texto() -> str:
    """Bloco INDICADORES ECONÔMICOS (SELIC meta, CDI e IPCA de 12 meses), buscado em código a cada análise.

    Repete o erro temporário. Falha final ou lista sem série conhecida devolve "", e a análise segue sem o bloco.
    """
    try:
        resposta = com_retentativas(
            lambda: cliente_mcp().chamar("get_economic_indicators"),
            contexto="[mcp] indicadores econômicos",
        )
        return texto_indicadores_economicos(_dados(resposta))
    except Exception as erro:
        logger.warning(f"[mcp] indicadores econômicos indisponíveis: {type(erro).__name__}")
        _registrar_falha("get_economic_indicators", erro)
        return ""


def detectar_sinais_anomalia(ticker: str) -> list[SinalAnomalia]:
    """Sinais de anomalia do ticker (queda de lucro, prejuízo, Piotroski fraco), calculados pelo servidor MCP.

    Repete o erro temporário. Falha final devolve lista vazia, e o guard do Supervisor segue sem Investigator.
    O servidor pode detectar mais tipos; `sinais_de_anomalia` deixa passar só os três que o guard usa.
    """
    base = _base(ticker)
    try:
        resultado = com_retentativas(
            lambda: cliente_mcp().chamar("detect_stock_anomalies", {"ticker": base}),
            contexto=f"[anomalias] {base}",
        )
        return sinais_de_anomalia(base, resultado)
    except Exception as erro:
        logger.exception(f"[anomalias] {base}: detecção falhou, sem sinais")
        _registrar_falha("detect_stock_anomalies", erro)
        return []


def buscar_historico_trimestral(ticker: str) -> str:
    """Tabela dos últimos trimestres com lucro líquido, receita e lucro bruto, para distinguir queda pontual de
    queda estrutural. Repete o erro temporário. Falha final devolve a mensagem de dado não encontrado.
    """
    base = _base(ticker)
    try:
        historico = com_retentativas(
            lambda: cliente_mcp().chamar("get_quarterly_history", {"ticker": base}),
            contexto=f"[mcp] histórico trimestral de {base}",
        )
        return texto_historico_trimestral(base, historico)
    except Exception as erro:
        logger.exception(f"[mcp] histórico trimestral de {base} falhou")
        _registrar_falha("get_quarterly_history", erro)
        return f"Dados trimestrais não encontrados para {base}.SA."


def pesquisar_pergunta(pergunta: str, ticker: str) -> str:
    """Uma busca na web para uma pergunta do subgrafo de pesquisa (agents/pesquisa.py), sem @tool.

    Quem chama é o código do subgrafo, então o erro temporário é repetido aqui. Devolve o achado dentro de
    <conteudo_externo>, com a linha Fontes por último dentro da tag. Busca sem texto ou erro final devolve
    "", e a pergunta fica sem achado.
    """
    base = _base(ticker)
    logger.info(f"[pesquisa] {base}: {pergunta[:80]}")
    try:
        resposta = com_retentativas(
            lambda: cliente_mcp().chamar("search_web", {"consulta": f"{base} {pergunta}"}),
            contexto=f"[pesquisa] {base}",
        )
        texto = texto_busca(_dados(resposta))
    except Exception as erro:
        registrar_falha_busca(f"[pesquisa] busca falhou para {base}", erro)
        _registrar_falha("search_web", erro)
        return ""
    if not texto:
        logger.warning(f"[pesquisa] {base}: busca sem resultado")
        return ""
    return tratar_conteudo_externo(texto, ORIGEM_MCP)


def conferir_ticker(ticker: str) -> str | None:
    """Recusa o ticker que a B3 não tem: devolve a mensagem do servidor só quando ele diz que não existe.

    Confere com `get_stock_quote`, a chamada barata. Só quando ela diz que o ticker não existe, pede
    `get_company_profile` para pegar a mensagem com a sugestão ("Você quis dizer WEGE3?"); se essa
    segunda chamada não trouxer a mensagem, devolve a do primeiro erro. Qualquer outra falha, ou
    sucesso, devolve None: a análise segue sem a conferência, como segue sem qualquer fonte opcional.
    """
    base = _base(ticker)
    try:
        cliente = cliente_mcp()
        cliente.chamar("get_stock_quote", {"ticker": base})
    except Exception as erro:
        if isinstance(erro, ErroMCP) and erro.ticker_nao_encontrado:
            try:
                cliente.chamar("get_company_profile", {"ticker": base})
            except ErroMCP as com_sugestao:
                if com_sugestao.ticker_nao_encontrado:
                    return str(com_sugestao)
            except Exception:
                pass
            return str(erro)
        logger.warning(f"[mcp] conferência do ticker {base} indisponível: {type(erro).__name__}")
    return None
