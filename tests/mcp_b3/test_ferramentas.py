"""Testes das ferramentas e funções de dado sobre o MCP B3 (mcp_b3/ferramentas.py).

O cliente é trocado por ClienteMCPFalso: nenhuma chamada sai da máquina. As respostas seguem os
campos que o servidor devolve, e os avisos de fonte parcial passam pelo mesmo caminho do cliente real.
"""
from unittest.mock import patch

import httpx
import pytest

from fluxo_financeiro.mcp_b3 import ferramentas
from fluxo_financeiro.mcp_b3.cliente import coletar_avisos
from fluxo_financeiro.shared.retry import ErroMCP
from tests.mcp_b3.falso import ClienteMCPFalso

COTACAO = {
    "ticker": "VALE3",
    "nome_empresa": "VALE ON",
    "preco_atual": 62.5,
    "variacao_dia_pct": 1.2,
    "minima_52s": 48.0,
    "maxima_52s": 71.3,
    "volume_dia": 30_000_000.0,
    "fonte": "Brapi",
    "atualizado_em": "2026-11-17T12:00:00Z",
}
MULTIPLOS = {
    "preco_sobre_lucro": 8.5,
    "lucro_por_acao": 7.35,
    "roe_pct": 18.0,
    "dividend_yield_pct": 6.1,
    "fonte": "yfinance",
}
HISTORICO = [{"data": f"2026-11-{dia:02d}", "fechamento": 60.0 + dia} for dia in range(10, 15)]
_PERFIL = {
    "nome": "Vale S.A.",
    "valor_mercado": 300_000_000_000.0,
    "setor": "Materiais Básicos",
    "subsetor": "Mineração",
    "sumario": "Mineradora de minério de ferro.",
    "pares": None,
}
METRICAS = {
    "selic_aa_pct": 14.75,
    "sharpe": 0.8,
    "sortino": 1.1,
    "max_drawdown_pct": -35.2,
    "var_95_diario_pct": -2.1,
    "beta": 0.95,
    "alpha_anual_pct": 3.2,
    "fonte": "yfinance e BCB",
}
PIOTROSKI = {
    "pontuacao": 6,
    "interpretacao": "Bom",
    "criterios": [{"nome": "Lucro líquido positivo", "passou": True, "detalhe": "lucro de R$ 1,0 bi"}],
}
_NOTICIAS = [
    {"titulo": "Vale anuncia novo plano de dividendos", "fonte": "Valor", "publicado_em": "2026-11-16T10:00:00",
     "resumo": "A mineradora aprovou a distribuição."},
    {"titulo": "Preço do minério sobe no mercado", "fonte": "Reuters", "publicado_em": "2026-11-15T09:00:00",
     "resumo": "O contrato de referência fechou em alta."},
]
_BUSCA = {
    "resposta": "A queda veio de uma provisão única no trimestre.",
    "resultados": [
        {"titulo": "Resultado 3T26", "trecho": "A empresa registrou provisão.", "dominio": "valor.globo.com"},
        {"titulo": "Análise", "trecho": "Impacto pontual.", "dominio": "infomoney.com.br"},
    ],
}
_INDICADORES = [
    {"codigo_bcb": 432, "valor": 14.75, "unidade": "% a.a.", "data_referencia": "2026-11-16"},
    {"codigo_bcb": 4389, "valor": 14.65, "unidade": "% a.a.", "data_referencia": "2026-11-16"},
    {"codigo_bcb": 13522, "valor": 4.5, "unidade": "%", "data_referencia": "2026-10-01"},
]
SINAIS_QUEDA = {
    "sinais": ["queda_lucro"],
    "detalhes": [{"tipo": "queda_lucro", "descricao": "Lucro caiu 40% contra o mesmo trimestre de 2025."}],
}
HISTORICO_TRIMESTRAL = {
    "moeda": "BRL",
    "fonte": "yfinance",
    "trimestres": [{"data_fim": "2026-09-30", "lucro_liquido": 1e9, "receita": 10e9, "lucro_bruto": 3e9}],
}
# O MCP devolve estas quatro tools como {"dados": ..., "avisos": [...]}; as outras, o modelo plano.
PERFIL = {"dados": _PERFIL, "avisos": []}
NOTICIAS = {"dados": _NOTICIAS, "avisos": []}
BUSCA = {"dados": _BUSCA, "avisos": []}
INDICADORES = {"dados": _INDICADORES, "avisos": []}
AVISO_BCB = {"fonte": "Banco Central (SGS)", "causa": "timeout", "retryable": True, "detalhe": "SELIC"}
ALVO = "fluxo_financeiro.mcp_b3.ferramentas.cliente_mcp"


@pytest.fixture
def mcp():
    """Liga o cliente MCP das ferramentas a um falso: `mcp(respostas)` devolve o falso, com as chamadas em `.chamadas`."""
    with patch(ALVO) as alvo:

        def montar(respostas):
            falso = ClienteMCPFalso(respostas)
            alvo.return_value = falso
            return falso

        yield montar


def ticker_inexistente() -> ErroMCP:
    """O erro que o servidor devolve para um ticker que a B3 não tem."""
    return ErroMCP(
        "Ticker XXXX9 não encontrado na B3.",
        retryable=False,
        ticker_nao_encontrado=True,
        ferramenta="get_stock_quote",
    )


def ultima_linha_antes_do_fechamento(texto: str) -> str:
    """A última linha não vazia antes de </conteudo_externo>: é onde o subgrafo procura a linha Fontes."""
    linhas = [linha for linha in texto.splitlines() if linha.strip()]
    return linhas[linhas.index("</conteudo_externo>") - 1]


def test_buscar_dados_acao_chama_as_quatro_tools_com_ticker_normalizado(mcp):
    """Confere que as quatro tools recebem VALE3 quando a entrada é vale3.sa, e o histórico pede 5 dias."""
    falso = mcp({
        "get_stock_quote": COTACAO,
        "get_fundamental_data": MULTIPLOS,
        "get_historical_prices": HISTORICO,
        "get_company_profile": PERFIL,
    })

    ferramentas.buscar_dados_acao_b3.invoke("vale3.sa")

    chamadas = dict(falso.chamadas)
    assert [nome for nome, _ in falso.chamadas] == [
        "get_stock_quote", "get_fundamental_data", "get_historical_prices", "get_company_profile",
    ]
    assert chamadas["get_stock_quote"] == {"ticker": "VALE3"}
    assert chamadas["get_fundamental_data"] == {"ticker": "VALE3"}
    assert chamadas["get_company_profile"] == {"ticker": "VALE3"}
    assert chamadas["get_historical_prices"] == {"ticker": "VALE3", "periodo": "5d"}


def test_buscar_dados_acao_perfil_fora_segue_sem_setor_e_registra_aviso(mcp):
    """Confere que, com o perfil fora do ar, a análise segue sem a linha de setor e a coleta ganha 1 aviso."""
    mcp({
        "get_stock_quote": COTACAO,
        "get_fundamental_data": MULTIPLOS,
        "get_historical_prices": HISTORICO,
        "get_company_profile": ErroMCP("Fonte fora do ar. Vale tentar de novo.", retryable=True),
    })

    with coletar_avisos() as avisos:
        texto = ferramentas.buscar_dados_acao_b3.invoke("VALE3")

    assert "Setor:" not in texto
    assert "Preço Atual: R$ 62,50" in texto
    assert len(avisos) == 1
    assert "get_company_profile" in avisos[0]


def test_buscar_dados_acao_ticker_inexistente_devolve_erro_em_texto(mcp):
    """Confere que um ticker que a B3 não tem vira o texto de erro, sem levantar exceção."""
    mcp({"get_stock_quote": ticker_inexistente()})

    texto = ferramentas.buscar_dados_acao_b3.invoke("XXXX9")

    assert texto == "Erro: o ticker XXXX9 não foi encontrado."


def test_buscar_dados_acao_erro_de_transporte_devolve_erro_em_texto(mcp):
    """Confere que um httpx.ConnectError dentro da tool do LLM devolve 'Erro ao' e não sobe."""
    mcp({"get_stock_quote": httpx.ConnectError("conexão recusada")})

    texto = ferramentas.buscar_dados_acao_b3.invoke("VALE3")

    assert texto.startswith("Erro ao buscar dados de VALE3: ")


def test_resultado_com_avisos_do_mcp_chega_a_coleta(mcp):
    """Confere que os avisos de dentro da resposta de get_risk_metrics chegam à coleta, e a métrica sai no texto."""
    mcp({"get_risk_metrics": {"dados": METRICAS, "avisos": [AVISO_BCB]}})

    with coletar_avisos() as avisos:
        texto = ferramentas.calcular_metricas_risco.invoke("vale3")

    assert avisos == ["Fonte parcial: Banco Central (SGS) (timeout, SELIC)."]
    assert "Max Drawdown:      -35,20%" in texto
    assert "Métricas de Risco para VALE3.SA" in texto


def test_risco_e_piotroski_normalizam_o_ticker_e_devolvem_o_texto(mcp):
    """Confere que risco e Piotroski recebem o ticker sem .SA e devolvem o bloco com o rótulo do Piotroski."""
    falso = mcp({
        "get_risk_metrics": {"dados": METRICAS, "avisos": []},
        "get_piotroski_score": PIOTROSKI,
    })

    texto_risco = ferramentas.calcular_metricas_risco.invoke("VALE3.SA")
    texto_piotroski = ferramentas.calcular_piotroski_score.invoke("vale3.sa")

    assert falso.chamadas[0] == ("get_risk_metrics", {"ticker": "VALE3"})
    assert falso.chamadas[1] == ("get_piotroski_score", {"ticker": "VALE3"})
    assert "Beta (vs IBOV):    0,95 (neutro)" in texto_risco
    assert "Piotroski F-Score para VALE3.SA: 6/9, Bom" in texto_piotroski


def test_risco_com_erro_devolve_erro_em_texto(mcp):
    """Confere que falha da tool de risco vira 'Erro ao calcular métricas de risco' e não sobe."""
    mcp({"get_risk_metrics": RuntimeError("servidor caiu")})

    texto = ferramentas.calcular_metricas_risco.invoke("VALE3")

    assert texto.startswith("Erro ao calcular métricas de risco de VALE3: ")


def test_noticias_passam_pela_tag_conteudo_externo_com_origem_mcp(mcp):
    """Confere que as notícias saem em <conteudo_externo origem="mcp"> e a lista de fontes vem dentro dela."""
    falso = mcp({"search_financial_news": NOTICIAS})

    texto = ferramentas.buscar_noticias.invoke("Vale")

    assert texto.startswith('<conteudo_externo origem="mcp">')
    assert texto.rstrip().endswith("</conteudo_externo>")
    assert "Vale anuncia novo plano de dividendos" in texto
    assert falso.chamadas == [("search_financial_news", {"query": "Vale", "limite": 5})]


def test_noticias_ultima_linha_antes_do_fechamento_e_a_de_fontes(mcp):
    """Confere que a linha Fontes fica dentro da tag, como a última antes do fechamento (o subgrafo a lê)."""
    mcp({"search_financial_news": NOTICIAS})

    texto = ferramentas.buscar_noticias.invoke("Vale")

    assert ultima_linha_antes_do_fechamento(texto) == "Fontes: Valor, Reuters"


def test_noticias_erro_devolve_erro_em_texto(mcp):
    """Confere que falha da busca de notícias vira 'Erro ao buscar notícias' e não sobe."""
    mcp({"search_financial_news": ErroMCP("Fonte fora do ar.", retryable=True)})

    texto = ferramentas.buscar_noticias.invoke("Vale")

    assert texto.startswith("Erro ao buscar notícias: ")


def test_indicadores_economicos_devolve_o_bloco_sem_indicador_na_chamada(mcp):
    """Confere que os indicadores saem no bloco INDICADORES ECONÔMICOS, chamados sem o parâmetro indicador."""
    falso = mcp({"get_economic_indicators": INDICADORES})

    texto = ferramentas.indicadores_economicos_em_texto()

    assert texto.startswith("INDICADORES ECONÔMICOS (Banco Central, buscados em código):")
    assert "- SELIC (meta): 14,75% a.a. (BCB, 2026-11-16)" in texto
    assert falso.chamadas == [("get_economic_indicators", {})]


def test_indicadores_economicos_erro_devolve_vazio(mcp):
    """Confere que falha do Banco Central, depois da repetição, devolve string vazia sem levantar."""
    falso = mcp({"get_economic_indicators": ErroMCP("Fonte fora do ar.", retryable=True)})

    assert ferramentas.indicadores_economicos_em_texto() == ""
    assert len(falso.chamadas) == 2


def test_detectar_sinais_erro_devolve_lista_vazia(mcp):
    """Confere que falha permanente do MCP em detect_stock_anomalies devolve lista vazia, sem levantar."""
    falso = mcp({"detect_stock_anomalies": ErroMCP("ticker recusado", retryable=False)})

    assert ferramentas.detectar_sinais_anomalia("VALE3") == []
    assert len(falso.chamadas) == 1


def test_detectar_sinais_repete_uma_vez_no_erro_temporario(mcp):
    """Confere que o erro temporário é repetido uma vez, e a segunda resposta vira o sinal de queda do lucro."""
    respostas = iter([
        ErroMCP("Fonte fora do ar. Vale tentar de novo.", retryable=True),
        SINAIS_QUEDA,
    ])

    def resposta(_):
        valor = next(respostas)
        if isinstance(valor, Exception):
            raise valor
        return valor

    falso = mcp({"detect_stock_anomalies": resposta})

    sinais = ferramentas.detectar_sinais_anomalia("VALE3.SA")

    assert len(falso.chamadas) == 2
    assert [sinal.tipo for sinal in sinais] == ["queda_lucro"]
    assert sinais[0].descricao.startswith("VALE3: ")


def test_historico_trimestral_erro_devolve_mensagem_de_dado_ausente(mcp):
    """Confere que falha do histórico trimestral vira a mensagem de dado não encontrado, com o .SA."""
    mcp({"get_quarterly_history": ErroMCP("Fonte fora do ar.", retryable=False)})

    texto = ferramentas.buscar_historico_trimestral("vale3")

    assert texto == "Dados trimestrais não encontrados para VALE3.SA."


def test_historico_trimestral_sucesso_monta_a_tabela(mcp):
    """Confere que o histórico com sucesso sai como tabela, com a moeda dos demonstrativos."""
    falso = mcp({"get_quarterly_history": HISTORICO_TRIMESTRAL})

    texto = ferramentas.buscar_historico_trimestral("VALE3.SA")

    assert falso.chamadas == [("get_quarterly_history", {"ticker": "VALE3"})]
    assert "Valores em bilhões de R$" in texto
    assert "Net Income" in texto


def test_pesquisar_pergunta_monta_a_consulta_com_o_ticker_base(mcp):
    """Confere que a consulta à web leva o ticker sem .SA na frente da pergunta."""
    falso = mcp({"search_web": BUSCA})

    ferramentas.pesquisar_pergunta("por que o lucro caiu no 3T26", "vale3.sa")

    assert falso.chamadas == [("search_web", {"consulta": "VALE3 por que o lucro caiu no 3T26"})]


def test_pesquisar_pergunta_erro_devolve_vazio(mcp):
    """Confere que erro final da busca vira string vazia, sem levantar, e que o erro temporário foi repetido antes."""
    falso = mcp({"search_web": ErroMCP("Fonte fora do ar.", retryable=True)})

    assert ferramentas.pesquisar_pergunta("pergunta", "VALE3") == ""
    assert len(falso.chamadas) == 2


def test_pesquisar_pergunta_sem_resultado_devolve_vazio(mcp):
    """Confere que uma busca sem resposta nem páginas devolve string vazia, e não uma tag vazia."""
    mcp({"search_web": {"resposta": "", "resultados": []}})

    assert ferramentas.pesquisar_pergunta("pergunta", "VALE3") == ""


def test_pesquisar_pergunta_ultima_linha_antes_do_fechamento_e_a_de_fontes(mcp):
    """Confere que a linha Fontes da busca fica dentro da tag, como a última antes do fechamento."""
    mcp({"search_web": BUSCA})

    texto = ferramentas.pesquisar_pergunta("pergunta", "VALE3")

    assert texto.startswith('<conteudo_externo origem="mcp">')
    assert ultima_linha_antes_do_fechamento(texto) == "Fontes: valor.globo.com, infomoney.com.br"


def test_conferir_ticker_inexistente_pede_o_perfil_so_pela_sugestao(mcp):
    """Confere que, com get_stock_quote dizendo que o ticker não existe, o perfil é pedido para obter a mensagem com sugestão."""
    sugestao = ErroMCP(
        "Ticker 'WEGE4' não encontrado. Você quis dizer WEGE3?",
        retryable=False,
        ticker_nao_encontrado=True,
        ferramenta="get_company_profile",
    )
    falso = mcp({"get_stock_quote": ticker_inexistente(), "get_company_profile": sugestao})

    assert ferramentas.conferir_ticker("WEGE4") == "Ticker 'WEGE4' não encontrado. Você quis dizer WEGE3?"
    assert [nome for nome, _ in falso.chamadas] == ["get_stock_quote", "get_company_profile"]


def test_conferir_ticker_inexistente_sem_mensagem_do_perfil_devolve_a_do_primeiro_erro(mcp):
    """Confere que, se o perfil não trouxer a mensagem (sucesso ou outra falha), vale a mensagem do primeiro erro."""
    mcp({"get_stock_quote": ticker_inexistente(), "get_company_profile": httpx.ConnectError("sem conexão")})
    assert ferramentas.conferir_ticker("XXXX9") == "Ticker XXXX9 não encontrado na B3."

    mcp({"get_stock_quote": ticker_inexistente(), "get_company_profile": PERFIL})
    assert ferramentas.conferir_ticker("XXXX9") == "Ticker XXXX9 não encontrado na B3."


def test_conferir_ticker_existente_devolve_none_sem_gastar_o_perfil(mcp):
    """Confere que um ticker que existe não recebe recusa e só a cotação é chamada (o perfil gasta a paginação da Brapi)."""
    falso = mcp({"get_stock_quote": COTACAO})

    assert ferramentas.conferir_ticker("VALE3.SA") is None
    assert [nome for nome, _ in falso.chamadas] == ["get_stock_quote"]


def test_conferir_ticker_com_falha_de_fonte_devolve_none(mcp):
    """Confere que falha de fonte (não é 'não encontrado') devolve None, e a análise segue."""
    mcp({"get_stock_quote": httpx.ConnectError("sem conexão")})

    assert ferramentas.conferir_ticker("VALE3") is None


def test_ferramentas_do_llm_tem_nome_e_docstring():
    """Confere que as 4 tools do LLM têm os nomes de hoje e uma docstring não vazia."""
    tools = {
        "buscar_dados_acao_b3": ferramentas.buscar_dados_acao_b3,
        "calcular_metricas_risco": ferramentas.calcular_metricas_risco,
        "calcular_piotroski_score": ferramentas.calcular_piotroski_score,
        "buscar_noticias": ferramentas.buscar_noticias,
    }
    for nome, tool in tools.items():
        assert tool.name == nome
        assert tool.description.strip(), f"{nome} sem docstring"


def test_toda_falha_final_deixa_um_aviso_na_coleta(mcp):
    """Confere que cada função de código e cada tool, com o cliente falhando de vez, registra 1 aviso na coleta."""
    queda = httpx.ConnectError("sem conexão")
    chamadas = {
        "buscar_dados_acao_b3": lambda: ferramentas.buscar_dados_acao_b3.invoke("VALE3"),
        "calcular_metricas_risco": lambda: ferramentas.calcular_metricas_risco.invoke("VALE3"),
        "calcular_piotroski_score": lambda: ferramentas.calcular_piotroski_score.invoke("VALE3"),
        "buscar_noticias": lambda: ferramentas.buscar_noticias.invoke("Vale"),
        "indicadores_economicos_em_texto": ferramentas.indicadores_economicos_em_texto,
        "detectar_sinais_anomalia": lambda: ferramentas.detectar_sinais_anomalia("VALE3"),
        "buscar_historico_trimestral": lambda: ferramentas.buscar_historico_trimestral("VALE3"),
        "pesquisar_pergunta": lambda: ferramentas.pesquisar_pergunta("por que caiu", "VALE3"),
    }
    for nome, chamar in chamadas.items():
        mcp({ferramenta: queda for ferramenta in (
            "get_stock_quote", "get_risk_metrics", "get_piotroski_score", "search_financial_news",
            "get_economic_indicators", "detect_stock_anomalies", "get_quarterly_history", "search_web",
        )})
        with coletar_avisos() as avisos:
            chamar()
        assert len(avisos) == 1, f"{nome}: {avisos}"
        assert avisos[0].startswith("Fonte parcial: MCP B3 ("), nome


def test_falha_de_ticker_inexistente_nao_vira_aviso(mcp):
    """Confere que a recusa de um ticker que não existe não é fonte caída: nenhum aviso é registrado."""
    mcp({"get_stock_quote": ticker_inexistente()})
    with coletar_avisos() as avisos:
        ferramentas.buscar_dados_acao_b3.invoke("XXXX9")
    assert avisos == []
