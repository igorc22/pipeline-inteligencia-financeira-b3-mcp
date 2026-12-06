"""Testes dos conversores do JSON do MCP para os blocos de texto do pipeline.

Os dicionários de entrada seguem os campos dos modelos do MCP (`dados` de cada tool, sem o embrulho
`avisos`) e as datas chegam como texto ISO, como viram depois de `model_dump(mode="json")`.
"""
from fluxo_financeiro.mcp_b3.formatacao import (
    TIPOS_DE_SINAL_ACEITOS,
    sinais_de_anomalia,
    texto_busca,
    texto_dados_acao,
    texto_historico_trimestral,
    texto_indicadores_economicos,
    texto_noticias,
    texto_piotroski,
    texto_risco,
)
from fluxo_financeiro.shared.prompts import envolver_conteudo_externo

COTACAO = {
    "ticker": "WEGE3",
    "nome_empresa": "WEG SA",
    "preco_atual": 48.19,
    "variacao_dia_pct": -0.23,
    "minima_52s": 41.15,
    "maxima_52s": 54.53,
    "volume_dia": 350_000_000.0,
    "fonte": "Brapi",
    "atualizado_em": "2026-11-17T12:00:00Z",
}

SUMARIO = "Fabricante de motores <elétricos> e <b>geradores</b> para indústria."

PERFIL = {
    "ticker": "WEGE3",
    "nome": "WEG S.A.",
    "setor": "Bens Industriais",
    "subsetor": "Máquinas e Equipamentos",
    "valor_mercado": 210_000_000_000.0,
    "sumario": SUMARIO,
    "pares": {
        "setor": "Producer Manufacturing",
        "posicao": 1,
        "total": 36,
        "pares": [
            {"ticker": "WEGE3", "nome": "WEG S.A.", "valor_mercado": 210_000_000_000.0},
            {"ticker": "EMBR3", "nome": "Embraer", "valor_mercado": 60_000_000_000.0},
            {"ticker": "TUPY3", "nome": "Tupy", "valor_mercado": None},
        ],
    },
    "fonte": "Brapi",
}

MULTIPLOS = {
    "ticker": "WEGE3",
    "preco_sobre_lucro": 32.1,
    "preco_sobre_vp": 9.0,
    "dividend_yield_pct": 1.85,
    "roe_pct": 30.5,
    "lucro_por_acao": 1.49,
    "ev_ebitda": 20.0,
    "margem_liquida_pct": 18.0,
    "divida_liquida_ebitda": -0.5,
    "fonte": "YFinance",
}

# Sete dias, do mais antigo ao mais recente: o bloco mostra só os cinco últimos.
HISTORICO = [
    {"data": f"2026-11-{dia:02d}", "abertura": 47.0, "maxima": 48.5, "minima": 46.8,
     "fechamento": preco, "volume": 1_000_000.0}
    for dia, preco in zip(range(9, 16), [46.10, 46.80, 47.20, 47.50, 47.90, 48.00, 48.19])
]


def _metricas(**mudancas):
    """Métricas de risco da WEGE3 com os valores de referência, trocando só o que o teste pede."""
    base = {
        "ticker": "WEGE3",
        "janela_pregoes": 240,
        "benchmark": "^BVSP",
        "selic_aa_pct": 13.75,
        "sharpe": 0.82,
        "sortino": 1.1,
        "max_drawdown_pct": -35.2,
        "var_95_diario_pct": -2.35,
        "beta": 0.9,
        "alpha_anual_pct": 3.4,
        "fonte": "YFinance e Banco Central (SGS)",
    }
    base.update(mudancas)
    return base


def _resultado_piotroski():
    """Nota 7 com oito critérios avaliados e um sem dado."""
    return {
        "ticker": "WEGE3",
        "pontuacao": 7,
        "criterios_avaliados": 9,
        "interpretacao": "Excelente (7 a 9)",
        "criterios": [
            {"nome": "Lucro líquido positivo (net_income)", "passou": True,
             "detalhe": "Lucro líquido de R$ 9,8 bi"},
            {"nome": "Fluxo de caixa operacional positivo (ocf)", "passou": False,
             "detalhe": "Fluxo de caixa operacional de R$ -0,4 bi"},
            {"nome": "Caixa maior que o lucro (cash_quality)", "passou": None,
             "detalhe": "Sem dado: fluxo de caixa operacional"},
        ],
    }


def _trimestres(n, moeda_lucro=2_100_000_000.0):
    """Trimestres do mais recente ao mais antigo, com um valor por campo."""
    datas = ["2026-09-30", "2026-06-30", "2026-03-31", "2025-12-31",
             "2025-09-30", "2025-06-30", "2025-03-31", "2024-12-31"]
    return [
        {"data_fim": datas[i], "lucro_liquido": moeda_lucro - i * 1e8,
         "lucro_bruto": 4_000_000_000.0 - i * 1e8, "receita": 9_400_000_000.0 - i * 1e8}
        for i in range(n)
    ]


def test_texto_dados_acao_tem_cabecalho_preco_multiplos_setor_pares_e_fonte():
    """Confere que o bloco de dados traz cabeçalho, preço, múltiplos, setor, pares, histórico e a fonte da cotação."""
    texto = texto_dados_acao("WEGE3", COTACAO, MULTIPLOS, HISTORICO, PERFIL)

    assert texto.startswith("Dados para WEGE3.SA:")
    assert "Empresa: WEG S.A." in texto
    assert "Preço Atual: R$ 48,19 (no dia: -0,23%)" in texto
    assert "Faixa de 52 semanas: R$ 41,15 a R$ 54,53" in texto
    assert "Valor de mercado: R$ 210,0 bi" in texto
    assert "P/L: 32,1x" in texto
    assert "ROE: 30,5%" in texto
    assert "DY: 1,85%" in texto
    assert "Setor: Bens Industriais | Subsetor: Máquinas e Equipamentos" in texto
    assert "WEGE3 é a 1ª de 36" in texto
    assert "  1. WEGE3 WEG S.A.: R$ 210,0 bi" in texto
    assert "  2. EMBR3 Embraer: R$ 60,0 bi" in texto
    assert "Histórico Recente (Últimos 5 dias de fechamento):" in texto
    assert "2026-11-15  R$ 48,19" in texto
    assert "2026-11-09" not in texto
    assert texto.splitlines()[-1] == "Fonte: cotação da Brapi; múltiplos da YFinance; perfil da Brapi"


def test_texto_dados_acao_sem_perfil_e_sem_multiplos_omite_as_linhas():
    """Confere que sem perfil e sem múltiplos as linhas de setor, P/L e LPA somem sem quebrar a resposta."""
    texto = texto_dados_acao("WEGE3", COTACAO, None, None, None)

    assert "Preço Atual: R$ 48,19" in texto
    assert "Setor:" not in texto
    assert "P/L:" not in texto
    assert "ROE:" not in texto
    assert "DY:" not in texto
    assert "LPA:" not in texto
    assert "Histórico Recente" not in texto
    assert texto.splitlines()[-1] == "Fonte: cotação da Brapi"


def test_texto_dados_acao_aceita_ticker_com_sa_ou_minusculo():
    """Confere que o ticker com .SA ou em minúsculas sai como WEGE3.SA no cabeçalho."""
    assert texto_dados_acao("wege3.sa", COTACAO, None, None, None).startswith("Dados para WEGE3.SA:")
    assert texto_dados_acao("wege3", COTACAO, None, None, None).startswith("Dados para WEGE3.SA:")


def test_texto_dados_acao_com_campos_none_nao_quebra():
    """Confere que campos None de cotação, perfil e múltiplos somem das linhas e não levantam exceção."""
    cotacao = dict(COTACAO, variacao_dia_pct=None, minima_52s=None, maxima_52s=None)
    perfil = dict(PERFIL, valor_mercado=None, sumario=None, setor=None, subsetor=None, pares=None)
    multiplos = dict(MULTIPLOS, preco_sobre_lucro=None, roe_pct=None, dividend_yield_pct=None,
                     lucro_por_acao=None)

    texto = texto_dados_acao("WEGE3", cotacao, multiplos, HISTORICO, perfil)

    assert "Preço Atual: R$ 48,19" in texto
    assert "(no dia:" not in texto
    assert "Faixa de 52 semanas" not in texto
    assert "Valor de mercado" not in texto
    assert "Setor:" not in texto
    assert "Maiores do setor" not in texto
    assert "N/A" in texto  # o sumário ausente aparece como N/A, como no formato de hoje


def test_lpa_some_quando_nao_bate_com_o_pl():
    """Confere que o LPA some quando preço dividido por LPA se afasta mais de 10% do P/L."""
    multiplos = dict(MULTIPLOS, lucro_por_acao=1.0)  # 48,19 / 1,00 = 48,2, contra P/L 32,1

    texto = texto_dados_acao("WEGE3", COTACAO, multiplos, None, None)

    assert "LPA:" not in texto
    assert "P/L: 32,1x" in texto


def test_sumario_do_negocio_sai_na_tag_conteudo_externo_com_origem_mcp():
    """Confere que o sumário vai dentro de <conteudo_externo origem="mcp"> com < e > escapados, e antes do histórico."""
    texto = texto_dados_acao("WEGE3", COTACAO, MULTIPLOS, HISTORICO, PERFIL)

    assert "Sumario de Negócio:\n" in texto
    assert envolver_conteudo_externo(SUMARIO, "mcp") in texto
    assert "<elétricos>" not in texto
    assert texto.index("Sumario de Negócio:") < texto.index("Histórico Recente")


def test_texto_risco_lista_as_seis_metricas_e_marca_selic_ausente():
    """Confere que o bloco de risco traz as seis métricas com os rótulos de hoje e marca o que ficou sem Selic."""
    texto = texto_risco("WEGE3", _metricas())

    assert texto.startswith("Métricas de Risco para WEGE3.SA (último 1 ano):")
    assert "Referência: Selic 13,75% a.a. (BCB), benchmark IBOV" in texto
    assert "Sharpe Ratio:      0,82 (OK)" in texto
    assert "Sortino Ratio:     1,10" in texto
    assert "Max Drawdown:      -35,20%" in texto
    assert "VaR 95% (diário):  -2,35%" in texto
    assert "Beta (vs IBOV):    0,90 (neutro)" in texto
    assert "Alpha (anual):     3,40% (acima do esperado pelo CAPM)" in texto


def test_texto_risco_sem_selic_marca_indisponivel():
    """Confere que, sem Selic, Sharpe, Sortino e alpha dizem indisponível e as outras métricas seguem."""
    metricas = _metricas(selic_aa_pct=None, sharpe=None, sortino=None, alpha_anual_pct=None)

    texto = texto_risco("WEGE3", metricas)

    assert "Referência: Selic indisponível, benchmark IBOV" in texto
    assert "Sharpe Ratio:      indisponível" in texto
    assert "Sortino Ratio:     indisponível" in texto
    assert "Alpha (anual):     indisponível" in texto
    assert "Max Drawdown:      -35,20%" in texto
    assert "Beta (vs IBOV):    0,90" in texto


def test_texto_risco_com_todas_metricas_none_nao_quebra():
    """Confere que nenhuma métrica None levanta exceção: cada uma sai como indisponível."""
    metricas = _metricas(sharpe=None, sortino=None, max_drawdown_pct=None, var_95_diario_pct=None,
                         beta=None, alpha_anual_pct=None)

    texto = texto_risco("WEGE3", metricas)

    assert texto.count("indisponível") == 6
    assert "Beta (vs IBOV):    indisponível" in texto


def test_texto_piotroski_tem_nota_interpretacao_e_marcas_ok_nao_e_sem_dado():
    """Confere que o Piotroski traz a nota, a interpretação e as marcas [OK], [NAO] e [SEM DADO]."""
    texto = texto_piotroski("WEGE3", _resultado_piotroski())

    assert texto.startswith("Piotroski F-Score para WEGE3.SA: 7/9, Excelente (7 a 9)")
    assert "Critérios:" in texto
    assert "[OK] Lucro líquido positivo (net_income): Lucro líquido de R$ 9,8 bi" in texto
    assert "[NAO] Fluxo de caixa operacional positivo (ocf)" in texto
    assert "[SEM DADO] Caixa maior que o lucro (cash_quality): Sem dado: fluxo de caixa operacional" in texto


def test_texto_indicadores_tem_o_titulo_do_bloco_e_uma_linha_por_serie():
    """Confere que o bloco de indicadores traz o título e uma linha por série, com o rótulo de hoje e a data do BCB."""
    indicadores = [
        {"nome": "Taxa Selic Meta", "codigo_bcb": 432, "valor": 13.75, "unidade": "% a.a.",
         "data_referencia": "09/12/2026"},
        {"nome": "Taxa CDI Acumulada", "codigo_bcb": 4389, "valor": 13.65, "unidade": "% a.a.",
         "data_referencia": "08/12/2026"},
        {"nome": "IPCA Acumulado 12 Meses", "codigo_bcb": 13522, "valor": 4.12, "unidade": "%",
         "data_referencia": "01/12/2026"},
    ]

    texto = texto_indicadores_economicos(indicadores)

    assert texto.splitlines()[0] == "INDICADORES ECONÔMICOS (Banco Central, buscados em código):"
    assert "- SELIC (meta): 13,75% a.a. (BCB, 09/12/2026)" in texto
    assert "- CDI: 13,65% a.a. (BCB, 08/12/2026)" in texto
    assert "- IPCA acumulado em 12 meses: 4,12% (BCB, 01/12/2026)" in texto


def test_texto_indicadores_lista_vazia_devolve_vazio():
    """Confere que sem nenhum indicador o bloco sai como string vazia."""
    assert texto_indicadores_economicos([]) == ""


def test_sinais_so_aceita_os_tres_tipos_do_guard():
    """Confere que variacao_dia fica de fora e só queda_lucro vira SinalAnomalia."""
    resultado = {
        "ticker": "WEGE3",
        "possui_anomalia": True,
        "descricao": "Variação intradiária atípica de -5,20%; O lucro líquido caiu 45%",
        "severidade": "media",
        "sinais": ["variacao_dia", "queda_lucro"],
        "detalhes": [
            {"tipo": "variacao_dia", "descricao": "Variação intradiária atípica de -5,20%"},
            {"tipo": "queda_lucro", "descricao": "O lucro líquido do trimestre caiu 45%."},
        ],
        "metricas_avaliadas": ["variacao_dia_pct", "lucro_trimestral"],
        "avisos": [],
    }

    sinais = sinais_de_anomalia("WEGE3", resultado)

    assert len(sinais) == 1
    assert sinais[0].tipo == "queda_lucro"
    assert set(TIPOS_DE_SINAL_ACEITOS) == {"prejuizo", "queda_lucro", "piotroski_fraco"}


def test_sinais_usa_detalhes_e_prefixa_o_ticker():
    """Confere que a descrição do sinal vem de detalhes e começa com o ticker sem .SA."""
    resultado = {
        "ticker": "WEGE3",
        "possui_anomalia": True,
        "sinais": ["prejuizo"],
        "detalhes": [{"tipo": "prejuizo", "descricao": "O último trimestre fechou com prejuízo líquido."}],
    }

    sinais = sinais_de_anomalia("wege3.sa", resultado)

    assert len(sinais) == 1
    assert sinais[0].descricao == "WEGE3: O último trimestre fechou com prejuízo líquido."


def test_sinais_sem_detalhes_usa_a_descricao_geral_por_tipo():
    """Confere que um resultado no formato antigo (sem detalhes) gera o texto fixo do tipo, sem a descrição geral."""
    resultado = {
        "ticker": "WEGE3",
        "possui_anomalia": True,
        "descricao": "Variação intradiária atípica de -5,20%; O lucro líquido caiu 45%.",
        "sinais": ["queda_lucro"],
    }

    sinais = sinais_de_anomalia("WEGE3", resultado)

    assert len(sinais) == 1
    assert sinais[0].tipo == "queda_lucro"
    assert "30%" in sinais[0].descricao
    assert "Variação" not in sinais[0].descricao


def test_sinais_sem_anomalia_devolve_lista_vazia():
    """Confere que sem sinais o detector devolve lista vazia."""
    resultado = {
        "ticker": "WEGE3",
        "possui_anomalia": False,
        "descricao": "Nenhuma anomalia crítica identificada nos parâmetros avaliados.",
        "sinais": [],
        "detalhes": [],
    }

    assert sinais_de_anomalia("WEGE3", resultado) == []


def test_texto_historico_trimestral_tem_tabela_com_8_trimestres_e_moeda():
    """Confere que a tabela traz as três linhas, até 8 trimestres, valores em bilhões e a moeda convertida."""
    historico = {"ticker": "VALE3", "moeda": "USD", "trimestres": _trimestres(8), "fonte": "YFinance"}

    texto = texto_historico_trimestral("VALE3", historico)

    assert texto.startswith("Histórico Trimestral de VALE3.SA (últimos 8 trimestres):")
    assert "Valores em bilhões de US$ (moeda dos demonstrativos)." in texto
    assert "Net Income" in texto
    assert "Total Revenue" in texto
    assert "Gross Profit" in texto
    assert "2026-09-30" in texto
    assert "2024-12-31" in texto
    assert "2,10" in texto  # 2_100_000_000 em bilhões
    assert texto.splitlines()[-1] == "Fonte: YFinance"


def test_texto_historico_trimestral_moeda_brl_e_ausente():
    """Confere que BRL vira R$ e que moeda None diz que a moeda não foi informada."""
    com_real = texto_historico_trimestral(
        "PETR4", {"ticker": "PETR4", "moeda": "BRL", "trimestres": _trimestres(2), "fonte": "YFinance"}
    )
    sem_moeda = texto_historico_trimestral(
        "PETR4", {"ticker": "PETR4", "moeda": None, "trimestres": _trimestres(2), "fonte": "YFinance"}
    )

    assert "Valores em bilhões de R$ (moeda dos demonstrativos)." in com_real
    assert "moeda não informada" in sem_moeda


def test_texto_historico_trimestral_com_valores_none_mostra_na():
    """Confere que um valor None sai como N/A na tabela e não levanta exceção."""
    trimestres = _trimestres(2)
    trimestres[0]["lucro_bruto"] = None

    texto = texto_historico_trimestral(
        "VALE3", {"ticker": "VALE3", "moeda": "USD", "trimestres": trimestres, "fonte": "YFinance"}
    )

    assert "Gross Profit" in texto
    assert "N/A" in texto


def test_texto_historico_trimestral_vazio_diz_que_nao_achou():
    """Confere que um histórico sem trimestres diz que os dados não foram encontrados."""
    historico = {"ticker": "VALE3", "moeda": None, "trimestres": [], "fonte": "YFinance"}

    assert "não encontrados" in texto_historico_trimestral("VALE3", historico)


def test_texto_noticias_lista_data_fonte_titulo_resumo_e_fontes():
    """Confere que cada notícia sai com data, fonte, título e resumo, e a última linha lista as fontes."""
    noticias = [
        {"titulo": "WEG anuncia expansão", "resumo": "A fábrica nova fica em Jaraguá do Sul.",
         "url": "https://valor.globo.com/x", "fonte": "Valor Econômico",
         "publicado_em": "2026-11-15T10:00:00Z"},
        {"titulo": "Setor de máquinas cresce", "resumo": None,
         "url": "https://reuters.com/y", "fonte": "Reuters", "publicado_em": None},
    ]

    texto = texto_noticias("WEG", noticias)

    assert texto.startswith("Notícias recentes sobre 'WEG':")
    assert "1. (2026-11-15) [Valor Econômico] WEG anuncia expansão" in texto
    assert "A fábrica nova fica em Jaraguá do Sul." in texto
    assert "2. (sem data) [Reuters] Setor de máquinas cresce" in texto
    assert texto.splitlines()[-1] == "Fontes: Valor Econômico, Reuters"


def test_texto_noticias_vazia_diz_que_nao_achou():
    """Confere que sem notícias o texto diz que nada foi encontrado para a consulta."""
    assert texto_noticias("WEG", []) == "Nenhuma notícia encontrada para a busca: WEG"


def test_texto_busca_poe_resposta_resultados_e_fontes_na_ultima_linha():
    """Confere que a busca traz a resposta, as páginas e, na última linha, as fontes sem repetir domínio e no máximo 5."""
    resultado = {
        "resposta": "A empresa registrou impairment de R$ 2 bi no 3T26.",
        "resultados": [
            {"titulo": "Impairment", "trecho": "Trecho um.", "dominio": "valor.globo.com",
             "url": "https://valor.globo.com/a"},
            {"titulo": "Outro", "trecho": "Trecho dois.", "dominio": "valor.globo.com",
             "url": "https://valor.globo.com/b"},
            {"titulo": "Reuters", "trecho": "Trecho três.", "dominio": "reuters.com",
             "url": "https://reuters.com/c"},
            {"titulo": "Estadão", "trecho": "Trecho quatro.", "dominio": "estadao.com.br",
             "url": "https://estadao.com.br/d"},
            {"titulo": "InfoMoney", "trecho": "Trecho cinco.", "dominio": "infomoney.com.br",
             "url": "https://infomoney.com.br/e"},
            {"titulo": "Exame", "trecho": "Trecho seis.", "dominio": "exame.com",
             "url": "https://exame.com/f"},
            {"titulo": "Brasil Econômico", "trecho": "Trecho sete.", "dominio": "brasileconomico.com.br",
             "url": "https://brasileconomico.com.br/g"},
        ],
    }

    texto = texto_busca(resultado)

    assert texto.startswith("A empresa registrou impairment de R$ 2 bi no 3T26.")
    assert "- Impairment: Trecho um." in texto
    assert texto.splitlines()[-1] == (
        "Fontes: valor.globo.com, reuters.com, estadao.com.br, infomoney.com.br, exame.com"
    )


def test_texto_busca_sem_resultados_devolve_vazio():
    """Confere que uma busca sem resposta e sem páginas devolve string vazia."""
    assert texto_busca({"resposta": None, "resultados": []}) == ""
