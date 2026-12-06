"""Conversores do JSON do MCP para os blocos de texto que o pipeline já usa. Funções puras, sem rede.

Contrato dos conversores:
- A entrada é o `dados` de cada tool do MCP (o dicionário do modelo). Os `avisos` não entram no texto:
  o cliente os leva às limitações do relatório, e repeti-los aqui duplicaria a limitação nos ramos paralelos.
- Datas chegam como texto ISO (`2026-09-30`), como o JSON as entrega. Valores `*_pct` já vêm em %.
- Campo None some da linha, ou vira `N/A` quando a linha é fixa. Nenhuma função levanta por campo ausente.
- Rótulos e termos dos blocos (`Dados para`, `Sumario de Negócio:`, `INDICADORES ECONÔMICOS`, as seções
  do Analyzer, as 4 linhas do diagnóstico) são os de hoje: o Consolidador, os guards e os evals leem esses textos.
- Busca e notícias saem sem a tag `<conteudo_externo>`: quem chama embrulha, porque a sanitização por IA
  depende de uma chamada ao LLM. Só o sumário do negócio entra na tag aqui.
"""
from fluxo_financeiro.shared.prompts import envolver_conteudo_externo
from fluxo_financeiro.shared.types import SinalAnomalia
from fluxo_financeiro.shared.utils import numero_br

# Os únicos sinais que o guard transforma em Investigator. O MCP detecta mais (variacao_dia, pl_negativo,
# roe_negativo); ficam de fora para o fluxo não mudar de comportamento.
TIPOS_DE_SINAL_ACEITOS = frozenset({"prejuizo", "queda_lucro", "piotroski_fraco"})

# Descrição fixa por tipo: o texto geral do MCP junta todas as regras, inclusive as não aceitas.
DESCRICAO_GERAL_POR_TIPO = {
    "prejuizo": "O último trimestre fechou com prejuízo líquido.",
    "queda_lucro": "O lucro líquido do último trimestre caiu mais de 30% em relação ao mesmo trimestre do ano anterior.",
    "piotroski_fraco": "Piotroski F-Score na faixa fraca (0 a 3), com os nove critérios avaliados.",
}

# Séries do bloco de indicadores: as três de hoje, pelo código do SGS. O dólar PTAX do MCP não entra.
ROTULOS_BCB = {432: "SELIC (meta)", 4389: "CDI", 13522: "IPCA acumulado em 12 meses"}

RUBRICAS_TRIMESTRAIS = (
    ("Net Income", "lucro_liquido"),
    ("Total Revenue", "receita"),
    ("Gross Profit", "lucro_bruto"),
)

SIMBOLO_DE_MOEDA = {"USD": "US$", "BRL": "R$"}
MARCA_DO_CRITERIO = {True: "[OK]", False: "[NAO]", None: "[SEM DADO]"}

MAX_FONTES = 5
MAX_TRIMESTRES = 8
MAX_DIAS_DE_HISTORICO = 5
# Preço dividido pelo LPA tem de bater com o P/L dessa margem, senão o LPA vem de outra base e some.
TOLERANCIA_LPA = 0.10


def _ticker_base(ticker: str) -> str:
    """O código sem .SA e em maiúsculas: a forma que o MCP recebe e que os textos mostram."""
    return ticker.strip().upper().removesuffix(".SA")


def _data(valor) -> str:
    """A data no formato ISO curto. O JSON manda texto; "" quando não há data."""
    return str(valor)[:10] if valor else ""


def _bilhoes(valor) -> str | None:
    """Valor de mercado em R$ com a unidade bi, ou None quando não veio."""
    if valor is None:
        return None
    return f"R$ {numero_br(valor / 1e9, 1)} bi"


def _distintos(itens: list) -> list[str]:
    """Os itens não vazios, sem repetir, na ordem em que aparecem."""
    vistos: list[str] = []
    for item in itens:
        if item and item not in vistos:
            vistos.append(item)
    return vistos


def _lpa_coerente(preco: float, lpa: float, pl: float | None) -> bool:
    """True quando o LPA bate com o P/L. Sem P/L não dá para conferir, então o LPA fica de fora."""
    if not preco or not lpa or not pl:
        return False
    return abs(preco / lpa - pl) / abs(pl) <= TOLERANCIA_LPA


def _bloco_pares(pares: dict, base: str) -> str:
    """Os maiores do setor, uma linha por empresa, com a posição do papel consultado quando ela está na lista."""
    titulo = f"Maiores do setor ({pares['setor']}, por valor de mercado):"
    if pares.get("posicao") is not None:
        titulo += f" {base} é a {pares['posicao']}ª de {pares['total']}."
    linhas = [titulo]
    for i, par in enumerate(pares["pares"], start=1):
        valor = _bilhoes(par.get("valor_mercado")) or "valor de mercado indisponível"
        linhas.append(f"  {i}. {par['ticker']} {par['nome']}: {valor}")
    return "\n".join(linhas)


def texto_dados_acao(
    ticker: str,
    cotacao: dict,
    multiplos: dict | None,
    historico: list[dict] | None,
    perfil: dict | None,
) -> str:
    """Bloco `dados_mercado` da ação: cotação, múltiplos, setor, pares, sumário, histórico e a fonte da cotação.

    `multiplos`, `historico` e `perfil` podem ser None (fonte fora do ar): o bloco segue sem essas linhas.
    A última linha é `Fonte:`, com a fonte de cada parte presente (cotação, múltiplos e perfil).
    """
    base = _ticker_base(ticker)
    perfil = perfil or {}
    multiplos = multiplos or {}
    preco = cotacao["preco_atual"]

    linhas = [f"Dados para {base}.SA:"]
    nome = perfil.get("nome") or cotacao.get("nome_empresa")
    if nome:
        linhas.append(f"Empresa: {nome}")

    linha_preco = f"Preço Atual: R$ {numero_br(preco)}"
    if cotacao.get("variacao_dia_pct") is not None:
        linha_preco += f" (no dia: {numero_br(cotacao['variacao_dia_pct'])}%)"
    linhas.append(linha_preco)

    minima, maxima = cotacao.get("minima_52s"), cotacao.get("maxima_52s")
    if minima is not None and maxima is not None:
        linhas.append(f"Faixa de 52 semanas: R$ {numero_br(minima)} a R$ {numero_br(maxima)}")

    valor_mercado = _bilhoes(perfil.get("valor_mercado"))
    if valor_mercado:
        linhas.append(f"Valor de mercado: {valor_mercado}")

    pl = multiplos.get("preco_sobre_lucro")
    lpa = multiplos.get("lucro_por_acao")
    if lpa is not None and _lpa_coerente(preco, lpa, pl):
        linhas.append(f"LPA: R$ {numero_br(lpa)}")
    if pl is not None:
        linhas.append(f"P/L: {numero_br(pl, 1)}x")
    if multiplos.get("roe_pct") is not None:
        linhas.append(f"ROE: {numero_br(multiplos['roe_pct'], 1)}%")
    if multiplos.get("dividend_yield_pct") is not None:
        linhas.append(f"DY: {numero_br(multiplos['dividend_yield_pct'])}%")

    setor = perfil.get("setor")
    if setor:
        subsetor = perfil.get("subsetor")
        linhas.append(f"Setor: {setor}" + (f" | Subsetor: {subsetor}" if subsetor else ""))
    if perfil.get("pares"):
        linhas.append(_bloco_pares(perfil["pares"], base))

    # O sumário é texto de terceiros: vai na tag. Fica antes do histórico, porque é o limite
    # que o corte de sumário dos evals usa (ver tests/evals/helpers.py).
    linhas.append("Sumario de Negócio:")
    sumario = perfil.get("sumario")
    linhas.append(envolver_conteudo_externo(sumario, "mcp") if sumario else "N/A")

    if historico:
        linhas.append("Histórico Recente (Últimos 5 dias de fechamento):")
        for dia in historico[-MAX_DIAS_DE_HISTORICO:]:
            if dia.get("fechamento") is not None:
                linhas.append(f"  {_data(dia['data'])}  R$ {numero_br(dia['fechamento'])}")

    partes = [("cotação", cotacao), ("múltiplos", multiplos), ("perfil", perfil)]
    fontes = [f"{rotulo} da {origem['fonte']}" for rotulo, origem in partes if origem.get("fonte")]
    linhas.append("Fonte: " + "; ".join(fontes))
    return "\n".join(linhas)


def _rotulo_sharpe(valor: float) -> str:
    """Faixa do Sharpe: acima de 1 é bom, de 0,5 a 1 é aceitável, abaixo de 0,5 é fraco."""
    return "Bom" if valor > 1.0 else "OK" if valor >= 0.5 else "Fraco"


def _rotulo_beta(valor: float) -> str:
    """Sensibilidade ao IBOV: acima de 1,2 é agressiva, abaixo de 0,8 é defensiva."""
    return "agressivo" if valor > 1.2 else "defensivo" if valor < 0.8 else "neutro"


def _campo_de_risco(valor, formatar) -> str:
    """O valor formatado, ou `indisponível` quando a métrica não veio (sem Selic, sem dado da série)."""
    return "indisponível" if valor is None else formatar(valor)


def texto_risco(ticker: str, metricas: dict) -> str:
    """Bloco de risco e retorno contra o IBOV. Os percentuais já vêm em % do MCP (-35,2 é queda de 35,2%).

    Sem Selic, o cabeçalho diz que a referência ficou indisponível e Sharpe, Sortino e alpha saem como
    `indisponível`; as outras métricas seguem.
    """
    base = _ticker_base(ticker)
    selic = metricas.get("selic_aa_pct")
    referencia = (
        "Referência: Selic indisponível, benchmark IBOV"
        if selic is None
        else f"Referência: Selic {numero_br(selic)}% a.a. (BCB), benchmark IBOV"
    )
    linhas = [
        f"Métricas de Risco para {base}.SA (último 1 ano):",
        referencia,
        "",
        "Sharpe Ratio:      " + _campo_de_risco(
            metricas.get("sharpe"), lambda v: f"{numero_br(v)} ({_rotulo_sharpe(v)})"),
        "Sortino Ratio:     " + _campo_de_risco(metricas.get("sortino"), numero_br),
        "Max Drawdown:      " + _campo_de_risco(metricas.get("max_drawdown_pct"), lambda v: f"{numero_br(v)}%"),
        "VaR 95% (diário):  " + _campo_de_risco(metricas.get("var_95_diario_pct"), lambda v: f"{numero_br(v)}%"),
        "Beta (vs IBOV):    " + _campo_de_risco(
            metricas.get("beta"), lambda v: f"{numero_br(v)} ({_rotulo_beta(v)})"),
        "Alpha (anual):     " + _campo_de_risco(
            metricas.get("alpha_anual_pct"),
            lambda v: f"{numero_br(v)}% ({'acima' if v > 0 else 'abaixo'} do esperado pelo CAPM)"),
        f"Fonte: {metricas['fonte']}",
    ]
    return "\n".join(linhas)


def texto_piotroski(ticker: str, resultado: dict) -> str:
    """Nota Piotroski com a interpretação do MCP e um critério por linha: [OK], [NAO] ou [SEM DADO]."""
    base = _ticker_base(ticker)
    linhas = [
        f"Piotroski F-Score para {base}.SA: {resultado['pontuacao']}/9, {resultado['interpretacao']}",
        "",
        "Critérios:",
    ]
    for criterio in resultado["criterios"]:
        marca = MARCA_DO_CRITERIO[criterio["passou"]]
        linhas.append(f"  {marca} {criterio['nome']}: {criterio['detalhe']}")
    return "\n".join(linhas)


def _valor_bcb(indicador: dict) -> str:
    """O valor com a unidade colada quando ela é percentual (13,75% a.a.), e separada quando não é (R$ 5,40)."""
    unidade = indicador["unidade"]
    numero = numero_br(indicador["valor"])
    return f"{numero}{unidade}" if unidade.startswith("%") else f"{unidade} {numero}"


def texto_indicadores_economicos(indicadores: list[dict]) -> str:
    """Bloco `INDICADORES ECONÔMICOS` com uma linha por série do bloco (SELIC, CDI e IPCA de 12 meses).

    A data é a `data_referencia` do BCB, sem conversão. Lista sem nenhuma série do bloco devolve "".
    """
    linhas = []
    for indicador in indicadores:
        rotulo = ROTULOS_BCB.get(indicador.get("codigo_bcb"))
        if rotulo is None:
            continue
        linhas.append(f"- {rotulo}: {_valor_bcb(indicador)} (BCB, {indicador['data_referencia']})")
    if not linhas:
        return ""
    return "INDICADORES ECONÔMICOS (Banco Central, buscados em código):\n" + "\n".join(linhas)


def sinais_de_anomalia(ticker: str, resultado: dict) -> list[SinalAnomalia]:
    """Os sinais do guard (prejuizo, queda_lucro, piotroski_fraco) como `SinalAnomalia`, com o ticker na frente.

    Usa `detalhes` quando vem preenchido. Sem ele (formato antigo), usa `sinais` com a descrição fixa do tipo.
    Os tipos fora de `TIPOS_DE_SINAL_ACEITOS` são descartados antes de montar o modelo.
    """
    base = _ticker_base(ticker)
    if resultado.get("detalhes"):
        pares = [(detalhe["tipo"], detalhe["descricao"]) for detalhe in resultado["detalhes"]]
    else:
        pares = [(tipo, DESCRICAO_GERAL_POR_TIPO.get(tipo, "")) for tipo in resultado.get("sinais", [])]
    return [
        SinalAnomalia(tipo=tipo, descricao=f"{base}: {descricao}")
        for tipo, descricao in pares
        if tipo in TIPOS_DE_SINAL_ACEITOS
    ]


def texto_historico_trimestral(ticker: str, historico: dict) -> str:
    """Tabela dos trimestres (até 8) com lucro líquido, receita e lucro bruto em bilhões.

    A moeda vem do MCP: USD vira US$, BRL vira R$, outro código sai como veio e None diz que a moeda
    não foi informada. Sem trimestres, a mensagem diz que os dados não foram encontrados.
    """
    base = _ticker_base(ticker)
    trimestres = (historico.get("trimestres") or [])[:MAX_TRIMESTRES]
    if not trimestres:
        return f"Dados trimestrais não encontrados para {base}.SA."

    moeda = historico.get("moeda")
    if moeda is None:
        aviso_moeda = "Valores em bilhões (moeda não informada)."
    else:
        simbolo = SIMBOLO_DE_MOEDA.get(moeda, moeda)
        aviso_moeda = f"Valores em bilhões de {simbolo} (moeda dos demonstrativos)."

    linhas = [
        f"Histórico Trimestral de {base}.SA (últimos {len(trimestres)} trimestres):",
        aviso_moeda,
        "",
        f"{'Métrica':<16}" + "".join(f"{_data(t['data_fim']):>12}" for t in trimestres),
    ]
    for rotulo, campo in RUBRICAS_TRIMESTRAIS:
        valores = (
            "N/A" if t.get(campo) is None else numero_br(t[campo] / 1e9, 2)
            for t in trimestres
        )
        linhas.append(f"{rotulo:<16}" + "".join(f"{valor:>12}" for valor in valores))
    linhas.append(f"Fonte: {historico['fonte']}")
    return "\n".join(linhas)


def texto_noticias(consulta: str, noticias: list[dict]) -> str:
    """Lista de notícias com data, fonte, título e resumo, e na última linha as fontes (sem repetir, até 5).

    Sem nenhuma notícia, diz que a busca não achou nada.
    """
    if not noticias:
        return f"Nenhuma notícia encontrada para a busca: {consulta}"

    linhas = [f"Notícias recentes sobre '{consulta}':", ""]
    for i, noticia in enumerate(noticias, start=1):
        data = _data(noticia.get("publicado_em")) or "sem data"
        fonte = f"[{noticia['fonte']}] " if noticia.get("fonte") else ""
        linhas.append(f"{i}. ({data}) {fonte}{noticia['titulo']}")
        if noticia.get("resumo"):
            linhas.append(f"   {noticia['resumo']}")

    fontes = _distintos([noticia.get("fonte") for noticia in noticias])[:MAX_FONTES]
    if fontes:
        linhas += ["", "Fontes: " + ", ".join(fontes)]
    return "\n".join(linhas)


def texto_busca(resultado: dict) -> str:
    """Resposta curta do provedor, as páginas (título e trecho) e, na última linha, `Fontes:` com os domínios.

    A última linha `Fontes:` é a que o subgrafo de pesquisa lê para montar as fontes do achado.
    Sem resposta e sem páginas, devolve "".
    """
    resposta = (resultado.get("resposta") or "").strip()
    paginas = resultado.get("resultados") or []

    blocos = []
    if resposta:
        blocos.append(resposta)
    if paginas:
        blocos.append("\n".join(f"- {pagina['titulo']}: {pagina['trecho']}" for pagina in paginas))
    if not blocos:
        return ""

    texto = "\n\n".join(blocos)
    dominios = _distintos([pagina.get("dominio") for pagina in paginas])[:MAX_FONTES]
    if dominios:
        texto += "\nFontes: " + ", ".join(dominios)
    return texto
