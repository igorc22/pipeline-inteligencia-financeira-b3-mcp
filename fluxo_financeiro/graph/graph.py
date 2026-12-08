import re
from typing import Callable

from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langgraph.graph import StateGraph, START, END

from fluxo_financeiro.shared.retry import (
    RespostaVazia,
    classificar_erro,
    com_retentativas,
    e_mensagem_de_erro,
    prefixo_de_erro,
)
from fluxo_financeiro.shared.types import ErroAgente, MessagesState
from fluxo_financeiro.agents.collectors import yfinance_agent
from fluxo_financeiro.agents.analysts import analyzer_agent, separar_secoes
from fluxo_financeiro.agents.pesquisa import investigar
from fluxo_financeiro.agents.consolidator import consolidar, formatar_relatorio, relatorio_de_emergencia
from fluxo_financeiro.graph.supervisor import DESTINOS_DO_ROUTER, supervisor_node, router
from fluxo_financeiro.shared.prompts import TAG_CONTEUDO_EXTERNO
from fluxo_financeiro.shared.rastreio import agente_ativo, metadados_de_analise
from fluxo_financeiro.shared.utils import extrair_ticker, logger
from fluxo_financeiro.mcp_b3.cliente import coletar_avisos
# O detector de anomalias e o bloco do Banco Central são funções do MCP B3 chamadas em código, em pontos
# fixos do fluxo: o LLM do YFinance nem sempre chamaria a tool, e o sinal precisa existir sempre.
from fluxo_financeiro.mcp_b3.ferramentas import detectar_sinais_anomalia, indicadores_economicos_em_texto


def _ticker_da_conversa(state: MessagesState):
    """Ticker do pedido original do usuário (a primeira mensagem sem `name`)."""
    for m in state["messages"]:
        if isinstance(m, HumanMessage) and not m.name:
            return extrair_ticker(m.text)
    return None


# Retry local do nó: até 2 execuções, com 2 s de espera, antes de o erro subir ao coordenador. O retry de cada
# chamada ao LLM é do gateway (max_retries=0 no cliente), para não multiplicar tentativas.
TENTATIVAS_LOCAIS = 2
ESPERA_LOCAL = 2.0
TAMANHO_MENSAGEM_ERRO = 300


def _resumo_do_erro(e: Exception) -> str:
    """Tipo e texto da exceção numa linha, cortado: o erro do Gemini traz o JSON inteiro da resposta."""
    return " ".join(f"{type(e).__name__}: {e}".split())[:TAMANHO_MENSAGEM_ERRO]


def _rodar_com_retry(nome: str, rodar: Callable[[], dict], state: MessagesState) -> dict:
    """Roda o nó repetindo o agente localmente; o que não resolver vira erro estruturado, sem levantar.

    Princípio: cada agente/parte resolve o retry localmente antes de escalar pro coordenador.
    Sucesso: o dict do nó, com o erro e as tentativas do agente zerados (uma nova falha do mesmo
    agente começa com o limite inteiro). Falha final: o erro no state, uma
    mensagem "Erro: ..." com o nome do agente e o campo do agente sem gravar.
    """
    rodadas = 0

    def contando() -> dict:
        nonlocal rodadas
        rodadas += 1
        # A coleta abre por rodada: se a rodada levantar erro, os avisos dela ficam para trás com a exceção.
        with (
            coletar_avisos() as avisos,
            agente_ativo(nome),
            metadados_de_analise(loop=state.get("loop_count", 0), tentativa=rodadas),
        ):
            resultado = rodar()
        return {**resultado, "avisos_fontes": list(avisos)}

    try:
        resultado = com_retentativas(
            contando, tentativas=TENTATIVAS_LOCAIS, espera=ESPERA_LOCAL, contexto=f"[node] {nome}"
        )
    except Exception as e:
        tipo = classificar_erro(e)
        falhas = (state.get("tentativas") or {}).get(nome, 0) + 1
        mensagem = _resumo_do_erro(e)
        texto = f"{prefixo_de_erro(nome)}{rodadas} {'tentativa' if rodadas == 1 else 'tentativas'} ({tipo}): {mensagem}"
        logger.error(f"[node] {texto}")
        logger.debug(f"[node] {nome}: traceback da falha", exc_info=True)
        return {
            "messages": [HumanMessage(content=texto, name=nome)],
            "erros": {nome: ErroAgente(tipo=tipo, mensagem=mensagem, tentativas=falhas)},
            "tentativas": {nome: falhas},
        }
    return {**resultado, "erros": {nome: None}, "tentativas": {nome: 0}}


def _historico(nome: str, state: MessagesState) -> list[BaseMessage]:
    """O histórico que o agente recebe, sem os "Erro: ..." dele mesmo.

    Na rodada mandada pelo coordenador, a última mensagem volta a ser a tarefa do Supervisor, como
    na primeira vez, e não o erro da rodada anterior.
    """
    return [m for m in state["messages"] if not e_mensagem_de_erro(m, nome)]


def _saida_das_tools(mensagens_novas) -> str:
    """Texto das tools quando o LLM do YFinance chama as tools e não escreve a resposta final.

    Aconteceu no e2e da VALE3: a mensagem ficou só com os blocos do código, e o relatório saiu sem
    P/L, risco e Piotroski e sem limitação. As tags de conteúdo externo saem (as messages do state
    não levam tags). Sem tool nenhuma, levanta RespostaVazia: o nó repete o agente e, se não
    adiantar, o erro vai para o coordenador.
    """
    saidas = [m.text for m in mensagens_novas if isinstance(m, ToolMessage) and m.text.strip()]
    if not saidas:
        raise RespostaVazia("o agente do YFinance não respondeu e nenhuma tool devolveu dados")
    logger.warning(f"[node] YFinance: resposta final vazia, usando a saída de {len(saidas)} tools")
    texto = "\n\n".join(saidas)
    return re.sub(rf"</?{TAG_CONTEUDO_EXTERNO}[^>]*>\n?", "", texto)


def _texto_final(nome: str, response: dict) -> str:
    """Texto da última mensagem do agente; vazio levanta RespostaVazia (o nó repete o agente)."""
    texto = response["messages"][-1].text
    logger.info(f"[node] {nome}: resposta recebida ({len(texto)} chars)")
    if not texto.strip():
        raise RespostaVazia(f"o agente do {nome} terminou sem resposta final")
    return texto


def _rodar_yfinance(state: MessagesState) -> dict:
    historico = _historico("YFinance", state)
    logger.info(f"[node] YFinance: invocando agente ({len(historico)} msgs)")
    response = yfinance_agent.invoke({"messages": historico})
    conteudo = response["messages"][-1].text
    logger.info(f"[node] YFinance: resposta recebida ({len(conteudo)} chars)")
    mensagens_novas = response["messages"][len(historico):]
    if not conteudo.strip():
        conteudo = _saida_das_tools(mensagens_novas)

    # Uma RespostaVazia repete o agente sem refazer o detector e o BCB. Os sinais calculados em código
    # alimentam o guard do Investigator e entram na mensagem para o Analyzer também verem.
    ticker = _ticker_da_conversa(state)
    sinais = detectar_sinais_anomalia(ticker) if ticker else []
    if sinais:
        conteudo += "\n\nSINAIS DE ANOMALIA (calculados em código):\n" + "\n".join(f"- {s.descricao}" for s in sinais)
    # SELIC, CDI e IPCA de 12 meses: a régua da renda fixa. BCB fora do ar devolve "" e a análise segue sem o bloco.
    bloco_bcb = indicadores_economicos_em_texto()
    if bloco_bcb:
        conteudo += "\n\n" + bloco_bcb

    return {
        "messages": [HumanMessage(content=conteudo, name="YFinance")],
        "sinais_anomalia": sinais,
        "dados_mercado": conteudo,
    }


def yfinance_node(state: MessagesState):
    return _rodar_com_retry("YFinance", lambda: _rodar_yfinance(state), state)


def _rodar_analyzer(state: MessagesState) -> dict:
    historico = _historico("Analyzer", state)
    logger.info(f"[node] Analyzer: invocando agente ({len(historico)} msgs)")
    texto = _texto_final("Analyzer", analyzer_agent.invoke({"messages": historico}))
    # Uma passagem só: notícias e setor em duas seções, cada uma no seu campo. Sem a seção do setor, o texto
    # inteiro vai para noticias e contexto_setor fica None (o Analyzer não roda de novo).
    noticias, contexto_setor = separar_secoes(texto)
    return {
        "messages": [HumanMessage(content=texto, name="Analyzer")],
        "noticias": noticias,
        "contexto_setor": contexto_setor,
    }


def analyzer_node(state: MessagesState):
    return _rodar_com_retry("Analyzer", lambda: _rodar_analyzer(state), state)


def _tarefa_do_investigator(state: MessagesState) -> str:
    """A última tarefa do Supervisor no histórico do ramo (sem os erros do próprio Investigator).

    No paralelo, o histórico do ramo só tem a tarefa do Investigator. Sem tarefa nenhuma, o
    subgrafo investiga o próprio pedido do usuário.
    """
    historico = _historico("Investigator", state)
    tarefa = next((m for m in reversed(historico) if isinstance(m, HumanMessage) and m.name == "Supervisor"), None)
    if tarefa is None:
        tarefa = next((m for m in historico if isinstance(m, HumanMessage) and not m.name), None)
    return tarefa.text if tarefa is not None else ""


def _rodar_investigator(state: MessagesState) -> dict:
    # Investigator = subgrafo de pesquisa (agents/pesquisa.py). Uma exceção lá dentro sobe até aqui e o
    # retry do nó roda o subgrafo inteiro de novo.
    tarefa = _tarefa_do_investigator(state)
    ticker = _ticker_da_conversa(state)
    logger.info(f"[node] Investigator: rodando o subgrafo de pesquisa ({ticker})")
    texto, pesquisa = investigar(tarefa, ticker)
    logger.info(f"[node] Investigator: diagnóstico pronto ({len(texto)} chars, {len(pesquisa.achados)} buscas)")
    if not texto.strip():
        raise RespostaVazia("o subgrafo de pesquisa do Investigator terminou sem diagnóstico")
    return {
        "messages": [HumanMessage(content=texto, name="Investigator")],
        "diagnostico": texto,
        "pesquisa": pesquisa,
    }


def investigator_node(state: MessagesState):
    return _rodar_com_retry("Investigator", lambda: _rodar_investigator(state), state)


def consolidador_node(state: MessagesState):
    """Fim de todo fluxo: junta as respostas dos agentes num relatório. Não soma loop_count."""
    logger.info(f"[node] Consolidador: consolidando ({len(state['messages'])} msgs)")
    try:
        relatorio = consolidar(state)
        conteudo = formatar_relatorio(relatorio, _ticker_da_conversa(state))
    except Exception:
        # A análise já custou várias chamadas: se o último passo falha, entrega o que os agentes disseram.
        logger.exception("[node] Consolidador: falha no LLM, usando as respostas dos agentes")
        relatorio = None
        conteudo = relatorio_de_emergencia(state["messages"], state.get("avisos_fontes"))
    logger.info(f"[node] Consolidador: relatório pronto ({len(conteudo)} chars)")
    return {"messages": [HumanMessage(content=conteudo, name="Consolidador")], "relatorio": relatorio}


workflow = StateGraph(MessagesState)

workflow.add_node("Supervisor", supervisor_node)
workflow.add_node("YFinance", yfinance_node)
workflow.add_node("Analyzer", analyzer_node)
workflow.add_node("Investigator", investigator_node)
workflow.add_node("Consolidador", consolidador_node)

workflow.add_edge(START, "Supervisor")
# O router devolve um nome ou uma lista de Send (o paralelo): a lista de destinos é explícita para o
# LangGraph desenhar as arestas do Supervisor.
workflow.add_conditional_edges("Supervisor", router, DESTINOS_DO_ROUTER)

workflow.add_edge("YFinance", "Supervisor")
workflow.add_edge("Analyzer", "Supervisor")
workflow.add_edge("Investigator", "Supervisor")
workflow.add_edge("Consolidador", END)

app = workflow.compile()
