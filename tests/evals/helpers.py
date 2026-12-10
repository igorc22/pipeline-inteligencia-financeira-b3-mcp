"""Funções puras dos evals. Não importa nada da deepeval.

Vivem aqui e não no conftest porque fixture do pytest não é importável, e tanto os módulos de eval
quanto o próprio conftest precisam delas. Por não tocarem na deepeval nem na rede, são testadas
offline em test_helpers.py, na suíte padrão.
"""
import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pytest
from langchain_core.messages import BaseMessage, messages_from_dict

PASTA_EVALS = Path(__file__).parent
NOTAS_CSV = PASTA_EVALS / "notas.csv"
FALHAS_DIR = PASTA_EVALS / "_falhas"
FIXTURES_DIR = PASTA_EVALS / "fixtures"

# Orçamento do juiz, não da produção: a produção recebe tudo, o eval corta para a chamada ao juiz
# não estourar o tempo limite da deepeval. Mudar estes valores só por timeout, nunca para uma nota passar.
MAX_FONTES = 20
MAX_CHARS_POR_FONTE = 6000

# Juiz: o alias do gateway LiteLLM (tests/evals/juiz.py), não o nome do modelo no provedor. Quem decide
# qual modelo responde pelo alias é o gateway. Temperatura não é enviada: o padrão do modelo vale.
JUIZ_PADRAO = "gemini-pro"

# Quem entra no contexto de um agente além das tools dele: o pedido (sem name), a resposta do YFinance
# (com os sinais calculados em código) e as tarefas do Supervisor. Respostas de Analyzer e Investigator
# ficam de fora: são saída de LLM, e um fato inventado numa passagem contaria como fiel na seguinte.
NOMES_NO_CONTEXTO = (None, "YFinance", "Supervisor")

CABECALHO = ["data", "fixture", "teste", "metrica", "nota", "threshold", "passou", "custo_usd", "juiz"]


# notas.csv e despejo das falhas

def _escrever_linha(caminho: Path, campos: list) -> None:
    novo = not caminho.exists()
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if novo:
            writer.writerow(CABECALHO)
        writer.writerow([datetime.now(timezone.utc).isoformat(), *campos])


def registrar(fixture: str, teste: str, metric, juiz: str, caminho: Path = NOTAS_CSV) -> None:
    """Acrescenta uma linha ao notas.csv, passando ou não. O cabeçalho entra só na primeira.

    O custo vem de metric.evaluation_cost (a deepeval calcula com o preço do modelo registrado; modelo
    sem preço deixa a coluna vazia). O LangSmith não vê as chamadas do juiz: o custo dos evals só fica aqui.
    """
    custo = getattr(metric, "evaluation_cost", None)
    _escrever_linha(caminho, [
        fixture, teste, metric.__name__, metric.score, metric.threshold, metric.success,
        "" if custo is None else custo, juiz,
    ])


def registrar_erro(fixture: str, teste: str, excecao: Exception, juiz: str, caminho: Path = NOTAS_CSV) -> None:
    """Acrescenta uma linha quando measure() quebra (timeout, 429) em vez de reprovar.

    Sem isso a tentativa some do notas.csv sem deixar rastro.
    """
    _escrever_linha(caminho, [fixture, teste, type(excecao).__name__, "", "", "erro", "", juiz])


def _bloco_contexto(tc) -> str:
    contexto = getattr(tc, "retrieval_context", None)
    if not contexto:
        return ""
    itens = "\n\n".join(f"[{i}]\n{texto}" for i, texto in enumerate(contexto, start=1))
    return f"\n\nretrieval_context ({len(contexto)} itens, já cortados por limitar_fontes):\n\n{itens}"


def despejar(fixture: str, teste: str, metric, tc, diretorio: Path = FALHAS_DIR) -> Path:
    """Na reprovação, grava entrada, saída, vereditos e o contexto que o juiz teve num arquivo, em vez de
    estourar dezenas de milhares de caracteres na mensagem do assert. Devolve o caminho do arquivo.

    O contexto vai um item por bloco numerado, para achar o trecho que o juiz tinha ao ler um veredito.
    """
    diretorio.mkdir(parents=True, exist_ok=True)
    caminho = diretorio / f"{fixture}-{teste}.txt"
    caminho.write_text(
        f"input:\n{tc.input}\n\nactual_output:\n{tc.actual_output}\n\n{formatar(metric)}{_bloco_contexto(tc)}",
        encoding="utf-8",
    )
    return caminho


def _rotulo(verdict: str) -> str:
    """'no' contradiz a fonte: o texto tem de mudar. 'idk' é a fonte não ter falado daquilo: o texto
    pode estar certo mesmo assim. Rótulos iguais escondiam essa diferença.
    """
    return "[contradiz]" if verdict.strip().lower() == "no" else "[nao confirmado]"


def formatar(metric) -> str:
    """Mensagem de um eval reprovado: a nota e o veredito item a item.

    A nota sozinha não diz o que mudar. Cada métrica guarda os vereditos num campo diferente, lido por
    hasattr, então não é preciso importar os tipos da deepeval.
    """
    linhas = [f"{metric.__name__}: {metric.score:.2f} (threshold {metric.threshold})"]
    if metric.reason:
        linhas.append(f"\n{metric.reason}\n")

    # Summarization: alinhamento (o resumo contradiz o original?) e cobertura (o que ficou de fora).
    if hasattr(metric, "alignment_verdicts"):
        linhas.append(f"breakdown: {metric.score_breakdown}\n")
        for v in metric.alignment_verdicts:
            if v.verdict.strip().lower() == "yes":
                continue
            linhas.append(f"{_rotulo(v.verdict)} {v.reason}")
        for v in metric.coverage_verdicts:
            no_original = v.original_verdict.strip().lower() == "yes"
            no_resumo = v.summary_verdict.strip().lower() == "yes"
            if no_original and not no_resumo:
                linhas.append(f"[ficou de fora] {v.question}")

    # Faithfulness: um veredito por afirmação extraída do texto avaliado.
    elif hasattr(metric, "claims") and hasattr(metric, "verdicts"):
        for claim, v in zip(metric.claims, metric.verdicts):
            if v.verdict == "yes":
                continue
            linhas.append(f"{_rotulo(v.verdict)} {claim}")
            if v.reason:
                linhas.append(f"       -> {v.reason}")

    # Contextual Relevancy: um grupo de vereditos por fonte.
    elif hasattr(metric, "verdicts_list"):
        for i, grupo in enumerate(metric.verdicts_list):
            for v in grupo.verdicts:
                if v.verdict.strip().lower() == "yes":
                    continue
                linhas.append(f"[fonte {i}] {v.statement[:150]}")
                if v.reason:
                    linhas.append(f"       -> {v.reason}")

    # GEval não produz vereditos: só nota e justificativa, já incluídas acima.
    return "\n".join(linhas)


def nota_rigida(metric) -> float | None:
    """Fração de vereditos 'yes' da Faithfulness: o que a fonte não confirma ('idk', 'borderline') conta
    contra, como o 'no'. Na nota normal da deepeval, só o 'no' conta contra.

    Só para métrica com claims e verdicts (Faithfulness); outra métrica devolve None. Sem vereditos, 1.0
    (nada afirmado, nada a contradizer). Sai dos vereditos que o juiz já devolveu: não há chamada nova.
    """
    if not (hasattr(metric, "claims") and hasattr(metric, "verdicts")):
        return None
    if not metric.verdicts:
        return 1.0
    sim = sum(1 for v in metric.verdicts if v.verdict.strip().lower() == "yes")
    return sim / len(metric.verdicts)


def medir_e_registrar(metric, tc, fixture: str, teste: str, juiz: str,
                      caminho: Path = NOTAS_CSV, diretorio: Path = FALHAS_DIR) -> None:
    """Mede sempre, registra a nota passando ou não, e só reprova o teste se a métrica reprovar.

    measure() que quebra (timeout, 429) vira linha 'erro' no CSV e a exceção sobe: o teste não passa
    em silêncio, nem dentro de um xfail(raises=pytest.fail.Exception). Reprovação despeja entrada,
    saída, vereditos e contexto em _falhas/ e a mensagem aponta para o arquivo.

    Na Faithfulness entra uma segunda linha, "(rígida)", com a nota_rigida: custo 0 (sem chamada nova)
    e nunca reprova. Quem decide a falha do teste continua sendo só metric.success.
    """
    try:
        metric.measure(tc)
    except Exception as e:
        registrar_erro(fixture, teste, e, juiz, caminho=caminho)
        raise
    registrar(fixture, teste, metric, juiz, caminho=caminho)
    rigida = nota_rigida(metric)
    if rigida is not None:
        _escrever_linha(caminho, [
            fixture, teste, f"{metric.__name__} (rígida)", rigida, metric.threshold,
            rigida >= metric.threshold, 0, juiz,
        ])
    if not metric.success:
        caminho_despejo = despejar(fixture, teste, metric, tc, diretorio=diretorio)
        pytest.fail(f"{formatar(metric)}\n\nentrada, saída e contexto em {caminho_despejo}")


# Leitura da fixture

def limitar_fontes(textos: list[str], max_fontes: int = MAX_FONTES, max_chars: int = MAX_CHARS_POR_FONTE) -> list[str]:
    """Corta a lista de textos do contexto no orçamento do juiz: no máximo max_fontes itens com no
    máximo max_chars caracteres cada. A produção não corta nada; test_fixture.py confere que, nas
    fixtures geradas, este corte não tira nada."""
    return [texto[:max_chars] for texto in textos[:max_fontes]]


# O cabeçalho que buscar_dados_acao_b3 escreve, seguido do sumário em um de quatro formatos, nesta ordem:
# a tag como a tool escreve, a tag escapada (montar_insumos escapa uma tag que o agente tenha repassado),
# "N/A" (sem sumário) e o texto sem tag até a linha do Histórico Recente, que é o caso real das fixtures
# (o prompt do YFinance manda repassar o sumário sem as tags). Sem o Histórico depois, nada é cortado:
# ir até o fim do texto levaria junto o Piotroski e as métricas de risco.
_SUMARIO = re.compile(
    r"^Sumario de Negócio:\n"
    r"(?:"
    r'<conteudo_externo origem="[^"]*">\n.*?\n</conteudo_externo>(?:\n|$)'
    r'|&lt;conteudo_externo origem="[^"]*"&gt;\n.*?\n&lt;/conteudo_externo&gt;(?:\n|$)'
    r"|N/A(?:\n|$)"
    r"|.*?(?=^Histórico Recente)"
    r")",
    re.DOTALL | re.MULTILINE,
)


def sem_sumario(texto: str) -> str:
    """Tira o sumário do negócio (o cabeçalho "Sumario de Negócio:" e o texto dele) da resposta do YFinance.

    Usado na cobertura do Consolidador: as perguntas do juiz saíam do sumário (ano de fundação, sede, nome
    antigo), que o relatório não precisa repetir. Texto sem o sumário volta igual.
    """
    return _SUMARIO.sub("", texto, count=1)


def carregar_fixture(caminho: Path) -> dict:
    """Lê a fixture em UTF-8 (a localidade desta máquina é cp1252). Sem o arquivo, pula o teste."""
    if not caminho.exists():
        pytest.skip("fixture ausente: gere com make eval-fixtures")
    return json.loads(caminho.read_text(encoding="utf-8"))


def mensagens(estado: dict) -> list[BaseMessage]:
    """Mensagens do state final, de volta a objetos do LangChain."""
    return messages_from_dict(estado["messages"])


def _texto(mensagem: BaseMessage) -> str:
    return mensagem.content if isinstance(mensagem.content, str) else mensagem.text


def _e_tarefa_investigador(mensagem: BaseMessage) -> bool:
    texto = _texto(mensagem).lower()
    return "investig" in texto or "anomalia" in texto


def _filtrar_mensagens_do_ramo(mensagens_anteriores: list[BaseMessage], agente: str) -> list[BaseMessage]:
    """Filtra mensagens anteriores para que cada ramo veja apenas a sua própria tarefa quando
    houver tarefas do Supervisor adjacentes (despacho em paralelo)."""
    indices_para_remover = set()
    for i in range(len(mensagens_anteriores) - 1):
        m1 = mensagens_anteriores[i]
        m2 = mensagens_anteriores[i + 1]
        if getattr(m1, "name", None) == "Supervisor" and getattr(m2, "name", None) == "Supervisor":
            # Par adjacente emitido no paralelo: m1 é Analyzer, m2 é Investigator
            m2_e_inv = _e_tarefa_investigador(m2) or not _e_tarefa_investigador(m1)
            idx_analista = i if m2_e_inv else (i + 1)
            idx_investigador = (i + 1) if m2_e_inv else i
            if agente == "Analyzer":
                indices_para_remover.add(idx_investigador)
            elif agente == "Investigator":
                indices_para_remover.add(idx_analista)
    return [m for i, m in enumerate(mensagens_anteriores) if i not in indices_para_remover]


def _indice_da_resposta(msgs: list[BaseMessage], agente: str, n: int) -> int | None:
    """Posição da n-ésima resposta do agente no histórico, ou None se ele não respondeu n vezes."""
    contagem = 0
    for i, m in enumerate(msgs):
        if m.name == agente:
            contagem += 1
            if contagem == n:
                return i
    return None


def resposta_do_agente(estado: dict, agente: str, n: int = 1) -> str | None:
    """Texto da n-ésima resposta do agente, ou None (fixture sem Investigator, por exemplo)."""
    msgs = mensagens(estado)
    indice = _indice_da_resposta(msgs, agente, n)
    return None if indice is None else _texto(msgs[indice])


def tarefa_do_supervisor(estado: dict, agente: str, n: int = 1) -> str | None:
    """Texto da última mensagem do Supervisor antes da n-ésima resposta do agente, ou None."""
    msgs = mensagens(estado)
    indice = _indice_da_resposta(msgs, agente, n)
    if indice is None:
        return None
    anteriores = _filtrar_mensagens_do_ramo(msgs[:indice], agente)
    return next((_texto(m) for m in reversed(anteriores) if m.name == "Supervisor"), None)


def _contexto_da_pesquisa(estado: dict, pesquisa: dict) -> list[str]:
    """O que o subgrafo de pesquisa do Investigator leu, e só isso: a tarefa do Supervisor, o histórico
    trimestral e um item por achado com texto ("pesquisa (<pergunta>): <texto>"). O pedido e a resposta
    do YFinance ficam de fora: o subgrafo não os recebe."""
    contexto = []
    tarefa = tarefa_do_supervisor(estado, "Investigator")
    if tarefa:
        contexto.append(f"Supervisor: {tarefa}")
    if pesquisa.get("historico"):
        contexto.append(f"buscar_historico_trimestral: {pesquisa['historico']}")
    contexto += [f"pesquisa ({a['pergunta']}): {a['texto']}" for a in pesquisa["achados"] if a["texto"].strip()]
    return contexto


def contexto_do_agente(estado: dict, agente: str, n: int = 1) -> list[str]:
    """O que o agente tinha em mãos na n-ésima passagem, um texto por item.

    Primeiro as saídas das tools daquela passagem ("<tool>: <conteúdo>"). Depois as mensagens
    anteriores à resposta cujo name está em NOMES_NO_CONTEXTO ("<name ou Usuario>: <texto>").
    Passagem sem tool (a busca falhou e o agente respondeu do histórico) devolve só o histórico permitido.

    O Investigator é o subgrafo de pesquisa, sem ToolMessage: o contexto dele é o de _contexto_da_pesquisa.
    """
    if agente == "Investigator":
        return _contexto_da_pesquisa(estado, estado["pesquisa"])
    passagem = next((p for p in estado["passagens"] if p["agente"] == agente and p["n"] == n), None)
    tools = passagem["tools"] if passagem else []
    contexto = [f"{t['nome']}: {t['conteudo']}" for t in tools]

    msgs = mensagens(estado)
    indice = _indice_da_resposta(msgs, agente, n)
    anteriores = msgs if indice is None else msgs[:indice]
    anteriores = _filtrar_mensagens_do_ramo(anteriores, agente)
    contexto += [f"{m.name or 'Usuario'}: {_texto(m)}" for m in anteriores if m.name in NOMES_NO_CONTEXTO]
    return contexto
