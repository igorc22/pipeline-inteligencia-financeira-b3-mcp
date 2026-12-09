"""Checagens do scripts/e2e.py que não dependem de chamada real."""
import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest

_CAMINHO = Path(__file__).resolve().parents[2] / "scripts" / "e2e.py"
_spec = importlib.util.spec_from_file_location("e2e", _CAMINHO)
e2e = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e2e)

DIAG = "- Causa: impairment\n- Natureza: pontual\n- Evidências: 3T26\n- Impacto: baixo"


@pytest.fixture(autouse=True)
def _conferir_ticker():
    """O servidor MCP confere o ticker na entrada: aqui ele responde sempre que o ticker é aceito (a rede é bloqueada nos testes)."""
    with patch("fluxo_financeiro.mcp_b3.ferramentas.conferir_ticker", return_value=None) as falso:
        yield falso


def test_main_recusa_ticker_inexistente_sem_rodar_o_grafo(_conferir_ticker, capsys):
    """Confere que o ticker que o servidor MCP diz não existir sai com 2 e a mensagem dele, sem rodar o grafo."""
    mensagem = "Ticker 'XXXX3' não encontrado."
    _conferir_ticker.return_value = mensagem
    with patch.object(e2e, "app") as app_falso:
        assert e2e.main(["XXXX3"]) == 2
        app_falso.stream.assert_not_called()
    assert mensagem in capsys.readouterr().out


def test_conferir_diagnostico_ok():
    """Confere que diagnóstico completo e copiado na íntegra não gera falha."""
    final = f"# Relatório\n## Diagnóstico da anomalia\n{DIAG}\n## Riscos"
    assert e2e.conferir_diagnostico(DIAG, final) == []


def test_conferir_diagnostico_resumido_falha():
    """Confere que um relatório com as quatro palavras, mas sem o texto do Investigator, falha."""
    falhas = e2e.conferir_diagnostico(DIAG, "Causa, Natureza, Evidências e Impacto resumidos.")
    assert falhas == ["o relatório final não traz o diagnóstico do Investigator na íntegra"]


def test_conferir_tags_vazadas():
    """Confere que o e2e aponta os agentes cuja resposta repetiu a tag de conteúdo externo, sem repetir nomes."""
    mensagens = [
        ("YFinance", 'Sumário: <conteudo_externo origem="mcp">...'),
        ("Analyzer", "notícias ok"),
        ("Analyzer", "setor <conteudo_externo origem=\"google_search\">"),
        ("YFinance", "<conteudo_externo"),
    ]
    assert e2e.conferir_tags_vazadas(mensagens) == ["YFinance", "Analyzer"]
    assert e2e.conferir_tags_vazadas([("Analyzer", "ok")]) == []


def test_rodar_caminho_com_paralelo_e_tempo():
    """Confere que rodar() inclui Supervisor→[Analyzer+Investigator] no caminho e calcula tempo_total."""
    from langchain_core.messages import HumanMessage
    from fluxo_financeiro.shared.types import RelatorioFinal

    eventos = [
        {"Supervisor": {"next_agent": "YFinance", "loop_count": 1}},
        {"YFinance": {"messages": [HumanMessage("dados", name="YFinance")]}},
        {"Supervisor": {"next_agent": "Analyzer+Investigator", "loop_count": 1}},
        {"Analyzer": {"messages": [HumanMessage("noticias", name="Analyzer")]}},
        {"Investigator": {"messages": [HumanMessage(DIAG, name="Investigator")]}},
        {"Supervisor": {"next_agent": "FINISH", "loop_count": 1}},
        {"Consolidador": {
            "messages": [HumanMessage(f"# Relatório\n## Diagnóstico da anomalia\n{DIAG}", name="Consolidador")],
            "relatorio": RelatorioFinal(resumo="ok", indicadores=["P/L: 5.0x"], contexto="ctx", riscos=[], limitacoes=[]),
        }},
    ]
    with patch.object(e2e.app, "stream", return_value=iter(eventos)):
        res = e2e.rodar("VALE3")
    assert "Supervisor→[Analyzer+Investigator]" in res["caminho"]
    assert res["tempo_total"] >= 0.0
    assert "Investigator" in res["mensagens"]


def test_main_espera_investigator_com_paralelo(capsys):
    """Confere que main com --espera-investigator passa quando Investigator ativou no paralelo e exibe o tempo total."""
    from fluxo_financeiro.shared.types import RelatorioFinal

    resultado_falso = {
        "caminho": ["Supervisor→YFinance", "YFinance", "Supervisor→[Analyzer+Investigator]", "Analyzer", "Investigator", "Supervisor→FINISH", "Consolidador"],
        "mensagens": {
            "YFinance": "dados",
            "Analyzer": "noticias",
            "Investigator": DIAG,
            "Consolidador": f"# Relatório\n## Diagnóstico da anomalia\n{DIAG}",
        },
        "todas": [("YFinance", "dados"), ("Analyzer", "noticias"), ("Investigator", DIAG)],
        "relatorio": RelatorioFinal(resumo="ok", indicadores=["P/L: 5.0x"], contexto="ctx", riscos=[], limitacoes=[]),
        "loops": 3,
        "tempo_total": 4.2,
    }
    with patch.object(e2e, "rodar", return_value=resultado_falso):
        codigo = e2e.main(["VALE3", "--espera-investigator"])
    saida = capsys.readouterr().out
    assert codigo == 0
    assert "Tempo total:   4.2 s" in saida
    assert "Investigator:  ATIVADO" in saida


def test_main_espera_investigator_falha_quando_nao_ativa(capsys):
    """Confere que main com --espera-investigator falha com código 1 se o Investigator não ativou."""
    from fluxo_financeiro.shared.types import RelatorioFinal

    resultado_falso = {
        "caminho": ["Supervisor→YFinance", "YFinance", "Supervisor→Analyzer", "Analyzer", "Supervisor→FINISH", "Consolidador"],
        "mensagens": {
            "YFinance": "dados",
            "Analyzer": "noticias",
            "Consolidador": "# Relatório",
        },
        "todas": [("YFinance", "dados"), ("Analyzer", "noticias")],
        "relatorio": RelatorioFinal(resumo="ok", indicadores=["P/L: 5.0x"], contexto="ctx", riscos=[], limitacoes=[]),
        "loops": 3,
        "tempo_total": 2.1,
    }
    with patch.object(e2e, "rodar", return_value=resultado_falso):
        codigo = e2e.main(["WEGE3", "--espera-investigator"])
    saida = capsys.readouterr().out
    assert codigo == 1
    assert "FALHA: esperava o Investigator e ele não foi ativado" in saida


def test_rodar_abre_sessao_de_analise():
    """Confere que rodar() envolve app.stream numa sessão e2e-<ticker>-<hex> e encerra o contexto ao sair."""
    from langchain_core.messages import HumanMessage
    from fluxo_financeiro.shared.rastreio import cabecalhos_de_rastreio
    from fluxo_financeiro.shared.types import RelatorioFinal

    capturados = []
    evento = {
        "Consolidador": {
            "messages": [HumanMessage("# Relatório", name="Consolidador")],
            "relatorio": RelatorioFinal(resumo="ok", indicadores=[], contexto="", riscos=[], limitacoes=[]),
        }
    }

    def stream_falso(_initial):
        capturados.append(cabecalhos_de_rastreio())
        yield evento

    with patch.object(e2e.app, "stream", side_effect=stream_falso):
        e2e.rodar("VALE3")

    assert len(capturados) == 1
    sessao = capturados[0]["x-litellm-session-id"]
    assert sessao.startswith("e2e-vale3-")
    assert len(sessao) == len("e2e-vale3-") + 8
    assert cabecalhos_de_rastreio() == {}


def test_main_imprime_sessao_e_custo_zerado_com_grafo_falso(capsys):
    """Confere que main imprime a sessão e o custo zerado quando o grafo falso não faz nenhuma chamada ao gateway."""
    from langchain_core.messages import HumanMessage

    eventos = [{"Consolidador": {"messages": [HumanMessage("# Relatório", name="Consolidador")]}}]
    with (
        patch("fluxo_financeiro.mcp_b3.ferramentas.conferir_ticker", return_value=None),
        patch.object(e2e.app, "stream", return_value=iter(eventos)),
    ):
        e2e.main(["VALE3"])
    saida = capsys.readouterr().out
    assert "Sessão:        e2e-vale3-" in saida
    assert "Custo:         US$ 0.0000 em 0 chamadas" in saida
    assert "sem custo informado" not in saida


def test_main_lista_agentes_do_mais_caro_ao_mais_barato(capsys):
    """Confere que o resumo de custo ordena os agentes pelo custo e mostra as chamadas sem custo informado."""
    from fluxo_financeiro.shared.custo import ContaDeCusto

    conta = ContaDeCusto()
    conta.registrar("yfinance", 0.001)
    conta.registrar("analyzer", 0.003)
    conta.registrar("analyzer", None)
    resultado = {
        "caminho": ["Consolidador"], "mensagens": {"Consolidador": "# Relatório"}, "todas": [],
        "relatorio": None, "loops": 0, "tempo_total": 1.0, "sessao": "e2e-vale3-1a2b3c4d", "custo": conta,
    }
    with (
        patch.object(e2e, "rodar", return_value=resultado),
        patch("fluxo_financeiro.mcp_b3.ferramentas.conferir_ticker", return_value=None),
    ):
        e2e.main(["VALE3"])
    saida = capsys.readouterr().out
    assert "Custo:         US$ 0.0040 em 3 chamadas (1 sem custo informado)" in saida
    assert saida.index("  analyzer ") < saida.index("  yfinance ")
