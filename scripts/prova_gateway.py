"""Provas do gateway LiteLLM: chamadas REAIS ao modelo pelo alias, sem o grafo (gasta créditos do gateway).

Uso, com o gateway no ar e LITELLM_API_KEY no .env:
    uv run python scripts/prova_gateway.py

Cada prova imprime `OK` ou `FALHOU: <motivo>`. O script sai com 1 se alguma falhar.
  1. texto: criar_llm().invoke(...) devolve resposta com conteúdo
  2. saída estruturada: saida_estruturada(criar_llm(), RouteDecision) com o método de LLM_METODO_SAIDA
  3. a mesma saída estruturada com LLM_METODO_SAIDA=json_schema, num processo filho

A prova 3 roda em processo filho porque o método é lido na importação (shared/config.py): trocar a
variável dentro deste processo não teria efeito.

Este arquivo não roda nos testes: serve para a conferência conjunta com o gateway no ar.
"""
import os
import subprocess
import sys

from langchain_core.messages import HumanMessage, SystemMessage

from fluxo_financeiro.shared.llm import criar_llm, saida_estruturada
from fluxo_financeiro.shared.types import RouteDecision

FLAG_SO_SAIDA = "--so-saida"
PEDIDO_ROTEAMENTO = [
    SystemMessage(content="Você escolhe o próximo agente de uma análise de ação da B3. Responda no formato pedido."),
    HumanMessage(content="Analise a VALE3. Ainda não há dados de mercado no histórico. Qual agente deve rodar?"),
]


def _motivo(erro: Exception) -> str:
    """Primeira linha do erro, com o tipo: o erro do gateway pode trazer um JSON longo."""
    primeira = next((linha.strip() for linha in str(erro).splitlines() if linha.strip()), "")
    return f"{type(erro).__name__}: {primeira[:300]}"


def prova_texto() -> str:
    """Confere que o alias responde a um pedido de texto simples."""
    resposta = criar_llm().invoke("Responda apenas: ok")
    if not str(resposta.content).strip():
        return "FALHOU: resposta vazia do gateway"
    if "ok" not in str(resposta.content).lower():
        return f"FALHOU: resposta inesperada: {str(resposta.content)[:120]!r}"
    return "OK"


def prova_saida_estruturada() -> str:
    """Confere que a saída estruturada volta como RouteDecision, pelo método configurado."""
    decisao = saida_estruturada(criar_llm(), RouteDecision).invoke(PEDIDO_ROTEAMENTO)
    if not isinstance(decisao, RouteDecision):
        return f"FALHOU: veio {type(decisao).__name__}, esperado RouteDecision"
    return f"OK (next_agent={decisao.next_agent})"


def _executar(nome: str, prova) -> bool:
    """Roda uma prova, imprime a linha dela e diz se passou. Erro vira FALHOU, não quebra as outras."""
    try:
        resultado = prova()
    except Exception as e:
        resultado = f"FALHOU: {_motivo(e)}"
    print(f"{nome}: {resultado}")
    return resultado.startswith("OK")


def prova_saida_json_schema_em_filho() -> bool:
    """Roda só a prova 2 num processo filho com LLM_METODO_SAIDA=json_schema e repassa a linha dele."""
    # O pai lê a saída como UTF-8; no Windows o filho escreveria em cp1252 e o pai quebraria no acento.
    ambiente = {**os.environ, "LLM_METODO_SAIDA": "json_schema", "PYTHONIOENCODING": "utf-8"}
    filho = subprocess.run(
        [sys.executable, os.path.abspath(__file__), FLAG_SO_SAIDA],
        env=ambiente, capture_output=True, text=True, encoding="utf-8",
    )
    saida = (filho.stdout or "").strip() or f"FALHOU: processo filho saiu com {filho.returncode}"
    print(f"3. saída estruturada (json_schema): {saida.splitlines()[-1] if saida else ''}")
    return filho.returncode == 0 and "OK" in saida


def main() -> int:
    if FLAG_SO_SAIDA in sys.argv:
        # Modo do processo filho da prova 3: uma linha, código 0 só se passar.
        return 0 if _executar("saída estruturada", prova_saida_estruturada) else 1

    ok_texto = _executar("1. texto", prova_texto)
    ok_saida = _executar("2. saída estruturada", prova_saida_estruturada)
    ok_json_schema = prova_saida_json_schema_em_filho()
    return 0 if (ok_texto and ok_saida and ok_json_schema) else 1


if __name__ == "__main__":
    sys.exit(main())
