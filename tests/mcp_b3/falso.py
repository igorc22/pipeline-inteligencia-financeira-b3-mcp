"""Cliente do MCP falso para os testes: a mesma interface de ClienteMCP, sem rede.

Cada resposta da tabela pode ser um valor pronto, uma exceção (que é levantada) ou uma função (que
recebe os argumentos). Ferramenta fora da tabela levanta AssertionError, para o teste perceber a
chamada que não estava prevista. Todo resultado passa por registrar_avisos_do_resultado, como no
cliente real, então os testes dos nós veem as limitações de fonte parcial do mesmo jeito.
"""
from typing import Any, Optional

from fluxo_financeiro.mcp_b3.cliente import registrar_avisos_do_resultado


class ClienteMCPFalso:
    """Substitui ClienteMCP nos testes e guarda as chamadas feitas em `chamadas`."""

    def __init__(self, respostas: dict[str, Any]):
        self.respostas = respostas
        self.chamadas: list[tuple[str, dict]] = []

    def chamar(self, ferramenta: str, argumentos: Optional[dict] = None) -> Any:
        """Devolve a resposta prevista para `ferramenta`, registrando a chamada antes de qualquer falha."""
        argumentos = argumentos or {}
        self.chamadas.append((ferramenta, argumentos))
        if ferramenta not in self.respostas:
            raise AssertionError(f"ferramenta sem resposta prevista no falso: {ferramenta}")
        resposta = self.respostas[ferramenta]
        if isinstance(resposta, Exception):
            raise resposta
        if callable(resposta):
            resposta = resposta(argumentos)
        registrar_avisos_do_resultado(resposta)
        return resposta
