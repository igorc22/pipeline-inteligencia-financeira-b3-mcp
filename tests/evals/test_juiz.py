"""Testes offline do juiz dos evals: o alias, a temperatura que não é enviada e as duas saídas (texto e schema).

Offline: o ChatOpenAI e a saída estruturada são falsos, então nenhuma chamada sai para o gateway. A deepeval
é importada dentro das funções, como manda o módulo de regras das evals.
"""
from unittest.mock import AsyncMock, MagicMock, patch

from pydantic import BaseModel

# Importado na coleta, como os outros módulos de teste: o ChatOpenAI dos agentes faz uma sonda de socket
# ao ser criado, e a primeira importação do pacote durante um teste cairia no bloqueio de rede.
import fluxo_financeiro.shared.llm  # noqa: F401
from tests.evals.juiz import criar_juiz


class Veredito(BaseModel):
    veredito: str


def _executa(corrotina):
    """Roda a corrotina sem event loop: o loop do asyncio abre um socketpair no Windows, e a rede está bloqueada.

    O AsyncMock não espera nada, então a corrotina termina no primeiro passo e o valor sai do StopIteration.
    """
    try:
        corrotina.send(None)
    except StopIteration as parada:
        return parada.value
    raise AssertionError("a corrotina esperou algo que um mock não deveria esperar")


def test_juiz_pede_o_alias_sem_temperatura_e_sem_retry_do_cliente():
    """Confere que o juiz chama o gateway pelo alias, sem enviar temperatura e com max_retries=0 (o gateway faz o retry)."""
    with patch("tests.evals.juiz.ChatOpenAI") as chat:
        juiz = criar_juiz("gemini-pro")

    kwargs = chat.call_args.kwargs
    assert kwargs["model"] == "gemini-pro"
    assert kwargs["base_url"].endswith("/v1")
    assert kwargs["temperature"] is None
    assert kwargs["max_retries"] == 0
    assert juiz.get_model_name() == "gemini-pro"


def test_juiz_sem_schema_devolve_o_texto_da_resposta():
    """Confere que, sem schema, o juiz devolve o texto da resposta, que a deepeval lê como JSON quando precisa."""
    with patch("tests.evals.juiz.ChatOpenAI") as chat:
        chat.return_value.invoke.return_value = MagicMock(content='{"veredito": "sim"}')
        juiz = criar_juiz("gemini-pro")

    assert juiz.generate("pergunta") == '{"veredito": "sim"}'


def test_juiz_com_schema_passa_pela_saida_estruturada():
    """Confere que, com schema, o juiz pede a saída estruturada do projeto e devolve a instância do schema."""
    with patch("tests.evals.juiz.ChatOpenAI") as chat, \
         patch("fluxo_financeiro.shared.llm.saida_estruturada") as estruturada:
        estruturada.return_value.invoke.return_value = Veredito(veredito="sim")
        juiz = criar_juiz("gemini-pro")
        resultado = juiz.generate("pergunta", schema=Veredito)

    estruturada.assert_called_once_with(chat.return_value, Veredito)
    assert resultado == Veredito(veredito="sim")


def test_a_generate_com_schema_usa_ainvoke():
    """Confere que a versão assíncrona, que as métricas usam por padrão, espera o ainvoke da saída estruturada."""
    with patch("tests.evals.juiz.ChatOpenAI"), \
         patch("fluxo_financeiro.shared.llm.saida_estruturada") as estruturada:
        estruturada.return_value.ainvoke = AsyncMock(return_value=Veredito(veredito="nao"))
        juiz = criar_juiz("gemini-pro")
        resultado = _executa(juiz.a_generate("pergunta", schema=Veredito))

    assert resultado == Veredito(veredito="nao")


def test_juiz_nao_e_nativo_para_a_deepeval():
    """Confere que a deepeval trata o juiz como modelo não nativo: a resposta vale como veio, sem tupla de custo."""
    from deepeval.metrics.utils.models import is_native_model

    with patch("tests.evals.juiz.ChatOpenAI"):
        juiz = criar_juiz("gemini-pro")

    assert not is_native_model(juiz)
