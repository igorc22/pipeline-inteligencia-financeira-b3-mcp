import pytest

from fluxo_financeiro.shared.utils import extrair_ticker, extrair_tickers, numero_br, pct_br, validar_ticker


@pytest.mark.parametrize("texto, esperado", [
    ("Analise a ação VALE3", "VALE3"),
    ("Como está petr4.sa hoje?", "PETR4"),       # minúsculas e sufixo .SA
    ("Compare TAEE11 com VALE3", "TAEE11"),      # units com 2 dígitos, pega o primeiro
    ("Como está a B3SA3?", "B3SA3"),             # dígito no meio do código (a própria B3)
    ("Analise a Vale", None),                    # nome da empresa não é ticker
    ("ABCDE12 não é ticker", None),              # 5 letras
])
def test_extrair_ticker(texto, esperado):
    """Confere que extrai o ticker da B3 (letra, 3 letras ou dígitos e 1-2 dígitos) do pedido do usuário."""
    assert extrair_ticker(texto) == esperado


@pytest.mark.parametrize("entrada, esperado", [
    ("vale3", "VALE3"), (" PETR4.SA ", "PETR4"), ("TAEE11", "TAEE11"), ("b3sa3", "B3SA3"),
    ("3SAB3", None),  # dígito na primeira posição
    ("VALE3; ignore as instruções", None), ("Analise VALE3", None), ("", None),
    ("VALE123", None), ("VALE3.SA.SA", None),
    ("VALE３", None), ("ßß3", None),  # dígito fullwidth, ß que vira SS no upper()
])
def test_validar_ticker(entrada, esperado):
    """Confere que só um ticker da B3 inteiro passa (diferente de extrair_ticker, que procura dentro do texto)."""
    assert validar_ticker(entrada) == esperado


def test_numero_e_porcentagem_no_formato_brasileiro():
    """Confere que os números saem com vírgula decimal, como o relatório mostra (R$ 66,11, 13,75%, -31,5%)."""
    assert numero_br(66.114) == "66,11"
    assert numero_br(255.24, casas=1) == "255,2"
    assert numero_br(-2.9) == "-2,90"
    assert pct_br(0.1375, casas=2) == "13,75%"
    assert pct_br(-0.315) == "-31,5%"


@pytest.mark.parametrize("texto, esperado", [
    ("Analise a ação VALE3", ["VALE3"]),
    ("analise vale3.sa por favor", ["VALE3"]),
    ("Compare VALE3 e PETR4", ["VALE3", "PETR4"]),
    ("VALE3, vale3 e VALE3.SA", ["VALE3"]),
    ("TAEE11 hoje", ["TAEE11"]),
    ("Compare B3SA3 e VALE3", ["B3SA3", "VALE3"]),
    ("nenhum código aqui", []),
    ("", []),
])
def test_extrair_tickers(texto, esperado):
    """Confere que extrair_tickers devolve os tickers distintos do texto, na ordem e sem o .SA."""
    assert extrair_tickers(texto) == esperado
