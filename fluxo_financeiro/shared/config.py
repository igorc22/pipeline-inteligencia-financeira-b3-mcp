import os
from typing import Optional

from dotenv import load_dotenv

load_dotenv()


def flag_ligada(valor: Optional[str]) -> bool:
    """Lê uma feature flag do .env: 1, true, sim, yes ou on (sem diferenciar maiúsculas) ligam."""
    return (valor or "").strip().lower() in ("1", "true", "sim", "yes", "on")


# Gateway LiteLLM (modelo e MCP B3). URL sem barra final, para montar /v1 e /mcp/ sem duplicar.
LITELLM_BASE_URL = os.getenv("LITELLM_BASE_URL", "http://localhost:4000").rstrip("/")
# Chave virtual do gateway. Vazia conta como ausente, e shared/llm.py usa um placeholder.
LITELLM_API_KEY = os.getenv("LITELLM_API_KEY") or None
# Alias do modelo no gateway: o nome que o LiteLLM conhece, não o nome do modelo no provedor.
LLM_ALIAS = os.getenv("LLM_ALIAS", "gemini-flash")
SANITIZACAO_MODELO = os.getenv("SANITIZACAO_MODELO", LLM_ALIAS)
# Como a saída estruturada é pedida ao modelo: function_calling (padrão) ou json_schema.
LLM_METODO_SAIDA = os.getenv("LLM_METODO_SAIDA", "function_calling")
# Prefixo que o gateway põe no nome das tools do MCP (ex: b3_finance-buscar_dados_acao_b3).
MCP_PREFIXO = os.getenv("MCP_PREFIXO", "b3_finance-")
MCP_TIMEOUT = float(os.getenv("MCP_TIMEOUT", "60"))

# Sanitização por IA: liga só a chamada extra ao LLM; as tags XML e a validação do ticker ficam sempre ligadas.
SANITIZACAO_ATIVA = flag_ligada(os.getenv("SANITIZACAO_ATIVA"))

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
