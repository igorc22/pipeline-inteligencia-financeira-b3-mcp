"""Juiz dos evals: um modelo do gateway LiteLLM, pelo alias, no contrato DeepEvalBaseLLM da deepeval.

A deepeval traz classes para endpoint compatível com a OpenAI (LocalModel, OpenAIModel e
DeepEvalOpenAICompatibleModel), mas todas mandam `temperature` em cada chamada, com 0.0 por padrão.
O projeto não manda temperatura (o Gemini 3 pede o padrão do modelo), e a LiteLLMModel depende do
pacote `litellm`, que o projeto não instala. Por isso o juiz é esta subclasse, com o mesmo ChatOpenAI
e a mesma saída estruturada dos agentes.

A deepeval só é importada dentro de criar_juiz: nenhum módulo de tests/evals pode importá-la no topo.
"""
from langchain_openai import ChatOpenAI


def criar_juiz(modelo: str):
    """Juiz para as métricas da deepeval, pelo alias `modelo` do gateway. Criar não faz chamada."""
    from deepeval.models import DeepEvalBaseLLM

    from fluxo_financeiro.shared.config import LITELLM_API_KEY, LITELLM_BASE_URL
    from fluxo_financeiro.shared.llm import CHAVE_AUSENTE, saida_estruturada

    class JuizDoGateway(DeepEvalBaseLLM):
        """Responde ao juiz pelo gateway. Sem schema devolve texto; com schema devolve a instância do schema.

        A deepeval trata uma resposta que não é DeepEvalBaseLLM nativo como o valor final: sem tupla de custo.
        """

        def __init__(self, alias: str):
            self._alias = alias
            super().__init__(alias)

        def load_model(self):
            # max_retries=0: o gateway é dono do retry do modelo, como em shared/llm.py.
            return ChatOpenAI(
                model=self._alias,
                base_url=f"{LITELLM_BASE_URL}/v1",
                api_key=LITELLM_API_KEY or CHAVE_AUSENTE,
                max_retries=0,
                temperature=None,
            )

        def generate(self, prompt: str, schema=None):
            if schema is None:
                return self.model.invoke(prompt).content
            return saida_estruturada(self.model, schema).invoke(prompt)

        async def a_generate(self, prompt: str, schema=None):
            if schema is None:
                return (await self.model.ainvoke(prompt)).content
            return await saida_estruturada(self.model, schema).ainvoke(prompt)

        def get_model_name(self) -> str:
            return self._alias

    return JuizDoGateway(modelo)
