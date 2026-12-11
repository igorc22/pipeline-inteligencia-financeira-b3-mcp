# Pipeline de Inteligência Financeira B3 (clone sobre MCP e LiteLLM)

Agente A2A que analisa uma ação da B3 a partir do código do ticker, como VALE3 ou WEGE3, e devolve um relatório em markdown e o mesmo relatório em JSON. Não há tela, CLI nem API própria: a entrada é o protocolo A2A. Os dados de mercado, as notícias, a busca na web e o modelo de linguagem saem todos pelo gateway LiteLLM, que repassa os dados ao servidor MCP B3.

Este repositório é um clone do pipeline original, copiado da branch `main`. O grafo, os agentes, o Supervisor e o servidor A2A são os mesmos. Mudaram duas coisas: a origem dos dados, que agora é só o MCP B3, e a origem do modelo, que é o gateway LiteLLM pelo alias. Nenhum módulo daqui chama Brapi, yfinance, Tavily, NewsAPI, Gemini ou Banco Central diretamente.

Estado em 19/11/2026: o código e os 436 testes unitários estão prontos, e o caminho completo foi conferido contra o gateway e o MCP reais. O `make prova-gateway` passa nos três itens. O `make e2e TICKER=VALE3` percorre o grafo em 65 s e aciona o Investigator pelo guard `queda_lucro`; o `make e2e-anomalia` (VALE3) leva 48 s, e o `make e2e-estavel` (WEGE3, sem Investigator) leva 62 s. Uma análise da VALE3 pedida por `/a2a/pipeline-b3-mcp` também terminou. Ainda faltam as fixtures dos evals e o alias `gemini-pro` na chave virtual.

![Arquitetura do clone: o chamador A2A entra pelo gateway LiteLLM, o servidor A2A roda o grafo (Coordenador, YFinance, Analyzer, Investigator e Consolidador), e modelo e MCP B3 saem só pelo gateway](docs/img/arquitetura.png)

## O que o agente faz

Um Supervisor decide a ordem do trabalho. O LLM só é chamado quando a decisão pede julgamento; as transições óbvias são regras em código.

- O nó `YFinance` coleta os dados pelo MCP B3: cotação, múltiplos, histórico recente, perfil, risco, Piotroski, indicadores econômicos e sinais de anomalia. O nome do nó ficou porque o Supervisor e os evals o usam como contrato, mas a fonte é o MCP.
- O `Analyzer` busca notícias da empresa e o contexto do setor numa passagem só, pela tool `search_financial_news`.
- O `Investigator` roda quando há sinal de anomalia, ou quando o LLM julga que a empresa merece investigação. É um subgrafo com caminho fixo: lê o histórico trimestral, escreve até 3 perguntas sobre a causa, busca cada uma com `search_web` em paralelo e passa o diagnóstico por um crítico, que pode pedir até 2 voltas.
- O `Consolidador` fecha toda análise com o relatório. Ele não recomenda compra nem venda.

Os guards do Supervisor disparam o Investigator só para três tipos de sinal: prejuízo, queda de lucro e Piotroski fraco. O MCP pode detectar mais tipos, mas o pipeline ignora os extras.

## Como o gateway é o único caminho

Há duas portas de saída, e as duas passam pelo gateway:

- O LLM vem de `criar_llm()` em `fluxo_financeiro/shared/llm.py`, um `ChatOpenAI` apontado para `{LITELLM_BASE_URL}/v1` e pelo alias `LLM_ALIAS` (padrão `gemini-flash`). O cliente usa `max_retries=0`, porque o gateway já repete erros transitórios do provedor.
- Os dados vêm de `ClienteMCP` em `fluxo_financeiro/mcp_b3/cliente.py`, que fala com `{LITELLM_BASE_URL}/mcp/` com o cabeçalho `Authorization: Bearer` e prefixa cada tool com `MCP_PREFIXO` (padrão `b3_finance-`).

Dentro do pacote, ticker, dado de mercado, notícia e busca só entram pela camada `mcp_b3/`. A conferência do ticker na entrada também passa por ela (`conferir_ticker`, que chama `get_company_profile`).

Quando uma fonte opcional falha, a análise segue e o aviso vai para a seção de limitações do relatório. Quando falha uma fonte obrigatória, como a cotação, a tool devolve um texto de erro e o agente decide o que fazer com ele.

## Tools do MCP usadas

| Tool no servidor | Quem usa |
|---|---|
| `get_stock_quote`, `get_fundamental_data`, `get_historical_prices`, `get_company_profile` | Coleta de dados (`buscar_dados_acao_b3`) e conferência do ticker |
| `get_risk_metrics`, `get_piotroski_score` | Tools `calcular_metricas_risco` e `calcular_piotroski_score` |
| `get_economic_indicators` | Bloco de SELIC, CDI e IPCA de 12 meses, buscado em código a cada análise |
| `detect_stock_anomalies` | Sinais de anomalia, calculados em código pelo nó `YFinance` |
| `get_quarterly_history` | Histórico trimestral do Investigator |
| `search_financial_news` | Notícias do Analyzer |
| `search_web` | Perguntas do subgrafo do Investigator |

## Registro no gateway

O agente só funciona pelo gateway com quatro itens configurados nele. Este projeto não altera o repositório do gateway, e no ambiente de desenvolvimento os quatro já existem.

1. Uma chave virtual para este agente, criada na UI do LiteLLM (`/ui`, aba Virtual Keys) ou por `POST /key/generate`, com acesso aos aliases `gemini-flash` e `gemini-pro` e às tools do MCP B3. O valor vai em `LITELLM_API_KEY`.
2. O servidor MCP B3 cadastrado com o alias `b3_finance`, que gera o prefixo `b3_finance-` nos nomes das tools. O servidor precisa ser a versão com `get_company_profile` e `search_web`, da branch `feat/perfil-e-busca` do repositório do MCP, e as duas tools têm de constar em `allowed_tools`.
3. O agente A2A cadastrado na aba Agents com o nome `pipeline-b3-mcp`, apontando para `http://pipeline-b3-mcp:10001`. Esse é o apelido do serviço `a2a` na rede `agentes-net`, definido no `docker-compose.yml` deste projeto. O nome `pipeline-b3` já pertence ao agente do pipeline original.
4. O apelido `pipeline-b3-mcp` em `user_url_allowed_hosts`, no `config.yaml` do gateway, ao lado de `pipeline-b3`. Sem essa linha, o gateway recusa a URL de rede interna.

O agente recebe chamadas em `http://localhost:4000/a2a/pipeline-b3-mcp`, com a chave virtual de quem chama. Um `Analise VALE3` por esse caminho terminou em `TASK_STATE_COMPLETED` em 27,7 s e em 32,4 s, e um ticker inexistente (`ZZZZ9`) voltou como `TASK_STATE_REJECTED`.

![Aba Agents do LiteLLM com o agente pipeline-b3-mcp ativo](docs/img/litellm-agentes.jpg)

## Como rodar

```bash
uv sync
cp .env.example .env     # preencha LITELLM_API_KEY
make test                # testes com a rede bloqueada, sem gastar créditos
make prova-gateway       # chamadas reais ao alias pelo gateway, com o gateway no ar
make e2e TICKER=VALE3    # análise real pelo gateway e pelo MCP, gasta créditos
make a2a                 # servidor A2A local em http://localhost:10001
```

No Windows, o `make` se instala com `winget install ezwinports.make`. Sem ele, os comandos dos alvos são os mesmos que estão no `Makefile`.

### Com Docker

A rede `agentes-net` é criada uma vez, fora do compose, porque outros projetos também entram nela:

```bash
docker network create agentes-net
make docker-a2a          # docker compose up --build -d, servidor em http://localhost:10002
make docker-a2a-logs     # acompanha o log
make docker-down         # para e remove o container
```

No container, o `docker-compose.yml` troca `LITELLM_BASE_URL` por `http://litellm:4000`, então o `.env` local pode continuar com `localhost`. A imagem tem dois estágios: o `uv` monta o `.venv` e só o `.venv`, `fluxo_financeiro/` e `servidor_a2a/` vão para a imagem final. O `.env` é lido na hora de subir e nunca entra na imagem.

### Pedido de exemplo

O servidor fala o protocolo A2A 1.0, com JSON-RPC na raiz. Este pedido vai direto ao servidor local e gasta créditos:

```bash
curl -s -X POST http://localhost:10001/ -H "Content-Type: application/json" -H "A2A-Version: 1.0" -d '{"jsonrpc":"2.0","id":"1","method":"SendMessage","params":{"message":{"role":"ROLE_USER","messageId":"m1","parts":[{"text":"Analise WEGE3"}]}}}'
```

A resposta é uma tarefa. Uma análise que termina traz `TASK_STATE_COMPLETED` e um artefato chamado `relatorio`, com a parte de texto em markdown e, quando o Consolidador gerou o relatório estruturado, uma parte de dados com `ticker` e `relatorio` em JSON. Se o LLM do Consolidador falha, sobra só o markdown. Um ticker que o servidor MCP não conhece, ou uma mensagem com dois tickers, volta com `TASK_STATE_REJECTED` e o motivo, antes de o grafo rodar. Durante a análise, o servidor manda uma mensagem a cada nó concluído, exceto o Supervisor, que passa várias vezes.

## Variáveis de ambiente

| Variável | Padrão | Para quê |
|---|---|---|
| `LITELLM_BASE_URL` | `http://localhost:4000` | Endereço do gateway (o compose troca por `http://litellm:4000`) |
| `LITELLM_API_KEY` | vazio | Chave virtual do agente. Sem ela, a primeira chamada ao gateway falha |
| `LLM_ALIAS` | `gemini-flash` | Alias do modelo dos agentes no gateway |
| `LLM_METODO_SAIDA` | `function_calling` | Método da saída estruturada: `function_calling` ou `json_schema` |
| `MCP_PREFIXO` | `b3_finance-` | Prefixo que o gateway põe no nome das tools do MCP |
| `MCP_TIMEOUT` | `60` | Segundos de espera de cada chamada ao MCP |
| `SANITIZACAO_ATIVA` | desligada | Liga o classificador de injeção no texto das buscas, com uma chamada extra ao modelo por busca |
| `SANITIZACAO_MODELO` | igual a `LLM_ALIAS` | Alias do classificador |
| `EVAL_MODELO` | `gemini-pro` | Alias do juiz dos evals |
| `A2A_URL_PUBLICA` | `http://pipeline-b3-mcp:10001/` | Endereço que o Agent Card anuncia |
| `LOG_LEVEL` | `INFO` | Nível do log do pacote |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_AGENT_ID`, `LANGSMITH_AGENT_ENVIRONMENT` | desligadas | Tracing no LangSmith. O agente se identifica por `LANGSMITH_AGENT_ID` (sugerido: `pipeline-b3-mcp`), nunca junto com `LANGSMITH_PROJECT` |

## Testes e evals

`make test` roda a suíte unitária com tudo mockado. A rede fica bloqueada pelo `pytest-socket`, então um mock esquecido reprova o teste em vez de chamar um serviço pago. São 436 testes (mais 7 de evals, fora da suíte padrão), e a execução leva cerca de 25 segundos.

O e2e (`make e2e`, `make e2e-anomalia`, `make e2e-estavel`) roda o grafo de verdade e falha se o caminho sair do esperado. Os evals (`make eval`, `make eval-vale3`, `make eval-wege3`, `make eval-todos`) medem o texto dos agentes com um LLM-juiz e custam dinheiro. As fixtures em `tests/evals/fixtures/` são do pipeline original, com dados que vinham da Brapi e do yfinance. Elas não servem para medir o clone: `make eval-fixtures` as regera a partir do MCP quando a conferência estiver feita.

## Chamadas no gateway

Tudo o que o agente faz passa pelo LiteLLM, então a aba Logs da UI (`/ui`) mostra cada chamada. Cada linha é uma chamada LLM (`gemini/gemini-3.5-flash-lite`) ou MCP (`b3_finance-*` e `list_tools`), com a chave virtual do agente, o time, a duração, os tokens e o custo.

![Aba Logs do LiteLLM com as chamadas do agente, LLM e MCP, em ordem de horário](docs/img/litellm-logs.jpg)

O GIF abaixo filma uma análise da VALE3 pedida por `/a2a/pipeline-b3-mcp` e a lista enchendo enquanto o grafo roda, em cerca de 30 s.

![GIF da aba Logs do LiteLLM recebendo as chamadas de um e2e da VALE3](docs/img/litellm-logs-ao-vivo.gif)

O detalhe de uma chamada traz modelo, provedor, tokens (3.905, sendo 3.076 do prompt e 829 da resposta), duração de 2,49 s e custo de US$ 0,0030.

![Detalhe de uma chamada LLM no LiteLLM com tokens, duração e custo](docs/img/litellm-detalhe-chamada.jpg)

Com `store_prompts_in_spend_logs` ligado no gateway, o detalhe de uma chamada mostra também o prompt e a resposta. Isso engorda o banco, porque cada chamada guarda notícia da web e dado de mercado, então só vale ligar para depurar.

## Logs agrupados por análise e por agente

Cada análise abre uma sessão no gateway, e cada chamada leva o nome do agente que a fez. O `shared/rastreio.py` guarda os dois em `ContextVar`, e o cliente de LLM (um hook do `httpx`) e o `ClienteMCP` mandam `x-litellm-session-id` e `x-litellm-tags` a cada requisição. A sessão no A2A é o `x-litellm-trace-id` que o gateway manda na chamada, ou o id da tarefa quando esse cabeçalho não vem, e no `make e2e` é `e2e-<ticker>-<8 caracteres>`. Usar o trace id do gateway põe as chamadas internas no mesmo grupo da chamada que as originou. O `scripts/gerar_fixture_eval.py` abre a sua própria sessão, `fixture-<ticker>-<hex>`. Os tags são `supervisor`, `yfinance`, `analyzer`, `investigator`, `consolidador` e `sanitizador`.

Na aba Logs, a sessão vira uma linha só, com o total de requisições, o custo e a duração. O GIF filma um `make e2e-anomalia` da VALE3 e a linha crescendo de 13 para 37 requisições.

![GIF da aba Logs do LiteLLM com a linha da sessão e2e-vale3 crescendo de 13 para 37 requisições durante a análise](docs/img/litellm-logs-sessao-e2e.gif)

A sessão `e2e-vale3-986e678d` terminou com 37 requisições, US$ 0,0155 e 62,9 s no total. Por tag, o banco mostra:

| Tag | Chamadas de LLM | Chamadas de tool |
|---|---|---|
| `yfinance` | 4 | 8 |
| `analyzer` | 2 | 1 |
| `investigator` | 3 | 4 |
| `supervisor` | 1 | 0 |
| `consolidador` | 1 | 0 |

![Aba Logs do LiteLLM com a sessão e2e-vale3 numa linha só, com 37 requisições, o custo e a duração totais](docs/img/litellm-sessao.jpg)

Clicar na linha abre a sessão, com a lista de todas as chamadas e o detalhe de cada uma, inclusive o tag.

![Visão da sessão no LiteLLM: 37 requisições (11 de LLM e 26 de MCP), a lista de chamadas e o detalhe de uma chamada do Consolidador](docs/img/litellm-sessao-detalhe.jpg)

O tag não tem filtro na aba Logs (os filtros são Team, Key Alias, Session ID, Model e afins). Ele aparece na coluna Tags da lista, que mostra só o primeiro, e no detalhe da chamada, que mostra todos. O custo por agente fica em Usage, no seletor Tag Usage, na tabela Spend Per Tag.

![Tela Usage do LiteLLM em Tag Usage, com a tabela Spend Per Tag: yfinance, investigator, analyzer, consolidador e supervisor, com gasto, requisições e tokens de cada um](docs/img/litellm-gasto-por-tag.jpg)

Duas coisas ficam de fora do agrupamento. As 13 linhas `list_tools` entram na sessão, mas sem tag. E no `make e2e` a conferência do ticker (`get_company_profile` e o `list_tools` dela) roda antes de a sessão abrir e aparece como duas linhas soltas. No A2A a sessão abre antes da conferência.

## Custo e metadados por análise

O `shared/custo.py` soma o custo de uma análise sem consultar o banco do gateway. O hook de resposta do cliente de LLM lê o cabeçalho `x-litellm-response-cost` de cada resposta e o `contar_custo()` acumula chamadas e valor por agente. O `make e2e` imprime no resumo uma linha `Sessão:` com o id da sessão e uma linha `Custo:` com o total e a divisão por agente. Uma resposta sem o cabeçalho, ou com valor que não é número, conta como chamada sem custo e entra no resumo como tal.

Cada chamada manda também o cabeçalho `x-litellm-spend-logs-metadata`, que o `metadados_de_analise()` monta no `shared/rastreio.py`. Os campos são três:

- `ticker`: o código da análise. O executor A2A o grava depois de validar o ticker, e o e2e e o gerador de fixtures também.
- `loop`: o `loop_count` do estado do grafo quando o agente rodou.
- `tentativa`: a rodada do nó dentro do wrapper de retry do grafo, que começa em 1.

`loop` e `tentativa` aparecem nos nós com retry local: YFinance, Analyzer e Investigator, que também levam o `ticker`. O Supervisor e o Consolidador levam só o `ticker`, e a conferência do ticker sai sem tag e sem metadata.

Conferi isso no gateway LiteLLM 1.109.1. Ele devolve `x-litellm-response-cost` em cada resposta e grava o header de metadata no banco, dentro de `metadata.spend_logs_metadata`. Uma análise da VALE3 pelo A2A caiu inteira numa sessão só, igual ao trace id do gateway e diferente do id da tarefa: 9 chamadas de LLM, 14 `call_mcp_tool`, 13 `list_mcp_tools` e a própria chamada A2A. O `make e2e TICKER=VALE3` imprimiu `Custo: US$ 0.0100 em 9 chamadas`, e a soma de `spend` da sessão no banco deu 0.009976. Chamada atendida pelo cache do Redis sai a custo zero, então uma análise repetida dentro do TTL do cache custa menos.

## Limitações

- No WEGE3 o Analyzer rodou duas vezes (4 passagens do Supervisor), porque o LLM o escolheu de novo na Etapa 3. O e2e aceita, mas vale conferir se é intencional.
- Depende de duas tools novas do MCP B3, `get_company_profile` e `search_web`, da branch `feat/perfil-e-busca` do repositório do MCP. Sem elas, a conferência do ticker recusa sem sugerir um código parecido, o perfil some com um aviso e as perguntas do Investigator ficam sem achado.
- A chave virtual atual lista só o alias `gemini-flash`. Os evals usam `gemini-pro` como juiz, então a chave precisa dele antes de `make eval`.
- As fixtures dos evals e os números de custo e de tempo são do pipeline original e serão refeitos.
- O cliente MCP abre uma sessão nova a cada tool. Como o `call_tool` do SDK (mcp 1.30.0) chama `list_tools` quando o nome da tool não está no cache de schemas da sessão, cada chamada gera também uma linha `list_tools` na aba Logs do gateway. Numa análise da VALE3 foram 14 chamadas de tool e 14 `list_tools`. Reaproveitar a sessão por análise cortaria isso, e fica como ponto de ajuste.
- A tool do MCP custa zero no gateway enquanto não houver preço configurado para ela, então o custo da sessão cobre só as chamadas de LLM. Cada `search_web` passa pelo gateway e aparece na aba Logs como chamada de tool, também a custo zero. O que o servidor MCP paga ao provedor da busca não passa pelo gateway e não entra na conta.
- As regras de anomalia são as do servidor MCP. Este projeto não as calibrou, e o guard usa só três dos tipos que o servidor pode devolver.
- A busca web do Investigator passa pelo `search_web` do MCP, que usa uma única fonte. Quando ela falha, a pergunta fica sem achado, o relatório ganha a limitação `Fonte parcial: MCP B3 (search_web)` e o diagnóstico sai com menos evidência, sem o fallback que o pipeline original tinha.

## Estrutura

```
fluxo_financeiro/
├── shared/    # config, fábrica do LLM pelo gateway, custo por análise, tipos, prompts, retry, sanitização, utilitários
├── mcp_b3/    # cliente MCP pelo gateway, conversores dos JSON em textos e as ferramentas de dado
├── agents/    # YFinance, Analyzer, subgrafo de pesquisa do Investigator e Consolidador
└── graph/     # Supervisor (guards e LLM) e o StateGraph
servidor_a2a/  # agente A2A: card, entrada, executor e saída em volta do grafo
scripts/       # e2e, gerador das fixtures dos evals e prova do gateway
tests/         # espelha o pacote, mais tests/evals (LLM-juiz)
docs/          # arquitetura.md, com os diagramas
```

A arquitetura por dentro está em `docs/arquitetura.md`, com os diagramas dos guards, do subgrafo, do retry, do caminho do A2A e das dependências entre as camadas.
