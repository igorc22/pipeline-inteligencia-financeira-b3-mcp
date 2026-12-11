# Arquitetura do clone

Este documento explica por dentro as partes que o README só descreve por fora: como o Supervisor decide, como o Investigator pesquisa, o que acontece quando uma chamada falha, como o texto é medido e como outro agente chama o pipeline. Ele mostra também por onde passa cada dado, porque no clone a regra é que tudo passa pelo gateway.

## Visão geral

O pipeline não conversa com provedor de modelo nem com fonte de dado. Ele fala só com o gateway LiteLLM, que tem duas rotas: o alias do modelo, usado pelos agentes, e o endpoint `/mcp/`, que repassa as tools ao servidor MCP B3. O chamador de A2A também passa pelo gateway.

![Arquitetura do clone, com o gateway como única porta de saída](img/arquitetura.png)

```mermaid
flowchart LR
    AGC["Agente chamador"] -->|"POST /a2a/<agente> com chave virtual"| GW["Gateway LiteLLM"]
    GW -->|"message/send"| SRV["Servidor A2A<br/>servidor_a2a/"]
    SRV --> GRF["Grafo LangGraph<br/>Supervisor e agentes"]
    GRF -->|"/v1 com o alias gemini-flash"| GW
    GRF -->|"/mcp/ com Bearer e prefixo b3_finance-"| GW
    GW -->|"tools do servidor B3"| MCP["Servidor MCP B3"]
    GW -->|"chamadas ao provedor do modelo"| PROV["Provedor do modelo"]
```

## Camadas do pacote

A dependência segue um sentido só: a camada de cima usa a de baixo, nunca o contrário. `shared/` não importa nada do projeto. `mcp_b3/` é a única camada que fala com o gateway para dados, e `agents/` e `graph/` só recebem dado por ela. `servidor_a2a/` e `scripts/` usam o grafo, e o servidor usa `mcp_b3` para conferir o ticker na entrada.

```mermaid
flowchart TD
    GRAPH["graph/<br/>Supervisor e StateGraph"] --> AGENTS["agents/<br/>YFinance, Analyzer, pesquisa, Consolidador"]
    GRAPH --> MCPB3["mcp_b3/<br/>cliente, conversores e ferramentas"]
    AGENTS --> MCPB3
    AGENTS --> SHARED["shared/<br/>config, LLM, tipos, retry, prompts"]
    MCPB3 --> SHARED
    GRAPH --> SHARED
    SRV["servidor_a2a/<br/>card, entrada, executor e saída"] --> GRAPH
    SRV --> MCPB3
    SCR["scripts/<br/>e2e, fixtures e prova do gateway"] --> GRAPH
```

## 1. Como o Supervisor decide

Antes de chamar o LLM, o Supervisor passa por uma sequência de regras em código, os guards. Quando um guard resolve a decisão, o LLM não é chamado, e a passagem aparece no trace com zero tokens. O LLM fica com o que pede julgamento, como decidir se uma empresa sem sinal numérico merece investigação.

O pipeline segue três etapas:

- Etapa 1: o nó `YFinance` coleta os dados pelo MCP B3. Ele grava o texto em `dados_mercado`, junto com os sinais de anomalia calculados pelo servidor e com os indicadores econômicos.
- Etapa 2: o `Analyzer` busca notícias da empresa e o contexto do setor numa passagem só. Se a Etapa 1 trouxe sinal de um dos três tipos que o guard aceita, o Supervisor manda o Investigator junto, no mesmo passo do LangGraph, com `Send`.
- Etapa 3: sem sinal, o LLM responde a uma pergunta: um investidor ficaria com dúvida de por que esse número aconteceu? Se sim, chama o Investigator. Se não, encerra.

Todo encerramento passa pelo Consolidador, inclusive o hard stop de 6 passagens.

```mermaid
flowchart TD
    INICIO(["Supervisor recebe o state"]) --> HARD_STOP{"loop_count >= 6?"}
    HARD_STOP -->|sim| F_HARD(["FINISH: hard stop"])
    HARD_STOP -->|não| G_RETRY{"agente com erro temporário<br/>abaixo de 2 tentativas?"}
    G_RETRY -->|sim| REENVIO(["o mesmo agente de novo<br/>sem somar volta no loop_count"])
    G_RETRY -->|não| G_YF{"YFinance desistiu?"}
    G_YF -->|sim| F_YF(["FINISH"])
    G_YF -->|não| G_ETAPA2{"dados_mercado gravado<br/>e noticias ausente?"}
    G_ETAPA2 -->|sim| G_SINAIS{"há sinais de anomalia?"}
    G_SINAIS -->|sim| DISP_PARALELO(["Analyzer e Investigator<br/>em paralelo com Send"])
    G_SINAIS -->|não| DISP_ANALYZER(["Analyzer sozinho<br/>notícias e setor"])
    G_ETAPA2 -->|não| G_CONCLUIDO{"Investigator e Analyzer<br/>resolvidos?"}
    G_CONCLUIDO -->|sim| F_CONCLUIDO(["FINISH"])
    G_CONCLUIDO -->|não| DECISAO_LLM["LLM com RouteDecision<br/>Etapa 1: YFinance<br/>Etapa 3: Investigator ou FINISH"]
    DECISAO_LLM --> G_DESISTIU{"escolheu um agente<br/>que desistiu?"}
    G_DESISTIU -->|sim| F_DESISTIU(["FINISH"])
    G_DESISTIU -->|não| DISP_AGENTE(["o agente escolhido,<br/>com a tarefa do LLM"])

    classDef guard fill:#e8f5e9,stroke:#2e7d32
    classDef llm fill:#e3f2fd,stroke:#1565c0
    class HARD_STOP,G_RETRY,G_YF,G_ETAPA2,G_SINAIS,G_CONCLUIDO,G_DESISTIU guard
    class DECISAO_LLM llm
```

Os guards leem os campos que cada agente grava no state (`dados_mercado`, `noticias`, `contexto_setor`, `diagnostico`) e não contam mensagens no histórico. Com o paralelo, a ordem das mensagens muda de uma execução para outra. Um campo preenchido diz sem ambiguidade que a etapa rodou.

## 2. O subgrafo de pesquisa do Investigator

O Investigator começou como agente com tools, que decidia sozinho quantas buscas fazer. Hoje é um subgrafo com caminho fixo em `agents/pesquisa.py`. O LLM entra em dois pontos que exigem escrita, e a busca passa pelo MCP.

- `preparar` lê o histórico trimestral pela tool `get_quarterly_history`, em código, sem LLM.
- `gerar_perguntas` escreve até 3 perguntas sobre a causa da anomalia.
- `buscar` faz uma chamada `search_web` por pergunta, todas em paralelo com `Send`. O texto volta dentro de `<conteudo_externo>`. Uma busca que falha deixa a pergunta sem achado e não derruba o subgrafo.
- `sintetizar` escreve o diagnóstico (causa, natureza, evidências, impacto). Se nenhuma busca trouxe texto, o código devolve a natureza `indeterminado` sem chamar o LLM.
- `criticar` aprova ou devolve lacunas. Cada volta traz no máximo 2 perguntas novas, e são no máximo 2 voltas. O pior caso são 7 buscas.

```mermaid
flowchart TD
    IN_PESQ(["tarefa do Supervisor e ticker"]) --> PREP["preparar<br/>histórico trimestral pelo MCP<br/>(código, sem LLM)"]
    PREP --> PERG["gerar_perguntas<br/>LLM: até 3 perguntas"]
    PERG -->|"um Send por pergunta"| B1["buscar<br/>pesquisar_pergunta() via search_web"]
    PERG -->|"um Send por pergunta"| B2["buscar"]
    PERG -->|"um Send por pergunta"| B3["buscar"]
    B1 --> SINT["sintetizar<br/>LLM com DiagnosticoPesquisa<br/>(sem achado: indeterminado em código)"]
    B2 --> SINT
    B3 --> SINT
    SINT --> CRIT{"criticar<br/>LLM com CriticaPesquisa"}
    CRIT -->|"lacunas e menos de 2 voltas<br/>até 2 perguntas novas"| B1
    CRIT -->|"aprovado ou limite de voltas"| FORMATO(["formatar_diagnostico<br/>Causa, Natureza, Evidências, Impacto e Fontes"])

    classDef llm fill:#e3f2fd,stroke:#1565c0
    classDef codigo fill:#e8f5e9,stroke:#2e7d32
    class PERG,SINT,CRIT llm
    class PREP,B1,B2,B3 codigo
```

As quatro linhas do diagnóstico saem de `formatar_diagnostico`, em código. O Consolidador copia o texto literalmente para o relatório, e o formato não depende de o LLM lembrar os títulos.

## 3. Retry em camadas

Uma falha numa chamada não derruba a análise. Quem está mais perto da falha tenta de novo primeiro, e só o que sobra sobe para o Supervisor.

- Camada 1: o gateway LiteLLM repete os erros transitórios do provedor (429 e 5xx) e faz failover entre modelos quando o alias tem fallback. Os clientes do pipeline usam `max_retries=0`, para não multiplicar as tentativas.
- Camada 2: o nó roda o agente até 2 vezes (`TENTATIVAS_LOCAIS`), com espera de 2 s que dobra, e só repete erro temporário: timeout, conexão, 429 por minuto e 5xx. As chamadas que o próprio código faz (indicadores, anomalias, histórico trimestral e as buscas do subgrafo) passam pela mesma regra em `com_retentativas`.
- Camada 3: se o nó esgotou e o erro era temporário, o Supervisor manda o mesmo agente mais uma vez, sem somar volta no `loop_count`. Se o erro é permanente, ou o agente já falhou em 2 rodadas, a análise segue sem ele, e o Consolidador registra a falta nas limitações.

```mermaid
flowchart TD
    FALHA(["falha numa chamada"]) --> CAMADA1["Camada 1: gateway LiteLLM<br/>repete 429 e 5xx do provedor"]
    CAMADA1 -->|"ainda falhou"| CAMADA2["Camada 2: o nó<br/>até 2 vezes, espera de 2 s que dobra<br/>só erro temporário repete"]
    CAMADA2 -->|"acertou"| SUCESSO(["campo do agente gravado<br/>erros e tentativas limpos"])
    CAMADA2 -->|"esgotou ou erro permanente"| ERRO_ESTRUTURADO["erro estruturado no state<br/>erros e tentativas do agente<br/>e a mensagem de erro no histórico"]
    ERRO_ESTRUTURADO --> CAMADA3{"Camada 3: Supervisor<br/>temporário e abaixo de 2 rodadas?"}
    CAMADA3 -->|sim| REENVIO["o mesmo agente mais uma vez<br/>sem somar volta no loop_count"]
    REENVIO --> CAMADA2
    CAMADA3 -->|"não: desistiu"| PROSSEGUE(["a análise segue sem o agente<br/>e o relatório registra a falta"])

    classDef camada fill:#e8f5e9,stroke:#2e7d32
    classDef decisao fill:#e3f2fd,stroke:#1565c0
    class CAMADA1,CAMADA2 camada
    class CAMADA3 decisao
```

O reenvio não soma volta porque uma análise com Investigator já gasta boa parte das 6 passagens do hard stop, e uma falha comum levaria o grafo ao limite. O limite por agente garante que o reenvio termina. A `RetryPolicy` do LangGraph ficou de fora porque só enxerga a exceção que escapa do nó. Aqui o nó transforma a exceção em erro estruturado, e o Supervisor decide com ele.

Falhas de transporte dentro de uma tool que o LLM chama não levantam exceção. A tool devolve um texto começando com `Erro ao ...`, e o agente decide o que fazer. Fonte opcional que falha (get_company_profile, por exemplo) vira aviso `Fonte parcial`, que o Consolidador põe nas limitações.

## 4. Como a qualidade é medida

Há três níveis de teste, cada um respondendo a uma pergunta diferente.

Os testes unitários (`make test`) conferem o código com tudo mockado. A rede fica bloqueada pelo `pytest-socket`, então um mock esquecido reprova o teste em vez de chamar um serviço pago.

O e2e (`make e2e-anomalia` e `make e2e-estavel`) roda o grafo de verdade pelo gateway e pelo MCP. Ele falha se o caminho sair do esperado: a VALE3 deve acionar o Investigator em paralelo, e a WEGE3 deve terminar sem ele.

Os evals conferem o texto. Uma análise real é gravada como fixture, e um LLM-juiz, o alias `gemini-pro`, lê a resposta de cada agente contra o que aquele agente tinha em mãos. O juiz é um alias mais forte que o dos agentes, `gemini-flash`, para que o modelo não avalie a própria saída. As fixtures atuais são do pipeline original e serão regeneradas com `make eval-fixtures`.

```mermaid
flowchart LR
    ANALISE["análise real<br/>(grafo com subgraphs=True)"] --> SCRIPT["scripts/gerar_fixture_eval.py"]
    SCRIPT --> FIX["fixture JSON<br/>state final e saídas das tools"]
    FIX --> PYT["pytest -m eval<br/>(make eval)"]
    PYT -->|"texto do agente e o contexto dele"| JUIZ["juiz gemini-pro<br/>pelo gateway"]
    JUIZ --> NOTAS["notas.csv<br/>toda nota, com o custo"]
    JUIZ -->|"reprovou"| FALHAS["_falhas/<br/>vereditos e contexto"]
```

| Agente | O que o juiz mede |
|---|---|
| Analyzer | Fidelidade às notícias |
| Investigator | Fidelidade ao que o subgrafo leu e qualidade do diagnóstico (GEval) |
| Consolidador | Fidelidade aos insumos, relevância e cobertura (a cobertura registra a nota e não reprova) |
| Relatório final | Neutralidade: nenhuma recomendação de compra ou venda |

Na fidelidade da `deepeval`, só a afirmação que a fonte contradiz derruba a nota. A que a fonte não menciona passa. Por isso cada fidelidade grava no `notas.csv` uma segunda nota, a rígida, que conta só as afirmações que a fonte confirma. Ela sai dos vereditos que o juiz já devolveu, não custa chamada nova e nunca reprova.

## 5. Como outro agente chama o pipeline

O pipeline atende o protocolo A2A num servidor próprio (`servidor_a2a/`), publicado no compose como o serviço `a2a`. O chamador passa pelo gateway, que confere a chave virtual e repassa a mensagem ao servidor pela rede `agentes-net`. O servidor, por sua vez, fala com o MCP B3 pelo gateway.

```mermaid
sequenceDiagram
    participant C as Agente chamador
    participant G as Gateway LiteLLM
    participant S as Servidor A2A
    participant M as Servidor MCP B3
    participant P as Grafo do pipeline

    C->>G: POST /a2a/<agente> (chave virtual)
    G->>S: message/send "Analise VALE3"
    S->>S: extrai e valida o formato do ticker
    S->>G: conferir_ticker (get_company_profile)
    G->>M: tool b3_finance-get_company_profile
    alt ticker inválido, inexistente ou mais de um
        S-->>G: tarefa recusada, com o motivo
    else ticker aceito
        S->>P: astream("Analise a ação VALE3")
        loop a cada nó concluído, exceto o Supervisor
            P-->>S: evento do nó
            S-->>G: status "Etapa concluída: nó"
        end
        P-->>S: state final
        S-->>G: artefato relatorio (markdown e JSON)
    end
    G-->>C: tarefa concluída ou recusada
```

O servidor nunca repassa o texto de quem chama ao grafo. Ele extrai o ticker, confere o formato e a existência, e monta o pedido com o ticker normalizado. A resposta sai num artefato com duas partes: o relatório em markdown e o mesmo relatório estruturado em JSON, que outro agente lê campo a campo. Quando o Consolidador não consegue gerar o relatório estruturado, o artefato traz só o markdown.

Se a conferência do ticker falha por indisponibilidade do MCP, a análise segue sem a recusa. Só a recusa do próprio servidor, por ticker inexistente, interrompe o pedido antes do grafo.
