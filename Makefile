# Atalhos do projeto. Uso: make <alvo>   (ex: make test, make e2e TICKER=PETR4, make a2a)
# As receitas são comandos simples para funcionar no Git Bash e no cmd/PowerShell.

TICKER ?= VALE3
FIXTURE ?= vale3

.DEFAULT_GOAL := help
.PHONY: help install test test-agents test-graph test-mcp check e2e e2e-anomalia e2e-estavel prova-gateway eval-fixtures eval eval-vale3 eval-wege3 eval-todos a2a docker-a2a docker-a2a-logs docker-down clean

help:
	@echo Alvos disponíveis:
	@echo   make install         - instala dependências com uv sync
	@echo   make test            - roda todos os testes unitários, mockados e sem gastar API
	@echo   make test-agents     - testes só da camada agents/
	@echo   make test-graph      - testes só do supervisor e do grafo
	@echo   make test-mcp        - testes só da camada mcp_b3/: cliente, conversores e ferramentas
	@echo   make check           - confere imports e lista os nós do grafo
	@echo   make prova-gateway   - prova o gateway: texto e saída estruturada pelo alias, GASTA CRÉDITOS
	@echo   make e2e TICKER=X    - roda o grafo real para um ticker pelo gateway e o MCP, GASTA CRÉDITOS
	@echo   make e2e-anomalia    - e2e com VALE3, espera o Investigator ativado
	@echo   make e2e-estavel     - e2e com WEGE3, espera o Investigator NÃO ativado
	@echo   make eval-fixtures   - gera as fixtures dos evals com análises reais de VALE3 e WEGE3, GASTA CRÉDITOS
	@echo   make eval FIXTURE=X  - roda os evals com LLM-juiz numa fixture, padrão vale3, GASTA CRÉDITOS
	@echo   make eval-vale3      - evals na fixture da VALE3, com Investigator, GASTA CRÉDITOS
	@echo   make eval-wege3      - evals na fixture da WEGE3, sem Investigator, GASTA CRÉDITOS
	@echo   make -k eval-todos   - evals nas duas fixtures. O -k roda a WEGE3 mesmo se a VALE3 reprovar, GASTA CRÉDITOS
	@echo   make a2a             - servidor A2A local em http://localhost:10001, cada análise GASTA CRÉDITOS
	@echo   make docker-a2a      - servidor A2A num container em http://localhost:10002, na rede agentes-net
	@echo   make docker-a2a-logs - acompanha o log do container do servidor A2A
	@echo   make docker-down     - para e remove o container do servidor A2A
	@echo   make clean           - apaga os caches __pycache__ e .pytest_cache

install:
	uv sync

test:
	uv run pytest tests/ -v

test-agents:
	uv run pytest tests/agents/ -v

test-graph:
	uv run pytest tests/graph/ -v

test-mcp:
	uv run pytest tests/mcp_b3/ -v

check:
	uv run python -c "from fluxo_financeiro import app; print(sorted(app.get_graph().nodes))"

prova-gateway:
	uv run python scripts/prova_gateway.py

e2e:
	uv run python scripts/e2e.py $(TICKER)

e2e-anomalia:
	uv run python scripts/e2e.py VALE3 --espera-investigator

e2e-estavel:
	uv run python scripts/e2e.py WEGE3 --espera-sem-investigator

eval-fixtures:
	uv run python scripts/gerar_fixture_eval.py VALE3
	uv run python scripts/gerar_fixture_eval.py WEGE3

# Evals com LLM-juiz (GASTAM CRÉDITOS). Variáveis exportadas por alvo, para o FIXTURE valer só aqui
eval: export EVAL_FIXTURE = $(FIXTURE)
eval: export DEEPEVAL_TELEMETRY_OPT_OUT = 1
eval:
	uv run pytest tests/evals -m eval -v

eval-vale3: export EVAL_FIXTURE = vale3
eval-vale3: export DEEPEVAL_TELEMETRY_OPT_OUT = 1
eval-vale3:
	uv run pytest tests/evals -m eval -v

eval-wege3: export EVAL_FIXTURE = wege3
eval-wege3: export DEEPEVAL_TELEMETRY_OPT_OUT = 1
eval-wege3:
	uv run pytest tests/evals -m eval -v

# Use com -k (make -k eval-todos): sem ele, uma reprovação na VALE3 impede a WEGE3 de rodar
eval-todos: eval-vale3 eval-wege3

a2a:
	uv run uvicorn servidor_a2a.servidor:app --host 127.0.0.1 --port 10001

# Sem perfil: o serviço a2a é o único do compose. Exige a rede agentes-net criada uma vez (ver README)
docker-a2a:
	docker compose up --build -d

docker-a2a-logs:
	docker compose logs -f a2a

docker-down:
	docker compose down

clean:
	uv run python -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for p in [*pathlib.Path('.').rglob('__pycache__'), pathlib.Path('.pytest_cache')] if '.venv' not in p.parts]"
