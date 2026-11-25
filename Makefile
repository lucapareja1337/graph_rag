# GraphRAG do MCR — atalhos para desenvolvimento e deploy.
# Use "make" ou "make help" para ver os comandos.

SHELL := /bin/bash
.DEFAULT_GOAL := help
.PHONY: help install lint format test check infra infra-down ingerir-simular ingerir-grafo ingerir \
        perguntar api front aguardar-api front-dev dev build up down logs ps ingerir-docker reset upgrade clean

COMPOSE := docker compose
APP     := $(COMPOSE) --profile app
P       ?= Quais são as condições do Pronaf Mulher?
API_LOCAL  ?= http://localhost:8000
ESPERA_API ?= 60

help: ## Mostra esta ajuda
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

# ------------------------------------------------------------ desenvolvimento
install: ## Instala as dependências (uv.lock)
	uv sync

lint: ## Verifica o código com o ruff
	uv run ruff check .

format: ## Formata o código e corrige o que for automático
	uv run ruff format .
	uv run ruff check --fix .

test: ## Roda os testes
	uv run pytest -v

check: lint test ## Lint + testes (rode antes de cada commit)

# ------------------------------------------------------------ infraestrutura local
infra: ## Sobe Neo4j e MLflow (Docker)
	$(COMPOSE) up -d neo4j mlflow

infra-down: ## Para Neo4j e MLflow (os dados ficam nos volumes)
	$(COMPOSE) stop neo4j mlflow

# ------------------------------------------------------------ ingestão e uso local
ingerir-simular: ## Parser + chunks, sem banco
	uv run mcr-ingerir --simular

ingerir-grafo: ## Recarrega só o grafo, sem embeddings (rápido)
	uv run mcr-ingerir --limpar --sem-embeddings

ingerir: ## Recarga completa: grafo + embeddings
	uv run mcr-ingerir --limpar

perguntar: ## Pergunta pelo terminal: make perguntar P="sua pergunta"
	uv run mcr-perguntar "$(P)"

api: ## API em modo desenvolvimento (recarrega ao salvar)
	uv run fastapi dev src/graphrag_api/api/main.py

front: ## Frontend Streamlit
	uv run streamlit run src/graphrag_api/frontend/app.py

aguardar-api: ## Espera a API responder em /health (até ESPERA_API segundos)
	@echo "Aguardando a API em $(API_LOCAL)..."
	@for i in $$(seq 1 $(ESPERA_API)); do \
		if curl -sf $(API_LOCAL)/health > /dev/null; then echo "API pronta após $${i}s."; exit 0; fi; \
		sleep 1; \
	done; \
	echo "A API não respondeu em $(ESPERA_API)s. Veja os erros acima."; exit 1

front-dev: ## Frontend, mas só depois que a API estiver no ar
	@$(MAKE) --no-print-directory aguardar-api
	@$(MAKE) --no-print-directory front

dev: ## API + frontend juntos (o frontend espera a API; Ctrl+C encerra os dois)
	$(MAKE) -j2 api front-dev

# ------------------------------------------------------------ deploy com Docker
build: ## Constrói a imagem da aplicação
	$(APP) build

up: ## Sobe tudo: Neo4j, MLflow, API e frontend
	$(APP) up -d --build
	@echo "Frontend: http://localhost:8501 | API: http://localhost:8000/docs | MLflow: http://localhost:5000"

down: ## Para e remove os containers (os volumes são mantidos)
	$(APP) down

logs: ## Acompanha os logs da API e do frontend
	$(APP) logs -f api frontend

ps: ## Situação dos containers
	$(APP) ps

ingerir-docker: ## Ingestão completa usando o container da API
	$(APP) run --rm api mcr-ingerir --limpar

reset: ## CUIDADO: remove containers E volumes (apaga o grafo e o MLflow)
	@read -p "Apagar todos os dados do Neo4j e do MLflow? [s/N] " r && [ "$$r" = "s" ]
	$(APP) down -v

# ------------------------------------------------------------ manutenção
upgrade: ## Atualiza as dependências dentro dos limites do pyproject e roda os testes
	uv lock --upgrade
	uv sync
	$(MAKE) check

clean: ## Remove caches locais
	find . -type d -name __pycache__ -not -path "./.venv/*" -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache
