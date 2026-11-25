"""
API do GraphRAG do MCR.

    uv run fastapi dev src/graphrag_api/api/main.py     # desenvolvimento (recarrega ao salvar)
    uv run fastapi run src/graphrag_api/api/main.py     # produção

Documentação interativa: http://localhost:8000/docs
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Annotated

import mlflow
from fastapi import Depends, FastAPI, HTTPException, Request
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from graphrag_api.rag.grafo import configurar_mlflow, construir_grafo
from graphrag_api.rag.retriever import RetrieverMCR


# ---------------------------------------------------------------- esquemas
class PerguntaIn(BaseModel):
    pergunta: str = Field(min_length=3, max_length=1000, examples=["Quais são as condições do Pronaf Mulher?"])


class TrechoOut(BaseModel):
    item_id: str
    secao: str
    capitulo: str
    score: float
    origens: list[str]
    fontes: list[str]


class RespostaOut(BaseModel):
    resposta: str
    citacoes_validas: list[str]
    citacoes_invalidas: list[str]
    trechos: list[TrechoOut]
    trace_id: str | None


class ItemOut(BaseModel):
    item_id: str
    secao_id: str
    secao: str
    capitulo: str
    texto: str
    revogado: bool
    fontes: list[str]
    remissoes: list[dict]
    normas: list[dict]


# ---------------------------------------------------------------- ciclo de vida
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Roda uma vez ao subir a API: conecta no Neo4j e monta o grafo; ao desligar, fecha a conexão."""
    from graphrag_api.ingestao.carga_neo4j import conectar

    configurar_mlflow()
    driver = conectar()
    app.state.driver = driver
    app.state.retriever = RetrieverMCR(driver)
    app.state.grafo = construir_grafo(app.state.retriever)
    yield
    driver.close()


app = FastAPI(title="GraphRAG – Manual de Crédito Rural", version="0.1.0", lifespan=lifespan)


# ---------------------------------------------------------------- dependências
def obter_grafo(request: Request) -> CompiledStateGraph:
    return request.app.state.grafo


def obter_retriever(request: Request) -> RetrieverMCR:
    return request.app.state.retriever


Grafo = Annotated[CompiledStateGraph, Depends(obter_grafo)]
Retriever = Annotated[RetrieverMCR, Depends(obter_retriever)]


# ---------------------------------------------------------------- rotas
@app.get("/health")
def health(request: Request) -> dict:
    try:
        request.app.state.driver.verify_connectivity()
        return {"status": "ok", "neo4j": "conectado"}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Neo4j indisponível: {e}") from e


@app.post("/perguntar", response_model=RespostaOut)
def perguntar(entrada: PerguntaIn, grafo: Grafo) -> RespostaOut: # type: ignore
    # Rota síncrona (def): o FastAPI a executa numa thread separada, sem travar as outras requisições.
    resultado = grafo.invoke({"pergunta": entrada.pergunta})
    return RespostaOut(
        resposta=resultado["resposta"],
        citacoes_validas=resultado.get("citacoes_validas", []),
        citacoes_invalidas=resultado.get("citacoes_invalidas", []),
        trechos=[
            TrechoOut(item_id=t.item_id, secao=t.secao_titulo, capitulo=t.capitulo,
                      score=t.score, origens=t.origens, fontes=t.fontes)
            for t in resultado["trechos"]
        ],
        trace_id=mlflow.get_last_active_trace_id(thread_local=True),
    )


@app.get("/itens/{item_id}", response_model=ItemOut)
def obter_item(item_id: str, retriever: Retriever) -> ItemOut:
    """Consulta direta ao grafo, sem LLM: o item com fontes, remissões e normas da seção."""
    dados = retriever.expandir([item_id]).get(item_id)
    if dados is None:
        raise HTTPException(status_code=404, detail=f"Item MCR {item_id} não encontrado")
    return ItemOut(
        item_id=item_id, secao_id=dados["secao_id"], secao=dados["secao_titulo"],
        capitulo=dados["capitulo"], texto=dados["texto"], revogado=bool(dados["revogado"]),
        fontes=dados["fontes"], remissoes=dados["remissoes"], normas=dados["normas"],
    )