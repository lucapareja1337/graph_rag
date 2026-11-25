"""
Fluxo de perguntas e respostas com LangGraph.

    recuperar ──(achou trechos?)──► gerar ──► verificar ──► FIM
                       │
                       └──(não)──► sem_contexto ──► FIM

Uso:
    uv run mcr-perguntar "Quais são as condições do Pronaf Mulher?"
"""
from __future__ import annotations

import re
import sys
from typing import TypedDict

import mlflow
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from graphrag_api.config import config
from graphrag_api.rag.retriever import RetrieverMCR, Trecho, formatar_contexto

PROMPT_SISTEMA = """Você é um assistente especializado no Manual de Crédito Rural (MCR) do Banco Central.

Regras:
- Responda APENAS com base no contexto fornecido. Se o contexto não trouxer a resposta, diga isso claramente.
- Cite os itens que embasam cada afirmação no formato [MCR 10-4-1].
- Quando houver valores, prazos, taxas ou condições, reproduza-os com exatidão.
- Se um item estiver marcado como revogado, avise.
- Responda em português, de forma objetiva."""

RESPOSTA_SEM_CONTEXTO = (
    "Não encontrei no Manual de Crédito Rural trechos relacionados a essa pergunta. "
    "Tente reformulá-la ou citar o programa ou a seção (por exemplo, MCR 10-4)."
)

CITACAO = re.compile(r"MCR (\d{1,2}-\d{1,2}(?:-[A-Z])?-(?:\d{1,2}(?:-[A-Z])?|b\d+))")


class Estado(TypedDict, total=False):
    pergunta: str
    trechos: list[Trecho]
    contexto: str
    resposta: str
    citacoes_validas: list[str]
    citacoes_invalidas: list[str]


def criar_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=config.nvidia_model,
        base_url=config.nvidia_base_url,
        api_key=config.nvidia_api_key,
        temperature=0.2,
        max_tokens=4096,
        extra_body={"chat_template_kwargs": {"enable_thinking": config.nemotron_raciocinio}},
    )


def construir_grafo(retriever: RetrieverMCR, llm: BaseChatModel | None = None):
    """Monta o grafo. O retriever e o LLM são injetados, o que facilita os testes."""
    llm = llm or criar_llm()

    def recuperar(estado: Estado) -> Estado:
        trechos = retriever.buscar(estado["pergunta"])
        return {"trechos": trechos, "contexto": formatar_contexto(trechos)}

    def decidir(estado: Estado) -> str:
        return "gerar" if estado["trechos"] else "sem_contexto"

    def gerar(estado: Estado) -> Estado:
        mensagens = [
            SystemMessage(PROMPT_SISTEMA),
            HumanMessage(f"Contexto do MCR:\n\n{estado['contexto']}\n\nPergunta: {estado['pergunta']}"),
        ]
        return {"resposta": llm.invoke(mensagens).content}

    def sem_contexto(estado: Estado) -> Estado:
        return {"resposta": RESPOSTA_SEM_CONTEXTO, "citacoes_validas": [], "citacoes_invalidas": []}

    def verificar(estado: Estado) -> Estado:
        """Confere se cada item citado na resposta estava mesmo no contexto (detecta citações inventadas)."""
        no_contexto = {t.item_id for t in estado["trechos"]}
        no_contexto |= {r["id"] for t in estado["trechos"] for r in t.remissoes}
        citadas = list(dict.fromkeys(CITACAO.findall(estado["resposta"])))
        return {
            "citacoes_validas": [c for c in citadas if c in no_contexto],
            "citacoes_invalidas": [c for c in citadas if c not in no_contexto],
        }

    g = StateGraph(Estado)
    g.add_node("recuperar", recuperar)
    g.add_node("gerar", gerar)
    g.add_node("sem_contexto", sem_contexto)
    g.add_node("verificar", verificar)
    g.add_edge(START, "recuperar")
    g.add_conditional_edges("recuperar", decidir, ["gerar", "sem_contexto"])
    g.add_edge("gerar", "verificar")
    g.add_edge("verificar", END)
    g.add_edge("sem_contexto", END)
    return g.compile()


def configurar_mlflow() -> None:
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    mlflow.set_experiment(config.mlflow_experiment)
    mlflow.langchain.autolog()   # rastreia o LangGraph e as chamadas ao LLM automaticamente


def main() -> None:
    from graphrag_api.ingestao.carga_neo4j import conectar

    pergunta = " ".join(sys.argv[1:]) or "Quais são as condições do Pronaf Mulher?"
    configurar_mlflow()
    driver = conectar()
    try:
        grafo = construir_grafo(RetrieverMCR(driver))
        resultado = grafo.invoke({"pergunta": pergunta})
    finally:
        driver.close()

    print(resultado["resposta"])
    print("\nItens usados:", ", ".join(t.item_id for t in resultado["trechos"]) or "-")
    if resultado.get("citacoes_invalidas"):
        print("ATENÇÃO, citações fora do contexto:", ", ".join(resultado["citacoes_invalidas"]))
    print("Rastreamento:", mlflow.get_last_active_trace_id())
    mlflow.flush_trace_async_logging()   # garante que o rastreamento foi gravado antes de sair


if __name__ == "__main__":
    main()