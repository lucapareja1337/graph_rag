"""Testes do fluxo LangGraph e da API, com retriever e LLM falsos (sem Neo4j, Ollama ou NVIDIA)."""
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from graphrag_api.api.main import app
from graphrag_api.rag.grafo import RESPOSTA_SEM_CONTEXTO, construir_grafo
from graphrag_api.rag.retriever import Trecho, _consulta_lucene, _rrf

TRECHO = Trecho(
    item_id="10-9-1", secao_id="10-9", secao_titulo="Pronaf Mulher", capitulo="Pronaf",
    texto="1 - texto do item", score=0.03, origens=["vetorial"], fontes=["CMN 5.230"],
    remissoes=[{"id": "10-2-3", "titulo": None, "texto": "3 - ..."}],
)


class RetrieverFalso:
    def __init__(self, trechos):
        self.trechos = trechos

    def buscar(self, pergunta):
        return self.trechos

    def expandir(self, ids):
        if "10-9-1" not in ids:
            return {}
        return {"10-9-1": {"secao_id": "10-9", "secao_titulo": "Pronaf Mulher", "capitulo": "Pronaf",
                           "texto": "1 - texto do item", "revogado": False, "fontes": ["CMN 5.230"],
                           "remissoes": [], "normas": []}}


class DriverFalso:
    def verify_connectivity(self):
        pass


def llm_falso(resposta: str) -> FakeListChatModel:
    return FakeListChatModel(responses=[resposta])


# ---------------------------------------------------------------- retriever (funções puras)
def test_rrf_premia_quem_aparece_nas_duas_listas():
    pontos = _rrf(["a", "b", "c"], ["c", "a"])
    assert max(pontos, key=pontos.get) == "a"
    assert pontos["c"] > pontos["b"]


def test_consulta_lucene_remove_operadores():
    assert _consulta_lucene('Prazo (MCR 10-4-1)? "custeio"') == "Prazo MCR 10 4 1 custeio"


# ---------------------------------------------------------------- grafo
def test_fluxo_com_contexto_detecta_citacao_inventada():
    grafo = construir_grafo(RetrieverFalso([TRECHO]), llm_falso("Ver [MCR 10-9-1], [MCR 10-2-3] e [MCR 7-6-2]."))
    r = grafo.invoke({"pergunta": "Pronaf Mulher?"})
    assert r["citacoes_validas"] == ["10-9-1", "10-2-3"]     # item recuperado + remissão
    assert r["citacoes_invalidas"] == ["7-6-2"]              # não estava no contexto


def test_fluxo_sem_contexto_nao_chama_o_llm():
    grafo = construir_grafo(RetrieverFalso([]), llm_falso("NÃO DEVERIA APARECER"))
    r = grafo.invoke({"pergunta": "receita de bolo"})
    assert r["resposta"] == RESPOSTA_SEM_CONTEXTO


# ---------------------------------------------------------------- API
@pytest.fixture
def cliente():
    retriever = RetrieverFalso([TRECHO])
    app.state.driver = DriverFalso()
    app.state.retriever = retriever
    app.state.grafo = construir_grafo(retriever, llm_falso("Resposta [MCR 10-9-1]."))
    return TestClient(app)   # sem "with": o lifespan real (Neo4j, MLflow) não é executado


def test_health(cliente):
    assert cliente.get("/health").json()["status"] == "ok"


def test_perguntar(cliente):
    r = cliente.post("/perguntar", json={"pergunta": "Pronaf Mulher?"})
    assert r.status_code == 200
    corpo = r.json()
    assert corpo["citacoes_validas"] == ["10-9-1"]
    assert corpo["trechos"][0]["item_id"] == "10-9-1"


def test_perguntar_valida_entrada(cliente):
    assert cliente.post("/perguntar", json={"pergunta": "x"}).status_code == 422


def test_item(cliente):
    assert cliente.get("/itens/10-9-1").json()["fontes"] == ["CMN 5.230"]
    assert cliente.get("/itens/99-1-1").status_code == 404