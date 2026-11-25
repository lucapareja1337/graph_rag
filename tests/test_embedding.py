"""Testes do módulo de embeddings: confere o JSON enviado à API, sem chamar a NVIDIA de verdade."""
import json

import httpx
import pytest
from openai import OpenAI, UnprocessableEntityError

from graphrag_api.config import config
from graphrag_api.ingestao.embeddings import embedding_consulta, gerar_embeddings


def cliente_simulado(requisicoes: list[dict]) -> OpenAI:
    """Cliente OpenAI real, mas com um servidor falso que registra cada requisição."""
    def responder(request: httpx.Request) -> httpx.Response:
        corpo = json.loads(request.content)
        requisicoes.append(corpo)
        dados = [{"object": "embedding", "index": i, "embedding": [0.1] * config.embedding_dim}
                 for i in range(len(corpo["input"]))]
        return httpx.Response(200, json={"object": "list", "data": dados, "model": corpo["model"],
                                         "usage": {"prompt_tokens": 1, "total_tokens": 1}})

    return OpenAI(base_url="https://api.simulada/v1", api_key="teste",
                  http_client=httpx.Client(transport=httpx.MockTransport(responder)))


def test_documentos_usam_passage_em_lotes():
    reqs: list[dict] = []
    vetores = gerar_embeddings([f"texto {i}" for i in range(70)], lote=32, client=cliente_simulado(reqs))
    assert len(vetores) == 70 and len(vetores[0]) == config.embedding_dim
    assert [len(r["input"]) for r in reqs] == [32, 32, 6]
    assert {r["input_type"] for r in reqs} == {"passage"}
    assert reqs[0]["model"] == config.embedding_model
    assert reqs[0]["dimensions"] == config.embedding_dim
    assert reqs[0]["truncate"] == "NONE" and reqs[0]["modality"] == "text"


def test_pergunta_usa_query():
    reqs: list[dict] = []
    vetor = embedding_consulta("Quais as condições do Pronaf Mulher?", client=cliente_simulado(reqs))
    assert len(vetor) == config.embedding_dim
    assert reqs[0]["input_type"] == "query"
    assert reqs[0]["input"] == ["Quais as condições do Pronaf Mulher?"]


def cliente_com_filtro(requisicoes: list[dict], proibido: str = "PROIBIDO") -> OpenAI:
    """Simula o filtro de conteúdo da NVIDIA: rejeita (422) qualquer lote que contenha o termo."""
    def responder(request: httpx.Request) -> httpx.Response:
        corpo = json.loads(request.content)
        requisicoes.append(corpo)
        if any(proibido in t for t in corpo["input"]):
            return httpx.Response(422, json={"detail": "input rejected by content safety screening"})
        dados = [{"object": "embedding", "index": i, "embedding": [0.1] * config.embedding_dim}
                 for i in range(len(corpo["input"]))]
        return httpx.Response(200, json={"object": "list", "data": dados, "model": corpo["model"],
                                         "usage": {"prompt_tokens": 1, "total_tokens": 1}})

    return OpenAI(base_url="https://api.simulada/v1", api_key="teste", max_retries=0,
                  http_client=httpx.Client(transport=httpx.MockTransport(responder)))


def test_texto_barrado_pelo_filtro_fica_sem_vetor():
    textos = [f"texto {i}" for i in range(40)]
    textos[5] = "texto PROIBIDO"
    textos[33] = "outro PROIBIDO"
    reqs: list[dict] = []
    vetores = gerar_embeddings(textos, lote=32, client=cliente_com_filtro(reqs))
    assert len(vetores) == 40
    assert [i for i, v in enumerate(vetores) if v is None] == [5, 33]
    assert all(len(v) == config.embedding_dim for v in vetores if v is not None)
    assert len(reqs) < 30   # a divisão ao meio isola o texto com poucas chamadas extras


def test_outros_erros_422_nao_sao_engolidos():
    def responder(request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json={"message": "input_type is required"})
    client = OpenAI(base_url="https://api.simulada/v1", api_key="teste", max_retries=0,
                    http_client=httpx.Client(transport=httpx.MockTransport(responder)))
    with pytest.raises(UnprocessableEntityError):
        gerar_embeddings(["texto"], client=client)