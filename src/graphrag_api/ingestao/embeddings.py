"""
Embeddings com o Nemotron 3.5 Embed 8B, pela API da NVIDIA (compatível com a da OpenAI).

- Documentos usam input_type="passage" e perguntas, input_type="query":
  a própria API aplica as instruções certas para cada caso.
- `dimensions` encurta o vetor (Matryoshka) e a API já o renormaliza.
- truncate="NONE": se algum texto passar do limite do modelo, a API devolve erro
  em vez de cortar em silêncio.
- O endpoint hospedado aplica um filtro de conteúdo: um texto barrado derruba o lote
  inteiro (erro 422). O lote é então dividido ao meio até isolar o texto, que fica sem vetor.
"""
from __future__ import annotations

import logging
import time
from functools import lru_cache
from typing import Literal

import mlflow
from mlflow.entities import SpanType
from openai import OpenAI, UnprocessableEntityError

from graphrag_api.config import config

log = logging.getLogger(__name__)

TipoEntrada = Literal["passage", "query"]


@lru_cache(maxsize=1)
def cliente() -> OpenAI:
    """Um único cliente para o processo inteiro (reaproveita as conexões HTTP)."""
    return OpenAI(
        base_url=config.embedding_base_url,
        api_key=config.nvidia_api_key,
        max_retries=6,          # o cliente refaz a chamada sozinho em erros 429/5xx, com espera crescente
        timeout=60.0,
    )


def embed(textos: list[str], tipo: TipoEntrada, client: OpenAI | None = None) -> list[list[float]]:
    resposta = (client or cliente()).embeddings.create(
        model=config.embedding_model,
        input=textos,
        dimensions=config.embedding_dim,
        encoding_format="float",
        extra_body={"input_type": tipo, "modality": "text", "truncate": "NONE"},
    )
    vetores = [d.embedding for d in sorted(resposta.data, key=lambda d: d.index)]
    if vetores and len(vetores[0]) != config.embedding_dim:
        raise ValueError(f"Dimensão {len(vetores[0])} != {config.embedding_dim} configurada")
    return vetores


def rejeitado_pelo_filtro(erro: Exception) -> bool:
    """O motivo pode vir na mensagem da exceção ou só no corpo da resposta, conforme o formato do JSON."""
    if not isinstance(erro, UnprocessableEntityError):
        return False
    corpo = erro.response.text if erro.response is not None else ""
    return "content safety" in f"{erro} {corpo}".lower()


def _embed_tolerante(textos: list[str], client: OpenAI | None) -> list[list[float] | None]:
    """Tenta o lote inteiro; se o filtro de conteúdo barrar, divide ao meio e tenta cada metade."""
    try:
        return embed(textos, "passage", client)
    except UnprocessableEntityError as e:
        if not rejeitado_pelo_filtro(e):
            raise
        if len(textos) == 1:
            return [None]
        meio = len(textos) // 2
        return _embed_tolerante(textos[:meio], client) + _embed_tolerante(textos[meio:], client)


def gerar_embeddings(textos: list[str], lote: int = 32, client: OpenAI | None = None) -> list[list[float] | None]:
    """Embeddings dos chunks (documentos), em lotes. Textos barrados pelo filtro da API viram None."""
    vetores: list[list[float] | None] = []
    inicio = time.perf_counter()
    for i in range(0, len(textos), lote):
        vetores.extend(_embed_tolerante(textos[i:i + lote], client))
        feitos = min(i + lote, len(textos))
        if feitos % (lote * 10) == 0 or feitos == len(textos):
            log.info("embeddings: %d/%d (%.0fs)", feitos, len(textos), time.perf_counter() - inicio)
    return vetores


@mlflow.trace(name="embedding_consulta", span_type=SpanType.EMBEDDING)
def embedding_consulta(pergunta: str, client: OpenAI | None = None) -> list[float]:
    """Embedding de uma pergunta (input_type="query")."""
    return embed([pergunta], "query", client)[0]