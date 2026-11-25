from __future__ import annotations

import re
from dataclasses import dataclass, field

import mlflow
from mlflow.entities import SpanType
from neo4j import Driver

from graphrag_api.ingestao.embeddings import embedding_consulta
from graphrag_api.ingestao.parser_mcr import extrair_refs

BUSCA_VETORIAL = """
CALL db.index.vector.queryNodes('chunk_embedding', $k, $vetor) YIELD node, score
MATCH (i:Item)-[:TEM_CHUNK]->(node)
RETURN i.id AS item_id, max(score) AS score
ORDER BY score DESC
"""

BUSCA_TEXTUAL = """
CALL db.index.fulltext.queryNodes('chunk_texto', $consulta, {limit: $k}) YIELD node, score
MATCH (i:Item)-[:TEM_CHUNK]->(node)
RETURN i.id AS item_id, max(score) AS score
ORDER BY score DESC
"""

EXPANDIR = """
UNWIND $ids AS id
MATCH (c:Capitulo)-[:TEM_SECAO]->(s:Secao)-[:TEM_ITEM]->(i:Item {id: id})
OPTIONAL MATCH (i)-[:FUNDAMENTADO_EM]->(r:Resolucao)
WITH c, s, i, collect(DISTINCT r.orgao + ' ' + r.numero) AS fontes
OPTIONAL MATCH (i)-[:REFERENCIA]->(ref)
WITH c, s, i, fontes,
     [x IN collect(DISTINCT {id: ref.id, titulo: ref.titulo, texto: left(ref.texto, 400)})
      WHERE x.id IS NOT NULL] AS remissoes
OPTIONAL MATCH (n:Resolucao)-[:AJUSTA]->(s)
RETURN i.id AS item_id, i.texto AS texto, i.revogado AS revogado,
       s.id AS secao_id, s.titulo AS secao_titulo, c.titulo AS capitulo,
       fontes, remissoes,
       [x IN collect(DISTINCT {numero: n.numero, tema: left(n.tema, 300)}) WHERE x.numero IS NOT NULL] AS normas
"""

_LUCENE_ESPECIAIS = re.compile(r'[+\-&|!(){}\[\]^"~*?:\\/]')


@dataclass
class Trecho:
    item_id: str
    secao_id: str
    secao_titulo: str
    capitulo: str
    texto: str
    score: float
    origens: list[str] = field(default_factory=list)   # "citado", "vetorial", "textual"
    fontes: list[str] = field(default_factory=list)
    remissoes: list[dict] = field(default_factory=list)
    normas: list[dict] = field(default_factory=list)
    revogado: bool = False


def _consulta_lucene(pergunta: str) -> str:
    """Remove os caracteres especiais do Lucene; os termos restantes são combinados com OU."""
    return " ".join(_LUCENE_ESPECIAIS.sub(" ", pergunta).split())


def _rrf(*rankings: list[str], k: int = 60) -> dict[str, float]:
    """Reciprocal Rank Fusion: cada lista contribui com 1/(k + posição)."""
    pontos: dict[str, float] = {}
    for ranking in rankings:
        for pos, item_id in enumerate(ranking, start=1):
            pontos[item_id] = pontos.get(item_id, 0.0) + 1.0 / (k + pos)
    return pontos


class RetrieverMCR:
    def __init__(self, driver: Driver, k_busca: int = 20, k_final: int = 6):
        self.driver = driver
        self.k_busca = k_busca
        self.k_final = k_final

    def _ids(self, cypher: str, **params) -> list[str]:
        registros, _, _ = self.driver.execute_query(cypher, **params)
        return [r["item_id"] for r in registros]

    @mlflow.trace(name="busca_vetorial", span_type=SpanType.RETRIEVER)
    def busca_vetorial(self, pergunta: str) -> list[str]:
        return self._ids(BUSCA_VETORIAL, k=self.k_busca, vetor=embedding_consulta(pergunta))

    @mlflow.trace(name="busca_textual", span_type=SpanType.RETRIEVER)
    def busca_textual(self, pergunta: str) -> list[str]:
        consulta = _consulta_lucene(pergunta)
        return self._ids(BUSCA_TEXTUAL, k=self.k_busca, consulta=consulta) if consulta else []

    @mlflow.trace(name="expandir_grafo")
    def expandir(self, ids: list[str]) -> dict[str, dict]:
        registros, _, _ = self.driver.execute_query(EXPANDIR, ids=ids)
        return {r["item_id"]: r.data() for r in registros}

    @mlflow.trace(name="retriever_mcr", span_type=SpanType.RETRIEVER)
    def buscar(self, pergunta: str) -> list[Trecho]:
        citados = [r for r in extrair_refs(pergunta) if r.count("-") >= 2]   # só itens (cap-sec-item)
        vetorial = self.busca_vetorial(pergunta)
        textual = self.busca_textual(pergunta)

        pontos = _rrf(vetorial, textual)
        for item_id in citados:                  # citados explicitamente vão para o topo
            pontos[item_id] = pontos.get(item_id, 0.0) + 1.0
        escolhidos = sorted(pontos, key=pontos.get, reverse=True)[: self.k_final]

        dados = self.expandir(escolhidos)
        trechos = []
        for item_id in escolhidos:
            if item_id not in dados:             # id citado que não existe no grafo
                continue
            d = dados[item_id]
            origens = [nome for nome, lista in (("citado", citados), ("vetorial", vetorial), ("textual", textual))
                       if item_id in lista]
            trechos.append(Trecho(
                item_id=item_id, secao_id=d["secao_id"], secao_titulo=d["secao_titulo"],
                capitulo=d["capitulo"], texto=d["texto"], score=round(pontos[item_id], 4),
                origens=origens, fontes=d["fontes"], remissoes=d["remissoes"],
                normas=d["normas"], revogado=bool(d["revogado"]),
            ))
        return trechos


def formatar_contexto(trechos: list[Trecho]) -> str:
    """Monta o texto que vai para o LLM, com o id de cada item para ele poder citar."""
    blocos = []
    for t in trechos:
        partes = [f"### [MCR {t.item_id}] {t.capitulo} > {t.secao_titulo}"]
        if t.revogado:
            partes.append("(item revogado)")
        partes.append(t.texto)
        if t.fontes:
            partes.append("Fundamento: " + ", ".join(t.fontes))
        for r in t.remissoes:
            alvo = r.get("titulo") or (r.get("texto") or "")[:200]
            partes.append(f"Remete a MCR {r['id']}: {alvo}")
        for n in t.normas:
            partes.append(f"Norma não codificada que ajusta esta seção: Res CMN {n['numero']} — {n['tema']}")
        blocos.append("\n".join(partes))
    return "\n\n".join(blocos)


if __name__ == "__main__":
    import sys

    from graphrag_api.ingestao.carga_neo4j import conectar

    pergunta = " ".join(sys.argv[1:]) or "Quais são as condições do Pronaf Mulher?"
    driver = conectar()
    try:
        for t in RetrieverMCR(driver).buscar(pergunta):
            print(f"{t.score:.4f}  MCR {t.item_id:<10} {', '.join(t.origens):<25} {t.secao_titulo[:60]}")
    finally:
        driver.close()


