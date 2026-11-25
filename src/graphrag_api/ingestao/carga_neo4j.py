"""
Carrega o MCR no Neo4j: estrutura, resoluções, referências, programas, chunks e embeddings.

Modelo do grafo
  (:Capitulo)-[:TEM_SECAO]->(:Secao)-[:TEM_ITEM]->(:Item)-[:TEM_CHUNK]->(:Chunk)
  (:Chunk)-[:PROXIMO]->(:Chunk)                       sequência dentro do item
  (:Item)-[:FUNDAMENTADO_EM {artigo}]->(:Resolucao)   "(Res CMN 4.883 art 1º)"
  (:Item)-[:REFERENCIA]->(:Item|:Secao)               "MCR 6-1-2", "MCR 6-2"
  (:Resolucao)-[:CITA]->(:Resolucao)                  normas não codificadas
  (:Resolucao)-[:AJUSTA]->(:Secao)                    normas não codificadas
  (:Resolucao)-[:REFERENCIA]->(:Secao|:Item)
  (:Capitulo|:Secao)-[:TRATA_DE]->(:Programa)         pelo título
  (:Item)-[:MENCIONA]->(:Programa)                    pelo texto
  (:Programa)-[:SUBPROGRAMA_DE]->(:Programa)
  (:Secao)-[:TEM_FINALIDADE]->(:Finalidade)
"""
from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator

from neo4j import Driver, GraphDatabase

from graphrag_api.config import config
from graphrag_api.ingestao.catalogo import PROGRAMAS, finalidades_em, programas_em
from graphrag_api.ingestao.chunker import Chunk
from graphrag_api.ingestao.parser_mcr import MCR, extrair_refs

log = logging.getLogger(__name__)

LOTE = 500

ESQUEMA = [
    "CREATE CONSTRAINT capitulo_num IF NOT EXISTS FOR (n:Capitulo) REQUIRE n.num IS UNIQUE",
    "CREATE CONSTRAINT secao_id IF NOT EXISTS FOR (n:Secao) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT item_id IF NOT EXISTS FOR (n:Item) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (n:Chunk) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT resolucao_id IF NOT EXISTS FOR (n:Resolucao) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT programa_nome IF NOT EXISTS FOR (n:Programa) REQUIRE n.nome IS UNIQUE",
    "CREATE CONSTRAINT finalidade_nome IF NOT EXISTS FOR (n:Finalidade) REQUIRE n.nome IS UNIQUE",
    (
        "CREATE FULLTEXT INDEX chunk_texto IF NOT EXISTS FOR (c:Chunk) ON EACH [c.texto] "
        "OPTIONS {indexConfig: {`fulltext.analyzer`: 'brazilian'}}"
    ),
]


def _lotes(dados: list, tamanho: int = LOTE) -> Iterator[list]:
    for i in range(0, len(dados), tamanho):
        yield dados[i:i + tamanho]


def _executar(driver: Driver, cypher: str, linhas: list[dict]) -> None:
    for lote in _lotes(linhas):
        driver.execute_query(cypher, linhas=lote)


def conectar() -> Driver:
    driver = GraphDatabase.driver(config.neo4j_uri, auth=(config.neo4j_user, config.neo4j_password))
    driver.verify_connectivity()
    return driver


def limpar_banco(driver: Driver) -> None:
    # CALL ... IN TRANSACTIONS exige transação implícita (session.run), não execute_query
    with driver.session() as sessao:
        sessao.run("MATCH (n) CALL (n) { DETACH DELETE n } IN TRANSACTIONS OF 5000 ROWS").consume()

def _recriar_indice_se_dimensao_mudou(driver: Driver, dim: int) -> None:
    """Um índice vetorial tem dimensão fixa. Ao trocar de modelo (ou de EMBEDDING_DIM),
    o índice antigo precisa ser apagado; senão os vetores novos não são indexados."""
    registros, _, _ = driver.execute_query(
        "SHOW VECTOR INDEXES YIELD name, options WHERE name = 'chunk_embedding' RETURN options")
    if not registros:
        return
    atual = registros[0]["options"]["indexConfig"].get("vector.dimensions")
    if atual != dim:
        log.warning("índice vetorial com %s dimensões; recriando com %d", atual, dim)
        driver.execute_query("DROP INDEX chunk_embedding")
        driver.execute_query("MATCH (c:Chunk) WHERE c.embedding IS NOT NULL REMOVE c.embedding")


def criar_esquema(driver: Driver) -> None:
    for comando in ESQUEMA:
        driver.execute_query(comando)
    dim = int(config.embedding_dim)  # OPTIONS não aceita parâmetros: valor interpolado (inteiro)
    _recriar_indice_se_dimensao_mudou(driver, dim)
    driver.execute_query(
        "CREATE VECTOR INDEX chunk_embedding IF NOT EXISTS FOR (c:Chunk) ON c.embedding "
        f"OPTIONS {{indexConfig: {{`vector.dimensions`: {dim}, `vector.similarity_function`: 'cosine'}}}}"
    )


def carregar_estrutura(driver: Driver, mcr: MCR) -> None:
    caps, secoes, itens = [], [], []
    for cap in mcr.capitulos.values():
        caps.append({"num": cap.num, "titulo": cap.titulo})
        for s in cap.secoes.values():
            secoes.append({
                "id": s.id, "num": s.num, "titulo": s.titulo, "cap": cap.num, "tabela": s.tabela,
                "atualizacao": s.atualizacao, "data_atualizacao": s.data_atualizacao,
                "pagina_inicial": s.paginas[0] if s.paginas else None,
                "pagina_final": s.paginas[-1] if s.paginas else None,
            })
            for ordem, i in enumerate(s.itens):
                itens.append({"id": i.id, "num": i.num, "texto": i.texto, "revogado": i.revogado,
                              "secao": s.id, "ordem": ordem})

    _executar(driver, "UNWIND $linhas AS l MERGE (c:Capitulo {num: l.num}) SET c.titulo = l.titulo", caps)
    _executar(driver, """
        UNWIND $linhas AS l
        MATCH (c:Capitulo {num: l.cap})
        MERGE (s:Secao {id: l.id})
        SET s += l {.num, .titulo, .tabela, .atualizacao, .data_atualizacao, .pagina_inicial, .pagina_final}
        MERGE (c)-[:TEM_SECAO]->(s)""", secoes)
    _executar(driver, """
        UNWIND $linhas AS l
        MATCH (s:Secao {id: l.secao})
        MERGE (i:Item {id: l.id})
        SET i += l {.num, .texto, .revogado, .ordem}
        MERGE (s)-[:TEM_ITEM]->(i)""", itens)
    log.info("estrutura: %d capítulos, %d seções, %d itens", len(caps), len(secoes), len(itens))


def carregar_resolucoes(driver: Driver, mcr: MCR) -> None:
    fundamentos = [
        {"item": i.id, "res": f.id, "orgao": f.orgao, "numero": f.numero, "artigo": f.artigo}
        for _, i in mcr.itens() for f in i.fontes
    ]
    _executar(driver, """
        UNWIND $linhas AS l
        MATCH (i:Item {id: l.item})
        MERGE (r:Resolucao {id: l.res}) ON CREATE SET r.orgao = l.orgao, r.numero = l.numero
        MERGE (i)-[f:FUNDAMENTADO_EM {artigo: coalesce(l.artigo, '')}]->(r)""", fundamentos)

    normas = [{"id": f"CMN-{n.numero}", "numero": n.numero, "tema": n.tema,
               "cita": [f"CMN-{c}" for c in n.resolucoes_citadas],
               "ajusta": n.secoes_citadas, "refs": extrair_refs(n.tema)}
              for n in mcr.normas_nao_codificadas]
    _executar(driver, """
        UNWIND $linhas AS l
        MERGE (r:Resolucao {id: l.id})
        SET r.orgao = 'CMN', r.numero = l.numero, r.tema = l.tema, r.codificada = false
        WITH r, l
        CALL (r, l) {
          UNWIND l.cita AS alvo
          MERGE (o:Resolucao {id: alvo}) ON CREATE SET o.orgao = 'CMN', o.numero = substring(alvo, 4)
          MERGE (r)-[:CITA]->(o)
        }
        CALL (r, l) {
          UNWIND l.ajusta AS sid
          MATCH (s:Secao {id: sid})
          MERGE (r)-[:AJUSTA]->(s)
        }
        CALL (r, l) {
          UNWIND l.refs AS ref
          MATCH (alvo) WHERE (alvo:Secao OR alvo:Item) AND alvo.id = ref
          MERGE (r)-[:REFERENCIA]->(alvo)
        }""", normas)
    log.info("resoluções: %d fundamentos, %d normas não codificadas", len(fundamentos), len(normas))


def carregar_referencias(driver: Driver, mcr: MCR) -> None:
    refs = [{"de": i.id, "para": r} for _, i in mcr.itens() for r in i.refs]
    _executar(driver, """
        UNWIND $linhas AS l
        MATCH (a:Item {id: l.de})
        MATCH (b) WHERE (b:Item OR b:Secao) AND b.id = l.para
        MERGE (a)-[:REFERENCIA]->(b)""", refs)
    log.info("referências cruzadas: %d", len(refs))


def carregar_programas(driver: Driver, mcr: MCR) -> None:
    progs = [{"nome": n, "pai": pai} for n, (_, pai) in PROGRAMAS.items()]
    _executar(driver, """
        UNWIND $linhas AS l
        MERGE (p:Programa {nome: l.nome})
        WITH p, l WHERE l.pai IS NOT NULL
        MERGE (pai:Programa {nome: l.pai})
        MERGE (p)-[:SUBPROGRAMA_DE]->(pai)""", progs)

    trata_cap = [{"cap": c.num, "prog": p} for c in mcr.capitulos.values() for p in programas_em(c.titulo)]
    trata_sec, finalidades, mencoes = [], [], []
    for cap in mcr.capitulos.values():
        for s in cap.secoes.values():
            trata_sec += [{"sec": s.id, "prog": p} for p in programas_em(s.titulo)]
            finalidades += [{"sec": s.id, "fin": f} for f in finalidades_em(s.titulo)]
            mencoes += [{"item": i.id, "prog": p} for i in s.itens for p in programas_em(i.texto)]

    _executar(driver, """UNWIND $linhas AS l MATCH (c:Capitulo {num: l.cap}), (p:Programa {nome: l.prog})
                         MERGE (c)-[:TRATA_DE]->(p)""", trata_cap)
    _executar(driver, """UNWIND $linhas AS l MATCH (s:Secao {id: l.sec}), (p:Programa {nome: l.prog})
                         MERGE (s)-[:TRATA_DE]->(p)""", trata_sec)
    _executar(driver, """UNWIND $linhas AS l MATCH (s:Secao {id: l.sec}) MERGE (f:Finalidade {nome: l.fin})
                         MERGE (s)-[:TEM_FINALIDADE]->(f)""", finalidades)
    _executar(driver, """UNWIND $linhas AS l MATCH (i:Item {id: l.item}), (p:Programa {nome: l.prog})
                         MERGE (i)-[:MENCIONA]->(p)""", mencoes)
    log.info("programas: %d trata_de, %d finalidades, %d menções",
             len(trata_cap) + len(trata_sec), len(finalidades), len(mencoes))


def carregar_chunks(driver: Driver, chunks: list[Chunk], embeddings: Iterable[list[float]] | None) -> None:
    vetores = list(embeddings) if embeddings is not None else [None] * len(chunks)
    linhas = [{"id": c.id, "item": c.item_id, "ordem": c.ordem, "texto": c.texto, "embedding": v}
              for c, v in zip(chunks, vetores, strict=True)]
    _executar(driver, """
        UNWIND $linhas AS l
        MATCH (i:Item {id: l.item})
        MERGE (c:Chunk {id: l.id})
        SET c.texto = l.texto, c.ordem = l.ordem
        FOREACH (_ IN CASE WHEN l.embedding IS NULL THEN [] ELSE [1] END |
                 SET c.embedding = l.embedding)
        MERGE (i)-[:TEM_CHUNK]->(c)""", linhas)
    driver.execute_query("""
        MATCH (i:Item)-[:TEM_CHUNK]->(c:Chunk)
        WITH i, c ORDER BY c.ordem
        WITH i, collect(c) AS cs
        UNWIND range(0, size(cs) - 2) AS k
        WITH cs[k] AS a, cs[k + 1] AS b
        MERGE (a)-[:PROXIMO]->(b)""")
    log.info("chunks: %d (com embedding: %s)", len(linhas), embeddings is not None)


def resumo(driver: Driver) -> list[dict]:
    registros, _, _ = driver.execute_query(
        "MATCH (n) RETURN labels(n)[0] AS rotulo, count(*) AS total ORDER BY total DESC")
    return [r.data() for r in registros]