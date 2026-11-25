"""
Ingestão do MCR no Neo4j.

    uv run mcr-ingerir --simular          # só parser + chunks, sem banco
    uv run mcr-ingerir --limpar           # apaga o banco e carrega tudo
    uv run mcr-ingerir --sem-embeddings   # carrega só o grafo (rápido)
"""
import argparse
import json
import logging
import statistics
import time

from graphrag_api.config import config
from graphrag_api.ingestao.chunker import gerar_chunks
from graphrag_api.ingestao.parser_mcr import parse_mcr

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("ingestao")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf", default=config.mcr_pdf)
    ap.add_argument("--simular", action="store_true", help="não acessa o Neo4j nem a API de embeddings")
    ap.add_argument("--limpar", action="store_true", help="apaga todos os nós antes de carregar")
    ap.add_argument("--sem-embeddings", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    mcr = parse_mcr(args.pdf)
    itens = [i for _, i in mcr.itens()]
    log.info("parser: %d capítulos, %d seções, %d itens, %d normas não codificadas (%.1fs)",
             len(mcr.capitulos), sum(1 for _ in mcr.secoes()), len(itens),
             len(mcr.normas_nao_codificadas), time.perf_counter() - t0)

    chunks = gerar_chunks(mcr)
    tamanhos = [len(c.texto) for c in chunks]
    log.info("chunks: %d | caracteres: mediana %d, máx %d", len(chunks),
             statistics.median(tamanhos), max(tamanhos))

    if args.simular:
        exemplo = next(c for c in chunks if c.item_id == "10-4-1")
        print("\nExemplo de chunk:\n" + exemplo.texto[:600])
        return

    from graphrag_api.ingestao import carga_neo4j as carga
    from graphrag_api.ingestao.embeddings import gerar_embeddings

    driver = carga.conectar()
    try:
        if args.limpar:
            log.info("limpando o banco…")
            carga.limpar_banco(driver)
        carga.criar_esquema(driver)
        carga.carregar_estrutura(driver, mcr)
        carga.carregar_resolucoes(driver, mcr)
        carga.carregar_referencias(driver, mcr)
        carga.carregar_programas(driver, mcr)
        vetores = None
        if not args.sem_embeddings:
            vetores = gerar_embeddings([c.texto for c in chunks])
            barrados = [c.id for c, v in zip(chunks, vetores, strict=True) if v is None]
            if barrados:
                log.warning("%d chunks barrados pelo filtro de conteúdo da API (ficam sem vetor, "
                            "mas seguem na busca textual e no grafo): %s", len(barrados), ", ".join(barrados))
        carga.carregar_chunks(driver, chunks, vetores)
        print(json.dumps(carga.resumo(driver), indent=2, ensure_ascii=False))
    finally:
        driver.close()
    log.info("ingestão concluída em %.0fs", time.perf_counter() - t0)


if __name__ == "__main__":
    main()