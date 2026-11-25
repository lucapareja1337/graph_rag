"""
Divide os itens do MCR em chunks que cabem no mxbai-embed-large (máx. 512 tokens).

Em português o tokenizador do mxbai (WordPiece em inglês) gera ~1 token a cada 2,5–3 caracteres,
então usamos ~900 caracteres de corpo + um prefixo curto de contexto (~150).
O corte respeita as linhas (alíneas "a)", incisos "I -") sempre que possível.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from graphrag_api.ingestao.parser_mcr import MCR

MAX_CHARS = 900


@dataclass
class Chunk:
    id: str          # "10-4-3#0"
    item_id: str
    ordem: int
    texto: str       # texto que vai para o embedding (com prefixo de contexto)


def _prefixo(cap_titulo: str, sec_titulo: str, item_id: str) -> str:
    return f"[MCR {item_id}] {cap_titulo} > {sec_titulo}\n"


def _quebrar_linha_longa(linha: str, limite: int) -> list[str]:
    partes, atual = [], ""
    for frase in re.split(r"(?<=[.;:])\s+", linha):
        while len(frase) > limite:                 # frase gigante (tabelas): corta por palavras
            espaco = frase.rfind(" ", 0, limite)
            corte = espaco if espaco > 0 else limite
            partes.append((atual + " " + frase[:corte]).strip())
            atual, frase = "", frase[corte:]
        if len(atual) + len(frase) + 1 > limite and atual:
            partes.append(atual.strip())
            atual = ""
        atual += " " + frase
    if atual.strip():
        partes.append(atual.strip())
    return partes


def dividir_texto(texto: str, limite: int = MAX_CHARS) -> list[str]:
    blocos, atual = [], []
    tamanho = 0
    for linha in texto.splitlines():
        pedacos = _quebrar_linha_longa(linha, limite) if len(linha) > limite else [linha]
        for p in pedacos:
            if tamanho + len(p) + 1 > limite and atual:
                blocos.append("\n".join(atual))
                atual, tamanho = [], 0
            atual.append(p)
            tamanho += len(p) + 1
    if atual:
        blocos.append("\n".join(atual))
    return blocos


def gerar_chunks(mcr: MCR, limite: int = MAX_CHARS) -> list[Chunk]:
    chunks: list[Chunk] = []
    for cap in mcr.capitulos.values():
        for secao in cap.secoes.values():
            for item in secao.itens:
                prefixo = _prefixo(cap.titulo, secao.titulo, item.id)
                for ordem, bloco in enumerate(dividir_texto(item.texto, limite)):
                    chunks.append(Chunk(f"{item.id}#{ordem}", item.id, ordem, prefixo + bloco))
    return chunks