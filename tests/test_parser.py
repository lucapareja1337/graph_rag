"""Testes do parser e do chunker com o PDF real (pulados se o PDF não estiver em data/)."""
from pathlib import Path

import pytest

from graphrag_api.ingestao.chunker import dividir_texto, gerar_chunks
from graphrag_api.ingestao.parser_mcr import extrair_fontes, extrair_refs, parse_mcr

PDF = Path(__file__).resolve().parents[1] / "data" / "mcr.pdf"


def test_extrair_fontes():
    fontes = extrair_fontes("texto (Res CMN nº 4.889 art 1º; Res CMN nº 5.021 art 8º)")
    assert [(f.id, f.artigo) for f in fontes] == [("CMN-4.889", "1"), ("CMN-5.021", "8")]


def test_extrair_refs():
    assert extrair_refs("ver MCR 6-2, MCR 6-1-2 e MCR 10-2-3-“d”") == ["6-2", "6-1-2", "10-2-3"]


def test_dividir_texto_respeita_limite():
    texto = "\n".join(f"{c}) alínea com algum texto de exemplo " * 5 for c in "abcdefghij")
    assert all(len(b) <= 300 for b in dividir_texto(texto, 300))


@pytest.fixture(scope="module")
def mcr():
    if not PDF.exists():
        pytest.skip("coloque o manual em data/mcr.pdf")
    return parse_mcr(PDF)


def test_estrutura(mcr):
    assert len(mcr.capitulos) == 12
    assert sum(1 for _ in mcr.secoes()) == 100
    assert len(mcr.normas_nao_codificadas) >= 29
    assert "Pronaf" in mcr.capitulos[10].titulo


def test_ids_unicos_e_sequencia(mcr):
    ids = [i.id for _, i in mcr.itens()]
    assert len(ids) == len(set(ids))
    for s in mcr.secoes():
        if s.tabela:
            continue
        nums = [int(i.num.split("-")[0]) for i in s.itens if i.num != "0"]
        assert set(range(1, max(nums) + 1)) <= set(nums), f"buraco na seção {s.id}"


def test_referencias_resolvem(mcr):
    ids = {i.id for _, i in mcr.itens()} | {s.id for s in mcr.secoes()}
    refs = [r for _, i in mcr.itens() for r in i.refs]
    assert sum(r in ids for r in refs) / len(refs) > 0.95


def test_chunks_pequenos(mcr):
    assert max(len(c.texto) for c in gerar_chunks(mcr)) < 1300