"""
Parser do Manual de Crédito Rural (MCR) — extrai a estrutura sem usar LLM.

Saída: capítulos → seções → itens, com as resoluções que fundamentam cada item,
as referências cruzadas "MCR x-y-z" e a tabela de "Normas não codificadas".

As páginas de DOCUMENTOS (formulários, leiaute do Sicor) ficam de fora nesta versão.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

# ---------------------------------------------------------------- padrões
LINHA_SEPARADORA = re.compile(r"^\s*_{20,}\s*$", re.MULTILINE)
CABECALHO = re.compile(
    r"CAPÍTULO\s*:\s*(?P<cap_titulo>[^\n]+?)\s+-\s+(?P<cap>\d+)\s*(?:\(\*\))?\s*"
    r"SEÇÃO\s*:\s*(?P<sec_titulo>.+?)\s+-\s+(?P<sec>\d+(?:-[A-Z])?)\s*(?:\(\*\))?\s*\n",
    re.DOTALL,
)
LINHA_DATADA = re.compile(
    r"^\s*(Atualização MCR|Resolução CMN|Resolução BCB|Instrução Normativa)\b.*\d{4}\s*$", re.MULTILINE
)
ATUALIZACAO = re.compile(r"Atualização MCR nº (\d+), de (\d{1,2} de \w+ de \d{4})")
INICIO_ITEM = re.compile(r"^[ \t]*(?P<num>\d{1,2}(?:-[A-Z])?) ?- ", re.MULTILINE)  # tolera "3- " e " 2 - "
CITACAO = re.compile(r"\(((?:Res|Resolução|Lei|Dec)[^()]{0,200})\)")
RESOLUCAO = re.compile(
    r"Res(?:olução)?\.?\s*(?P<orgao>CMN|BCB)?\s*(?:n[º°o]\.?\s*)?"
    r"(?P<num>\d{1,2}\.\d{3}|\d{1,4})(?:,?\s*art\.?\s*(?P<art>\d+)[º°]?(?:-[A-Z])?)?"
)
REF_MCR = re.compile(r"MCR (\d{1,2})-(\d{1,2}(?:-[A-Z])?)(?:-(\d{1,2}(?:-[A-Z])?))?(?![\d])")
# tabela de normas não codificadas: o número vem numa linha e o tema nas seguintes
NORMA_NAO_CODIFICADA = re.compile(r"^(\d\.\d{3})(?:\s+(.+))?$")


# ---------------------------------------------------------------- modelos
@dataclass
class Fonte:
    orgao: str          # CMN | BCB
    numero: str         # "4.883"
    artigo: str | None  # "1"

    @property
    def id(self) -> str:
        return f"{self.orgao}-{self.numero}"


@dataclass
class Item:
    id: str                       # "10-4-3"
    num: str                      # "3"
    texto: str
    fontes: list[Fonte] = field(default_factory=list)
    refs: list[str] = field(default_factory=list)   # ids "6-2" (seção) ou "6-1-2" (item)
    revogado: bool = False


@dataclass
class Secao:
    id: str                       # "10-4"
    num: str
    titulo: str
    atualizacao: int | None = None
    data_atualizacao: str | None = None
    paginas: list[int] = field(default_factory=list)
    itens: list[Item] = field(default_factory=list)
    tabela: bool = False
    _texto: list[str] = field(default_factory=list, repr=False)


@dataclass
class Capitulo:
    num: int
    titulo: str
    secoes: dict[str, Secao] = field(default_factory=dict)


@dataclass
class NormaNaoCodificada:
    numero: str
    tema: str
    resolucoes_citadas: list[str] = field(default_factory=list)
    secoes_citadas: list[str] = field(default_factory=list)


@dataclass
class MCR:
    capitulos: dict[int, Capitulo]
    normas_nao_codificadas: list[NormaNaoCodificada]

    def secoes(self):
        for c in self.capitulos.values():
            yield from c.secoes.values()

    def itens(self):
        for s in self.secoes():
            for i in s.itens:
                yield s, i


# ---------------------------------------------------------------- utilidades
def _num_inteiro(num: str) -> int:
    return int(num.split("-")[0])


def _normalizar(texto: str) -> str:
    linhas = [l.rstrip() for l in texto.splitlines()]
    texto = "\n".join(l for l in linhas if l.strip() and l.strip() != "(*)")  # (*) = marca de alteração
    texto = re.sub(r"[ \t]+", " ", texto)
    return texto.strip()


def _limpar_rodape(corpo: str) -> str:
    linhas = corpo.rstrip().splitlines()
    while linhas and re.fullmatch(r"\s*(\(\*\)|\d{1,3})?\s*", linhas[-1]):
        linhas.pop()
    return "\n".join(linhas)


def extrair_fontes(texto: str) -> list[Fonte]:
    fontes, vistos = [], set()
    for cit in CITACAO.findall(texto):
        for m in RESOLUCAO.finditer(cit):
            num = m["num"]
            orgao = m["orgao"] or ("CMN" if "." in num else "BCB")
            chave = (orgao, num, m["art"])
            if chave not in vistos:
                vistos.add(chave)
                fontes.append(Fonte(orgao, num, m["art"]))
    return fontes


def extrair_refs(texto: str) -> list[str]:
    refs = []
    for cap, sec, item in REF_MCR.findall(texto):
        ref = f"{cap}-{sec}-{item}" if item else f"{cap}-{sec}"
        if ref not in refs:
            refs.append(ref)
    return refs


# ---------------------------------------------------------------- parsing
def _dividir_itens(secao: Secao) -> None:
    """Divide o texto da seção em itens, exigindo numeração crescente
    (evita confundir uma linha que começa com 'N - ' no meio de um item).

    Seções em formato de tabela (ex.: Cap. 7, encargos e limites) repetem a
    numeração a cada bloco; nesse caso os itens viram blocos sequenciais
    ("7-6-b3") e a seção é marcada como tabela."""
    texto = "\n".join(secao._texto)
    cortes, ultimo = [], 0
    for m in INICIO_ITEM.finditer(texto):
        n = _num_inteiro(m["num"])
        if (not cortes and n <= 5) or (cortes and ultimo <= n <= ultimo + 3):
            cortes.append(m)
            ultimo = n
    nums = [m["num"] for m in cortes]
    secao.tabela = len(nums) != len(set(nums))
    if secao.tabela:  # recorta em todas as linhas "N - " e numera em sequência
        cortes = list(INICIO_ITEM.finditer(texto))
    preambulo = _normalizar(texto[: cortes[0].start()]) if cortes else _normalizar(texto)
    cortes_txt = [("0", preambulo)] if len(preambulo) > 40 else []
    for i, m in enumerate(cortes):
        fim = cortes[i + 1].start() if i + 1 < len(cortes) else len(texto)
        cortes_txt.append((m["num"], _normalizar(texto[m.start():fim])))
    for seq, (num, bruto) in enumerate(cortes_txt, start=1):
        num_id = f"b{seq}" if secao.tabela else num
        item_id = f"{secao.id}-{num_id}"
        secao.itens.append(Item(
            id=item_id,
            num=num_id,
            texto=bruto,
            fontes=extrair_fontes(bruto),
            refs=[r for r in extrair_refs(bruto) if r != item_id],
            revogado=bool(re.match(r"^\S+ - \(?Revogad[oa]", bruto)),
        ))
    secao._texto.clear()


def _parse_normas_nao_codificadas(paginas: list[str]) -> list[NormaNaoCodificada]:
    normas: list[NormaNaoCodificada] = []
    for texto in paginas:
        for l in texto.splitlines():
            l = l.strip()
            if not l or LINHA_SEPARADORA.match(l) or ATUALIZACAO.search(l):
                continue
            if l.startswith(("MANUAL DE CRÉDITO RURAL", "Normas não codificadas", "Resoluções CMN")) or l == "Tema":
                continue
            if re.fullmatch(r"\d{1,3}", l):
                continue
            if m := NORMA_NAO_CODIFICADA.match(l):
                normas.append(NormaNaoCodificada(m[1], m[2] or ""))
            elif normas:
                normas[-1].tema += " " + l
    for n in normas:
        n.tema = re.sub(r"\s+", " ", n.tema).strip()
        n.resolucoes_citadas = sorted(
            {r for r in re.findall(r"\b(\d\.\d{3})\b", n.tema) if r != n.numero}
        )
        n.secoes_citadas = [
            f"{c}-{s}"
            for s, c in re.findall(r"Seção (\d+(?:-[A-Z])?)\b[^()]*(?:\([^)]*\))?\s*do Capítulo (\d+)", n.tema)
        ]
    return normas


def parse_mcr(caminho_pdf: str | Path) -> MCR:
    doc = pymupdf.open(caminho_pdf)
    capitulos: dict[int, Capitulo] = {}
    paginas_normas: list[str] = []

    for idx, pagina in enumerate(doc):
        texto = pagina.get_text()
        if "Normas não codificadas no MCR" in texto:
            paginas_normas.append(texto)
            continue

        m = CABECALHO.search(texto)
        if not m:
            continue  # índice, documentos etc.
        corpo = LINHA_DATADA.sub("", LINHA_SEPARADORA.sub("", texto[m.end():]))

        cap_num = int(m["cap"])
        cap = capitulos.setdefault(cap_num, Capitulo(cap_num, m["cap_titulo"].strip()))
        sec_id = f"{cap_num}-{m['sec']}"
        secao = cap.secoes.get(sec_id)
        if secao is None:
            secao = Secao(id=sec_id, num=m["sec"], titulo=re.sub(r"\s+", " ", m["sec_titulo"]).strip())
            cap.secoes[sec_id] = secao
        if u := ATUALIZACAO.search(texto):
            versao = int(u[1])
            if secao.atualizacao is None or versao > secao.atualizacao:
                secao.atualizacao, secao.data_atualizacao = versao, u[2]
        secao.paginas.append(idx + 1)
        secao._texto.append(_limpar_rodape(corpo))

    for cap in capitulos.values():
        for secao in cap.secoes.values():
            _dividir_itens(secao)

    return MCR(capitulos=dict(sorted(capitulos.items())),
               normas_nao_codificadas=_parse_normas_nao_codificadas(paginas_normas))


if __name__ == "__main__":
    import sys

    mcr = parse_mcr(sys.argv[1] if len(sys.argv) > 1 else "data/mcr.pdf")
    n_itens = sum(1 for _ in mcr.itens())
    print(f"{len(mcr.capitulos)} capítulos | {sum(1 for _ in mcr.secoes())} seções | {n_itens} itens | "
          f"{len(mcr.normas_nao_codificadas)} normas não codificadas")
    for c in mcr.capitulos.values():
        print(f"  Cap {c.num:>2} {c.titulo[:60]:<60} {len(c.secoes):>2} seções "
              f"{sum(len(s.itens) for s in c.secoes.values()):>4} itens")