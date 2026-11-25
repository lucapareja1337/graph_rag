"""
Catálogo fechado de programas e finalidades do MCR.

Detectados por regex (sem LLM) nos títulos e no texto dos itens. Um esquema
fechado mantém o grafo limpo; o Nemotron pode enriquecer depois o que ficar de fora.
"""
import re

# nome canônico -> (padrão regex, programa-pai)
PROGRAMAS: dict[str, tuple[str, str | None]] = {
    "Pronaf": (r"\bPronaf\b", None),
    "Pronaf Mais Alimentos": (r"\bPronaf Mais Alimentos\b", "Pronaf"),
    "Pronaf Agroindústria": (r"\bPronaf Agroind[úu]stria\b", "Pronaf"),
    "Pronaf Industrialização de Agroindústria Familiar": (r"\bPronaf Industrializa[çc][ãa]o\b", "Pronaf"),
    "Pronaf Floresta": (r"\bPronaf Floresta\b", "Pronaf"),
    "Pronaf Semiárido": (r"\bPronaf Semi[áa]rido\b", "Pronaf"),
    "Pronaf Mulher": (r"\bPronaf Mulher\b", "Pronaf"),
    "Pronaf Jovem": (r"\bPronaf Jovem\b", "Pronaf"),
    "Pronaf Cotas-Partes": (r"\bPronaf Cotas-?\s?Partes\b", "Pronaf"),
    "Pronaf Agroecologia": (r"\bPronaf Agroecologia\b", "Pronaf"),
    "Pronaf Bioeconomia": (r"\bPronaf Bioeconomia\b", "Pronaf"),
    "Pronaf Produtivo Orientado": (r"\bPronaf Produtivo Orientado\b", "Pronaf"),
    "PGPAF": (r"\bPGPAF\b", "Pronaf"),
    "Pronamp": (r"\bPronamp\b", None),
    "Funcafé": (r"\bFuncaf[ée]\b", None),
    "FAC": (r"\bFAC\b|Financiamento para Aquisi[çc][ãa]o de Caf[ée]", "Funcafé"),
    "Proagro": (r"\bProagro\b(?! Mais)", None),
    "Proagro Mais": (r"\bProagro Mais\b", "Proagro"),
    "InvestAgro": (r"\bInvestAgro\b", None),
    "Procap-Agro": (r"\bProcap-?Agro\b", "InvestAgro"),
    "Proirriga": (r"\bProirriga\b", "InvestAgro"),
    "Inovagro": (r"\bInovagro\b", "InvestAgro"),
    "Moderfrota": (r"\bModerfrota\b", "InvestAgro"),
    "Prodecoop": (r"\bProdecoop\b", "InvestAgro"),
    "RenovAgro": (r"\bRenovAgro\b", "InvestAgro"),
    "PCA": (r"\bPCA\b|Constru[çc][ãa]o e Amplia[çc][ãa]o de Armaz[ée]ns", "InvestAgro"),
    "FNO": (r"\bFNO\b", "Fundos Constitucionais"),
    "FNE": (r"\bFNE\b", "Fundos Constitucionais"),
    "FCO": (r"\bFCO\b", "Fundos Constitucionais"),
    "Fundos Constitucionais": (r"Fundos? Constitucion(?:al|ais) de Financiamento", None),
    "Fundo de Terras e da Reforma Agrária": (r"Fundo de Terras e da Reforma Agr[áa]ria", None),
}

FINALIDADES: dict[str, str] = {
    "Custeio": r"\bcusteio\b",
    "Investimento": r"\binvestimento\b",
    "Comercialização": r"\bcomercializa[çc][ãa]o\b",
    "Industrialização": r"\bindustrializa[çc][ãa]o\b",
}

_PROG_RE = {nome: re.compile(p, re.IGNORECASE if nome.startswith("Fundo") else 0) for nome, (p, _) in PROGRAMAS.items()}
_FIN_RE = {nome: re.compile(p, re.IGNORECASE) for nome, p in FINALIDADES.items()}


def programas_em(texto: str) -> list[str]:
    return [nome for nome, rx in _PROG_RE.items() if rx.search(texto)]


def finalidades_em(texto: str) -> list[str]:
    return [nome for nome, rx in _FIN_RE.items() if rx.search(texto)]