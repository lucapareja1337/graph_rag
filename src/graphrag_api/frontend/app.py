"""
Interface de chat do GraphRAG do MCR.

O frontend não acessa Neo4j nem o LLM: ele só conversa com a API (FastAPI).

    uv run streamlit run src/graphrag_api/frontend/app.py
"""
from __future__ import annotations

import re

import httpx
import streamlit as st

from graphrag_api.config import config

TIMEOUT = httpx.Timeout(10.0, read=180.0)   # o LLM pode levar até alguns minutos
CITACAO = re.compile(r"\[MCR ([0-9A-Zb-]+)\]")

st.set_page_config(page_title="MCR · GraphRAG", page_icon="🌾", layout="centered")


# ---------------------------------------------------------------- acesso à API
def api_ok() -> tuple[bool, str]:
    try:
        r = httpx.get(f"{config.api_url}/health", timeout=5.0)
        return r.status_code == 200, r.json().get("detail", "") if r.status_code != 200 else ""
    except httpx.HTTPError as e:
        return False, str(e)


def perguntar(pergunta: str) -> dict:
    r = httpx.post(f"{config.api_url}/perguntar", json={"pergunta": pergunta}, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=3600, show_spinner=False)
def obter_item(item_id: str) -> dict | None:
    r = httpx.get(f"{config.api_url}/itens/{item_id}", timeout=10.0)
    return r.json() if r.status_code == 200 else None


# ---------------------------------------------------------------- exibição
def destacar_citacoes(texto: str, invalidas: list[str]) -> str:
    """Citações válidas em negrito; inválidas riscadas e marcadas."""
    def trocar(m: re.Match) -> str:
        item = m.group(1)
        return f"~~MCR {item}~~ ⚠️" if item in invalidas else f"**[MCR {item}]**"
    return CITACAO.sub(trocar, texto)


def mostrar_resposta(dados: dict) -> None:
    st.markdown(destacar_citacoes(dados["resposta"], dados["citacoes_invalidas"]))

    if dados["citacoes_invalidas"]:
        st.warning("Citações que não estavam no contexto recuperado (possível alucinação): "
                   + ", ".join(f"MCR {c}" for c in dados["citacoes_invalidas"]))

    if dados["trechos"]:
        with st.expander(f"📚 Fontes consultadas ({len(dados['trechos'])})"):
            for t in dados["trechos"]:
                st.markdown(f"**MCR {t['item_id']}** — {t['capitulo']} › {t['secao']}")
                st.caption(f"busca: {', '.join(t['origens'])} · score {t['score']:.4f}"
                           + (f" · fundamento: {', '.join(t['fontes'])}" if t["fontes"] else ""))
                item = obter_item(t["item_id"])
                if item:
                    st.text(item["texto"][:1500] + ("…" if len(item["texto"]) > 1500 else ""))
                st.divider()

    if dados.get("trace_id"):
        st.caption(f"Rastreamento MLflow: `{dados['trace_id']}`")


# ---------------------------------------------------------------- barra lateral
with st.sidebar:
    st.header("🌾 MCR · GraphRAG")
    st.write("Perguntas sobre o **Manual de Crédito Rural** do Banco Central.")
    ok, detalhe = api_ok()
    if ok:
        st.success("API conectada")
    else:
        st.error(f"API indisponível em {config.api_url}")
        st.caption(detalhe)
    st.caption(f"Rastreamentos: [{config.mlflow_ui_url}]({config.mlflow_ui_url})")
    if st.button("🗑️ Limpar conversa", width="stretch"):
        st.session_state.mensagens = []
        st.rerun()
    st.divider()
    st.caption("Exemplos")
    exemplos = [
        "Quais são as condições do Pronaf Mulher?",
        "O que diz o MCR 10-4-1?",
        "Quais finalidades o Moderfrota financia?",
    ]
    for ex in exemplos:
        if st.button(ex, width="stretch"):
            st.session_state.pergunta_exemplo = ex


# ---------------------------------------------------------------- chat
if "mensagens" not in st.session_state:
    st.session_state.mensagens = []   # [{"papel": "user"|"assistant", "conteudo": str|dict}]

st.title("Manual de Crédito Rural")
st.caption("Respostas com base no MCR, com os itens citados e verificados.")

for msg in st.session_state.mensagens:
    with st.chat_message(msg["papel"]):
        if msg["papel"] == "user":
            st.markdown(msg["conteudo"])
        elif isinstance(msg["conteudo"], dict):
            mostrar_resposta(msg["conteudo"])
        else:
            st.error(msg["conteudo"])

pergunta = st.chat_input("Pergunte sobre o MCR…") or st.session_state.pop("pergunta_exemplo", None)

if pergunta:
    st.session_state.mensagens.append({"papel": "user", "conteudo": pergunta})
    with st.chat_message("user"):
        st.markdown(pergunta)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Consultando o manual…"):
                dados = perguntar(pergunta)
            mostrar_resposta(dados)
            st.session_state.mensagens.append({"papel": "assistant", "conteudo": dados})
        except httpx.HTTPStatusError as e:
            erro = f"A API respondeu com erro {e.response.status_code}: {e.response.text[:300]}"
            st.error(erro)
            st.session_state.mensagens.append({"papel": "assistant", "conteudo": erro})
        except httpx.HTTPError as e:
            erro = f"Não foi possível falar com a API ({config.api_url}): {e}"
            st.error(erro)
            st.session_state.mensagens.append({"papel": "assistant", "conteudo": erro})