import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

@dataclass(frozen=True)
class Config:
    nvidia_api_key: str = os.getenv("NVIDIA_API_KEY", "")
    nvidia_base_url: str = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
    nvidia_model: str = os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3-ultra-550b-a55b")
    nemotron_raciocinio: bool = os.getenv("NEMOTRON_RACIOCINIO", "false").lower() == "true"
        # Embeddings: mesma API e mesma chave da NVIDIA
    embedding_base_url: str = os.getenv("EMBEDDING_BASE_URL", os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"))
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-8b")
    # O modelo gera 4096 dimensões; vetores menores (Matryoshka) economizam espaço com pouca perda.
    embedding_dim: int = int(os.getenv("EMBEDDING_DIM", "2048"))
    # O mxbai recomenda este prefixo nas CONSULTAS (não nos documentos).
    embedding_query_prefix: str = "Represent this sentence for searching relevant passages: "

    neo4j_uri: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user: str = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password: str = os.getenv("NEO4J_PASSWORD", "mcr-senha-123")

    mlflow_tracking_uri: str = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow_experiment: str = os.getenv("MLFLOW_EXPERIMENT", "graphrag-mcr")
        # Endereço do MLflow visto pelo navegador (no Docker, difere do usado pela API)
    mlflow_ui_url: str = os.getenv("MLFLOW_UI_URL", os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))

    mcr_pdf: str = os.getenv("MCR_PDF", "data/mcr.pdf")
    api_url: str = os.getenv("API_URL", "http://localhost:8000")


config = Config()
