"""Redução de dimensionalidade para a Atividade 04: PCA e t-SNE.

Concentra o ajuste, as curvas de variância, as eigenimagens, as reconstruções
e a projeção t-SNE. Todas as funções recebem ``random_state`` explícito para
que os resultados sejam reproduzíveis.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split

from .config import REALWASTE_IMG_SIZE, SEED


# --------------------------------------------------------------------------
# PCA
# --------------------------------------------------------------------------
def ajustar_pca(
    X: np.ndarray,
    n_components: int | float | None = None,
    svd_solver: str = "auto",
    random_state: int = SEED,
) -> tuple[PCA, np.ndarray]:
    """Ajusta o PCA e devolve ``(modelo, scores)``.

    Use ``n_components=None`` para todas as componentes (``svd_solver="full"``)
    e ``svd_solver="randomized"`` quando pedir poucas componentes.
    """
    pca = PCA(
        n_components=n_components,
        svd_solver=svd_solver,
        random_state=random_state,
    )
    scores = pca.fit_transform(X)
    return pca, scores


def tabela_variancia(pca: PCA) -> pd.DataFrame:
    """Variância explicada por componente e acumulada."""
    razao = np.asarray(pca.explained_variance_ratio_, dtype=float)
    return pd.DataFrame(
        {
            "componente": np.arange(1, len(razao) + 1),
            "variancia_explicada": razao,
            "variancia_acumulada": np.cumsum(razao),
        }
    )


def componentes_para_variancia(
    pca: PCA,
    alvos: tuple[float, ...] = (0.80, 0.90, 0.95),
) -> dict[float, int]:
    """Número mínimo de componentes para atingir cada alvo de variância."""
    acumulada = np.cumsum(pca.explained_variance_ratio_)
    return {alvo: int(np.searchsorted(acumulada, alvo) + 1) for alvo in alvos}


def projetar(pca: PCA, X: np.ndarray, n_components: int = 2) -> np.ndarray:
    """Projeta ``X`` nas primeiras ``n_components`` componentes."""
    return pca.transform(X)[:, :n_components]


def eigenimagens(
    pca: PCA,
    img_size: tuple[int, int] = REALWASTE_IMG_SIZE,
    n: int = 8,
) -> np.ndarray:
    """Primeiras ``n`` componentes reorganizadas como imagens 32 x 32 x 3.

    Cada componente é normalizada por min-max individualmente apenas para
    exibição (os valores originais são negativos e positivos).
    """
    largura, altura = img_size
    componentes = pca.components_[:n].reshape(n, altura, largura, 3)
    minimo = componentes.min(axis=(1, 2, 3), keepdims=True)
    maximo = componentes.max(axis=(1, 2, 3), keepdims=True)
    return (componentes - minimo) / (maximo - minimo + 1e-12)


def reconstruir_com_pca(
    pca: PCA,
    X: np.ndarray,
    k: int,
) -> np.ndarray:
    """Reconstrói ``X`` usando apenas as ``k`` primeiras componentes."""
    scores = pca.transform(X)
    scores[:, k:] = 0.0
    return pca.inverse_transform(scores)


def erro_reconstrucao(
    X: np.ndarray,
    X_reconstruido: np.ndarray,
) -> dict[str, float]:
    """MSE e RMSE por imagem (média sobre atributos e amostras)."""
    erro = X - X_reconstruido
    mse = float(np.mean(erro ** 2))
    return {"mse": mse, "rmse": float(np.sqrt(mse))}


# --------------------------------------------------------------------------
# t-SNE
# --------------------------------------------------------------------------
def rodar_tsne(
    X: np.ndarray,
    perplexidade: float = 30,
    random_state: int = SEED,
    n_iter: int = 1000,
    verbose: bool = False,
) -> np.ndarray:
    """Projeta ``X`` (idealmente a saída de um PCA com ~50 componentes) em 2D."""
    parametros = dict(
        n_components=2,
        perplexity=perplexidade,
        # A inicialização por PCA é determinística e ignora ``random_state``;
        # com ela, duas sementes produzem exatamente a mesma projeção. Para
        # avaliar a estabilidade entre sementes, usamos a inicialização
        # aleatória, que de fato depende de ``random_state``.
        init="random",
        learning_rate="auto",
        random_state=random_state,
        verbose=0 if not verbose else 1,
    )
    try:
        tsne = TSNE(max_iter=n_iter, **parametros)
    except TypeError:  # scikit-learn antigo usa n_iter
        tsne = TSNE(n_iter=n_iter, **parametros)
    return tsne.fit_transform(X)


def comparar_perplexidades(
    X: np.ndarray,
    perplexidades: tuple[float, ...] = (5, 30, 50),
    seeds: tuple[int, ...] = (42, 7),
) -> dict[tuple[float, int], np.ndarray]:
    """Roda t-SNE para cada combinação (perplexidade, semente)."""
    resultados: dict[tuple[float, int], np.ndarray] = {}
    for perplexidade in perplexidades:
        for seed in seeds:
            resultados[(perplexidade, seed)] = rodar_tsne(
                X, perplexidade=perplexidade, random_state=seed
            )
    return resultados


# --------------------------------------------------------------------------
# Amostragem
# --------------------------------------------------------------------------
def subamostra_estratificada(
    y: np.ndarray,
    n: int = 300,
    random_state: int = SEED,
) -> np.ndarray:
    """Índices de uma subamostra estratificada por classe (para o dendrograma)."""
    indices = np.arange(len(y))
    if n >= len(y):
        return indices
    subamostra, _ = train_test_split(
        indices, train_size=n, stratify=y, random_state=random_state
    )
    return np.sort(subamostra)
