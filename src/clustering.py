"""Agrupamento e avaliação para a Atividade 04.

Reúne K-Means, agrupamento hierárquico aglomerativo, DBSCAN, as métricas
internas (Silhouette, Davies-Bouldin, Calinski-Harabasz), as externas (ARI e
NMI), a pureza dos grupos, a estabilidade e a curva k-distância.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors

from .config import SEED

METRICAS_INTERNAS = ["silhouette", "davies_bouldin", "calinski_harabasz"]
METRICAS_EXTERNAS = ["ari", "nmi"]


# --------------------------------------------------------------------------
# Métricas
# --------------------------------------------------------------------------
def metricas_internas(
    X: np.ndarray,
    labels: np.ndarray,
    random_state: int = SEED,
    max_silhouette: int = 2000,
) -> dict[str, float | int]:
    """Métricas internas calculadas no mesmo espaço em que se agrupou.

    Pontos de ruído do DBSCAN (rótulo ``-1``) são excluídos, pois não
    pertencem a nenhum grupo. Se sobrar menos de 2 grupos, as métricas são
    ``NaN``.
    """
    labels = np.asarray(labels)
    mascara = labels != -1
    grupos = np.unique(labels[mascara])
    n_ruidos = int((~mascara).sum())

    resultado: dict[str, float | int] = {
        "n_grupos": int(len(grupos)),
        "n_ruidos": n_ruidos,
        "silhouette": float("nan"),
        "davies_bouldin": float("nan"),
        "calinski_harabasz": float("nan"),
    }
    X_validos = X[mascara]
    labels_validos = labels[mascara]
    n = len(labels_validos)

    # O Silhouette exige 2 <= n_grupos <= n_amostras - 1. O DBSCAN pode
    # produzir um grupo por ponto (ou quase isso) quando eps é pequeno demais.
    if len(grupos) < 2 or len(grupos) >= n:
        return resultado

    amostra = None if n <= max_silhouette else max_silhouette
    resultado["silhouette"] = float(
        silhouette_score(
            X_validos,
            labels_validos,
            sample_size=amostra,
            random_state=random_state,
        )
    )
    resultado["davies_bouldin"] = float(davies_bouldin_score(X_validos, labels_validos))
    resultado["calinski_harabasz"] = float(calinski_harabasz_score(X_validos, labels_validos))
    return resultado


def metricas_externas(y: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """ARI e NMI entre a partição e as classes de referência.

    As classes são usadas **somente aqui** e na coloração dos gráficos.
    """
    return {
        "ari": float(adjusted_rand_score(y, labels)),
        "nmi": float(normalized_mutual_info_score(y, labels)),
    }


def avaliar(
    X: np.ndarray,
    y: np.ndarray,
    labels: np.ndarray,
    espaco: str,
    algoritmo: str,
    hiperparametros: str = "",
) -> dict:
    """Linha completa de avaliação (internas + externas) para a tabela-resumo."""
    linha = {
        "espaco": espaco,
        "algoritmo": algoritmo,
        "hiperparametros": hiperparametros,
    }
    linha.update(metricas_internas(X, labels))
    linha.update(metricas_externas(y, labels))
    return linha


# --------------------------------------------------------------------------
# K-Means
# --------------------------------------------------------------------------
def ajustar_kmeans(
    X: np.ndarray,
    k: int,
    random_state: int = SEED,
    n_init: int = 10,
) -> tuple[KMeans, np.ndarray]:
    modelo = KMeans(n_clusters=k, n_init=n_init, random_state=random_state)
    labels = modelo.fit_predict(X)
    return modelo, labels


def curva_kmeans(
    X: np.ndarray,
    ks: range | list[int] = range(2, 13),
    random_state: int = SEED,
    n_init: int = 10,
    max_silhouette: int = 2000,
) -> pd.DataFrame:
    """Inércia e Silhouette médio para cada K (cotovelo + Silhouette)."""
    linhas = []
    for k in ks:
        modelo, labels = ajustar_kmeans(X, k, random_state=random_state, n_init=n_init)
        n = len(labels)
        amostra = None if n <= max_silhouette else max_silhouette
        linhas.append(
            {
                "k": int(k),
                "inercia": float(modelo.inertia_),
                "silhouette": float(
                    silhouette_score(
                        X, labels, sample_size=amostra, random_state=random_state
                    )
                ),
            }
        )
    return pd.DataFrame(linhas)


def centroides_imagens(modelo: KMeans) -> np.ndarray:
    """Centroides do K-Means (cada linha é uma imagem média do grupo)."""
    return np.asarray(modelo.cluster_centers_, dtype=np.float32)


# --------------------------------------------------------------------------
# Hierárquico
# --------------------------------------------------------------------------
def matriz_ligacao(
    X: np.ndarray,
    metodo: str = "ward",
) -> np.ndarray:
    """Matriz de ligação para o dendrograma (``ward``, ``average``, etc.)."""
    return linkage(X, method=metodo)


def cortar_dendrograma(
    Z: np.ndarray,
    k: int,
) -> np.ndarray:
    """Rótulos de ``k`` grupos obtidos pelo corte da árvore."""
    return fcluster(Z, t=k, criterion="maxclust") - 1


def comparar_particoes(labels_a: np.ndarray, labels_b: np.ndarray) -> float:
    """ARI entre duas partições calculadas sobre as mesmas amostras."""
    return float(adjusted_rand_score(labels_a, labels_b))


# --------------------------------------------------------------------------
# DBSCAN
# --------------------------------------------------------------------------
def curva_k_distancia(
    X: np.ndarray,
    k: int = 10,
) -> np.ndarray:
    """Distância ao k-ésimo vizinho mais próximo, ordenada (para achar o eps)."""
    vizinhos = NearestNeighbors(n_neighbors=k).fit(X)
    distancias, _ = vizinhos.kneighbors(X)
    return np.sort(distancias[:, -1])


def ajustar_dbscan(
    X: np.ndarray,
    eps: float,
    min_samples: int,
) -> np.ndarray:
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)


# --------------------------------------------------------------------------
# Pureza e estabilidade
# --------------------------------------------------------------------------
def pureza_por_grupo(y: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    """Classe majoritária e pureza de cada grupo (ruído excluído)."""
    df = pd.DataFrame({"classe": y, "grupo": labels})
    df = df[df["grupo"] != -1]
    tabela = pd.crosstab(df["grupo"], df["classe"])
    resultado = pd.DataFrame(
        {
            "grupo": tabela.index,
            "n": tabela.sum(axis=1).to_numpy(),
            "classe_majoritaria": tabela.idxmax(axis=1).to_numpy(),
            "pureza": (tabela.max(axis=1) / tabela.sum(axis=1)).to_numpy(),
        }
    )
    return resultado.reset_index(drop=True)


def pureza_global(y: np.ndarray, labels: np.ndarray) -> float:
    """Proporção de amostras na classe majoritária do próprio grupo."""
    df = pd.DataFrame({"classe": y, "grupo": labels})
    df = df[df["grupo"] != -1]
    if df.empty:
        return float("nan")
    tabela = pd.crosstab(df["grupo"], df["classe"])
    return float(tabela.max(axis=1).sum() / tabela.to_numpy().sum())


def eta2(valores: np.ndarray, grupos: np.ndarray) -> float:
    """Fração da variância de ``valores`` explicada pelos ``grupos`` (eta²)."""
    valores = np.asarray(valores, dtype=float)
    grupos = np.asarray(grupos)
    media = valores.mean()
    total = float(((valores - media) ** 2).sum())
    if total <= 0:
        return float("nan")
    entre = 0.0
    for grupo in np.unique(grupos):
        mascara = grupos == grupo
        entre += float(mascara.sum()) * float((valores[mascara].mean() - media) ** 2)
    return entre / total


def perfis_quantitativos(
    X: np.ndarray,
    y: np.ndarray,
    labels: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Pureza e descritores de captura (brilho, contraste e cor média) por grupo.

    Também calcula o eta²: quanto da variância de brilho/contraste é explicada
    pelos grupos e, para comparação, pelas classes de material. Se os grupos
    explicam mais que as classes, eles capturam condições de captura.
    """
    brilho = X.mean(axis=1)
    contraste = X.std(axis=1)
    linhas = []
    for grupo in sorted(set(labels) - {-1}):
        mascara = labels == grupo
        n = int(mascara.sum())
        classes = pd.Series(y[mascara]).value_counts()
        cor = X[mascara].reshape(n, -1, 3).mean(axis=(0, 1))
        linhas.append(
            {
                "grupo": int(grupo),
                "n": n,
                "classe_majoritaria": str(classes.index[0]),
                "pureza": float(classes.iloc[0] / n),
                "brilho_medio": float(brilho[mascara].mean()),
                "contraste_medio": float(contraste[mascara].mean()),
                "R_medio": float(cor[0]),
                "G_medio": float(cor[1]),
                "B_medio": float(cor[2]),
            }
        )
    tabela = pd.DataFrame(linhas)
    resumo = {
        "eta2_brilho_grupos": eta2(brilho, labels),
        "eta2_brilho_classes": eta2(brilho, y),
        "eta2_contraste_grupos": eta2(contraste, labels),
        "eta2_contraste_classes": eta2(contraste, y),
    }
    return tabela, resumo


def matriz_contingencia(y: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    """Tabela cluster x classe (``pd.crosstab``)."""
    return pd.crosstab(
        pd.Series(labels, name="grupo"),
        pd.Series(y, name="classe"),
    )


def estabilidade_seeds(
    X: np.ndarray,
    k: int,
    seeds: tuple[int, ...] = (42, 7, 2026),
    n_init: int = 10,
) -> dict:
    """ARI entre execuções do K-Means com sementes diferentes."""
    rotulos = [
        ajustar_kmeans(X, k, random_state=seed, n_init=n_init)[1]
        for seed in seeds
    ]
    aries = [
        adjusted_rand_score(rotulos[i], rotulos[j])
        for i in range(len(rotulos))
        for j in range(i + 1, len(rotulos))
    ]
    return {
        "seeds": list(seeds),
        "ari_medio": float(np.mean(aries)),
        "ari_desvio": float(np.std(aries)),
        "ari_minimo": float(np.min(aries)),
        "ari_maximo": float(np.max(aries)),
        "pares": aries,
    }


def estabilidade_subamostra(
    X: np.ndarray,
    k: int,
    fracao: float = 0.8,
    seeds: tuple[int, ...] = (42, 7, 2026),
    n_init: int = 10,
    random_state: int = SEED,
) -> dict:
    """Estabilidade do K-Means em uma subamostra de 80% das imagens.

    A mesma subamostra é usada em todas as sementes; o ARI é calculado entre
    as partições obtidas dentro dela e também contra a partição de referência
    (K-Means em todos os dados).
    """
    rng = np.random.default_rng(random_state)
    n_sub = int(round(fracao * len(X)))
    indices = np.sort(rng.choice(len(X), size=n_sub, replace=False))
    X_sub = X[indices]

    rotulos = [
        ajustar_kmeans(X_sub, k, random_state=seed, n_init=n_init)[1]
        for seed in seeds
    ]
    aries_sub = [
        adjusted_rand_score(rotulos[i], rotulos[j])
        for i in range(len(rotulos))
        for j in range(i + 1, len(rotulos))
    ]
    referencia = ajustar_kmeans(X, k, random_state=seeds[0], n_init=n_init)[1][indices]
    aries_ref = [adjusted_rand_score(referencia, rotulos[i]) for i in range(len(rotulos))]
    return {
        "fracao": fracao,
        "n_amostras": int(n_sub),
        "ari_medio_subamostras": float(np.mean(aries_sub)),
        "ari_minimo_subamostras": float(np.min(aries_sub)),
        "ari_medio_vs_completo": float(np.mean(aries_ref)),
    }


def perfil_grupos(
    X: np.ndarray,
    y: np.ndarray,
    labels: np.ndarray,
    n_exemplos: int = 4,
    random_state: int = SEED,
) -> dict[int, dict]:
    """Resumo visual de cada grupo: tamanho, cor média e índices de exemplos.

    A cor média ajuda a testar a hipótese de que iluminação/fundo organizam
    as imagens; ela é calculada apenas para interpretação.
    """
    rng = np.random.default_rng(random_state)
    perfis: dict[int, dict] = {}
    for grupo in sorted(set(labels) - {-1}):
        indices = np.flatnonzero(labels == grupo)
        exemplos = rng.choice(
            indices, size=min(n_exemplos, len(indices)), replace=False
        )
        perfis[int(grupo)] = {
            "n": int(len(indices)),
            "classe_majoritaria": str(pd.Series(y[indices]).value_counts().index[0]),
            "cor_media": X[indices].reshape(len(indices), -1, 3).mean(axis=(0, 1)).tolist(),
            "exemplos": exemplos.tolist(),
        }
    return perfis
