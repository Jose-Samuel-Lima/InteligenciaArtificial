"""Figuras da Atividade 04 (RealWaste): EDA, PCA, t-SNE e agrupamento."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram

from .config import (
    FIGURE_DPI,
    PALETTE,
    REALWASTE_CLASSES_PT,
    REALWASTE_FIGURES,
    REALWASTE_IMG_SIZE,
)

sns.set_theme(style="whitegrid", context="notebook")


def _salvar(fig, nome: str | Path) -> Path:
    caminho = Path(nome)
    if caminho.parent == Path("."):
        caminho = REALWASTE_FIGURES / caminho
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(caminho, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return caminho


def _rotulos(y: np.ndarray) -> list[str]:
    classes = sorted(set(y))
    return [REALWASTE_CLASSES_PT.get(c, c) for c in classes]


def _cores(y: np.ndarray) -> dict[str, tuple]:
    classes = sorted(set(y))
    paleta = sns.color_palette("tab10", len(classes))
    return {c: paleta[i] for i, c in enumerate(classes)}


# --------------------------------------------------------------------------
# Parte 2 — exploração
# --------------------------------------------------------------------------
def plot_contagem_classes(contagem: pd.DataFrame, nome: str = "01_contagem_classes.png") -> Path:
    fig, ax = plt.subplots(figsize=(10, 4.8))
    sns.barplot(data=contagem, x="classe_pt", y="n", color=PALETTE["primary"], ax=ax)
    for i, linha in contagem.reset_index(drop=True).iterrows():
        ax.text(i, linha["n"], f'{linha["n"]}\n({linha["percentual"]:.1f}%)',
                ha="center", va="bottom", fontsize=8)
    ax.set_title("Distribuição das imagens por classe de material")
    ax.set_xlabel("Classe")
    ax.set_ylabel("Número de imagens")
    ax.set_ylim(0, contagem["n"].max() * 1.18)
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    return _salvar(fig, nome)


def plot_amostras_por_classe(
    X: np.ndarray,
    y: np.ndarray,
    indices: np.ndarray,
    img_size: tuple[int, int] = REALWASTE_IMG_SIZE,
    nome: str = "02_amostras_por_classe.png",
) -> Path:
    classes = sorted(set(y))
    n_por_classe = int(np.sum(y[indices] == classes[0]))
    fig, axes = plt.subplots(
        n_por_classe, len(classes),
        figsize=(1.9 * len(classes), 1.9 * n_por_classe),
        squeeze=False,
    )
    for j, classe in enumerate(classes):
        idx_classe = [i for i in indices if y[i] == classe]
        for i in range(n_por_classe):
            ax = axes[i, j]
            ax.axis("off")
            if i < len(idx_classe):
                ax.imshow(X[idx_classe[i]].reshape(img_size[1], img_size[0], 3))
            if i == 0:
                ax.set_title(REALWASTE_CLASSES_PT.get(classe, classe), fontsize=8)
    fig.suptitle("Exemplos de imagens por classe (32 x 32)", fontsize=12)
    fig.tight_layout()
    return _salvar(fig, nome)


def plot_distribuicao_desvio(
    desvios: np.ndarray,
    nome: str = "03_desvio_padrao_atributos.png",
) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sns.histplot(desvios, bins=60, color=PALETTE["secondary"], ax=ax)
    ax.axvline(desvios.mean(), color=PALETTE["danger"], linestyle="--",
               label=f"média = {desvios.mean():.3f}")
    ax.set_title("Desvio padrão de cada atributo (pixel/canal)")
    ax.set_xlabel("Desvio padrão")
    ax.set_ylabel("Número de atributos")
    ax.legend()
    fig.tight_layout()
    return _salvar(fig, nome)


# --------------------------------------------------------------------------
# Parte 3 — PCA
# --------------------------------------------------------------------------
def plot_variancia(
    tabela: pd.DataFrame,
    marcos: dict[float, int],
    nome: str = "04_variancia_explicada.png",
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    axes[0].plot(tabela["componente"], tabela["variancia_explicada"],
                 color=PALETTE["primary"], linewidth=1.2)
    axes[0].set_yscale("log")
    axes[0].set_title("Variância explicada por componente")
    axes[0].set_xlabel("Componente")
    axes[0].set_ylabel("Razão de variância (log)")

    axes[1].plot(tabela["componente"], tabela["variancia_acumulada"],
                 color=PALETTE["accent"], linewidth=1.6)
    for alvo, k in marcos.items():
        axes[1].axhline(alvo, color=PALETTE["grey"], linestyle=":", linewidth=1)
        axes[1].axvline(k, color=PALETTE["danger"], linestyle="--", linewidth=1)
        axes[1].annotate(f"{int(alvo * 100)}%: {k} comp.",
                         xy=(k, alvo), xytext=(k + 12, alvo - 0.08),
                         fontsize=8, color=PALETTE["danger"])
    axes[1].set_title("Variância acumulada")
    axes[1].set_xlabel("Componente")
    axes[1].set_ylabel("Variância acumulada")
    axes[1].set_ylim(0, 1.02)
    fig.tight_layout()
    return _salvar(fig, nome)


def plot_projecao(
    Z: np.ndarray,
    y: np.ndarray,
    titulo: str,
    nome: str,
    variancia: tuple[float, float] | None = None,
) -> Path:
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    cores = _cores(y)
    for classe in sorted(set(y)):
        mascara = y == classe
        ax.scatter(Z[mascara, 0], Z[mascara, 1], s=9, alpha=0.55,
                   color=cores[classe], label=REALWASTE_CLASSES_PT.get(classe, classe))
    if variancia is not None:
        ax.set_xlabel(f"PC1 ({100 * variancia[0]:.1f}% da variância)")
        ax.set_ylabel(f"PC2 ({100 * variancia[1]:.1f}% da variância)")
    else:
        ax.set_xlabel("Dimensão 1")
        ax.set_ylabel("Dimensão 2")
    ax.set_title(titulo)
    ax.legend(markerscale=2, fontsize=8, loc="best", framealpha=0.9)
    fig.tight_layout()
    return _salvar(fig, nome)


def plot_projecao_comparacao(
    Z_raw: np.ndarray,
    Z_std: np.ndarray,
    y: np.ndarray,
    var_raw: tuple[float, float],
    var_std: tuple[float, float],
    nome: str = "05_pca_com_sem_padronizacao.png",
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    cores = _cores(y)
    for ax, Z, variancia, titulo in (
        (axes[0], Z_raw, var_raw, "PCA sem padronização (só centralizado)"),
        (axes[1], Z_std, var_std, "PCA com padronização (z-score)"),
    ):
        for classe in sorted(set(y)):
            mascara = y == classe
            ax.scatter(Z[mascara, 0], Z[mascara, 1], s=7, alpha=0.5,
                       color=cores[classe], label=REALWASTE_CLASSES_PT.get(classe, classe))
        ax.set_xlabel(f"PC1 ({100 * variancia[0]:.1f}%)")
        ax.set_ylabel(f"PC2 ({100 * variancia[1]:.1f}%)")
        ax.set_title(titulo)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8,
               markerscale=2, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return _salvar(fig, nome)


def plot_eigenimagens(
    imagens: np.ndarray,
    nome: str = "06_eigenimagens.png",
) -> Path:
    n = len(imagens)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(2.4 * ((n + 1) // 2), 5.2))
    axes = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i < n:
            ax.imshow(np.clip(imagens[i], 0, 1))
            ax.set_title(f"PC{i + 1}", fontsize=10)
    fig.suptitle("Primeiras componentes principais como imagens", fontsize=12)
    fig.tight_layout()
    return _salvar(fig, nome)


def plot_reconstrucoes(
    originais: np.ndarray,
    reconstrucoes: dict[int, np.ndarray],
    img_size: tuple[int, int] = REALWASTE_IMG_SIZE,
    nome: str = "07_reconstrucoes.png",
) -> Path:
    ks = sorted(reconstrucoes)
    n_imagens = len(originais)
    fig, axes = plt.subplots(
        n_imagens, len(ks) + 1,
        figsize=(2.3 * (len(ks) + 1), 2.3 * n_imagens),
        squeeze=False,
    )
    for i in range(n_imagens):
        axes[i, 0].imshow(originais[i].reshape(img_size[1], img_size[0], 3))
        axes[i, 0].set_title("Original" if i == 0 else "", fontsize=9)
        axes[i, 0].axis("off")
        for j, k in enumerate(ks, start=1):
            axes[i, j].imshow(
                np.clip(reconstrucoes[k][i], 0, 1).reshape(img_size[1], img_size[0], 3)
            )
            axes[i, j].set_title(f"k = {k}" if i == 0 else "", fontsize=9)
            axes[i, j].axis("off")
    fig.tight_layout()
    return _salvar(fig, nome)


def plot_erro_reconstrucao(
    tabela: pd.DataFrame,
    nome: str = "08_erro_reconstrucao.png",
) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(tabela["k"], tabela["rmse"], marker="o", color=PALETTE["primary"])
    ax.set_xscale("log")
    ax.set_xlabel("Número de componentes (k)")
    ax.set_ylabel("RMSE de reconstrução")
    ax.set_title("Erro de reconstrução em função de k")
    fig.tight_layout()
    return _salvar(fig, nome)


# --------------------------------------------------------------------------
# Parte 4 — t-SNE
# --------------------------------------------------------------------------
def plot_tsne_paineis(
    resultados: dict[tuple[float, int], np.ndarray],
    y: np.ndarray,
    nome: str = "09_tsne_perplexidades.png",
) -> Path:
    chaves = sorted(resultados)
    n_linhas = len({s for _, s in chaves})
    n_colunas = len({p for p, _ in chaves})
    fig, axes = plt.subplots(
        n_linhas, n_colunas,
        figsize=(4.6 * n_colunas, 4.1 * n_linhas),
        squeeze=False,
    )
    cores = _cores(y)
    for ax in axes.ravel():
        ax.axis("off")
    for i, seed in enumerate(sorted({s for _, s in chaves})):
        for j, perp in enumerate(sorted({p for p, _ in chaves})):
            ax = axes[i, j]
            ax.axis("on")
            Z = resultados[(perp, seed)]
            for classe in sorted(set(y)):
                mascara = y == classe
                ax.scatter(Z[mascara, 0], Z[mascara, 1], s=6, alpha=0.55,
                           color=cores[classe], label=REALWASTE_CLASSES_PT.get(classe, classe))
            ax.set_title(f"perplexidade = {perp:g}, semente = {seed}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8,
               markerscale=2, frameon=False)
    fig.suptitle("t-SNE sobre 50 componentes do PCA", fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    return _salvar(fig, nome)


# --------------------------------------------------------------------------
# Parte 5 — agrupamento
# --------------------------------------------------------------------------
def plot_cotovelo(
    tabela: pd.DataFrame,
    k_escolhido: int,
    nome: str = "10_cotovelo_silhouette.png",
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(tabela["k"], tabela["inercia"], marker="o", color=PALETTE["primary"])
    axes[0].axvline(k_escolhido, color=PALETTE["danger"], linestyle="--",
                    label=f"K escolhido = {k_escolhido}")
    axes[0].set_title("Método do cotovelo (inércia)")
    axes[0].set_xlabel("K")
    axes[0].set_ylabel("Inércia")
    axes[0].legend()

    axes[1].plot(tabela["k"], tabela["silhouette"], marker="o", color=PALETTE["accent"])
    axes[1].axvline(k_escolhido, color=PALETTE["danger"], linestyle="--",
                    label=f"K escolhido = {k_escolhido}")
    axes[1].set_title("Silhouette médio")
    axes[1].set_xlabel("K")
    axes[1].set_ylabel("Silhouette")
    axes[1].legend()
    fig.tight_layout()
    return _salvar(fig, nome)


def plot_centroides(
    centroides: np.ndarray,
    img_size: tuple[int, int] = REALWASTE_IMG_SIZE,
    nome: str = "11_centroides_kmeans.png",
) -> Path:
    k = len(centroides)
    n_colunas = 4
    n_linhas = int(np.ceil(k / n_colunas))
    fig, axes = plt.subplots(n_linhas, n_colunas, figsize=(2.6 * n_colunas, 2.7 * n_linhas))
    axes = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i < k:
            ax.imshow(np.clip(centroides[i].reshape(img_size[1], img_size[0], 3), 0, 1))
            ax.set_title(f"Grupo {i}", fontsize=9)
    fig.suptitle("Centroides do K-Means como imagens médias", fontsize=12)
    fig.tight_layout()
    return _salvar(fig, nome)


def plot_dendrograma(
    Z: np.ndarray,
    k: int,
    nome: str = "12_dendrograma.png",
    metodo: str = "ward",
) -> Path:
    fig, ax = plt.subplots(figsize=(13, 5.5))
    corte = 0.7 * Z[-k + 1, 2] if k < len(Z) else Z[-1, 2]
    dendrogram(Z, ax=ax, no_labels=True, color_threshold=corte,
               above_threshold_color=PALETTE["grey"])
    ax.axhline(corte, color=PALETTE["danger"], linestyle="--",
               label=f"corte para K = {k}")
    ax.set_title(f"Dendrograma (ligação = {metodo}, amostra de {Z.shape[0] + 1} imagens)")
    ax.set_xlabel("Imagens")
    ax.set_ylabel("Distância de fusão")
    ax.legend()
    fig.tight_layout()
    return _salvar(fig, nome)


def plot_k_distancia(
    distancias: np.ndarray,
    eps_values: list[float],
    nome: str = "13_k_distancia.png",
) -> Path:
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(np.arange(len(distancias)), distancias, color=PALETTE["primary"])
    for eps in eps_values:
        ax.axhline(eps, linestyle="--", linewidth=1, label=f"eps = {eps:.3f}")
    ax.set_title("Curva k-distância (procura do joelho para o eps do DBSCAN)")
    ax.set_xlabel("Pontos ordenados")
    ax.set_ylabel("Distância ao k-ésimo vizinho")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _salvar(fig, nome)


def plot_matriz_contingencia(
    tabela: pd.DataFrame,
    nome: str = "14_matriz_cluster_classe.png",
) -> Path:
    fig, ax = plt.subplots(figsize=(10, max(4, 0.55 * len(tabela))))
    sns.heatmap(tabela, annot=True, fmt="d", cmap="Blues", ax=ax,
                cbar_kws={"label": "Número de imagens"})
    ax.set_title("Matriz cluster x classe")
    ax.set_xlabel("Classe de material")
    ax.set_ylabel("Grupo")
    fig.tight_layout()
    return _salvar(fig, nome)


def plot_perfis(
    X: np.ndarray,
    y: np.ndarray,
    labels: np.ndarray,
    perfis: dict[int, dict],
    img_size: tuple[int, int] = REALWASTE_IMG_SIZE,
    nome: str = "15_perfis_grupos.png",
) -> Path:
    grupos = sorted(perfis)
    n_exemplos = max(len(p["exemplos"]) for p in perfis.values())
    fig, axes = plt.subplots(len(grupos), n_exemplos,
                             figsize=(2.2 * n_exemplos, 2.4 * len(grupos)),
                             squeeze=False)
    for i, grupo in enumerate(grupos):
        for j in range(n_exemplos):
            ax = axes[i, j]
            ax.axis("off")
            exemplos = perfis[grupo]["exemplos"]
            if j < len(exemplos):
                ax.imshow(X[exemplos[j]].reshape(img_size[1], img_size[0], 3))
            if j == 0:
                perfil = perfis[grupo]
                ax.set_ylabel(
                    f"Grupo {grupo}\n{REALWASTE_CLASSES_PT.get(perfil['classe_majoritaria'], perfil['classe_majoritaria'])}",
                    fontsize=8,
                )
    fig.suptitle("Exemplos de imagens de cada grupo", fontsize=12)
    fig.tight_layout()
    return _salvar(fig, nome)


def plot_estabilidade(
    resultados: pd.DataFrame,
    nome: str = "16_estabilidade.png",
) -> Path:
    fig, ax = plt.subplots(figsize=(9, 4.4))
    sns.barplot(data=resultados, x="cenario", y="ari", color=PALETTE["primary"], ax=ax)
    ax.axhline(1.0, color=PALETTE["grey"], linestyle=":")
    ax.set_ylim(0, 1.05)
    ax.set_title("Estabilidade do K-Means (ARI)")
    ax.set_xlabel("")
    ax.set_ylabel("ARI")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    return _salvar(fig, nome)
