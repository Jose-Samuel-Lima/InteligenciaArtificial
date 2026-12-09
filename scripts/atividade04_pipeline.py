"""Pipeline completo da Atividade 04 — RealWaste.

Executa as Partes 1 a 6 do roteiro e grava figuras, tabelas e artefatos em
``reports/figures/atividade04`` e ``reports/tables/atividade04``. O relatório
(Parte 7) é gerado por ``scripts/gerar_relatorio_4.py``.

Uso:
    python scripts/atividade04_pipeline.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import clustering as clu
from src import realwaste as rw
from src import reducao as red
from src import visualizacao04 as viz
from src.config import REALWASTE_FIGURES, REALWASTE_TABLES

SEED = 42


# --------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------
def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Tipo não serializável: {type(obj)}")


def _salvar_json(obj, nome: str) -> Path:
    caminho = REALWASTE_TABLES / nome
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )
    return caminho


def _salvar_csv(df: pd.DataFrame, nome: str) -> Path:
    caminho = REALWASTE_TABLES / nome
    caminho.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(caminho, index=False)
    return caminho


def _joelho(distancias: np.ndarray) -> float:
    """Ponto de maior afastamento da curva k-distância em relação à diagonal.

    Implementação simples do critério Kneedle: normaliza e escolhe o índice que
    maximiza ``x_norm - y_norm`` (a curva é crescente e convexa, e o joelho
    fica abaixo da diagonal).
    """
    x = np.linspace(0.0, 1.0, len(distancias))
    y = (distancias - distancias.min()) / (distancias.max() - distancias.min() + 1e-12)
    # A curva k-distância é crescente e convexa: o joelho é o ponto mais
    # afastado *abaixo* da diagonal (x - y máximo). Usar y - x escolheria o
    # início da curva, onde a distância ainda é quase constante.
    return float(distancias[int(np.argmax(x - y))])


# --------------------------------------------------------------------------
# Partes 1 e 2 — carga, exploração e padronização
# --------------------------------------------------------------------------
def partes_1_2() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, StandardScaler, np.ndarray, np.ndarray, object
]:
    print("\n[Partes 1-2] Carregando e explorando o RealWaste...")
    X, y, arquivos = rw.carregar_ou_criar_cache()
    n, d = X.shape
    print(f"  {n} imagens x {d} atributos; {len(np.unique(y))} classes")

    _salvar_csv(pd.DataFrame({"classe": y, "arquivo": arquivos}), "imagens_meta.csv")

    contagem = rw.contagem_classes(y)
    _salvar_csv(contagem, "classes.csv")
    viz.plot_contagem_classes(contagem)

    indices = rw.indices_amostra_por_classe(y, n_por_classe=3)
    viz.plot_amostras_por_classe(X, y, indices)

    medias = X.mean(axis=0)
    desvios = X.std(axis=0)
    _salvar_csv(
        pd.DataFrame(
            {
                "atributo": [f"px_{i}" for i in range(d)],
                "media": medias,
                "desvio_padrao": desvios,
            }
        ),
        "estatisticas_atributos.csv",
    )
    viz.plot_distribuicao_desvio(desvios)

    scaler = StandardScaler()
    X_std = scaler.fit_transform(X).astype(np.float32)
    print(f"  padronização: média ~ {X_std.mean():.3e}, desvio ~ {X_std.std():.3f}")

    # Concentração das distâncias: sem e com padronização (amostra de 800).
    rng = np.random.default_rng(SEED)
    amostra = rng.choice(n, size=min(800, n), replace=False)
    concentracao = {}
    for nome, matriz in (("sem_padronizacao", X[amostra]), ("com_padronizacao", X_std[amostra])):
        distancias = pairwise_distances(matriz, metric="euclidean")
        iu = np.triu_indices(len(amostra), k=1)
        valores = distancias[iu]
        concentracao[nome] = float(valores.mean() / valores.std())

    # PCA completo nos dois espaços (a padronização é comparada na Parte 3).
    print("  ajustando PCA sem padronização (todas as componentes)...")
    pca_raw, scores_raw = red.ajustar_pca(X, n_components=None, svd_solver="full")
    marcos_raw = red.componentes_para_variancia(pca_raw)
    Z_raw = scores_raw[:, :2].copy()
    var_raw = tuple(float(v) for v in pca_raw.explained_variance_ratio_[:2])
    var_raw_50 = float(np.sum(pca_raw.explained_variance_ratio_[:50]))
    del scores_raw, pca_raw

    print("  ajustando PCA com padronização (todas as componentes)...")
    pca_std, scores_std = red.ajustar_pca(X_std, n_components=None, svd_solver="full")
    marcos_std = red.componentes_para_variancia(pca_std)
    Z_std = scores_std[:, :2].copy()
    var_std = tuple(float(v) for v in pca_std.explained_variance_ratio_[:2])
    var_std_50 = float(np.sum(pca_std.explained_variance_ratio_[:50]))

    comparacao = pd.DataFrame(
        [
            {
                "espaco": "sem_padronizacao",
                "k_80": marcos_raw[0.80],
                "k_90": marcos_raw[0.90],
                "k_95": marcos_raw[0.95],
                "var_2": float(sum(var_raw)),
                "var_50": var_raw_50,
                "razao_media_desvio_distancias": concentracao["sem_padronizacao"],
            },
            {
                "espaco": "com_padronizacao",
                "k_80": marcos_std[0.80],
                "k_90": marcos_std[0.90],
                "k_95": marcos_std[0.95],
                "var_2": float(sum(var_std)),
                "var_50": var_std_50,
                "razao_media_desvio_distancias": concentracao["com_padronizacao"],
            },
        ]
    )
    _salvar_csv(comparacao, "comparacao_padronizacao.csv")
    viz.plot_projecao_comparacao(Z_raw, Z_std, y, var_raw, var_std)

    np.savez_compressed(
        REALWASTE_TABLES / "pca_artefatos.npz",
        scores_50=scores_std[:, :50].astype(np.float32),
        components_200=pca_std.components_[:200].astype(np.float32),
        mean=pca_std.mean_.astype(np.float32),
        explained_variance_ratio=pca_std.explained_variance_ratio_.astype(np.float32),
        scaler_mean=scaler.mean_.astype(np.float32),
        scaler_scale=scaler.scale_.astype(np.float32),
    )

    _salvar_json(
        {
            "n_imagens": int(n),
            "n_atributos": int(d),
            "n_classes": int(len(np.unique(y))),
            "classes": contagem.to_dict(orient="records"),
            "marcos_pca_sem_padronizacao": marcos_raw,
            "marcos_pca_com_padronizacao": marcos_std,
            "var_2_sem": var_raw,
            "var_2_com": var_std,
            "concentracao_distancias": concentracao,
        },
        "parte_1_2.json",
    )
    return X, y, arquivos, scaler, X_std, scores_std, pca_std


# --------------------------------------------------------------------------
# Parte 3 — PCA
# --------------------------------------------------------------------------
def parte_3(
    X: np.ndarray,
    y: np.ndarray,
    scaler: StandardScaler,
    scores_std: np.ndarray,
    pca_std,
) -> None:
    print("\n[Parte 3] PCA: variância, projeção, componentes e reconstruções...")
    tabela = red.tabela_variancia(pca_std)
    marcos = red.componentes_para_variancia(pca_std)
    _salvar_csv(tabela, "pca_variancia.csv")
    _salvar_csv(pd.DataFrame([marcos]), "pca_marcos.csv")
    viz.plot_variancia(tabela, marcos)

    var2 = tuple(float(v) for v in pca_std.explained_variance_ratio_[:2])
    viz.plot_projecao(
        scores_std[:, :2], y,
        "PCA 2D (pixels padronizados)",
        "05_pca_2d.png",
        variancia=var2,
    )

    eigen = red.eigenimagens(pca_std, n=8)
    np.savez_compressed(REALWASTE_TABLES / "eigenimagens.npz", imagens=eigen)
    viz.plot_eigenimagens(eigen)

    # Reconstruções de três imagens (uma por classe, escolhidas ao acaso).
    rng = np.random.default_rng(SEED)
    idx_recon: list[int] = []
    for classe in sorted(np.unique(y))[:3]:
        candidatos = np.flatnonzero(y == classe)
        idx_recon.append(int(rng.choice(candidatos)))
    idx_recon = np.asarray(idx_recon)

    reconstrucoes: dict[int, np.ndarray] = {}
    for k in (10, 50, 200):
        rec_std = scores_std[idx_recon, :k] @ pca_std.components_[:k] + pca_std.mean_
        reconstrucoes[k] = scaler.inverse_transform(rec_std).astype(np.float32)
    np.savez_compressed(
        REALWASTE_TABLES / "reconstrucoes.npz",
        original=X[idx_recon],
        **{f"k{k}": v for k, v in reconstrucoes.items()},
        indices=idx_recon,
    )
    viz.plot_reconstrucoes(X[idx_recon], reconstrucoes)

    # Curva de erro de reconstrução em uma amostra de 500 imagens.
    amostra = rng.choice(len(X), size=min(500, len(X)), replace=False)
    linhas = []
    for k in (1, 2, 5, 10, 20, 50, 100, 200, 300, 500):
        rec_std = scores_std[amostra, :k] @ pca_std.components_[:k] + pca_std.mean_
        rec = scaler.inverse_transform(rec_std)
        erro = red.erro_reconstrucao(X[amostra], rec)
        linhas.append({"k": k, **erro})
    erro_df = pd.DataFrame(linhas)
    _salvar_csv(erro_df, "erro_reconstrucao.csv")
    viz.plot_erro_reconstrucao(erro_df)

    _salvar_json(
        {
            "marcos": marcos,
            "var_2": var2,
            "var_50": float(np.sum(pca_std.explained_variance_ratio_[:50])),
            "indices_reconstrucao": idx_recon,
            "erro_reconstrucao": erro_df.to_dict(orient="records"),
        },
        "parte_3.json",
    )


# --------------------------------------------------------------------------
# Parte 4 — t-SNE
# --------------------------------------------------------------------------
def parte_4(X_pca50: np.ndarray, y: np.ndarray) -> dict[tuple[float, int], np.ndarray]:
    print("\n[Parte 4] t-SNE (3 perplexidades x 2 sementes)...")
    resultados = red.comparar_perplexidades(X_pca50, (5, 30, 50), (42, 7))
    np.savez_compressed(
        REALWASTE_TABLES / "tsne_resultados.npz",
        **{f"p{p}_s{s}": v.astype(np.float32) for (p, s), v in resultados.items()},
    )
    viz.plot_tsne_paineis(resultados, y)
    return resultados


# --------------------------------------------------------------------------
# Parte 5 — agrupamento
# --------------------------------------------------------------------------
def parte_5(
    X: np.ndarray,
    X_std: np.ndarray,
    X_pca50: np.ndarray,
    y: np.ndarray,
    scaler: StandardScaler,
    pca_std,
) -> dict:
    print("\n[Parte 5] K-Means, hierárquico e DBSCAN...")
    linhas: list[dict] = []
    extras: dict = {}

    # ---------------- K-Means ----------------
    print("  K-Means: curva K=2..12 (espaço PCA 50)...")
    curva = clu.curva_kmeans(X_pca50, range(2, 13))
    _salvar_csv(curva, "kmeans_curva.csv")
    k_escolhido = int(curva.loc[curva["silhouette"].idxmax(), "k"])
    viz.plot_cotovelo(curva, k_escolhido)
    print(f"  K escolhido pelo Silhouette: {k_escolhido}")

    modelo_pca, labels_pca = clu.ajustar_kmeans(X_pca50, k_escolhido)
    linhas.append(
        clu.avaliar(
            X_pca50, y, labels_pca, "PCA (50 componentes)", "K-Means",
            f"K={k_escolhido}, n_init=10, semente=42",
        )
    )

    print("  K-Means nos pixels padronizados (3072 atributos)...")
    t0 = time.time()
    _, labels_px = clu.ajustar_kmeans(X_std, k_escolhido)
    tempo_px = time.time() - t0
    linhas.append(
        clu.avaliar(
            X_std, y, labels_px, "pixels padronizados (3072)", "K-Means",
            f"K={k_escolhido}, n_init=10, semente=42",
        )
    )

    # Referência: K = 9 (número de materiais), apenas para interpretação.
    _, labels_9 = clu.ajustar_kmeans(X_pca50, 9)
    linha_9 = clu.avaliar(
        X_pca50, y, labels_9, "PCA (50 componentes)", "K-Means (K=9)",
        "K=9 (referência: nº de classes)",
    )
    extras["kmeans_k9"] = linha_9

    # Centroides como imagens médias.
    cent_std = modelo_pca.cluster_centers_ @ pca_std.components_[:50] + pca_std.mean_
    cent_px = scaler.inverse_transform(cent_std).reshape(k_escolhido, 32, 32, 3)
    np.savez_compressed(REALWASTE_TABLES / "centroides_kmeans.npz", centroides=cent_px)
    viz.plot_centroides(cent_px)

    # ---------------- Hierárquico ----------------
    print("  Hierárquico: amostra estratificada de 300 imagens...")
    idx_h = red.subamostra_estratificada(y, n=300)
    X_h = X_pca50[idx_h]
    y_h = y[idx_h]
    Z_ward = clu.matriz_ligacao(X_h, "ward")
    Z_avg = clu.matriz_ligacao(X_h, "average")
    labels_h_ward = clu.cortar_dendrograma(Z_ward, k_escolhido)
    labels_h_avg = clu.cortar_dendrograma(Z_avg, k_escolhido)
    ari_ward_avg = clu.comparar_particoes(labels_h_ward, labels_h_avg)
    ari_ward_kmeans = clu.comparar_particoes(labels_h_ward, labels_pca[idx_h])
    ari_avg_kmeans = clu.comparar_particoes(labels_h_avg, labels_pca[idx_h])

    for nome, labels_h in (("ward", labels_h_ward), ("average", labels_h_avg)):
        linhas.append(
            clu.avaliar(
                X_h, y_h, labels_h, "PCA (50), amostra 300",
                f"Hierárquico {nome}",
                f"K={k_escolhido}, linkage={nome}",
            )
        )
    viz.plot_dendrograma(Z_ward, k_escolhido, metodo="ward")
    np.savez_compressed(
        REALWASTE_TABLES / "hierarquico_artefatos.npz",
        Z_ward=Z_ward, Z_average=Z_avg, indices=idx_h,
        labels_ward=labels_h_ward, labels_average=labels_h_avg,
    )
    extras["hierarquico"] = {
        "n_amostra": int(len(idx_h)),
        "ari_ward_vs_average": ari_ward_avg,
        "ari_ward_vs_kmeans": ari_ward_kmeans,
        "ari_average_vs_kmeans": ari_avg_kmeans,
    }

    # ---------------- DBSCAN ----------------
    print("  DBSCAN: escolha de eps pela curva k-distância...")
    # 2*d seria 100 em 50 dimensões e tornaria quase tudo ruído. Com 4.752
    # imagens, min_samples=5 é um limite prático para exigir vizinhança sem
    # transformar cada ponto isolado em um grupo.
    min_samples = 5

    def rodar_dbscan(
        espaco_nome: str,
        X_espaco: np.ndarray,
        X_amostra: np.ndarray,
        nome_figura: str,
    ) -> pd.DataFrame:
        distancias = clu.curva_k_distancia(X_amostra, k=min_samples)
        eps_joelho = _joelho(distancias)
        eps_valores = sorted({round(eps_joelho * f, 3) for f in (0.6, 0.8, 1.0, 1.2)})
        viz.plot_k_distancia(distancias, eps_valores, nome=nome_figura)
        registros = []
        for eps in eps_valores:
            labels = clu.ajustar_dbscan(X_espaco, eps=eps, min_samples=min_samples)
            registros.append(
                clu.avaliar(
                    X_espaco, y, labels, espaco_nome, "DBSCAN",
                    f"eps={eps}, min_samples={min_samples}, k-dist={min_samples}",
                )
            )
        df = pd.DataFrame(registros)
        df["eps"] = eps_valores
        return df

    amostra_px = np.random.default_rng(SEED).choice(len(X_std), size=min(1500, len(X_std)), replace=False)
    dbscan_pca = rodar_dbscan(
        "PCA (50 componentes)", X_pca50, X_pca50, "13_k_distancia_pca.png"
    )
    dbscan_px = rodar_dbscan(
        "pixels padronizados (3072)", X_std, X_std[amostra_px],
        "13_k_distancia_pixels.png",
    )
    _salvar_csv(dbscan_pca, "dbscan_pca.csv")
    _salvar_csv(dbscan_px, "dbscan_pixels.csv")
    linhas.extend(dbscan_pca.to_dict(orient="records"))
    linhas.extend(dbscan_px.to_dict(orient="records"))

    extras["dbscan"] = {
        "min_samples": min_samples,
        "eps_pca": dbscan_pca["eps"].tolist(),
        "eps_pixels": dbscan_px["eps"].tolist(),
    }

    # ---------------- Tabela-resumo ----------------
    resumo = pd.DataFrame(linhas)
    colunas = [
        "espaco", "algoritmo", "hiperparametros", "n_grupos", "n_ruidos",
        "silhouette", "davies_bouldin", "calinski_harabasz", "ari", "nmi",
    ]
    resumo = resumo[colunas]
    _salvar_csv(resumo, "resumo_clustering.csv")

    # ---------------- Matriz cluster x classe e pureza ----------------
    contingencia = clu.matriz_contingencia(y, labels_pca)
    _salvar_csv(contingencia.reset_index(), "matriz_contingencia_kmeans.csv")
    viz.plot_matriz_contingencia(contingencia)
    pureza = clu.pureza_por_grupo(y, labels_pca)
    _salvar_csv(pureza, "pureza_grupos_kmeans.csv")
    pureza_global = clu.pureza_global(y, labels_pca)

    perfis_df, eta2_perfis = clu.perfis_quantitativos(X, y, labels_pca)
    _salvar_csv(perfis_df, "perfis_grupos.csv")

    # ---------------- Estabilidade ----------------
    print("  Estabilidade do K-Means...")
    est_seeds = clu.estabilidade_seeds(X_pca50, k_escolhido, seeds=(42, 7, 2026))
    est_sub = clu.estabilidade_subamostra(X_pca50, k_escolhido, fracao=0.8, seeds=(42, 7, 2026))
    est_df = pd.DataFrame(
        [
            {"cenario": "3 sementes (dados completos)", "ari": est_seeds["ari_medio"]},
            {"cenario": "3 sementes (80% das imagens)", "ari": est_sub["ari_medio_subamostras"]},
            {"cenario": "80% vs dados completos", "ari": est_sub["ari_medio_vs_completo"]},
        ]
    )
    _salvar_csv(est_df, "estabilidade.csv")
    viz.plot_estabilidade(est_df)

    # ---------------- Perfis de grupos ----------------
    tamanhos = pd.Series(labels_pca).value_counts()
    grupos_dois = [int(g) for g in tamanhos.index[:2]]
    perfis_todos = clu.perfil_grupos(X, y, labels_pca)
    perfis_dois = {g: perfis_todos[g] for g in grupos_dois}
    _salvar_json(perfis_dois, "perfis_grupos.json")
    viz.plot_perfis(X, y, labels_pca, perfis_dois)

    # ---------------- Resultados ----------------
    resultados = {
        "k_escolhido": k_escolhido,
        "curva_kmeans": curva.to_dict(orient="records"),
        "tempo_kmeans_pixels_s": tempo_px,
        "pureza_global_kmeans": pureza_global,
        "eta2_perfis": eta2_perfis,
        "ari_kmeans_k9": linha_9["ari"],
        "nmi_kmeans_k9": linha_9["nmi"],
        "estabilidade_sementes": est_seeds,
        "estabilidade_subamostra": est_sub,
        "hierarquico": extras["hierarquico"],
        "dbscan": extras["dbscan"],
        "resumo": resumo.to_dict(orient="records"),
        "perfis": perfis_dois,
    }
    _salvar_json(resultados, "resultados.json")
    return resultados


# --------------------------------------------------------------------------
# Orquestração
# --------------------------------------------------------------------------
def main() -> None:
    REALWASTE_FIGURES.mkdir(parents=True, exist_ok=True)
    REALWASTE_TABLES.mkdir(parents=True, exist_ok=True)
    inicio = time.time()

    X, y, arquivos, scaler, X_std, scores_std, pca_std = partes_1_2()
    parte_3(X, y, scaler, scores_std, pca_std)
    X_pca50 = scores_std[:, :50]
    parte_4(X_pca50, y)
    parte_5(X, X_std, X_pca50, y, scaler, pca_std)

    print(f"\nPipeline concluído em {time.time() - inicio:.1f} s")
    print(f"Figuras: {REALWASTE_FIGURES}")
    print(f"Tabelas: {REALWASTE_TABLES}")


if __name__ == "__main__":
    main()
