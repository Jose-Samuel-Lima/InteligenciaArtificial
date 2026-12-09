"""Gera os notebooks da Atividade 04 (documentação e visualização).

Os notebooks carregam os artefatos produzidos por
``scripts/atividade04_pipeline.py``; execute o pipeline antes de abri-los.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = ROOT / "notebooks"


def md(texto: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(texto.strip())


def code(texto: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(texto.strip())


SETUP = """
from pathlib import Path
import json
import sys

ROOT = Path.cwd()
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display

from src.config import REALWASTE_FIGURES, REALWASTE_TABLES
from src import realwaste as rw
from src import reducao as red
from src import clustering as clu
from src import visualizacao04 as viz

%matplotlib inline

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)


def mostrar(nome):
    \"\"\"Exibe uma figura salva pelo pipeline.\"\"\"
    caminho = Path(nome)
    if not caminho.is_absolute():
        caminho = REALWASTE_FIGURES / nome
    display(Image(filename=str(caminho)))
"""


def salvar(nome: str, celulas: list) -> None:
    notebook = nbf.v4.new_notebook()
    notebook["cells"] = celulas
    notebook["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12"},
    }
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, NOTEBOOKS / nome)


# --------------------------------------------------------------------------
# Notebook 09 — Partes 1 e 2
# --------------------------------------------------------------------------
nb09 = [
    md("""
# Atividade 04 — Parte 1 e 2: carga e exploração do RealWaste

**DCT1401 — Inteligência Artificial — 2026.2**

Este notebook carrega o dataset **RealWaste**, vetoriza cada imagem em
`32 x 32 x 3 = 3072` atributos normalizados em `[0, 1]` e explora o conjunto
antes de reduzir dimensionalidade ou agrupar.

> As classes são **rótulos de referência**: aparecem apenas na coloração dos
> gráficos e nas métricas externas (ARI e NMI). Elas nunca são usadas para
> ajustar PCA, t-SNE ou agrupamento.
"""),
    code(SETUP),
    md("## 1.1 Carga e DataFrame\n\nO cache `.npz` evita reler ~4,7 mil JPEGs a cada execução."),
    code("""
X, y, arquivos = rw.carregar_ou_criar_cache()
print(f"Imagens: {X.shape[0]}")
print(f"Atributos por imagem: {X.shape[1]}")
print(f"Classes: {sorted(set(y))}")
"""),
    code("""
df = rw.dataframe_imagens(X, y, arquivos)
print(df.shape)
df.iloc[:3, :8]
"""),
    md("""
## 1.2 Balanceamento

O conjunto é balanceado? Como o desbalanceamento influenciaria um
agrupamento? (Um grupo grande pode absorver grupos menores, e o Silhouette
tende a favorecer clusters compactos e isolados.)
"""),
    code("""
contagem = rw.contagem_classes(y)
display(contagem)
mostrar("01_contagem_classes.png")
"""),
    md("## 1.3 Inspeção visual\n\nCada imagem é reconstruída a partir do vetor `3072` com `reshape(32, 32, 3)`."),
    code("""
indices = rw.indices_amostra_por_classe(y, n_por_classe=3)
mostrar("02_amostras_por_classe.png")
"""),
    md("""
## 1.4 Escala: média e desvio padrão

Pixels já estão em `[0, 1]`, mas isso **não** significa que todos os atributos
tenham a mesma variabilidade. A padronização (z-score) dá o mesmo peso a cada
pixel/canal; a centralização é obrigatória no PCA.

A tabela abaixo compara os dois espaços: quantas componentes são necessárias
para 80%, 90% e 95% da variância e a razão média/desvio das distâncias
euclidianas (quanto menor, mais concentradas as distâncias).
"""),
    code("""
estat = pd.read_csv(REALWASTE_TABLES / "estatisticas_atributos.csv")
display(estat[["media", "desvio_padrao"]].describe().T)

comparacao = pd.read_csv(REALWASTE_TABLES / "comparacao_padronizacao.csv")
display(comparacao)
mostrar("05_pca_com_sem_padronizacao.png")
"""),
    md("""
## 1.5 Reflexão: material x iluminação, fundo e enquadramento

A classe depende do material, mas a distância euclidiana entre vetores de
pixels também responde a iluminação, cor do fundo, sombras e enquadramento.
Um fundo claro e uniforme, por exemplo, pode fazer duas imagens de materiais
diferentes ficarem mais próximas do que duas imagens do mesmo material.

**Como testar:** calcular descritores simples (brilho médio, cor média,
desvio no fundo) e verificar se os grupos do K-Means se separam por esses
fatores; comparar a pureza dos grupos antes e depois de padronizar; ou treinar
um classificador usando apenas cor/brilho e verificar se ele prevê a classe
melhor que o acaso.
"""),
]

# --------------------------------------------------------------------------
# Notebook 10 — Parte 3
# --------------------------------------------------------------------------
nb10 = [
    md("""
# Atividade 04 — Parte 3: PCA

O PCA é ajustado nos **pixels padronizados** (3072 atributos). Cada componente
é uma combinação linear de todos os pixels e pode ser visualizada como uma
**eigenimagem**. O PCA não separa classes: ele explica a variabilidade total.
"""),
    code(SETUP),
    code("""
art = np.load(REALWASTE_TABLES / "pca_artefatos.npz")
var = pd.read_csv(REALWASTE_TABLES / "pca_variancia.csv")
marcos = pd.read_csv(REALWASTE_TABLES / "pca_marcos.csv").iloc[0].to_dict()
p3 = json.loads((REALWASTE_TABLES / "parte_3.json").read_text(encoding="utf-8"))

print("Componentes para 80/90/95%:", p3["marcos"])
print(f"PC1+PC2 explicam {100 * p3['var_2'][0] + 100 * p3['var_2'][1]:.2f}%")
print(f"As 50 primeiras explicam {100 * p3['var_50']:.2f}%")
var.head()
"""),
    md("## 3.1 Variância explicada e acumulada"),
    code("""
display(var.tail(3))
mostrar("04_variancia_explicada.png")
"""),
    md("## 3.2 Projeção em duas componentes\n\nAs classes aparecem separadas? Quanta variância os dois eixos explicam?"),
    code("""
mostrar("05_pca_2d.png")
"""),
    md("## 3.3 As 8 primeiras componentes como imagens\n\nO que cada uma parece capturar: cor, brilho, textura, forma ou fundo?"),
    code("""
mostrar("06_eigenimagens.png")
"""),
    md("## 3.4 Reconstrução com k = 10, 50 e 200 componentes"),
    code("""
erro = pd.read_csv(REALWASTE_TABLES / "erro_reconstrucao.csv")
display(erro)
mostrar("07_reconstrucoes.png")
mostrar("08_erro_reconstrucao.png")
"""),
    md("""
## 3.5 Discussão

A curva de variância acumulada basta para escolher `k`? Para **visualização**,
poucas componentes (2) são suficientes para enxergar tendências, mas podem
perder detalhes. Para **classificação**, o critério relevante é o desempenho
preditivo: um `k` que preserva 95% da variância pode descartar justamente a
variação discriminante entre materiais. O erro de reconstrução ajuda a escolher
`k`, mas não garante separação de classes.
"""),
]

# --------------------------------------------------------------------------
# Notebook 11 — Parte 4
# --------------------------------------------------------------------------
nb11 = [
    md("""
# Atividade 04 — Parte 4: t-SNE

O t-SNE é não linear e serve principalmente para **visualização**. Usamos 50
componentes do PCA antes para reduzir ruído e custo. Distâncias globais e
tamanhos dos grupos não são confiáveis; o resultado depende da semente e da
perplexidade.
"""),
    code(SETUP),
    code("""
_, y, _ = rw.carregar_cache()
arr = np.load(REALWASTE_TABLES / "tsne_resultados.npz")
resultados = {}
for chave in arr.files:
    p, s = chave.split("_")
    resultados[(float(p[1:]), int(s[1:]))] = arr[chave]
print(sorted(resultados))
mostrar("09_tsne_perplexidades.png")
"""),
    md("## 4.1 t-SNE x PCA 2D\n\nQual separa melhor as classes? A comparação é justa?"),
    code("""
art = np.load(REALWASTE_TABLES / "pca_artefatos.npz")
Z_pca = art["scores_50"][:, :2]
Z_tsne = resultados[(30, 42)]

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
classes = sorted(set(y))
cores = {c: plt.cm.tab10(i) for i, c in enumerate(classes)}
for ax, Z, titulo in ((axes[0], Z_pca, "PCA 2D"), (axes[1], Z_tsne, "t-SNE (perplexidade 30)")):
    for c in classes:
        m = y == c
        ax.scatter(Z[m, 0], Z[m, 1], s=6, alpha=0.5, color=cores[c], label=c)
    ax.set_title(titulo)
    ax.set_xticks([]); ax.set_yticks([])
axes[0].legend(markerscale=2, fontsize=7, loc="best")
fig.tight_layout()
"""),
    md("""
## 4.2 Estabilidade e interpretação

Compare as colunas (perplexidades) e as linhas (sementes). O que muda e o que
se mantém? Grupos que desaparecem ou se fragmentam com outra semente não são
conclusões robustas.

**Cuidados:** o t-SNE clássico do scikit-learn não tem `transform` para novas
imagens; ele não serve como etapa de um pipeline de predição. Distâncias entre
grupos visualmente separados não devem ser interpretadas como distâncias reais
no espaço de pixels.
"""),
]

# --------------------------------------------------------------------------
# Notebook 12 — Parte 5
# --------------------------------------------------------------------------
nb12 = [
    md("""
# Atividade 04 — Parte 5: agrupamento

Comparamos **K-Means**, **hierárquico aglomerativo** e **DBSCAN**. As métricas
internas são calculadas no mesmo espaço em que o agrupamento foi feito; ARI e
NMI usam as classes apenas para avaliação externa.
"""),
    code(SETUP),
    code("""
curva = pd.read_csv(REALWASTE_TABLES / "kmeans_curva.csv")
resumo = pd.read_csv(REALWASTE_TABLES / "resumo_clustering.csv")
r = json.loads((REALWASTE_TABLES / "resultados.json").read_text(encoding="utf-8"))
k = r["k_escolhido"]
print("K escolhido:", k)
display(curva)
display(resumo)
"""),
    md("## 5.1 K-Means: cotovelo, Silhouette e centroides"),
    code("""
mostrar("10_cotovelo_silhouette.png")
mostrar("11_centroides_kmeans.png")
"""),
    md("## 5.2 Hierárquico: dendrograma e critérios de ligação"),
    code("""
print(json.dumps(r["hierarquico"], indent=2, ensure_ascii=False))
mostrar("12_dendrograma.png")
"""),
    md("## 5.3 DBSCAN: k-distância, eps e ruído"),
    code("""
display(pd.read_csv(REALWASTE_TABLES / "dbscan_pca.csv"))
display(pd.read_csv(REALWASTE_TABLES / "dbscan_pixels.csv"))
mostrar("13_k_distancia_pca.png")
mostrar("13_k_distancia_pixels.png")
"""),
    md("""
## 5.4 Discussão

- O K-Means impõe grupos esféricos e minimiza a inércia; o cotovelo e o
  Silhouette podem discordar.
- O hierárquico é irreversível: uma fusão errada não é desfeita. O custo cresce
  rápido com o número de amostras (por isso usamos 300).
- O DBSCAN encontra grupos de densidade arbitrária e marca ruído. Em 3072
  dimensões as distâncias se concentram (maldição da dimensionalidade) e quase
  tudo pode virar ruído; no espaço PCA o resultado é mais informativo.
"""),
]

# --------------------------------------------------------------------------
# Notebook 13 — Parte 6
# --------------------------------------------------------------------------
nb13 = [
    md("""
# Atividade 04 — Parte 6: integração e análise

Tabela-resumo, matriz cluster x classe, pureza, estabilidade e interpretação
dos perfis. A pergunta central é: **o agrupamento recupera os materiais?**
"""),
    code(SETUP),
    code("""
resumo = pd.read_csv(REALWASTE_TABLES / "resumo_clustering.csv")
contingencia = pd.read_csv(REALWASTE_TABLES / "matriz_contingencia_kmeans.csv", index_col=0)
pureza = pd.read_csv(REALWASTE_TABLES / "pureza_grupos_kmeans.csv")
estabilidade = pd.read_csv(REALWASTE_TABLES / "estabilidade.csv")
r = json.loads((REALWASTE_TABLES / "resultados.json").read_text(encoding="utf-8"))
perfis = json.loads((REALWASTE_TABLES / "perfis_grupos.json").read_text(encoding="utf-8"))

display(resumo.sort_values("ari", ascending=False))
display(pureza)
display(estabilidade)
print(f"Pureza global do K-Means: {r['pureza_global_kmeans']:.3f}")
print(f"ARI do K-Means com K=9: {r['ari_kmeans_k9']:.3f}")
"""),
    md("## 6.1 Matriz cluster x classe e pureza"),
    code("""
mostrar("14_matriz_cluster_classe.png")
"""),
    md("## 6.2 Estabilidade"),
    code("""
mostrar("16_estabilidade.png")
"""),
    md("## 6.3 Perfis dos dois maiores grupos"),
    code("""
for grupo, perfil in perfis.items():
    print(f"Grupo {grupo}: n={perfil['n']}, classe majoritária={perfil['classe_majoritaria']}")
mostrar("15_perfis_grupos.png")
"""),
    md("## 6.4 Perfis quantitativos: material x condições de captura"),
    code("""
perfis_quant = pd.read_csv(REALWASTE_TABLES / "perfis_grupos.csv")
display(perfis_quant)
eta = r["eta2_perfis"]
print(f"eta² brilho  — grupos: {eta['eta2_brilho_grupos']:.3f} | classes: {eta['eta2_brilho_classes']:.3f}")
print(f"eta² contraste — grupos: {eta['eta2_contraste_grupos']:.3f} | classes: {eta['eta2_contraste_classes']:.3f}")
"""),
    md("""
## 6.5 Resposta à pergunta central

Os números acima respondem à pergunta: se o ARI é baixo e a pureza é apenas
moderada, o agrupamento **não** recupera diretamente os 9 materiais. Os grupos
podem estar organizados por iluminação, fundo, enquadramento ou cor dominante.

O teste de hipótese foi implementado no pipeline: brilho, contraste e cor média
por grupo e eta² (fração da variância explicada). Se os grupos explicam mais
variância de brilho/contraste do que as classes de material, há evidência de
que as condições de captura pesam mais que o material na partição.
"""),
    md("""
## 6.6 Perguntas de revisão (síntese)

1. **Atributos e redundância:** pixels vizinhos são altamente redundantes;
   o PCA remove parte dessa redundância, mas as componentes ainda misturam
   cor, textura e fundo.
2. **Proximidade:** a distância euclidiana trata todos os pixels igualmente;
   após padronização, pixels de baixa variância ganham peso e podem amplificar
   ruído.
3. **Critério:** K-Means busca compactação; o hierárquico busca conectividade;
   o DBSCAN busca densidade. Nenhum critério é "o correto" — depende do que se
   procura.
4. **Algoritmo e parâmetros:** K e eps foram escolhidos por critérios
   observáveis (cotovelo/Silhouette e joelho da k-distância), mas são sensíveis
   ao espaço e à amostra.
5. **Validade e estabilidade:** os ARIs entre sementes e subamostras indicam
   se a partição é robusta; valores baixos exigem cautela.
6. **Significado:** os grupos descrevem semelhança visual; não explicam
   causalidade nem garantem que o material seja o fator organizador.
"""),
]


def main() -> None:
    salvar("09_realwaste_carga_eda.ipynb", nb09)
    salvar("10_realwaste_pca.ipynb", nb10)
    salvar("11_realwaste_tsne.ipynb", nb11)
    salvar("12_realwaste_clustering.ipynb", nb12)
    salvar("13_realwaste_integracao.ipynb", nb13)
    print("Notebooks gerados em", NOTEBOOKS)


if __name__ == "__main__":
    main()
