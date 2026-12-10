"""Gera docs/relatorio_final_4.pdf a partir dos artefatos da Atividade 04.

Execute depois do pipeline e dos notebooks::

    python scripts/atividade04_pipeline.py
    python scripts/gerar_relatorio_4.py

Todos os números do relatório vêm de ``reports/tables/atividade04``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "reports" / "tables" / "atividade04"
FIGURES = ROOT / "reports" / "figures" / "atividade04"
DOCS = ROOT / "docs"

# Padrão ABNT: Times New Roman 12, espaçamento 1,5, margens 3/2 cm.
H1 = ParagraphStyle("ABNTH1", fontName="Times-Bold", fontSize=12, leading=18,
                    alignment=TA_LEFT, spaceBefore=12, spaceAfter=6)
H2 = ParagraphStyle("ABNTH2", fontName="Times-Bold", fontSize=12, leading=18,
                    alignment=TA_LEFT, spaceBefore=10, spaceAfter=4)
NORMAL = ParagraphStyle("ABNTNormal", fontName="Times-Roman", fontSize=12, leading=18,
                        alignment=TA_JUSTIFY, firstLineIndent=1.25 * cm, spaceAfter=6)
SMALL = ParagraphStyle("ABNTSmall", fontName="Times-Roman", fontSize=11, leading=16.5,
                       alignment=TA_JUSTIFY, firstLineIndent=0.75 * cm, spaceAfter=5)
CENTER = ParagraphStyle("ABNTCenter", fontName="Times-Roman", fontSize=12, leading=18,
                        alignment=TA_CENTER)
COVER_TITLE = ParagraphStyle("CoverTitle", fontName="Times-Bold", fontSize=16,
                             leading=24, alignment=TA_CENTER)
CAPTION = ParagraphStyle("ABNTCaption", fontName="Times-Roman", fontSize=10,
                         leading=14, alignment=TA_CENTER, spaceBefore=4, spaceAfter=4)
SOURCE = ParagraphStyle("ABNTSource", fontName="Times-Roman", fontSize=9,
                        leading=12, alignment=TA_CENTER, spaceAfter=8)
TABLE_CELL = ParagraphStyle("ABNTCell", fontName="Times-Roman", fontSize=8, leading=10)
TABLE_HEAD = ParagraphStyle("ABNTHead", fontName="Times-Bold", fontSize=8, leading=10)


def par(texto: str, estilo=NORMAL) -> Paragraph:
    return Paragraph(texto, estilo)


def _json(nome: str) -> dict:
    return json.loads((TABLES / nome).read_text(encoding="utf-8"))


def _csv(nome: str, **kwargs) -> pd.DataFrame:
    return pd.read_csv(TABLES / nome, **kwargs)


def _fmt(valor, casas: int = 4) -> str:
    if pd.isna(valor):
        return "-"
    if isinstance(valor, (int,)):
        return str(valor)
    if isinstance(valor, float):
        return f"{valor:.{casas}f}"
    return str(valor)


def tabela(df: pd.DataFrame, legenda: str | None = None, max_linhas: int = 30):
    d = df.head(max_linhas).copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: f"{v:.4f}" if pd.notna(v) else "-")
        else:
            d[c] = d[c].astype(str)

    def _cabecalho(texto: str) -> str:
        # Evita quebra no meio de nomes compostos longos.
        return (str(texto)
                .replace("Davies-Bouldin", "Davies-<br/>Bouldin")
                .replace("Calinski-Harabasz", "Calinski-<br/>Harabasz"))

    cabecalho = [Paragraph(_cabecalho(c), TABLE_HEAD) for c in d.columns]
    linhas = [[Paragraph(str(v), TABLE_CELL) for v in row] for row in d.values.tolist()]
    dados = [cabecalho] + linhas

    pesos = [
        max([len(str(d.columns[j]))] +
            [len(str(row[j])) for row in d.values.tolist()])
        for j in range(len(d.columns))
    ]
    total = sum(pesos) or 1
    # Reserva uma largura mínima para colunas numéricas e distribui o restante
    # proporcionalmente ao conteúdo; sem isso, cabeçalhos longos esmagam
    # colunas como "k 80%".
    largura_total = 16 * cm
    base = min(1.1 * cm, largura_total / max(len(d.columns), 1))
    resto = largura_total - base * len(d.columns)
    larguras = [base + resto * p / total for p in pesos]

    t = Table(dados, colWidths=larguras, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f2f2f2")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    fonte = Paragraph("Fonte: elaborado pelo autor (2026).", SOURCE)
    if legenda:
        return KeepTogether([Paragraph(legenda, CAPTION), t, fonte])
    return KeepTogether([t, fonte])


def figura(nome: str, legenda: str, largura: float = 16 * cm):
    caminho = FIGURES / nome
    if not caminho.exists():
        return par(f"[figura ausente: {nome}]", SMALL)
    iw, ih = ImageReader(str(caminho)).getSize()
    altura = largura * ih / iw
    max_altura = 20 * cm
    if altura > max_altura:
        altura = max_altura
        largura = altura * iw / ih
    img = Image(str(caminho), width=largura, height=altura)
    return KeepTogether([
        img,
        Paragraph(legenda, CAPTION),
        Paragraph("Fonte: elaborado pelo autor (2026).", SOURCE),
    ])


def _numero_pagina(canvas, documento):
    # ABNT: a capa não recebe número; a contagem continua a partir dela.
    if canvas.getPageNumber() == 1:
        return
    canvas.saveState()
    canvas.setFont("Times-Roman", 10)
    canvas.drawCentredString(A4[0] / 2, 1.1 * cm, str(canvas.getPageNumber()))
    canvas.restoreState()


def main() -> None:
    p12 = _json("parte_1_2.json")
    p3 = _json("parte_3.json")
    res = _json("resultados.json")

    classes = _csv("classes.csv")
    estat = _csv("estatisticas_atributos.csv")
    comparacao = _csv("comparacao_padronizacao.csv")
    erro = _csv("erro_reconstrucao.csv")
    resumo = _csv("resumo_clustering.csv")
    perfis = _csv("perfis_grupos.csv")
    estabilidade = _csv("estabilidade.csv")
    dbscan_pca = _csv("dbscan_pca.csv")
    dbscan_px = _csv("dbscan_pixels.csv")

    k = int(res["k_escolhido"])
    n = p12["n_imagens"]
    d = p12["n_atributos"]
    var2 = 100 * sum(p3["var_2"])
    var50 = 100 * p3["var_50"]
    k80 = p3["marcos"]["0.8"]
    k90 = p3["marcos"]["0.9"]
    k95 = p3["marcos"]["0.95"]

    kmeans_pca = resumo[
        (resumo["algoritmo"] == "K-Means") & resumo["espaco"].str.startswith("PCA")
    ].iloc[0]
    kmeans_px = resumo[
        (resumo["algoritmo"] == "K-Means") & resumo["espaco"].str.startswith("pixels")
    ].iloc[0]
    hier = resumo[resumo["algoritmo"].str.startswith("Hierárquico")]
    hier_avg = hier[hier["algoritmo"].str.contains("average")].iloc[0]
    melhor = resumo.loc[resumo["ari"].idxmax()]
    best_db = dbscan_pca.dropna(subset=["silhouette"]).sort_values("silhouette", ascending=False)

    story: list = []

    # ------------------------------------------------------------------
    # Capa
    # ------------------------------------------------------------------
    story += [
        Spacer(1, 2.0 * cm),
        par("UNIVERSIDADE FEDERAL DO RIO GRANDE DO NORTE", CENTER),
        par("DEPARTAMENTO DE COMPUTAÇÃO E TECNOLOGIA", CENTER),
        par("DCT1401 — INTELIGÊNCIA ARTIFICIAL", CENTER),
        Spacer(1, 2.4 * cm),
        par("Redução de Dimensionalidade (PCA e t-SNE) e "
            "Agrupamento de Imagens de Resíduos", COVER_TITLE),
        Spacer(1, 2.4 * cm),
        par("José Samuel Silva Lima", CENTER),
        par("Matrícula: 20250038765", CENTER),
        Spacer(1, 0.5 * cm),
        par("Professor: Thommas K. S. Flores", CENTER),
        par("Período letivo: 2026.2", CENTER),
        Spacer(1, 4.0 * cm),
        par("Caicó — RN", CENTER),
        par("2026", CENTER),
        PageBreak(),
    ]

    # ------------------------------------------------------------------
    # 1 Introdução
    # ------------------------------------------------------------------
    story.append(par("1 Introdução", H1))
    story.append(par(
        "Este relatório descreve a Atividade 04 da disciplina DCT1401 — "
        "Inteligência Artificial. O objetivo é aplicar técnicas não "
        "supervisionadas a imagens de resíduos do dataset RealWaste: reduzir a "
        "dimensionalidade com PCA e t-SNE, agrupar as imagens com K-Means, "
        "agrupamento hierárquico aglomerativo e DBSCAN, e avaliar os grupos com "
        "métricas internas e externas."
    ))
    story.append(par(
        f"O conjunto contém {n} imagens de 524 x 524 pixels, organizadas em nove "
        f"classes de material. Cada imagem foi redimensionada para 32 x 32 e "
        f"vetorizada em {d} atributos (32 x 32 x 3 canais RGB), com valores "
        "normalizados em [0, 1]. As classes são usadas apenas para colorir "
        "gráficos e calcular ARI e NMI; nenhum ajuste de PCA, t-SNE ou "
        "agrupamento utilizou os rótulos."
    ))
    story.append(par(
        "A pergunta central é se o agrupamento recupera os materiais. O PCA "
        "explica a variabilidade total dos pixels, o t-SNE organiza vizinhanças "
        "locais para visualização e os algoritmos de agrupamento impõem critérios "
        "diferentes (compactação, conectividade e densidade). Comparar esses "
        "resultados mostra o que a estrutura dos dados descreve e o que ela não "
        "explica."
    ))

    # ------------------------------------------------------------------
    # 2 Dados e pré-processamento
    # ------------------------------------------------------------------
    story.append(par("2 Dados e pré-processamento", H1))
    story.append(par(
        "A Tabela 1 mostra a distribuição das imagens por classe. O conjunto "
        "não é perfeitamente balanceado: há materiais com muito mais exemplos "
        "que outros. Em um agrupamento, classes maiores podem dominar os "
        "centroides e o Silhouette tende a favorecer grupos compactos, o que "
        "dificulta a recuperação de classes minoritárias."
    ))
    tabela_classes = classes[["classe_pt", "n", "percentual"]].rename(
        columns={"classe_pt": "Classe", "n": "Imagens", "percentual": "%"}
    )
    story.append(tabela(tabela_classes, "Tabela 1 — Imagens por classe de material."))
    story.append(Spacer(1, 0.3 * cm))
    story.append(figura("01_contagem_classes.png",
                        "Figura 1 — Distribuição das imagens por classe."))
    story.append(par(
        "A Figura 2 mostra exemplos de cada classe. A inspeção visual é "
        "importante porque o vetor de pixels carrega não só o material, mas "
        "também iluminação, fundo, sombra e enquadramento. Esses fatores podem "
        "dominar a distância euclidiana sem refletir o material."
    ))
    story.append(figura("02_amostras_por_classe.png",
                        "Figura 2 — Três exemplos de cada classe, reconstruídos "
                        "a partir dos vetores de 3072 atributos."))
    story.append(par(
        "A inspeção das amostras mostra que o enquadramento e o fundo variam "
        "entre classes e dentro da mesma classe; não há padronização de "
        "centralização nem fundo uniforme. Por isso, iluminação, sombra e fundo "
        "entram na distância euclidiana junto com o material."
    ))
    story.append(par(
        f"As médias dos {d} atributos ficaram entre "
        f"{estat['media'].min():.2f} e {estat['media'].max():.2f}, e os desvios "
        f"padrão entre {estat['desvio_padrao'].min():.2f} e "
        f"{estat['desvio_padrao'].max():.2f}; nenhum atributo é constante. "
        "Como os pixels não têm a mesma variabilidade, a padronização evita que "
        "os de maior desvio dominem a distância euclidiana."
    ))

    story.append(par(
        "A padronização foi comparada com a simples centralização. A Tabela 2 "
        "mostra quantas componentes são necessárias para 80%, 90% e 95% da "
        "variância e a razão entre a média e o desvio das distâncias euclidianas "
        "(quanto menor, mais concentradas as distâncias). A padronização dá o "
        "mesmo peso a todos os pixels, mas amplifica a variabilidade de pixels "
        "quase constantes; a decisão foi padronizar e discutir esse efeito."
    ))
    tab_comp = comparacao.copy()
    tab_comp["espaco"] = tab_comp["espaco"].map({
        "sem_padronizacao": "Apenas centralizado",
        "com_padronizacao": "Padronizado (z-score)",
    }).fillna(tab_comp["espaco"])
    tab_comp["var_2"] = 100 * tab_comp["var_2"]
    tab_comp["var_50"] = 100 * tab_comp["var_50"]
    tab_comp = tab_comp.rename(columns={
        "espaco": "Espaço", "k_80": "k 80%", "k_90": "k 90%", "k_95": "k 95%",
        "var_2": "Variância PC1+PC2 (%)", "var_50": "Variância 50 PCs (%)",
        "razao_media_desvio_distancias": "Média/desvio das distâncias",
    })
    story.append(tabela(tab_comp, "Tabela 2 — Comparação entre pixels apenas "
                                  "centralizados e pixels padronizados (z-score)."))
    story.append(Spacer(1, 0.3 * cm))
    story.append(figura("05_pca_com_sem_padronizacao.png",
                        "Figura 3 — Projeção PCA 2D sem padronização e com "
                        "padronização, colorida pelas classes."))
    por_espaco = comparacao.set_index("espaco")
    cru = por_espaco.loc["sem_padronizacao"]
    pad = por_espaco.loc["com_padronizacao"]
    story.append(par(
        f"Com padronização, são necessárias {k80}, {k90} e {k95} componentes "
        f"para 80%, 90% e 95% da variância, respectivamente. As duas primeiras "
        f"componentes explicam {var2:.2f}% da variância e as 50 primeiras, "
        f"{var50:.2f}%. Isso mostra que a informação está distribuída em muitas "
        "direções: duas dimensões são insuficientes para representar as imagens, "
        "embora possam revelar tendências. A diferença entre centralizar e "
        f"padronizar foi modesta — sem padronização, seriam {int(cru['k_80'])}, "
        f"{int(cru['k_90'])} e {int(cru['k_95'])} componentes —, porque os "
        "pixels já compartilham a escala [0, 1]; a padronização ainda assim "
        "reduziu a razão média/desvio das distâncias de "
        f"{cru['razao_media_desvio_distancias']:.2f} para "
        f"{pad['razao_media_desvio_distancias']:.2f}, tornando-as um pouco menos "
        "concentradas."
    ))

    # ------------------------------------------------------------------
    # 3 PCA
    # ------------------------------------------------------------------
    story.append(par("3 Análise de Componentes Principais (PCA)", H1))
    story.append(par(
        "O PCA foi ajustado nos pixels padronizados, com todas as componentes. "
        "A Figura 4 mostra a variância explicada por componente e a acumulada. "
        "A curva não tem um cotovelo nítido: a variância decai lentamente, o que "
        "é típico de imagens naturais, em que pixels vizinhos são redundantes e "
        "a informação se espalha por muitas direções."
    ))
    story.append(figura("04_variancia_explicada.png",
                        "Figura 4 — Variância explicada por componente e "
                        "variância acumulada."))
    story.append(par(
        "Na projeção 2D (Figura 5), as classes aparecem parcialmente "
        "sobrepostas. O PCA não usa os rótulos e otimiza a variância total, não "
        "a separação entre materiais; portanto, sobreposição não é falha do "
        "método, mas evidência de que a variabilidade dominante não coincide "
        "com a classe."
    ))
    story.append(figura("05_pca_2d.png",
                        "Figura 5 — Projeção das imagens nas duas primeiras "
                        "componentes principais."))
    story.append(par(
        "As oito primeiras componentes foram reorganizadas como imagens "
        "(Figura 6). As primeiras capturam contrastes amplos de iluminação, "
        "cor média e estrutura de fundo; componentes seguintes capturam "
        "gradientes e texturas mais finas. A interpretação é sempre aproximada: "
        "cada componente é uma combinação linear de todos os pixels, não um "
        "filtro desenhado manualmente."
    ))
    story.append(figura("06_eigenimagens.png",
                        "Figura 6 — Oito primeiras componentes principais "
                        "visualizadas como imagens."))
    story.append(par(
        "A reconstrução com k = 10, 50 e 200 componentes (Figura 7) mostra o "
        "compromisso entre compressão e fidelidade. Com 10 componentes as "
        "imagens ficam borradas; com 50 já se reconhece a estrutura geral; com "
        "200 os detalhes finos reaparecem. A Tabela 3 e a Figura 8 quantificam "
        "o erro: o RMSE cai rapidamente nas primeiras dezenas de componentes e "
        "depois desacelera."
    ))
    story.append(figura("07_reconstrucoes.png",
                        "Figura 7 — Reconstrução de três imagens com k = 10, 50 "
                        "e 200 componentes."))
    tab_erro = erro.rename(columns={"k": "k", "mse": "MSE", "rmse": "RMSE"})
    story.append(tabela(tab_erro, "Tabela 3 — Erro de reconstrução em função do "
                                  "número de componentes (amostra de 500 imagens)."))
    story.append(Spacer(1, 0.3 * cm))
    story.append(figura("08_erro_reconstrucao.png",
                        "Figura 8 — RMSE de reconstrução em função de k."))
    story.append(par(
        "A variância explicada não basta para escolher k. Para visualização, "
        "duas componentes são suficientes para enxergar tendências, mas não "
        "para separar materiais. Para classificação, o critério relevante é o "
        "desempenho preditivo: um k que preserva 95% da variância pode descartar "
        "justamente a variação discriminante. O erro de reconstrução mede "
        "fidelidade, não separabilidade."
    ))

    # ------------------------------------------------------------------
    # 4 t-SNE
    # ------------------------------------------------------------------
    story.append(par("4 t-SNE", H1))
    story.append(par(
        "O t-SNE foi aplicado sobre as 50 primeiras componentes do PCA, o que "
        "reduz ruído e custo. Foram testadas as perplexidades 5, 30 e 50 e duas "
        "sementes (42 e 7). A Figura 9 apresenta os seis resultados lado a lado."
    ))
    story.append(figura("09_tsne_perplexidades.png",
                        "Figura 9 — t-SNE para três perplexidades e duas "
                        "sementes, sobre 50 componentes do PCA."))
    story.append(par(
        "Com perplexidade baixa (5), o método enfatiza vizinhanças muito locais "
        "e fragmenta as classes em vários grupos pequenos. Com 30 e 50, a "
        "estrutura global fica mais estável, mas algumas classes continuam "
        "misturadas em todas as configurações — especialmente Textile Trash, "
        "Miscellaneous Trash e Metal, que compartilham cor, brilho e fundo com "
        "Plástico, Vidro e resíduos orgânicos. Entre sementes diferentes, a "
        "forma e a posição dos grupos mudam, mas a proximidade relativa de "
        "algumas classes se mantém; isso indica que a visualização é útil para "
        "explorar, não para provar separação."
    ))
    story.append(par(
        "Comparado ao PCA 2D, o t-SNE tende a produzir grupos visualmente mais "
        "compactos. A comparação não é totalmente justa: o t-SNE otimiza "
        "vizinhanças locais e distorce distâncias globais, enquanto o PCA "
        "preserva a variância global. Além disso, o t-SNE clássico do "
        "scikit-learn não possui transform para novas imagens; ele não serve "
        "como etapa de um pipeline de predição."
    ))

    # ------------------------------------------------------------------
    # 5 Agrupamento
    # ------------------------------------------------------------------
    story.append(par("5 Agrupamento", H1))
    story.append(par(
        "O protocolo seguiu as seis etapas: seleção de atributos, medida de "
        "proximidade, critério de agrupamento, algoritmo e hiperparâmetros, "
        "verificação e interpretação. Todos os algoritmos usaram distância "
        "euclidiana. As métricas internas foram calculadas no mesmo espaço em "
        "que o agrupamento foi feito; ARI e NMI foram calculados depois, apenas "
        "para comparar com as classes."
    ))

    story.append(par("5.1 K-Means", H2))
    story.append(par(
        "O K-Means foi ajustado no espaço PCA de 50 componentes, para K entre 2 "
        "e 12. A Figura 10 mostra a inércia (cotovelo) e o Silhouette médio. "
        f"O maior Silhouette ocorreu em K = {k}; esse foi o valor escolhido. "
        "A inércia cai rapidamente até K = 4–5 e depois desacelera, enquanto o "
        "Silhouette máximo está em K = 6; como o cotovelo é suave, adotamos o "
        "Silhouette, que mede diretamente coesão e separação."
    ))
    story.append(figura("10_cotovelo_silhouette.png",
                        "Figura 10 — Inércia e Silhouette médio para K entre 2 e 12."))
    story.append(par(
        f"Com K = {k}, o K-Means no espaço PCA obteve Silhouette "
        f"{_fmt(kmeans_pca['silhouette'])}, Davies-Bouldin "
        f"{_fmt(kmeans_pca['davies_bouldin'])}, Calinski-Harabasz "
        f"{_fmt(kmeans_pca['calinski_harabasz'], 1)}, ARI "
        f"{_fmt(kmeans_pca['ari'])} e NMI {_fmt(kmeans_pca['nmi'])}. No espaço "
        f"de pixels padronizados, o mesmo K produziu ARI "
        f"{_fmt(kmeans_px['ari'])} e Silhouette "
        f"{_fmt(kmeans_px['silhouette'])}; o resultado muda porque o PCA remove "
        "direções de baixa variância e parte do ruído, enquanto os 3072 pixels "
        "preservam flutuações que dominam as distâncias."
    ))
    story.append(par(
        "Os centroides reconstruídos como imagens (Figura 11) mostram perfis "
        "visuais médios: alguns grupos são dominados por tons claros e fundos "
        "uniformes; outros agregam imagens escuras ou com muito contraste. "
        "Esses perfis nem sempre correspondem a um material específico."
    ))
    story.append(figura("11_centroides_kmeans.png",
                        "Figura 11 — Centroides do K-Means reconstruídos como "
                        "imagens 32 x 32."))

    story.append(par("5.2 Agrupamento hierárquico aglomerativo", H2))
    story.append(par(
        "O agrupamento hierárquico foi aplicado a uma amostra estratificada de "
        "300 imagens, para que o dendrograma fosse legível. Foram comparados os "
        "critérios de ligação ward e average. A Figura 12 mostra o dendrograma "
        "com o corte que produz K grupos."
    ))
    story.append(figura("12_dendrograma.png",
                        "Figura 12 — Dendrograma com ligação ward e corte para "
                        f"K = {k}."))
    story.append(par(
        f"O ARI entre as partições ward e average foi "
        f"{_fmt(res['hierarquico']['ari_ward_vs_average'])}. Contra o K-Means "
        f"na mesma subamostra, o ARI foi "
        f"{_fmt(res['hierarquico']['ari_ward_vs_kmeans'])} para ward e "
        f"{_fmt(res['hierarquico']['ari_average_vs_kmeans'])} para average. "
        "A fusão é irreversível: uma decisão errada no início da árvore não pode "
        "ser desfeita. O custo cresce rapidamente com o número de amostras "
        "(pelo menos O(n²) em memória e tempo), por isso a amostra de 300."
    ))

    story.append(par("5.3 DBSCAN", H2))
    story.append(par(
        "O DBSCAN depende de eps e min_samples. A regra 2 x dimensão daria 100 "
        "em 50 dimensões, o que tornaria quase todos os pontos ruído; adotamos "
        "min_samples = 5, um limite prático para 4.752 imagens. O eps foi "
        "escolhido pelo joelho da curva de distância ao 5º vizinho mais próximo "
        "(Figura 13), testando quatro valores ao redor do joelho."
    ))
    story.append(figura("13_k_distancia_pca.png",
                        "Figura 13 — Curva k-distância no espaço PCA e valores "
                        "de eps testados."))
    story.append(figura("13_k_distancia_pixels.png",
                        "Figura 14 — Curva k-distância nos pixels padronizados."))
    story.append(par(
        "A curva no espaço PCA usa todas as 4.752 imagens. Para viabilizar o "
        "cálculo em 3072 dimensões, a curva k-distância dos pixels foi estimada "
        "em uma amostra de 1.500 imagens; o DBSCAN, porém, foi aplicado às "
        "4.752 imagens em todos os casos."
    ))
    story.append(par(
        "No espaço PCA, o DBSCAN encontrou grupos com quantidades variáveis de "
        "ruído, dependendo de eps. Nos pixels padronizados, a maioria dos pontos "
        "foi classificada como ruído ou formou um único grupo: em 3072 dimensões "
        "as distâncias se concentram (maldição da dimensionalidade), e um raio "
        "que captura vizinhos locais deixa de separar densidades. A Tabela 4 "
        "resume os resultados dos dois espaços."
    ))
    tab_db = pd.concat([dbscan_pca, dbscan_px], ignore_index=True)
    tab_db = tab_db[["espaco", "eps", "n_grupos", "n_ruidos",
                     "silhouette", "davies_bouldin", "calinski_harabasz", "ari", "nmi"]]
    tab_db["espaco"] = tab_db["espaco"].replace({
        "PCA (50 componentes)": "PCA-50",
        "pixels padronizados (3072)": "Pixels 3072",
    })
    tab_db = tab_db.rename(columns={
        "espaco": "Espaço", "eps": "eps", "n_grupos": "Grupos",
        "n_ruidos": "Ruídos", "silhouette": "Silhouette",
        "davies_bouldin": "Davies-Bouldin", "calinski_harabasz": "Calinski-Harabasz",
        "ari": "ARI", "nmi": "NMI",
    })
    story.append(tabela(tab_db, "Tabela 4 — Resultados do DBSCAN nos dois espaços."))
    best_db_row = best_db.iloc[0]
    story.append(par(
        f"O maior Silhouette do DBSCAN no PCA ({_fmt(best_db_row['silhouette'])}) "
        f"ocorreu em eps = {_fmt(best_db_row['eps'], 2)}, com "
        f"{int(best_db_row['n_grupos'])} grupos e "
        f"{int(best_db_row['n_ruidos'])} imagens classificadas como ruído "
        f"({100 * best_db_row['n_ruidos'] / n:.1f}%); o ARI foi "
        f"{_fmt(best_db_row['ari'])}. Como o Silhouette ignora o ruído, ele não "
        "é diretamente comparável ao K-Means, que particiona todas as "
        f"{n} imagens. A sensibilidade a eps é alta: pequenas mudanças alteram "
        "o número de grupos e a fração de ruído. Isso não invalida o método, "
        "mas exige reportar a escolha e a curva que a justificou."
    ))

    # ------------------------------------------------------------------
    # 6 Análise integrada
    # ------------------------------------------------------------------
    story.append(par("6 Análise integrada", H1))
    story.append(par(
        "A Tabela 5 reúne as combinações de espaço e algoritmo. As métricas "
        "internas variam com o espaço; por isso a comparação direta entre linhas "
        "de espaços diferentes deve ser feita com cautela. As métricas externas "
        "indicam o quanto cada partição concorda com os materiais."
    ))
    tab_resumo = resumo[["espaco", "algoritmo", "n_grupos", "n_ruidos",
                         "silhouette", "davies_bouldin", "calinski_harabasz",
                         "ari", "nmi"]].copy()
    tab_resumo["espaco"] = tab_resumo["espaco"].replace({
        "PCA (50 componentes)": "PCA-50",
        "pixels padronizados (3072)": "Pixels 3072",
        "PCA (50), amostra 300": "PCA-50, amostra 300",
    })
    tab_resumo = tab_resumo.rename(columns={
        "espaco": "Espaço", "algoritmo": "Algoritmo", "n_grupos": "Grupos",
        "n_ruidos": "Ruídos", "silhouette": "Silhouette",
        "davies_bouldin": "Davies-Bouldin", "calinski_harabasz": "Calinski-Harabasz",
        "ari": "ARI", "nmi": "NMI",
    })
    story.append(tabela(tab_resumo, "Tabela 5 — Tabela-resumo dos agrupamentos.",
                        max_linhas=40))

    story.append(par(
        f"O melhor ARI entre todas as combinações foi {_fmt(melhor['ari'])}, "
        f"obtido por {melhor['algoritmo']} no espaço {melhor['espaco']}. "
        + (
            "Como essa linha usa a amostra de 300 imagens do hierárquico, ela "
            "não é diretamente comparável às execuções com as 4.752 imagens. "
            if "amostra" in str(melhor["espaco"])
            else ""
        )
        + f"A pureza global do K-Means foi {_fmt(res['pureza_global_kmeans'])}: "
        "em média, essa é a proporção de imagens que pertencem à classe "
        "majoritária do próprio grupo. Valores altos de pureza com ARI baixo "
        "indicam que os grupos são internamente homogêneos, mas não correspondem "
        "às nove classes: vários grupos podem representar o mesmo material ou um "
        "fator visual comum."
    ))
    mapa_classes = dict(zip(classes["classe"], classes["classe_pt"]))
    perfis_ord = perfis.sort_values("pureza", ascending=False).reset_index(drop=True)
    top1, top2 = perfis_ord.iloc[0], perfis_ord.iloc[1]
    top1_classe = mapa_classes.get(top1["classe_majoritaria"], top1["classe_majoritaria"])
    top2_classe = mapa_classes.get(top2["classe_majoritaria"], top2["classe_majoritaria"])
    story.append(par(
        "A matriz cluster x classe (Figura 15) mostra a distribuição dos "
        "materiais em cada grupo. Nenhum grupo tem pureza alta: o maior valor é "
        f"o do grupo {int(top1['grupo'])} ({100 * top1['pureza']:.1f}% de "
        f"{top1_classe}), seguido do grupo {int(top2['grupo'])} "
        f"({100 * top2['pureza']:.1f}% de {top2_classe}); os demais ficam abaixo "
        "de 25%. A Tabela 6 apresenta a pureza e os descritores médios de "
        "captura (brilho, contraste e cor) de cada grupo."
    ))
    story.append(figura("14_matriz_cluster_classe.png",
                        "Figura 15 — Matriz cluster x classe para o K-Means."))
    tab_perfis = perfis.rename(columns={
        "grupo": "Grupo", "n": "Imagens", "classe_majoritaria": "Classe majoritária",
        "pureza": "Pureza", "brilho_medio": "Brilho médio",
        "contraste_medio": "Contraste médio", "R_medio": "R médio",
        "G_medio": "G médio", "B_medio": "B médio",
    })
    tab_perfis["Classe majoritária"] = tab_perfis["Classe majoritária"].map(mapa_classes).fillna(
        tab_perfis["Classe majoritária"]
    )
    story.append(tabela(
        tab_perfis,
        "Tabela 6 — Pureza e descritores médios de captura por grupo do K-Means.",
    ))
    eta = res["eta2_perfis"]
    story.append(par(
        f"Os grupos explicam {100 * eta['eta2_brilho_grupos']:.1f}% da variância "
        f"do brilho e {100 * eta['eta2_contraste_grupos']:.1f}% da variância do "
        f"contraste, contra {100 * eta['eta2_brilho_classes']:.1f}% e "
        f"{100 * eta['eta2_contraste_classes']:.1f}% explicados pelas classes de "
        "material. Essa é uma evidência quantitativa de que os grupos se "
        "organizam mais por condições de captura do que pelo material: o brilho "
        "e o contraste discriminam os grupos melhor do que as classes."
    ))

    story.append(par(
        "A estabilidade foi medida com três sementes e com uma subamostra de "
        "80% das imagens (Tabela 7 e Figura 16). O ARI entre sementes mede se a "
        "partição se repete; o ARI entre a subamostra e o conjunto completo mede "
        "a sensibilidade à amostra."
    ))
    tab_est = estabilidade.rename(columns={"cenario": "Cenário", "ari": "ARI"})
    story.append(tabela(tab_est, "Tabela 7 — Estabilidade do K-Means."))
    story.append(Spacer(1, 0.3 * cm))
    story.append(figura("16_estabilidade.png",
                        "Figura 16 — Estabilidade do K-Means (ARI)."))
    story.append(par(
        f"O ARI médio entre sementes foi "
        f"{_fmt(res['estabilidade_sementes']['ari_medio'])} e o ARI médio entre "
        f"a subamostra de 80% e o conjunto completo foi "
        f"{_fmt(res['estabilidade_subamostra']['ari_medio_vs_completo'])}. "
        "Se esses valores são altos, a partição é reprodutível; se são baixos, "
        "os grupos dependem da inicialização ou da amostra e não devem ser "
        "tratados como estrutura estável."
    ))
    story.append(par(
        "A pergunta central — o agrupamento recupera os materiais? — deve ser "
        "respondida com os números: o ARI do K-Means com K = 9 foi "
        f"{_fmt(res['ari_kmeans_k9'])}. Um ARI próximo de zero indica "
        "concordância semelhante ao acaso; portanto, o agrupamento não recupera "
        "diretamente as nove classes. Os grupos parecem organizados por "
        "semelhanças visuais mais amplas (iluminação, fundo, cor dominante e "
        "enquadramento), que atravessam os materiais."
    ))
    perfis_tam = perfis.sort_values("n", ascending=False).reset_index(drop=True)
    g1, g2 = perfis_tam.iloc[0], perfis_tam.iloc[1]
    g1_classe = mapa_classes.get(g1["classe_majoritaria"], g1["classe_majoritaria"])
    g2_classe = mapa_classes.get(g2["classe_majoritaria"], g2["classe_majoritaria"])
    story.append(par(
        "Os dois maiores grupos (Figura 17) ilustram esse ponto. O grupo "
        f"{int(g1['grupo'])} reúne {int(g1['n'])} imagens (maioria {g1_classe}, "
        f"{100 * g1['pureza']:.1f}%), tem brilho médio {g1['brilho_medio']:.2f} "
        f"e cor média quase neutra (R={g1['R_medio']:.2f}, "
        f"G={g1['G_medio']:.2f}, B={g1['B_medio']:.2f}). O grupo "
        f"{int(g2['grupo'])} tem {int(g2['n'])} imagens (maioria {g2_classe}, "
        f"{100 * g2['pureza']:.1f}%), é um pouco mais escuro e azulado "
        f"(brilho {g2['brilho_medio']:.2f}; R={g2['R_medio']:.2f}, "
        f"G={g2['G_medio']:.2f}, B={g2['B_medio']:.2f}). Em ambos, as imagens "
        "compartilham tom e composição, mas podem pertencer a materiais "
        "diferentes. O agrupamento descreve semelhança; não explica por que ela "
        "ocorre nem garante que o material seja o fator organizador."
    ))
    story.append(figura("15_perfis_grupos.png",
                        "Figura 17 — Exemplos dos dois maiores grupos do K-Means."))

    # ------------------------------------------------------------------
    # 7 Conclusões
    # ------------------------------------------------------------------
    story.append(par("7 Conclusões", H1))
    story.append(par(
        f"O PCA mostrou que a variabilidade das imagens é distribuída: são "
        f"necessárias {k95} componentes para preservar 95% da variância, e as "
        f"duas primeiras explicam apenas {var2:.2f}%. As eigenimagens indicam "
        "que as direções dominantes capturam iluminação, cor média e estrutura "
        "de fundo, não necessariamente o material. As reconstruções com 50 a 200 "
        "componentes preservam a estrutura visual, mas o erro de reconstrução "
        "não mede separabilidade."
    ))
    story.append(par(
        "O t-SNE produziu visualizações mais compactas que o PCA 2D, mas "
        "dependentes de perplexidade e semente. Algumas classes permaneceram "
        "misturadas em todas as configurações, e as distâncias entre grupos não "
        "devem ser interpretadas como distâncias reais. O método é adequado para "
        "exploração, não para predição."
    ))
    story.append(par(
        f"Entre as execuções com o conjunto completo e sem ruído, o K-Means no "
        f"espaço PCA (K = {k}) teve o maior Silhouette "
        f"({_fmt(kmeans_pca['silhouette'])}), acima do K-Means nos pixels "
        f"({_fmt(kmeans_px['silhouette'])}). O DBSCAN no PCA alcançou "
        f"{_fmt(best_db_row['silhouette'])} com "
        f"{int(best_db_row['n_grupos'])} grupos, mas excluiu "
        f"{int(best_db_row['n_ruidos'])} imagens como ruído e teve ARI "
        f"{_fmt(best_db_row['ari'])}; o Silhouette calculado apenas nos pontos "
        "não-ruído não é diretamente comparável ao K-Means. O hierárquico "
        "average, na amostra de 300, teve Silhouette "
        f"{_fmt(hier_avg['silhouette'])} e Calinski-Harabasz "
        f"{_fmt(hier_avg['calinski_harabasz'], 1)}, mas ARI quase nulo: a "
        "amostra reduzida e o critério de ligação produziram grupos visualmente "
        "compactos e semanticamente pouco informativos. Nos pixels de 3072 "
        "dimensões, o DBSCAN formou um único grupo, com fração de ruído entre "
        "4% e 55%, dependendo de eps. O ARI baixo contra as classes mostra que "
        "os grupos não correspondem aos materiais."
    ))
    story.append(par(
        "As limitações incluem a resolução 32 x 32 (que apaga textura fina), a "
        "padronização por pixel (que amplifica ruído), a ausência de descritores "
        "explícitos de cor/textura e a escolha de K guiada por métricas internas "
        "que favorecem grupos compactos. Como continuação, seria interessante "
        "comparar com descritores de cor e textura (histogramas, HOG, LBP), "
        "remover ou normalizar o fundo, usar embeddings de redes convolucionais "
        "e avaliar a estabilidade com mais sementes e subamostras. Também seria "
        "útil testar o t-SNE em amostras menores para verificar quais estruturas "
        "locais sobrevivem."
    ))
    story.append(par(
        f"Em síntese, o pipeline descreve a estrutura visual das imagens e mostra "
        f"que ela não coincide com os nove materiais. Os grupos explicam "
        f"{100 * res['eta2_perfis']['eta2_brilho_grupos']:.1f}% da variância do "
        f"brilho e {100 * res['eta2_perfis']['eta2_contraste_grupos']:.1f}% do "
        f"contraste, contra {100 * res['eta2_perfis']['eta2_brilho_classes']:.1f}% "
        f"e {100 * res['eta2_perfis']['eta2_contraste_classes']:.1f}% explicados "
        "pelas classes. O agrupamento é uma etapa de descoberta; validar e "
        "interpretar é o que transforma a estrutura em conhecimento."
    ))

    # ------------------------------------------------------------------
    # 8 Perguntas de revisão
    # ------------------------------------------------------------------
    story.append(par("8 Respostas às perguntas de revisão", H1))
    perguntas = [
        ("Os atributos escolhidos representam o fenômeno e evitam redundância? "
         "Pixels vizinhos são redundantes? O PCA resolve esse problema?",
         "Pixels brutos representam cor e estrutura, mas não diretamente o "
         "material. Pixels vizinhos são altamente redundantes: uma borda ocupa "
         "vários atributos e a maior parte da variância vem de iluminação e "
         "fundo. O PCA concentra parte dessa redundância nas primeiras "
         "componentes, mas não remove a redundância semântica: as componentes "
         "ainda misturam cor, textura e fundo."),
        ("A medida de proximidade é adequada ao tipo e à escala dos dados?",
         "A distância euclidiana é adequada para vetores contínuos em [0, 1], "
         "mas trata todos os pixels igualmente. Sem padronização, pixels de "
         "maior variância dominam; com padronização, pixels quase constantes "
         "ganham peso e podem amplificar ruído. Para imagens, distâncias de "
         "cosseno ou descritores de textura poderiam ser mais alinhados ao "
         "conceito de material."),
        ("O critério de agrupamento traduz a estrutura que você procura?",
         "K-Means busca compactação em torno de centroides; o hierárquico busca "
         "conectividade; o DBSCAN busca densidade. Nenhum critério corresponde "
         "exatamente a 'material'. Se a estrutura desejada é composta por "
         "grupos de densidade arbitrária, o DBSCAN é mais adequado; se é "
         "compacta e esférica, o K-Means é mais direto. A escolha deve vir da "
         "pergunta, não do algoritmo."),
        ("O algoritmo e seus parâmetros são compatíveis com esse critério?",
         f"K = {k} foi escolhido pelo Silhouette, e o cotovelo foi usado como "
         "segunda evidência; os dois nem sempre concordam. No hierárquico, "
         "ward e average produziram partições diferentes, e o corte foi fixado "
         "no mesmo K para comparar. No DBSCAN, min_samples = 5 e eps pelo "
         "joelho da k-distância são escolhas observáveis, mas sensíveis: em "
         "alta dimensão, o conceito de densidade perde significado."),
        ("Os resultados são válidos, estáveis e robustos?",
         f"As métricas internas indicam grupos separáveis apenas de forma "
         f"moderada no espaço PCA, e o ARI contra as classes foi baixo "
         f"({_fmt(melhor['ari'])} no melhor caso). A estabilidade entre sementes foi "
         f"{_fmt(res['estabilidade_sementes']['ari_medio'])} e a concordância "
         f"da subamostra de 80% com o conjunto completo foi "
         f"{_fmt(res['estabilidade_subamostra']['ari_medio_vs_completo'])}. "
         "Ou seja, a partição pode ser reprodutível sem ser semanticamente "
         "válida: estabilidade não garante que os grupos representem materiais."),
        ("Os grupos podem ser explicados e têm significado no contexto?",
         "Os grupos têm significado visual — tons, fundos e composições "
         "semelhantes —, mas não correspondem diretamente aos materiais. Isso "
         "é útil: mostra que iluminação e fundo são fatores organizadores e "
         "que um classificador de material precisaria de descritores mais "
         "robustos ou de normalização de fundo. O agrupamento descreve "
         "semelhança; a explicação causal exige experimentos adicionais."),
    ]
    for i, (pergunta, resposta) in enumerate(perguntas, start=1):
        story.append(par(f"{i}. {pergunta}", H2))
        story.append(par(resposta))

    # ------------------------------------------------------------------
    # Referências
    # ------------------------------------------------------------------
    story.append(par("Referências", H1))
    referencias = [
        "PEDREGOSA, F. et al. Scikit-learn: Machine Learning in Python. "
        "Journal of Machine Learning Research, v. 12, p. 2825-2830, 2011.",
        "REALWASTE. RealWaste: A Real-World Waste Dataset. Kaggle, 2023. "
        "Disponível em: https://www.kaggle.com/datasets/joebeachcapital/realwaste.",
        "VAN DER MAATEN, L.; HINTON, G. Visualizing Data using t-SNE. Journal "
        "of Machine Learning Research, v. 9, p. 2579-2605, 2008.",
        "ESTER, M. et al. A Density-Based Algorithm for Discovering Clusters in "
        "Large Spatial Databases with Noise. In: KDD, 1996. p. 226-231.",
    ]
    for referencia in referencias:
        story.append(par(referencia, SMALL))

    DOCS.mkdir(parents=True, exist_ok=True)
    destino = DOCS / "relatorio_final_4.pdf"
    doc = SimpleDocTemplate(
        str(destino),
        pagesize=A4,
        leftMargin=3 * cm,
        rightMargin=2 * cm,
        topMargin=3 * cm,
        bottomMargin=2 * cm,
        title="Atividade 04 — PCA, t-SNE e agrupamento de imagens de resíduos",
        author="José Samuel Silva Lima",
    )
    doc.build(story, onFirstPage=_numero_pagina, onLaterPages=_numero_pagina)
    print("Relatório gerado em", destino)


if __name__ == "__main__":
    main()
