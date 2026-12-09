# DCT1401 — Inteligência Artificial

**Aluno:** José Samuel Silva Lima  
**Matrícula:** 20250038765  
**Disciplina:** DCT1401 — Inteligência Artificial  
**Unidade:** UFRN — CERES — DCT, Campus Caicó  
**Período:** 2026.2  
**Repositório:** [github.com/Jose-Samuel-Lima/InteligenciaArtificial](https://github.com/Jose-Samuel-Lima/InteligenciaArtificial)

**Datasets:**

- **Atividades 02–03:** [Mental Health and Burnout Prediction Dataset (Kaggle)](https://www.kaggle.com/datasets/mobeenfatimah/mental-health-and-burnout-prediction-dataset/data) — 50.000 registros e 40 variáveis.
- **Atividade 04:** [RealWaste (Kaggle)](https://www.kaggle.com/datasets/joebeachcapital/realwaste) — 4.752 imagens de resíduos em 9 classes.

---

## Sobre o repositório

Este repositório reúne as atividades da disciplina de Inteligência Artificial. A **Atividade 02** compara três famílias de modelos no mesmo dataset de saúde mental e burnout:

1. **Sistema especialista** baseado em regras SE–ENTÃO;
2. **Árvore de decisão**;
3. **Ensemble learning**: Random Forest (obrigatório) e Gradient Boosting (segundo método).

São avaliados dois problemas:

- **Regressão:** prever `Burnout_Score` (0 a 100);
- **Classificação:** prever `Burnout_Risk` em `Low`, `Moderate` e `High`.

A **Atividade 04** muda de problema: aplica aprendizado não supervisionado ao **RealWaste**, com PCA, t-SNE e três algoritmos de agrupamento (K-Means, hierárquico e DBSCAN). O objetivo não é prever o material, mas investigar se a estrutura visual das imagens coincide com as nove classes.

---

## Estrutura

```text
.
├── data/
│   ├── raw/                  # datasets originais (RealWaste baixado via kagglehub)
│   └── processed/            # dados codificados e cache realwaste_32.npz (não versionado)
├── docs/
│   ├── relatorio.pdf         # relatório da Atividade 01
│   ├── relatorio_final.pdf   # relatório da Atividade 02
│   ├── relatorio_final_3.pdf # relatório da Atividade 03
│   └── relatorio_final_4.pdf # relatório da Atividade 04
├── logs/
│   └── cronometro_regras.csv # esforço humano medido com cronômetro
├── notebooks/
│   ├── 01_eda.ipynb … 08_eficiencia_computacional.ipynb
│   ├── 09_realwaste_carga_eda.ipynb
│   ├── 10_realwaste_pca.ipynb
│   ├── 11_realwaste_tsne.ipynb
│   ├── 12_realwaste_clustering.ipynb
│   └── 13_realwaste_integracao.ipynb
├── reports/
│   ├── figures/atividade04/  # figuras da Atividade 04
│   ├── models/               # modelos/parâmetros salvos
│   ├── predictions/          # predições (npz)
│   └── tables/atividade04/   # tabelas/CSVs da Atividade 04
├── rules/                    # base de conhecimento do sistema especialista
├── scripts/
│   ├── gerar_relatorio.py
│   ├── gerar_relatorio_3.py
│   ├── atividade04_pipeline.py
│   ├── gerar_notebooks_04.py
│   └── gerar_relatorio_4.py
├── src/
│   ├── config.py
│   ├── data.py
│   ├── eda.py
│   ├── expert_system.py      # motor de inferência e base de regras
│   ├── metrics.py
│   ├── profiling.py
│   ├── realwaste.py          # download, cache e vetorização do RealWaste
│   ├── reducao.py            # PCA, t-SNE e reconstruções
│   ├── clustering.py         # métricas, pureza, estabilidade e DBSCAN
│   ├── visualizacao04.py     # figuras da Atividade 04
│   └── visualization.py
└── requirements.txt
```

Os notebooks `01_eda.ipynb` e `02_preprocessing.ipynb` registram a **Atividade 01** (análise exploratória e preparação). Os notebooks `03`–`08` cobrem as Atividades 02 e 03. Os notebooks `09`–`13` cobrem a Atividade 04. Os datasets finais usados na Atividade 02 estão versionados em `data/processed/`; o cache de imagens do RealWaste é reproduzível e não versionado.

---

## Atividade 01 — análise e preparação

- 50.000 registros, 40 variáveis, valores ausentes tratados por mediana (numéricas) e moda (categóricas).
- Variáveis nominais codificadas com One-Hot; ordinais preservam a ordem; binárias em 0/1.
- Distribuição de `Burnout_Risk`: **Low 25.369 (50,738%)**, **Moderate 14.780 (29,560%)**, **High 9.851 (19,702%)**.
- Correlações mais fortes com `Burnout_Score`:

| Variável | Correlação |
|---|---:|
| `Anxiety_Score` | +0,917 |
| `Emotional_Stability` | −0,910 |
| `Mood_Score` | −0,908 |
| `Depression_Score` | +0,904 |
| `Productivity_Score` | −0,885 |
| `Stress_Level` | +0,866 |
| `Chronic_Stress` | +0,627 |
| `Work_Hours_Per_Week` | +0,608 |

---

## Atividade 02 — avaliação comparativa de modelos

### Protocolo

- Divisão **80/20**: 40.000 treino e 10.000 teste; `random_state=42`.
- Classificação com divisão estratificada; regressão com divisão aleatória simples.
- Prevenção de vazamento: excluídas `Burnout_Score`, `Burnout_Risk`, `Mental_Health_Status`, `AI_Wellness_Recommendation` e `Person_ID`.
- Nenhum ajuste foi feito no teste. A calibração da regressão do especialista e os limiares das regras usam apenas o treino.
- Validação cruzada **K=5** no treino para árvore, Random Forest e Gradient Boosting (média ± desvio-padrão).
- Tempo e memória medidos separadamente para treino e inferência; treinamento padronizado em `n_jobs=1` para comparação justa.

### Sistema especialista

- **19 regras** de classificação e **16 regras** de regressão, com condições estruturadas (variável, operador, limiar), peso e justificativa.
- Encadeamento para frente vetorizado; votos ponderados na classificação e soma de deltas calibrada na regressão.
- Esforço humano medido com cronômetro: **3 sessões de classificação** (127 min, 42,33 ± 3,79 min, 6,68 min/regra) e **3 sessões de regressão** (115 min, 38,33 ± 2,08 min, 7,19 min/regra). Total: **242 min**.

### Resultados no teste — classificação

| Modelo | Acurácia | F1-macro | ROC-AUC | PR-AUC | Gap F1 |
|---|---:|---:|---:|---:|---:|
| Especialista | 0,7987 | 0,7907 | 0,8884 | 0,7796 | −0,0078 |
| Árvore de decisão | 0,8096 | 0,7899 | 0,9417 | 0,8498 | 0,0004 |
| Random Forest | 0,8179 | 0,8000 | 0,9463 | 0,8653 | 0,0511 |
| Gradient Boosting | **0,8187** | **0,8009** | **0,9469** | **0,8671** | **0,0005** |

Na classe **High**, o especialista tem o maior recall (**0,8127**), contra 0,7142 da árvore e cerca de 0,77 dos ensembles: ele deixa passar menos casos graves, ao custo de mais falsos positivos.

### Resultados no teste — regressão

| Modelo | MAE | MSE | RMSE | MAPE (%) | R² | MedAE | Gap RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Especialista | 13,1626 | 250,6768 | 15,8328 | 92,55 | 0,6367 | 11,9892 | 0,0144 |
| Árvore de decisão | 7,7679 | 83,9369 | 9,1617 | 39,05 | 0,8784 | 7,2214 | 0,1214 |
| Random Forest | **7,5587** | **78,1057** | **8,8377** | 37,88 | **0,8868** | **7,1666** | 0,8302 |
| Gradient Boosting | 7,6073 | 79,3224 | 8,9063 | 37,90 | 0,8850 | 7,2081 | **0,0625** |

O MAPE é sensível a escores reais próximos de zero (700 observações de teste têm escore 0 e 1.116 têm escore de até 5); por isso MAE, RMSE e MedAE são as métricas principais.

### Validação cruzada K=5

| Modelo | F1-macro (classificação) | RMSE (regressão) |
|---|---:|---:|
| Árvore de decisão | 0,7870 ± 0,0033 | 9,1756 ± 0,0770 |
| Random Forest | 0,7962 ± 0,0045 | 8,8519 ± 0,0628 |
| Gradient Boosting | 0,7966 ± 0,0038 | 8,9115 ± 0,0496 |

### Generalização e eficiência

- **Gradient Boosting** é o mais estável: gap de 0,0005 no F1 e 0,0625 no RMSE.
- **Random Forest** tem o melhor RMSE absoluto, mas o maior gap (0,8302 no RMSE e 0,0511 no F1): árvores profundas memorizam o treino.
- **Árvore ajustada**: gap de 0,0004 no F1 e 0,1214 no RMSE; é o modelo mais leve e rápido.
- **Tamanho em disco**: árvore 5–6 KB; Gradient Boosting 26–57 KB; especialista 6,5–8,5 KB; Random Forest 2,5–2,8 MB.
- **Treinamento single-thread**: árvore 0,67–0,86 s; Random Forest 37,9–79,6 s; Gradient Boosting 23,4–70,7 s.
- **Inferência**: 0,0018–0,0022 ms/amostra (árvore), 0,0025–0,0117 (especialista), 0,0061–0,0146 (Gradient Boosting) e 0,0270–0,0306 (Random Forest).
- **Energia/CO₂** (CPU de 45 W, PUE 1,0, 0,0817 kgCO₂/kWh): treinamento entre 8,3 e 994,7 mWh; inferência de 1.000 amostras abaixo de 0,4 mWh. São estimativas de ordem de grandeza, não medições na tomada.

## Atividade 03 — redes neurais com PyTorch

Continuação da atividade 02 sobre **os mesmos datasets, targets e divisão treino/teste**. Em vez de comparar famílias de modelos, agora são treinadas MLPs para os dois problemas, com estudo controlado de hiperparâmetros, persistência em `.pt` e inferência em ambiente limpo.

### Novos arquivos

- `notebooks/03_mlp_regressao.ipynb` a `08_eficiencia_computacional.ipynb`;
- `src/models.py` (MLP parametrizável), `src/train.py` (loop + early stopping + sementes), `src/split.py` (splits salvos), `src/experimento.py`, `src/hparam_study.py`, `src/persistencia.py`, `src/inference.py`, `src/avaliacao_final.py`, `src/eficiencia.py`;
- `data/processed/splits/` (índices de treino/validação/teste, idênticos ao teste da atividade 02);
- `models/modelo_regressao.pt` e `models/modelo_classificacao.pt` (checkpoints completos);
- `logs/hiperparametros.csv` (todas as configurações e sementes);
- `scripts/gerar_relatorio_3.py` → `docs/relatorio_final_3.pdf`.

### Protocolo

- 32.000 treino / 8.000 validação / 10.000 teste (semente 42); o teste é consultado apenas na avaliação final.
- `StandardScaler` ajustado no treino; na regressão o alvo também é padronizado e invertido antes das métricas.
- Classificação multiclasse: 3 logits + `CrossEntropyLoss` (Low=0, Moderate=1, High=2); regressão: 1 saída linear + `MSELoss`.
- 3 sementes por configuração no estudo, 5 sementes na configuração final; `torch.set_num_threads(2)` conforme benchmark local.
- Estudo com 3.000 registros (screening, 12 épocas, 3 sementes); baseline, configuração final, K-fold e teste com o conjunto completo.

### Como executar

```bash
pip install -r requirements.txt
python -m src.split
# notebooks 03 a 08, nesta ordem (a 05 e a 07 só recalculam se os artefatos não existirem)
python src/inference.py --modelo models/modelo_classificacao.pt \
  --entrada data/processed/dataset_classification.csv --n 5
python scripts/gerar_relatorio_3.py
```

### Resultados

Relatório completo (diagramação ABNT: margens 3/2 cm, Times 12, espaçamento 1,5, figuras e tabelas numeradas): `docs/relatorio_final_3.pdf`.

| Problema | Configuração escolhida | Validação | Teste |
|---|---|---|---|
| Regressão | MLP `(64,64)` Tanh, AdamW, lr≈2,4e-3, batch 256, dropout 0,1, L2=1e-4 | RMSE 9,13 (média de 5 sementes) | RMSE 9,06; MAE 7,70; R² 0,881; MedAE 7,28 |
| Classificação | MLP `(16,16,16)` LeakyReLU, AdamW, lr≈1,3e-3, batch 32, dropout 0,1, L2=1e-3 | F1-macro 0,793 (média de 5 sementes) | F1-macro 0,796; acurácia 0,815; ROC-AUC 0,945; PR-AUC 0,862 |

- K-fold (K=5): regressão RMSE **9,11 ± 0,05**; classificação F1-macro **0,793 ± 0,003**.
- Gaps treino-teste pequenos (RMSE -0,07; F1-macro 0,0069), sem evidência de overfitting relevante.
- Checkpoints: 45,15 KB (regressão, 9.729 parâmetros) e 15,02 KB (classificação, 1.971 parâmetros). Recarregados reproduzem os logits de validação com diferença máxima ≤ 2e-6.
- Inferência em lote (10.000 amostras): ~9,9 ms (regressão) e ~3,7 ms (classificação), com 2 threads; memória medida por `psutil` (RSS).

### Como reproduzir

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Executar os notebooks **na ordem**, a partir da pasta `notebooks/`:

1. `03_expert_system.ipynb` — constrói a base de regras, mede o esforço humano e avalia o especialista.
2. `04_decision_tree.ipynb` — compara critérios, ajusta a árvore com `GridSearchCV`, demonstra overfitting, gera a figura e as 3 regras.
3. `05_ensemble.ipynb` — ajusta Random Forest e Gradient Boosting, gera as curvas de erro e salva os modelos.
4. `06_evaluation_metrics.ipynb` — calcula todas as métricas, gaps exatos, matrizes de confusão, ROC/PR e CV K=5.
5. `07_generalization_efficiency.ipynb` — mede hardware, tempo/memória, tamanho, energia/CO₂ e gera as tabelas comparativas finais.

Os arquivos `reports/models/*.joblib` e `reports/predictions/*.npz` são artefatos binários reproduzíveis e não estão versionados; os notebooks 04 e 05 os geram. Depois de executar 03–07, gerar o relatório com:

```bash
python scripts/gerar_relatorio.py
```

O PDF final é escrito em `docs/relatorio_final.pdf`.

---

## Atividade 04 — PCA, t-SNE e agrupamento no RealWaste

Aplicação não supervisionada ao **RealWaste**: 4.752 imagens de resíduos em **9 classes**, originalmente 524 × 524, redimensionadas para 32 × 32 e vetorizadas em **3.072 atributos** RGB em [0, 1]. As colunas `classe` e `arquivo` não entram como atributos; os rótulos são usados apenas para colorir gráficos e calcular ARI/NMI.

### Arquivos

- notebooks `09_realwaste_carga_eda.ipynb` a `13_realwaste_integracao.ipynb` (Partes 1–6);
- `src/realwaste.py` (download, cache e vetorização), `src/reducao.py` (PCA/t-SNE), `src/clustering.py` (métricas, pureza, estabilidade e DBSCAN), `src/visualizacao04.py`;
- `scripts/atividade04_pipeline.py` (pipeline completo), `scripts/gerar_notebooks_04.py` e `scripts/gerar_relatorio_4.py`;
- `docs/relatorio_final_4.pdf` (ABNT), `reports/figures/atividade04/` e `reports/tables/atividade04/`.

### Protocolo

- PCA ajustado nos pixels padronizados (z-score), com todas as componentes; comparação com pixels apenas centralizados.
- t-SNE em 2D com perplexidades 5, 30 e 50 e sementes 7 e 42.
- K-Means no espaço PCA-50; K escolhido pelo maior Silhouette na curva K = 2…12 → **K = 6**.
- Hierárquico aglomerativo em amostra estratificada de 300 imagens, comparando `ward` e `average`.
- DBSCAN com `min_samples = 5`; `eps` pelo joelho da curva k-distância (k = 5) e quatro valores ao redor. No espaço de 3072 pixels, a curva é estimada em uma amostra de 1.500 imagens; o agrupamento usa as 4.752.
- Métricas internas calculadas no mesmo espaço do ajuste; ARI e NMI usados apenas como avaliação externa.

### Como executar

```bash
pip install -r requirements.txt
python scripts/atividade04_pipeline.py   # ~8,5 min; baixa o dataset na primeira vez
python scripts/gerar_notebooks_04.py

jupyter nbconvert --to notebook --execute --inplace notebooks/09_realwaste_carga_eda.ipynb
# repetir para 10, 11, 12 e 13
python scripts/gerar_relatorio_4.py
```

O cache `data/processed/realwaste_32.npz` e as imagens originais não são versionados. O download usa `kagglehub.dataset_download("joebeachcapital/realwaste")`; o caminho de origem fica em `data/raw/realwaste_origem.json`.

### Resultados principais

| Execução | Espaço | Silhouette | ARI | NMI |
|---|---|---:|---:|---:|
| K-Means K = 6 | PCA-50 | 0,142 | 0,060 | 0,125 |
| K-Means K = 6 | pixels 3072 | 0,112 | 0,061 | 0,124 |
| Hierárquico ward | PCA-50, amostra 300 | 0,095 | 0,079 | 0,175 |
| DBSCAN eps = 45,89 | PCA-50 | 0,360 | 0,008 | 0,031 |

- Pureza global do K-Means: **0,259**; com K = 9, ARI **0,071**.
- Estabilidade entre sementes: ARI médio **0,963**; 80% vs conjunto completo: **0,774**.
- DBSCAN nos pixels de 3.072 dimensões formou um único grupo, com fração de ruído entre 4% e 55%; no PCA-50, o melhor eps (3 grupos, 6,9% de ruído) teve Silhouette 0,360, mas ARI 0,008.
- Os grupos explicam **33,7%** da variância do brilho e **47,0%** do contraste, contra **7,7%** e **13,4%** explicados pelas classes: os agrupamentos refletem mais condições de captura do que material.
- Conclusão: o pipeline revela estrutura visual, mas não recupera as 9 classes; ARI baixo e pureza moderada mostram que agrupamento não substitui rótulos.

---

## Principais correções desta versão

- Os notebooks 03–07, antes esqueletos sem execução, foram reescritos e executados de ponta a ponta.
- O motor do sistema especialista foi corrigido: a versão anterior não avaliava as condições e retornava sempre falso.
- A base foi ampliada para 19 regras de classificação e 16 de regressão, compatível com o cronômetro.
- As tabelas comparativas foram separadas em **Tabela 2a (classificação)** e **Tabela 2b (regressão)** na seção 6.2; a seção 6.3 trata apenas de generalização.
- Os gaps são calculados diretamente sobre os arrays de predição, sem usar valores arredondados.
- O relatório não contém placeholders: todas as métricas, tempos, memórias e tamanhos vêm dos CSVs gerados pelos notebooks.
- Atividade 04 incorporada com notebooks 09–13, pipeline reproduzível e relatório ABNT próprio (`docs/relatorio_final_4.pdf`).
- Corrigida a amostragem estratificada do hierárquico (300 imagens, não o complemento) e o critério do joelho do DBSCAN (ponto mais afastado abaixo da diagonal da curva k-distância).
- O relatório da Atividade 04 quantifica a interpretação: os grupos explicam mais variância de brilho e contraste do que as classes de material, evidência de que capturam condições de captura.
