"""Carga e vetorização do dataset RealWaste (Atividade 04).

Cada imagem é redimensionada para ``REALWASTE_IMG_SIZE`` (32 x 32 por padrão),
convertida para RGB e achatada em um vetor de ``32 * 32 * 3 = 3072`` valores
normalizados em ``[0, 1]``. O resultado é persistido em um arquivo ``.npz``
para que os notebooks seguintes não precisem reler milhares de JPEGs.

As classes (pastas do dataset) são mantidas apenas como rótulos de referência:
elas nunca devem ser usadas para ajustar PCA, t-SNE ou os algoritmos de
agrupamento. Este módulo apenas as carrega junto com as imagens.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .config import (
    PROCESSED_DIR,
    REALWASTE_CACHE,
    REALWASTE_CLASSES_PT,
    REALWASTE_DIR,
    REALWASTE_IMG_SIZE,
    REALWASTE_KAGGLE,
    SEED,
)

EXTENSOES_IMAGEM = {".jpg", ".jpeg", ".png"}
ARQUIVO_ORIGEM = REALWASTE_DIR.parent / "realwaste_origem.json"


# --------------------------------------------------------------------------
# Localização e download
# --------------------------------------------------------------------------
def listar_imagens(base: str | Path) -> list[Path]:
    """Lista todas as imagens de um diretório, recursivamente, em ordem."""
    base = Path(base)
    return sorted(
        p for p in base.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSOES_IMAGEM
    )


def _tem_imagens(base: str | Path) -> bool:
    base = Path(base)
    return base.exists() and any(
        p.suffix.lower() in EXTENSOES_IMAGEM for p in base.rglob("*") if p.is_file()
    )


def obter_caminho_dataset(forcar_download: bool = False) -> Path:
    """Retorna a pasta com as imagens do RealWaste.

    Ordem de preferência:
    1. ``data/raw/realwaste`` (download manual ou cache local);
    2. caminho salvo em ``data/raw/realwaste_origem.json``;
    3. download automático via ``kagglehub`` (dataset público).

    Se o Kaggle exigir autenticação, coloque ``kaggle.json`` em
    ``%USERPROFILE%\\.kaggle\\`` ou baixe o ZIP manualmente e extraia em
    ``data/raw/realwaste``.
    """
    if not forcar_download and _tem_imagens(REALWASTE_DIR):
        return REALWASTE_DIR

    if not forcar_download and ARQUIVO_ORIGEM.exists():
        try:
            caminho = Path(json.loads(ARQUIVO_ORIGEM.read_text(encoding="utf-8"))["caminho"])
            if _tem_imagens(caminho):
                return caminho
        except (KeyError, ValueError, OSError):
            pass

    try:
        import kagglehub
    except ImportError as exc:  # pragma: no cover - depende do ambiente
        raise RuntimeError(
            "kagglehub não instalado. Execute `pip install kagglehub` ou baixe o "
            f"dataset manualmente em {REALWASTE_DIR}."
        ) from exc

    try:
        caminho = Path(kagglehub.dataset_download(REALWASTE_KAGGLE))
    except Exception as exc:  # pragma: no cover - depende de rede/credenciais
        raise RuntimeError(
            "Falha ao baixar o RealWaste via kagglehub. Verifique a conexão e as "
            "credenciais do Kaggle (`%USERPROFILE%\\.kaggle\\kaggle.json`) ou "
            f"baixe o ZIP manualmente e extraia em {REALWASTE_DIR}."
        ) from exc

    if not _tem_imagens(caminho):
        raise RuntimeError(f"O download não contém imagens: {caminho}")

    ARQUIVO_ORIGEM.parent.mkdir(parents=True, exist_ok=True)
    ARQUIVO_ORIGEM.write_text(
        json.dumps({"caminho": str(caminho)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return caminho


# --------------------------------------------------------------------------
# Vetorização
# --------------------------------------------------------------------------
def vetorizar_imagens(
    base: str | Path,
    img_size: tuple[int, int] = REALWASTE_IMG_SIZE,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Converte cada imagem em um vetor de pixels normalizado em ``[0, 1]``.

    Retorna ``(X, y, arquivos)``:
    - ``X``: matriz ``(n_imagens, altura * largura * 3)`` em ``float32``;
    - ``y``: nomes das pastas (classes de referência);
    - ``arquivos``: nomes dos arquivos.
    """
    arquivos = listar_imagens(base)
    if not arquivos:
        raise FileNotFoundError(f"Nenhuma imagem encontrada em {base}")

    largura, altura = img_size
    X = np.empty((len(arquivos), altura * largura * 3), dtype=np.float32)
    classes: list[str] = []
    nomes: list[str] = []

    for i, arq in enumerate(arquivos):
        with Image.open(arq) as img:
            img = img.convert("RGB").resize((largura, altura))
            X[i] = np.asarray(img, dtype=np.float32).ravel() / 255.0
        classes.append(arq.parent.name)
        nomes.append(arq.name)
        if verbose and (i + 1) % 500 == 0:
            print(f"  vetorizadas {i + 1}/{len(arquivos)} imagens")

    if verbose:
        print(f"  vetorizadas {len(arquivos)}/{len(arquivos)} imagens")
    return X, np.asarray(classes), np.asarray(nomes)


# --------------------------------------------------------------------------
# Cache em disco
# --------------------------------------------------------------------------
def salvar_cache(
    X: np.ndarray,
    y: np.ndarray,
    arquivos: np.ndarray,
    caminho: str | Path = REALWASTE_CACHE,
) -> Path:
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(caminho, X=X, y=y.astype(str), arquivos=arquivos.astype(str))
    return caminho


def carregar_cache(caminho: str | Path = REALWASTE_CACHE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    caminho = Path(caminho)
    if not caminho.exists():
        raise FileNotFoundError(
            f"Cache não encontrado: {caminho}. Execute `python -m src.realwaste` "
            "ou o notebook 09 para criá-lo."
        )
    with np.load(caminho, allow_pickle=False) as dados:
        X = dados["X"]
        y = dados["y"].astype(str)
        arquivos = dados["arquivos"].astype(str)
    return X, y, arquivos


def carregar_ou_criar_cache(
    base: str | Path | None = None,
    img_size: tuple[int, int] = REALWASTE_IMG_SIZE,
    caminho: str | Path = REALWASTE_CACHE,
    forcar: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Carrega o cache; se não existir (ou ``forcar=True``), baixa e vetoriza."""
    caminho = Path(caminho)
    if caminho.exists() and not forcar:
        return carregar_cache(caminho)

    if base is None:
        base = obter_caminho_dataset()
    X, y, arquivos = vetorizar_imagens(base, img_size=img_size)
    salvar_cache(X, y, arquivos, caminho)
    return X, y, arquivos


# --------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------
def dataframe_imagens(
    X: np.ndarray,
    y: np.ndarray,
    arquivos: np.ndarray,
) -> pd.DataFrame:
    """DataFrame no formato pedido: ``classe``, ``arquivo`` e ``px_0...``."""
    df = pd.DataFrame(X, columns=[f"px_{i}" for i in range(X.shape[1])])
    df.insert(0, "classe", y)
    df.insert(1, "arquivo", arquivos)
    return df


def reconstruir(
    vetor: np.ndarray,
    img_size: tuple[int, int] = REALWASTE_IMG_SIZE,
) -> np.ndarray:
    """Reconstrói a matriz ``altura x largura x 3`` a partir de um vetor."""
    largura, altura = img_size
    return np.asarray(vetor, dtype=np.float32).reshape(altura, largura, 3)


def contagem_classes(y: np.ndarray) -> pd.DataFrame:
    """Contagem e percentual por classe, com rótulo em português."""
    contagem = pd.Series(y).value_counts().rename_axis("classe").reset_index(name="n")
    contagem["percentual"] = 100 * contagem["n"] / contagem["n"].sum()
    contagem["classe_pt"] = contagem["classe"].map(REALWASTE_CLASSES_PT).fillna(contagem["classe"])
    return contagem.sort_values("n", ascending=False).reset_index(drop=True)


def indices_amostra_por_classe(
    y: np.ndarray,
    n_por_classe: int = 3,
    seed: int = SEED,
) -> np.ndarray:
    """Índices de ``n_por_classe`` imagens de cada classe (para inspeção visual)."""
    rng = np.random.default_rng(seed)
    indices: list[int] = []
    for classe in np.unique(y):
        candidatos = np.flatnonzero(y == classe)
        escolhidos = rng.choice(candidatos, size=min(n_por_classe, len(candidatos)), replace=False)
        indices.extend(escolhidos.tolist())
    return np.asarray(indices)


def main() -> None:
    """Baixa (se necessário), vetoriza e grava o cache do RealWaste."""
    print("Localizando o dataset RealWaste...")
    caminho = obter_caminho_dataset()
    print(f"Imagens em: {caminho}")

    print("Vetorizando imagens...")
    X, y, arquivos = vetorizar_imagens(caminho)

    destino = salvar_cache(X, y, arquivos)
    print(f"Cache salvo em: {destino}")
    print(f"Formato: {X.shape[0]} imagens x {X.shape[1]} atributos")
    print(f"Classes: {sorted(np.unique(y))}")


if __name__ == "__main__":
    main()
