"""Gera a grade de datasets sintéticos de tamanhos diferentes (colunas x linhas).

Uso (na raiz do projeto):
    uv run python scripts/generate_size_grid.py                 # grade completa (~56 MB)
    uv run python scripts/generate_size_grid.py --out data/synthetic/size_grid --seeds 3

Gera um ``.zip`` por configuração (``cols{d}_n{n}.zip``), carregável com
``load_copula_environments``. Os arquivos ficam fora do git: são reproduzíveis.
"""

from __future__ import annotations

import argparse

from causal_foundations import generate_size_grid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/synthetic/size_grid")
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()

    grid = generate_size_grid(output_path=args.out, n_seeds=args.seeds)
    for name, (train, envs) in grid.items():
        print(f"{name:>14}: treino {train.shape} | teste {envs.shape}")


if __name__ == "__main__":
    main()
