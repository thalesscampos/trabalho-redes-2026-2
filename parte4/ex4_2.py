#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ig_starter"))

from ig_metrics import aligned, decompose_series, load_run

BYTES_POR_PACOTE = 1500


def capacidade(meta):
    banda = meta["args"]["bw"] * 1e6
    rtt = meta["rtt_prop_ms_por_fluxo"][0] / 1000
    bdp = banda * rtt / (8 * BYTES_POR_PACOTE)
    return bdp + meta["args"]["buffer"]


def desenha(t, metricas, c, saida):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t, metricas["D"], color="black", lw=1.6, label="D_IS")
    ax.plot(t, metricas["U"], color="tab:blue", lw=0.9, label="U (injustiça)")
    ax.plot(t, metricas["I"], color="tab:orange", lw=0.9, label="I (ineficiência)")
    ax.set_yscale("log")
    ax.set_ylim(bottom=1e-6)
    ax.set_xlabel("tempo (s)")
    ax.set_ylabel("valor (escala log)")
    ax.set_title(f"Decomposição pitagórica, c = {c:.1f} pacotes")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(saida, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pasta_rodada")
    ap.add_argument("-o", "--saida", default="p4-decomp-reno-n2-B100.png")
    args = ap.parse_args()

    fluxos, meta = load_run(args.pasta_rodada)
    if not fluxos or not meta:
        sys.exit(f"Não achei flow*.csv e metadata.json em {args.pasta_rodada}")

    t, janelas, nomes = aligned(fluxos)
    c = capacidade(meta)
    metricas = decompose_series(janelas, np.ones(len(nomes)), c)

    erro = np.abs(metricas["D"] - (metricas["U"] + metricas["I"]))
    print(f"fluxos: {len(nomes)}   c = {c:.1f} pacotes")
    print(f"amostras com todos os fluxos ativos: {np.isfinite(erro).sum()}")
    print(f"maior |D_IS - (U + I)|: {np.nanmax(erro):.1e}")

    desenha(t, metricas, c, args.saida)
    print(f"gravado {args.saida}")


if __name__ == "__main__":
    main()