#!/usr/bin/env python3
"""Plota U(t), I(t) e D_IS(x(t) || x*) em escala log e linear, e confere D_IS = U + I (Parte 4, item 4.2)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ig_starter"))
from ig_metrics import aligned, decompose_series, load_run  # noqa: E402


def capacidade_pacotes(meta: dict) -> float:
    """Calcula c = BDP + B em pacotes de 1500 bytes a partir do metadata.json."""
    args = meta.get("args", {})
    bw_mbps = float(args.get("bw", 10.0))
    rtt_ms = float(args.get("rtt_ms", 40.0))
    buf_pkts = float(args.get("buffer", 100.0))
    bdp_pkts = (bw_mbps * 1e6 * (rtt_ms * 1e-3)) / (1500.0 * 8.0)
    return bdp_pkts + buf_pkts


def salva_grafico(t: np.ndarray, dec: dict[str, np.ndarray], c: float, caminho: Path, linear: bool) -> None:
    """Desenha e salva a decomposicao pitagorica na escala escolhida."""
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t, dec["D"], color="black", lw=1.6, label="D_IS")
    ax.plot(t, dec["U"], color="tab:blue", lw=1.0, label="U (injustiça)")
    ax.plot(t, dec["I"], color="tab:orange", lw=1.0, label="I (ineficiência)")

    if linear:
        ax.set_yscale("linear")
        ax.set_ylim(bottom=-0.02)
        ax.set_ylabel("valor (escala linear)")
    else:
        ax.set_yscale("log")
        ax.set_ylim(bottom=1e-6)
        ax.set_ylabel("valor (escala log)")

    ax.set_xlabel("tempo (s)")
    ax.set_title(f"Decomposição pitagórica, c = {c:.1f} pacotes")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print(f"gravado {caminho}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", help="diretorio da rodada (ex: ig_starter/dados/p4/reno-n2-B100/rep1)")
    ap.add_argument("-o", "--output", default="parte4/p4-decomp-reno-n2-B100.png",
                    help="caminho do grafico em escala log (padrao: parte4/p4-decomp-reno-n2-B100.png)")
    ap.add_argument("--output-linear", default=None,
                    help="caminho do grafico em escala linear (padrao: <output>-linear.png)")
    args = ap.parse_args()

    flows, meta = load_run(args.run_dir)
    n = len(flows)
    c = capacidade_pacotes(meta)
    mu = np.ones(n, dtype=float)

    t, X, _ = aligned(flows, column="cwnd_pkts", dt=0.01)
    dec = decompose_series(X, mu, c)

    ok = np.isfinite(dec["D"])
    erro_max = float(np.max(np.abs(dec["D"][ok] - (dec["U"][ok] + dec["I"][ok]))))
    print(f"c = {c:.1f} pacotes | erro max |D_IS - (U + I)| = {erro_max:.3e}")

    out_log = Path(args.output)
    out_linear = (
        Path(args.output_linear)
        if args.output_linear
        else out_log.with_name(f"{out_log.stem}-linear{out_log.suffix}")
    )

    salva_grafico(t, dec, c, out_log, linear=False)
    salva_grafico(t, dec, c, out_linear, linear=True)


if __name__ == "__main__":
    main()