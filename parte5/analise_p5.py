#!/usr/bin/env python3
"""Parte 5, item 5.1: expoente alfa da lei  w ~ p^(-1/alfa)  a partir das rodadas do run_p5.sh.

    python3 analise_p5.py                      # le dados/p5/, grava p5-scaling.png
    python3 analise_p5.py --cc reno --descarte 20

Saidas (na pasta do script): p5-scaling.png, p5-rodadas.csv, p5-resumo.txt
"""

import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("IG_DIR", os.path.join(AQUI, "..", "ig_starter")))
from ig_metrics import load_run, throughput_mbps  # noqa: E402

ALFA_TEORICO = {"reno": 2.0, "cubic": 4 / 3, "scalable": 1.0}
MATHIS_C = 1.22  # w ~ 1,22 / sqrt(p)
# t de Student bilateral, 95%, por graus de liberdade (evita depender do scipy)
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
        9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
        16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074,
        23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042}


def t975(df):
    return T975.get(int(df), 1.96)


# ----------------------------------------------------------------------------- leitura
def contadores_netem(meta):
    """(pacotes enviados, pacotes descartados) da fila folha (handle 20:) do gargalo."""
    txt = meta.get("qdisc_gargalo", "")
    for b in ("qdisc " + b for b in txt.split("qdisc ") if b.strip()):
        if b.split("\n")[0].split()[2:3] == ["20:"]:
            m = re.search(r"Sent (\d+) bytes (\d+) pkt \(dropped (\d+)", b)
            if m:
                return int(m.group(2)), int(m.group(3))
    return None, None


def carrega(base, cc, descarte):
    linhas, avisos = [], []
    for pasta in sorted(glob.glob(os.path.join(base, f"{cc}-p*", "rep*"))):
        if not os.path.exists(os.path.join(pasta, "metadata.json")):
            avisos.append(f"{pasta}: sem metadata.json (rodada incompleta), ignorada")
            continue
        flows, meta = load_run(pasta)
        df = next(iter(flows.values()))
        a = meta["args"]
        dur, p = a["duration"], a["loss"] / 100.0
        d = df[(df["t_s"] >= descarte) & (df["t_s"] <= dur)].dropna(subset=["cwnd_pkts"])
        env, drop = contadores_netem(meta)
        total = (env or 0) + (drop or 0)
        r = dict(cc=cc, p=p, rep=int(re.search(r"rep(\d+)", os.path.basename(pasta)).group(1)),
                 w_medio=d["cwnd_pkts"].mean(), amostras=len(d),
                 frac_amostras=len(d) / ((dur - descarte) / a["interval"]),
                 vazao_mbps=throughput_mbps(df, descarte, dur),
                 pacotes=total, perdas_netem=drop,
                 p_efetivo=drop / total if total else np.nan,
                 loadavg=meta["loadavg_fim"][0], bw=a["bw"], pasta=pasta)
        nome = f"{os.path.basename(os.path.dirname(pasta))}/{os.path.basename(pasta)}"
        if r["frac_amostras"] < 0.8:
            avisos.append(f"{nome}: so {100 * r['frac_amostras']:.0f}% das amostras esperadas "
                          "(monitor atrasado? CPU saturada?)")
        if r["vazao_mbps"] > 1.02 * r["bw"]:
            avisos.append(f"{nome}: vazao {r['vazao_mbps']:.1f} Mb/s > C = {r['bw']:g} Mb/s (impossivel)")
        if total and abs(drop - p * total) > 3 * np.sqrt(p * total):
            avisos.append(f"{nome}: {drop} perdas no netem, esperado ~{p * total:.0f} "
                          "(fora de 3 desvios de Poisson)")
        linhas.append(r)
    return pd.DataFrame(linhas), avisos


# ----------------------------------------------------------------------------- estatistica
def ajusta(logp, logw):
    """MQO de log w = a + b log p, com IC 95% (t) para a inclinacao b."""
    n = len(logp)
    X = np.column_stack([np.ones(n), logp])
    beta, *_ = np.linalg.lstsq(X, logw, rcond=None)
    res = logw - X @ beta
    gl = n - 2
    s2 = res @ res / gl
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    r2 = 1 - (res @ res) / np.sum((logw - logw.mean()) ** 2)
    t = t975(gl)
    return dict(a=beta[0], b=beta[1], se_b=se[1], b_lo=beta[1] - t * se[1],
                b_hi=beta[1] + t * se[1], r2=r2, gl=gl)


def alfa_de(b):
    """alfa = -1/inclinacao (so faz sentido com inclinacao < 0)."""
    return -1.0 / b if b < 0 else np.nan


def resume_por_p(df):
    r = df.groupby("p")["w_medio"].agg(["count", "mean", "std"]).reset_index()
    r["ic95"] = [t975(c - 1) * s / np.sqrt(c) if c > 1 else np.nan
                 for c, s in zip(r["count"], r["std"])]
    r["mathis"] = MATHIS_C / np.sqrt(r["p"])
    r["razao"] = r["mean"] / r["mathis"]
    return r


# ----------------------------------------------------------------------------- grafico
def grafico(df, r, f, cc, saida):
    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    ax.scatter(df["p"], df["w_medio"], s=16, alpha=0.4, color="tab:blue", label="rodadas")
    yerr = np.nan_to_num(r["ic95"].to_numpy())
    lower = np.minimum(yerr, r["mean"].to_numpy() * 0.999)  # barra nao cruza 0 no eixo log
    ax.errorbar(r["p"], r["mean"], yerr=[lower, yerr], fmt="o", color="tab:blue", capsize=4,
                ms=6, label="media $\\pm$ IC 95%")
    g = np.geomspace(r["p"].min() / 1.5, r["p"].max() * 1.5, 100)
    alfa, a_lo, a_hi = alfa_de(f["b"]), alfa_de(f["b_lo"]), alfa_de(f["b_hi"])  # b mais negativo -> alfa menor
    ax.plot(g, np.exp(f["a"]) * g ** f["b"], color="tab:red",
            label=f"ajuste: $\\hat\\alpha$ = {alfa:.2f}  [{a_lo:.2f}; {a_hi:.2f}]")
    if cc == "reno":
        ax.plot(g, MATHIS_C / np.sqrt(g), "k--", label="Mathis: $1{,}22/\\sqrt{p}$ ($\\alpha=2$)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("probabilidade de perda $p$")
    ax.set_ylabel("janela media $\\bar w$ (pacotes)")
    ax.set_title(f"{cc}: janela media contra perda (log-log)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(saida, dpi=150)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dados", default=os.path.join(AQUI, "dados", "p5"))
    ap.add_argument("--cc", default="reno")
    ap.add_argument("--descarte", type=float, default=20.0, help="segundos iniciais descartados")
    ap.add_argument("--saida", default=AQUI, help="pasta de saida")
    args = ap.parse_args()

    df, avisos = carrega(args.dados, args.cc, args.descarte)
    if df.empty:
        sys.exit(f"nenhuma rodada de {args.cc} em {args.dados} (rode sudo ./run_p5.sh)")
    if df["p"].nunique() < 3:
        sys.exit("preciso de pelo menos 3 valores de p diferentes para ajustar a reta")

    linhas = []

    def say(s=""):
        print(s)
        linhas.append(s)

    r = resume_por_p(df)
    f = ajusta(np.log(df["p"].to_numpy()), np.log(df["w_medio"].to_numpy()))
    alfa, a_lo, a_hi = alfa_de(f["b"]), alfa_de(f["b_lo"]), alfa_de(f["b_hi"])  # b mais negativo -> alfa menor
    teo = ALFA_TEORICO.get(args.cc)

    say(f"== {args.cc}: {len(df)} rodadas, descartando os primeiros {args.descarte:g} s ==")
    say(r.to_string(index=False, float_format=lambda x: f"{x:.4g}",
                    header=["p", "n", "w_medio", "desvio", "IC95", "Mathis", "w/Mathis"]))
    say()
    say(f"ajuste log-log (todas as rodadas, gl = {f['gl']}): inclinacao = {f['b']:.3f} "
        f"[{f['b_lo']:.3f}; {f['b_hi']:.3f}],  R2 = {f['r2']:.4f}")
    say(f"alfa estimado = {alfa:.2f}  IC95% [{a_lo:.2f}; {a_hi:.2f}]"
        + (f"   (teoria: {teo:.2f})" if teo else ""))
    loc = np.diff(np.log(r["mean"])) / np.diff(np.log(r["p"]))
    say("inclinacao local entre p vizinhos: " + ", ".join(f"{x:.3f}" for x in loc)
        + "   (curvatura = desvio da lei de potencia)")
    say()
    say("sanidade por rodada:")
    cols = ["p", "rep", "w_medio", "vazao_mbps", "pacotes", "perdas_netem", "p_efetivo", "frac_amostras", "loadavg"]
    say(df.sort_values(["p", "rep"])[cols].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    for a in avisos:
        say(f"AVISO: {a}")

    os.makedirs(args.saida, exist_ok=True)
    df.drop(columns=["pasta"]).to_csv(os.path.join(args.saida, "p5-rodadas.csv"), index=False)
    with open(os.path.join(args.saida, "p5-resumo.txt"), "w") as fh:
        fh.write("\n".join(linhas) + "\n")
    grafico(df, r, f, args.cc, os.path.join(args.saida, "p5-scaling.png"))
    print(f"\ngravado: p5-scaling.png, p5-rodadas.csv, p5-resumo.txt em {args.saida}")


if __name__ == "__main__":
    main()