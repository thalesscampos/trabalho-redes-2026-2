#!/usr/bin/env python3
"""Analise dos itens 4.3 e 4.4 da Parte 4:
- 4.3: Detecao de perdas (detect_backoffs), comparacao de U antes/depois da perda
       e verificacao de quando a previsao (i) falha.
- 4.4: Estimativa da razao U_{m+1} / U_m entre ciclos limpos (pos-slow-start e acima
       do piso de ruido) e comparacao com beta^2 = 0.25 (com IC 95%).
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ig_starter"))
from ig_metrics import aligned, decompose_series, detect_backoffs, load_run  # noqa: E402

# Quantis t de Student bilaterais (alpha = 0.05) para gl = 1..20 (evita dependencia de scipy)
_T_975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
}


def capacidade_pacotes(meta: dict) -> tuple[float, float]:
    """Devolve (c_pacotes, rtt_s) a partir do metadata.json (c = BDP + B)."""
    args = meta.get("args", {})
    bw_mbps = float(args.get("bw", 10.0))
    rtt_ms = float(args.get("rtt_ms", 40.0))
    buf_pkts = float(args.get("buffer", 100.0))
    rtt_s = rtt_ms * 1e-3
    bdp_pkts = (bw_mbps * 1e6 * rtt_s) / (1500.0 * 8.0)
    return bdp_pkts + buf_pkts, rtt_s


def agrupa_eventos(
    backoffs_por_fluxo: dict[str, np.ndarray], delta_s: float = 0.20
) -> list[tuple[float, float, list[str]]]:
    """Agrupa reducoes de janela proximas (< delta_s) num mesmo evento de perda.

    Devolve lista de (t_inicio, t_fim, fluxos_atingidos).
    """
    todos: list[tuple[float, str]] = []
    for nome, tempos in backoffs_por_fluxo.items():
        for tk in tempos:
            todos.append((float(tk), nome))
    todos.sort(key=lambda item: item[0])

    eventos: list[tuple[float, float, list[str]]] = []
    idx = 0
    while idx < len(todos):
        t0, f0 = todos[idx]
        t_fim = t0
        atingidos = {f0}
        idx += 1
        while idx < len(todos) and (todos[idx][0] - t0) <= delta_s:
            t_fim = todos[idx][0]
            atingidos.add(todos[idx][1])
            idx += 1
        eventos.append((t0, t_fim, sorted(atingidos)))
    return eventos


def valor_em(t_grid: np.ndarray, serie: np.ndarray, t_alvo: float) -> float:
    """Devolve o valor da serie no instante mais proximo de t_alvo."""
    pos = int(np.clip(np.searchsorted(t_grid, t_alvo), 0, len(t_grid) - 1))
    return float(serie[pos])


def analisa_rodada(run_dir: str, mult_piso: float = 2.0) -> dict:
    """Executa a analise completa (4.3 e 4.4) numa repeticao."""
    flows, meta = load_run(run_dir)
    n = len(flows)
    c, rtt_s = capacidade_pacotes(meta)
    mu = np.ones(n, dtype=float)

    t, X, names = aligned(flows, column="cwnd_pkts", dt=0.01)
    dec = decompose_series(X, mu, c)
    U = dec["U"]

    # Detecao de reducoes e timeouts por fluxo
    reducoes: dict[str, np.ndarray] = {}
    timeouts: dict[str, np.ndarray] = {}
    primeira_perda_fluxo: list[float] = []

    for nome in names:
        df = flows[nome]
        t_red, t_to = detect_backoffs(
            df["t_s"].to_numpy(),
            df["cwnd_pkts"].to_numpy(),
            df["ssthresh_pkts"].to_numpy() if "ssthresh_pkts" in df else None,
        )
        reducoes[nome] = t_red
        timeouts[nome] = t_to
        if t_red.size > 0:
            primeira_perda_fluxo.append(float(t_red[0]))

    todos_timeouts = np.sort(np.concatenate(list(timeouts.values()))) if timeouts else np.array([])
    eventos = agrupa_eventos(reducoes, delta_s=0.20)

    # Instante em que todos os fluxos ja estao ativos e sairam do slow start inicial
    stagger = float(meta.get("args", {}).get("stagger", 15.0))
    t_todos_ativos = (n - 1) * stagger
    t_fim_slow_start = max(primeira_perda_fluxo) if len(primeira_perda_fluxo) == n else t_todos_ativos

    # --- Item 4.3: U imediatamente antes e depois de cada evento (com n fluxos ativos) ---
    eventos_43 = []
    for idx, (t_ini, t_fim, atingidos) in enumerate(eventos):
        if t_ini <= t_todos_ativos + 0.05:
            continue
        t_antes = max(t_todos_ativos + 0.01, t_ini - 0.03)
        # No Linux (PRR, RFC 6937), a queda de cwnd leva ~1 RTT apos a mudanca de ssthresh
        t_depois = t_fim + 1.5 * rtt_s
        if idx + 1 < len(eventos):
            t_depois = min(t_depois, eventos[idx + 1][0] - 0.03)
        if t_depois <= t_antes or t_depois >= t[-1]:
            continue

        u_antes = valor_em(t, U, t_antes)
        u_depois = valor_em(t, U, t_depois)
        soma_antes = float(np.sum(X[int(np.searchsorted(t, t_antes))]))
        if not (np.isfinite(u_antes) and np.isfinite(u_depois) and u_antes > 1e-12):
            continue

        eventos_43.append({
            "t_ini": t_ini,
            "t_antes": t_antes,
            "t_depois": t_depois,
            "n_atingidos": len(atingidos),
            "atingidos": atingidos,
            "u_antes": u_antes,
            "u_depois": u_depois,
            "razao_md": u_depois / u_antes,
            "soma_cwnd_antes": soma_antes,
        })

    # --- Item 4.4: Razao U_{m+1} / U_m entre ciclos limpos (amostrados antes das perdas) ---
    # Piso de ruido para n=2: (2 * w_bar)^(-2), com w_bar ~ (3/4) * (c / n)
    w_bar = 0.75 * (c / n)
    piso_ruido = 1.0 / ((2.0 * w_bar) ** 2)

    ev_pos_ss = [ev for ev in eventos_43 if ev["t_ini"] >= t_fim_slow_start - 0.01]
    razoes_por_limiar: dict[float, list[float]] = {1.0: [], 2.0: [], 4.0: []}

    for m in range(len(ev_pos_ss) - 1):
        ev_m = ev_pos_ss[m]
        ev_next = ev_pos_ss[m + 1]

        # Ciclo limpo exige perdas sincronizadas nos dois extremos e ausencia de timeouts no meio
        if ev_m["n_atingidos"] != n or ev_next["n_atingidos"] != n:
            continue
        tem_timeout = np.any((todos_timeouts >= ev_m["t_antes"]) & (todos_timeouts <= ev_next["t_antes"]))
        if tem_timeout:
            continue

        u_m = ev_m["u_antes"]
        u_next = ev_next["u_antes"]
        if u_next <= 1e-8:  # limite de precisao numerica indicado no Apendice D
            continue

        for mult in razoes_por_limiar:
            if u_m > mult * piso_ruido:
                razoes_por_limiar[mult].append(u_next / u_m)

    return {
        "run_dir": run_dir,
        "n": n,
        "c": c,
        "rtt_s": rtt_s,
        "piso_ruido": piso_ruido,
        "n_timeouts": int(todos_timeouts.size),
        "eventos_43": eventos_43,
        "razoes_por_limiar": razoes_por_limiar,
        "razoes_limpas": razoes_por_limiar[mult_piso],
    }


def ic95(valores: list[float]) -> tuple[float, float, float]:
    """Devolve (media, desvio_padrao, semi_amplitude_ic95) entre repeticoes."""
    arr = np.asarray(valores, dtype=float)
    k = arr.size
    media = float(arr.mean())
    if k < 2:
        return media, float("nan"), float("nan")
    dp = float(arr.std(ddof=1))
    t_crit = _T_975.get(k - 1, 1.96)
    margem = t_crit * dp / math.sqrt(k)
    return media, dp, margem


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+", help="diretorios das repeticoes (ex: dados/p4/reno-n2-B100/rep*)")
    args = ap.parse_args()

    resultados = [analisa_rodada(d) for d in sorted(args.run_dirs)]
    ref = resultados[0]

    print("=" * 72)
    print(f"PARTE 4 (4.3 e 4.4) — {len(resultados)} repeticoes | c = {ref['c']:.1f} pkts | "
          f"piso ruido (2w)^-2 = {ref['piso_ruido']:.2e}")
    print("=" * 72)

    # Resumo 4.3
    sinc_ratios = []
    dessinc_ratios = []
    somas_antes = []
    for res in resultados:
        print(f"\n[{res['run_dir']}] timeouts detectados: {res['n_timeouts']}")
        for ev in res["eventos_43"]:
            somas_antes.append(ev["soma_cwnd_antes"])
            tipo = f"SINCRONIZADA ({ev['n_atingidos']}/{res['n']})" if ev["n_atingidos"] == res["n"] else f"ASSIMETRICA ({ev['n_atingidos']}/{res['n']})"
            if ev["n_atingidos"] == res["n"]:
                sinc_ratios.append(ev["razao_md"])
            else:
                dessinc_ratios.append(ev["razao_md"])
            print(
                f"  t={ev['t_ini']:6.2f}s | {tipo:<18} | "
                f"U_antes={ev['u_antes']:.3e} -> U_depois={ev['u_depois']:.3e} "
                f"(U_dep/U_ant = {ev['razao_md']:.3f}) | sum_cwnd={ev['soma_cwnd_antes']:.1f}"
            )

    print("\n--- Resumo Item 4.3 (Verificacao da previsao (i): MD nao muda U) ---")
    if somas_antes:
        print(f"Media de sum(cwnd) antes das perdas: {np.mean(somas_antes):.1f} pkts (teorico c = {ref['c']:.1f} pkts)")
    if sinc_ratios:
        print(f"Perdas sincronizadas ({len(sinc_ratios)} eventos): mediana U_depois/U_antes = {np.median(sinc_ratios):.3f} "
              f"(media = {np.mean(sinc_ratios):.3f}; teoria = 1.000)")
    if dessinc_ratios:
        print(f"Perdas assimetricas  ({len(dessinc_ratios)} eventos, 1 fluxo reduz): mediana U_depois/U_antes = {np.median(dessinc_ratios):.3f} "
              f"(min={np.min(dessinc_ratios):.3f}, max={np.max(dessinc_ratios):.3f}) -> previsao (i) falha!")

    # Resumo 4.4
    print("\n--- Resumo Item 4.4 (Contracao por ciclo U_{m+1}/U_m vs beta^2 = 0.25) ---")
    medias_rep: list[float] = []
    for res in resultados:
        r_limpas = res["razoes_limpas"]
        if r_limpas:
            m_rep = float(np.mean(r_limpas))
            medias_rep.append(m_rep)
            vals_str = ", ".join(f"{v:.3f}" for v in r_limpas)
            print(f"  {res['run_dir']}: {len(r_limpas)} ciclos limpos -> media = {m_rep:.4f}  [{vals_str}]")
        else:
            print(f"  {res['run_dir']}: 0 ciclos limpos acima do piso")

    if medias_rep:
        media_geral, dp_geral, margem = ic95(medias_rep)
        print(f"\nRazao media por ciclo (R = {len(medias_rep)} repeticoes, corte > 2x piso):")
        print(f"  U_{{m+1}} / U_m = {media_geral:.4f} +- {margem:.4f} (IC 95%, dp = {dp_geral:.4f}) | Teoria Reno: beta^2 = 0.2500")

    print("\nSensibilidade ao corte do piso de ruido (todas as repeticoes):")
    for mult in (1.0, 2.0, 4.0):
        todas = [v for res in resultados for v in res["razoes_por_limiar"][mult]]
        if todas:
            print(f"  corte > {mult:g}x piso ({mult * ref['piso_ruido']:.2e}): "
                  f"n_ciclos = {len(todas):2d}, media = {np.mean(todas):.4f}")


if __name__ == "__main__":
    main()