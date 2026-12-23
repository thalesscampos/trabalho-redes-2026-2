#!/usr/bin/env python3
"""Analise revisada dos itens 4.3 e 4.4 da Parte 4:
- 4.3: Detecao auditavel de backoffs (ssthresh + queda acumulada cwnd), extracao causal
       de estados conjuntos (t_minus, t_plus) via fim da recuperacao, metricas U2,
       delta_U, fatores beta individuais e exportacao de CSVs.
- 4.4: Revalidacao de U_{m+1} / U_m sobre pares realmente consecutivos de perdas
       sincronizadas limpas (pos-slow-start e acima do piso de ruido em ambos extremos).
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ig_starter"))
from ig_metrics import (  # noqa: E402
    detect_backoff_episodes,
    load_run,
    unfairness,
)

_T_975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
}


# ----------------------------------------------------------------------------- metricas 4.3
def U2(x) -> float:
    """Injustica estavel via log1p para n=2 fluxos com RTTs iguais: -log(1 - u^2)."""
    x = np.asarray(x, dtype=float)
    if x.shape != (2,) or not np.all(np.isfinite(x)) or np.any(x <= 0):
        raise ValueError(f"Estado invalido para U2: {x}")
    u = (x[0] - x[1]) / x.sum()
    return float(-np.log1p(-u * u))


def compute_U(x) -> float:
    """Usa U2 estavel para n=2 e unfairness original para n != 2."""
    x = np.asarray(x, dtype=float)
    if x.size == 2:
        return U2(x)
    return unfairness(x, np.ones_like(x))


def event_metrics(x_minus, x_plus) -> dict:
    """Calcula delta_U, fatores efetivos beta e pisos de quantizacao."""
    a = np.asarray(x_minus, dtype=float)
    b = np.asarray(x_plus, dtype=float)
    um = compute_U(a)
    up = compute_U(b)
    beta = b / a
    res = {
        "u_before": um,
        "u_after": up,
        "delta_u": float(up - um),
        "abs_delta_u": float(abs(up - um)),
        "ratio": float(up / um) if um > 0 else float("nan"),
        "floor_before": float(1.0 / (a.sum() ** 2)),
        "floor_after": float(1.0 / (b.sum() ** 2)),
    }
    if a.size == 2:
        res.update({
            "beta1": float(beta[0]),
            "beta2": float(beta[1]),
            "beta_gap": float(abs(beta[0] - beta[1])),
            "log_beta_ratio": float(np.log(beta[0] / beta[1])),
        })
    else:
        res.update({
            "beta1": float(beta[0]),
            "beta2": float("nan"),
            "beta_gap": float(np.max(beta) - np.min(beta)),
            "log_beta_ratio": float("nan"),
        })
    return res


# ----------------------------------------------------------------------------- preparacao e grade causal
def capacidade_pacotes(meta: dict) -> tuple[float, float]:
    """Devolve (c_pacotes, rtt_prop_s) a partir do metadata.json (c = BDP + B)."""
    args = meta.get("args", {})
    bw_mbps = float(args.get("bw", 10.0))
    rtt_ms = float(args.get("rtt_ms", 40.0))
    buf_pkts = float(args.get("buffer", 100.0))
    rtt_s = rtt_ms * 1e-3
    bdp_pkts = (bw_mbps * 1e6 * rtt_s) / (1500.0 * 8.0)
    return bdp_pkts + buf_pkts, rtt_s


def extrai_rtt_segundos(df: pd.DataFrame, fallback_s: float) -> np.ndarray:
    """Converte srtt_ms (ou rtt_ms) para segundos uma unica vez."""
    for col in ("srtt_ms", "rtt_ms", "srtt_us"):
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            scale = 1e-6 if col.endswith("_us") else 1e-3
            vals = vals * scale
            return np.where(np.isfinite(vals) & (vals > 0), vals, fallback_s)
    return np.full(len(df), fallback_s, dtype=float)


def causal_grid(
    flows: dict[str, pd.DataFrame],
    dt: float = 0.01,
    max_age_s: float = 0.025,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Grade comum de 10 ms com forward-fill causal limitado a max_age_s (sem interpolacao linear)."""
    names = list(flows)
    t_min = min(float(df["t_s"].min()) for df in flows.values())
    t_max = max(float(df["t_s"].max()) for df in flows.values())
    t_start = math.floor(t_min / dt) * dt
    t_grid = np.arange(t_start, t_max + 0.5 * dt, dt)

    X = np.full((t_grid.size, len(names)), np.nan, dtype=float)
    ages = np.full((t_grid.size, len(names)), np.nan, dtype=float)

    for j, name in enumerate(names):
        df = flows[name].dropna(subset=["t_s", "cwnd_pkts"]).sort_values("t_s")
        ts = df["t_s"].to_numpy(dtype=float)
        ws = df["cwnd_pkts"].to_numpy(dtype=float)
        idx = np.searchsorted(ts, t_grid, side="right") - 1
        ok = idx >= 0
        age = np.where(ok, t_grid - ts[np.maximum(idx, 0)], np.inf)
        valid = ok & (age <= max_age_s)
        X[valid, j] = ws[idx[valid]]
        ages[valid, j] = age[valid]

    return t_grid, X, ages, names


# ----------------------------------------------------------------------------- recuperacao e agrupamento
def recovery_end(
    t: np.ndarray,
    w: np.ndarray,
    onset: int,
    rtt_s: float,
    next_onset: float = np.inf,
    stab_mult: float = 0.5,
    max_rtt_mult: float = 3.0,
) -> int | None:
    """Encontra indice do fim da recuperacao (vale seguido por stab_mult * RTT sem nova queda)."""
    if not np.isfinite(rtt_s) or rtt_s <= 0 or onset + 1 >= len(t):
        return None
    stop = min(t[onset] + max_rtt_mult * rtt_s, next_onset)
    end = int(np.searchsorted(t, stop, side="left"))
    for k in range(onset + 1, end):
        if not np.isfinite(w[k]) or w[k] > w[k - 1]:
            continue
        j = int(np.searchsorted(t, t[k] + stab_mult * rtt_s, side="left"))
        if j >= end:
            break
        segment = w[k : j + 1]
        if np.all(np.isfinite(segment)) and np.all(segment >= w[k]):
            return k
    return None


def group_events(events: list[dict], delta: float = 0.20) -> list[list[dict]]:
    """Agrupa candidatos em janela ancorada no primeiro evento (sem encadeamento transitivo)."""
    groups: list[list[dict]] = []
    for ev in sorted(events, key=lambda item: item["t"]):
        if not groups or (ev["t"] - groups[-1][0]["t"]) > delta:
            groups.append([ev])
        else:
            groups[-1].append(ev)
    return groups


# ----------------------------------------------------------------------------- analise por repeticao
def analisa_rodada(
    run_dir: str,
    delta_s: float = 0.20,
    drop_frac: float = 0.25,
    stab_mult: float = 0.5,
    max_rtt_mult: float = 3.0,
    mult_piso: float = 2.0,
) -> dict:
    flows, meta = load_run(run_dir)
    n = len(flows)
    c, rtt_prop_s = capacidade_pacotes(meta)
    rep_name = Path(run_dir).name

    t_grid, X, ages, names = causal_grid(flows, dt=0.01, max_age_s=0.025)
    valid_joint = np.all(np.isfinite(X) & (X > 0), axis=1)

    series_fluxo: dict[str, dict] = {}
    todos_candidatos: list[dict] = []
    candidatos_rejeitados: list[dict] = []
    primeira_perda_fluxo: list[float] = []

    for name in names:
        df = flows[name].sort_values("t_s").reset_index(drop=True)
        ts = df["t_s"].to_numpy(dtype=float)
        ws = pd.to_numeric(df["cwnd_pkts"], errors="coerce").to_numpy(dtype=float)
        ss = (
            pd.to_numeric(df["ssthresh_pkts"], errors="coerce").to_numpy(dtype=float)
            if "ssthresh_pkts" in df.columns
            else None
        )
        rtts = extrai_rtt_segundos(df, fallback_s=rtt_prop_s)
        series_fluxo[name] = {"t": ts, "w": ws, "ss": ss, "rtt": rtts}

        episodes, rejected = detect_backoff_episodes(
            t=ts,
            cwnd=ws,
            ssthresh=ss,
            rtt_s=rtts,
            drop_frac=drop_frac,
            default_rtt_s=rtt_prop_s,
        )

        for rej in rejected:
            candidatos_rejeitados.append({
                "rep": rep_name,
                "flow": name,
                "t": rej["t"],
                "source": rej["source"],
                "reason": rej["reason"],
            })

        for idx_ep, ep in enumerate(episodes):
            next_on = episodes[idx_ep + 1]["t"] if idx_ep + 1 < len(episodes) else np.inf
            rtt_loc = float(rtts[ep["onset"]])
            rec_idx = recovery_end(
                ts, ws, ep["onset"], rtt_loc,
                next_onset=next_on,
                stab_mult=stab_mult,
                max_rtt_mult=max_rtt_mult,
            )
            ep_full = dict(ep)
            ep_full["flow"] = name
            ep_full["rtt_local"] = rtt_loc
            ep_full["rec_idx"] = rec_idx
            ep_full["t_rec"] = float(ts[rec_idx]) if rec_idx is not None else np.nan
            todos_candidatos.append(ep_full)

        non_to = [ep["t"] for ep in episodes if not ep["is_timeout"]]
        if non_to:
            primeira_perda_fluxo.append(float(non_to[0]))

    stagger = float(meta.get("args", {}).get("stagger", 15.0))
    t_todos_ativos = (n - 1) * stagger
    t_fim_slow_start = max(primeira_perda_fluxo) if len(primeira_perda_fluxo) == n else t_todos_ativos

    grupos = group_events(todos_candidatos, delta=delta_s)
    eventos_export: list[dict] = []

    for ev_id, grp in enumerate(grupos, start=1):
        t_inicio = float(grp[0]["t"])
        t_fim = float(grp[-1]["t"])
        dispersao = t_fim - t_inicio

        # Ignora inicializacao antes de todos os fluxos estarem ativos
        if t_inicio <= t_todos_ativos + 0.05:
            continue

        por_fluxo: dict[str, list[dict]] = {}
        for item in grp:
            por_fluxo.setdefault(item["flow"], []).append(item)

        atingidos = sorted(por_fluxo.keys())
        n_atingidos = len(atingidos)
        has_timeout = any(item["is_timeout"] for item in grp)
        duplicatas = sum(max(0, len(v) - 1) for v in por_fluxo.values())

        ambiguous = False
        motivos: list[str] = []

        if has_timeout:
            motivos.append("possivel_timeout")
        if duplicatas > 0:
            ambiguous = True
            motivos.append("multiplos_candidatos_mesmo_fluxo")
        if any(item["ambiguous"] for item in grp):
            ambiguous = True
            motivos.append("episodios_sobrepostos")

        # 1. t_minus: ultima amostra conjunta valida estritamente antes de t_inicio
        cand_minus = np.flatnonzero(valid_joint & (t_grid < t_inicio))
        if cand_minus.size == 0:
            ambiguous = True
            motivos.append("sem_amostra_conjunta_antes")
            t_minus = np.nan
            x_minus = np.full(n, np.nan)
        else:
            idx_minus = int(cand_minus[-1])
            t_minus = float(t_grid[idx_minus])
            if (t_inicio - t_minus) > 0.05:
                ambiguous = True
                motivos.append("lacuna_antes_evento")
            x_minus = X[idx_minus]

        # 2. Fim da recuperacao de todos os fluxos afetados
        t_recs: list[float] = []
        for f_name, items in por_fluxo.items():
            # Usa o primeiro inicio e o ultimo fim de recuperacao do fluxo no grupo
            last_item = items[-1]
            if last_item["rec_idx"] is None or not np.isfinite(last_item["t_rec"]):
                ambiguous = True
                motivos.append(f"recuperacao_nao_confirmada_{f_name}")
            else:
                t_recs.append(float(last_item["t_rec"]))

        next_group_t = grupos[ev_id][0]["t"] if ev_id < len(grupos) else np.inf
        rtt_local_med = float(np.median([item["rtt_local"] for item in grp]))

        if t_recs and not ambiguous:
            t_rec_max = max(t_recs)
            if t_rec_max >= next_group_t:
                ambiguous = True
                motivos.append("nova_perda_antes_fim_recuperacao")
            cand_plus = np.flatnonzero(valid_joint & (t_grid >= t_rec_max) & (t_grid < next_group_t))
            if cand_plus.size == 0:
                ambiguous = True
                motivos.append("sem_amostra_conjunta_depois")
                t_plus = np.nan
                x_plus = np.full(n, np.nan)
            else:
                idx_plus = int(cand_plus[0])
                t_plus = float(t_grid[idx_plus])
                if (t_plus - t_rec_max) > 0.05:
                    ambiguous = True
                    motivos.append("lacuna_apos_recuperacao")
                x_plus = X[idx_plus]
        else:
            t_rec_max = np.nan
            t_plus = np.nan
            x_plus = np.full(n, np.nan)

        fontes_str = ";".join(
            f"{f}:{'+'.join(sorted({it['source'] for it in por_fluxo[f]}))}"
            for f in atingidos
        )

        row = {
            "rep": rep_name,
            "event_id": ev_id,
            "t_inicio": t_inicio,
            "t_fim": t_fim,
            "dispersao_s": dispersao,
            "t_minus": t_minus,
            "t_plus": t_plus,
            "duracao_rec_s": (t_plus - t_inicio) if np.isfinite(t_plus) else np.nan,
            "fontes": fontes_str,
            "n_atingidos": n_atingidos,
            "timeout": has_timeout,
            "ambiguous": ambiguous,
            "motivo": "|".join(dict.fromkeys(motivos)),
            "cwnd1_minus": float(x_minus[0]) if n >= 1 else np.nan,
            "cwnd2_minus": float(x_minus[1]) if n >= 2 else np.nan,
            "cwnd1_plus": float(x_plus[0]) if n >= 1 else np.nan,
            "cwnd2_plus": float(x_plus[1]) if n >= 2 else np.nan,
            "rtt_local_s": rtt_local_med,
        }

        if np.all(np.isfinite(x_minus)) and np.all(x_minus > 0) and np.all(np.isfinite(x_plus)) and np.all(x_plus > 0):
            row.update(event_metrics(x_minus, x_plus))
        else:
            row.update({
                "u_before": np.nan, "u_after": np.nan,
                "delta_u": np.nan, "abs_delta_u": np.nan,
                "beta1": np.nan, "beta2": np.nan,
                "beta_gap": np.nan, "log_beta_ratio": np.nan,
                "ratio": np.nan, "floor_before": np.nan, "floor_after": np.nan,
            })

        eventos_export.append(row)

    # --- Item 4.4: Pares realmente consecutivos de eventos pos-slow-start ---
    w_bar = 0.75 * (c / n)
    piso_ruido = 1.0 / ((2.0 * w_bar) ** 2)

    ev_pos_ss = [ev for ev in eventos_export if ev["t_inicio"] >= t_fim_slow_start - 0.01]
    razoes_por_limiar: dict[float, list[float]] = {1.0: [], 2.0: [], 4.0: []}
    exclusoes_44: dict[str, int] = {
        "nao_sincronizado": 0,
        "ambiguo_ou_timeout": 0,
        "abaixo_piso_ou_numerico": 0,
    }

    # Forma pares (m, m+1) ANTES de filtrar eventos descartados
    for m in range(len(ev_pos_ss) - 1):
        ev_m = ev_pos_ss[m]
        ev_next = ev_pos_ss[m + 1]

        if ev_m["timeout"] or ev_next["timeout"] or ev_m["ambiguous"] or ev_next["ambiguous"]:
            exclusoes_44["ambiguo_ou_timeout"] += 1
            continue
        if ev_m["n_atingidos"] != n or ev_next["n_atingidos"] != n:
            exclusoes_44["nao_sincronizado"] += 1
            continue

        u_m = ev_m["u_before"]
        u_next = ev_next["u_before"]
        if not (np.isfinite(u_m) and np.isfinite(u_next)) or u_m <= 1e-8 or u_next <= 1e-8:
            exclusoes_44["abaixo_piso_ou_numerico"] += 1
            continue

        for mult in razoes_por_limiar:
            lim = mult * piso_ruido
            if u_m > lim and u_next > lim:
                razoes_por_limiar[mult].append(float(u_next / u_m))
            elif mult == mult_piso:
                exclusoes_44["abaixo_piso_ou_numerico"] += 1

    return {
        "rep": rep_name,
        "run_dir": run_dir,
        "n": n,
        "c": c,
        "rtt_prop_s": rtt_prop_s,
        "piso_ruido": piso_ruido,
        "eventos": eventos_export,
        "rejeitados": candidatos_rejeitados,
        "razoes_por_limiar": razoes_por_limiar,
        "razoes_limpas": razoes_por_limiar[mult_piso],
        "exclusoes_44": exclusoes_44,
    }


def ic95(valores: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(valores, dtype=float)
    k = arr.size
    media = float(arr.mean())
    if k < 2:
        return media, float("nan"), float("nan")
    dp = float(arr.std(ddof=1))
    t_crit = _T_975.get(k - 1, 1.96)
    return media, dp, float(t_crit * dp / math.sqrt(k))


def resume_categoria(rows: list[dict]) -> str:
    if not rows:
        return "n=0"
    du = np.array([r["delta_u"] for r in rows], dtype=float)
    adu = np.array([r["abs_delta_u"] for r in rows], dtype=float)
    b1 = np.array([r["beta1"] for r in rows], dtype=float)
    b2 = np.array([r["beta2"] for r in rows], dtype=float)
    bgap = np.array([r["beta_gap"] for r in rows], dtype=float)
    q25, q75 = np.nanpercentile(du, [25, 75])
    return (
        f"n={len(rows):2d} | med(dU)={np.nanmedian(du):+.4f} (IQR={q75 - q25:.4f}) | "
        f"med(|dU|)={np.nanmedian(adu):.4f} | med(b1,b2)=({np.nanmedian(b1):.3f},{np.nanmedian(b2):.3f}) | "
        f"med(|b1-b2|)={np.nanmedian(bgap):.3f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+", help="diretorios das repeticoes (ex: dados/p4/reno-n2-B100/rep*)")
    ap.add_argument("--delta", type=float, default=0.25, help="janela de agrupamento ancorada (s)")
    ap.add_argument("--drop", type=float, default=0.25, help="queda relativa minima para detector cwnd")
    ap.add_argument("--out-dir", default=None, help="diretorio para exportar backoff_events.csv e rejeitados")
    args = ap.parse_args()

    resultados = [
        analisa_rodada(d, delta_s=args.delta, drop_frac=args.drop)
        for d in sorted(args.run_dirs)
    ]
    ref = resultados[0]
    out_dir = Path(args.out_dir) if args.out_dir else Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)

    todos_eventos = [ev for res in resultados for ev in res["eventos"]]
    todos_rejeitados = [rej for res in resultados for rej in res["rejeitados"]]

    # Exportacao CSV
    if todos_eventos:
        ev_path = out_dir / "backoff_events.csv"
        with open(ev_path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(todos_eventos[0].keys()))
            writer.writeheader()
            writer.writerows(todos_eventos)
    if todos_rejeitados:
        rej_path = out_dir / "backoff_candidates.csv"
        with open(rej_path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(todos_rejeitados[0].keys()))
            writer.writeheader()
            writer.writerows(todos_rejeitados)

    print("=" * 84)
    print(f"PARTE 4 REVISADA (4.3 e 4.4) — {len(resultados)} repeticoes | c = {ref['c']:.1f} pkts | "
          f"piso = {ref['piso_ruido']:.2e}")
    print("=" * 84)

    for res in resultados:
        evs = res["eventos"]
        limpos_sinc = [e for e in evs if not e["ambiguous"] and not e["timeout"] and e["n_atingidos"] == res["n"]]
        limpos_assim = [e for e in evs if not e["ambiguous"] and not e["timeout"] and e["n_atingidos"] < res["n"]]
        ambs = [e for e in evs if e["ambiguous"]]
        tos = [e for e in evs if e["timeout"]]
        print(f"\n[{res['rep']}] total={len(evs)} | sinc_limpos={len(limpos_sinc)} | "
              f"assim_limpos={len(limpos_assim)} | ambiguos={len(ambs)} | timeouts={len(tos)}")
        print(f"  Sincronizados : {resume_categoria(limpos_sinc)}")
        print(f"  Assimetricos  : {resume_categoria(limpos_assim)}")

    print("\n--- Resumo Global 4.3 (todas as repeticoes) ---")
    all_sinc = [e for e in todos_eventos if not e["ambiguous"] and not e["timeout"] and e["n_atingidos"] == ref["n"]]
    all_assim = [e for e in todos_eventos if not e["ambiguous"] and not e["timeout"] and e["n_atingidos"] < ref["n"]]
    all_amb = [e for e in todos_eventos if e["ambiguous"]]
    all_to = [e for e in todos_eventos if e["timeout"]]
    print(f"  Sincronizados limpos : {resume_categoria(all_sinc)}")
    print(f"  Assimetricos limpos  : {resume_categoria(all_assim)}")
    print(f"  Ambiguos excluidos   : n={len(all_amb)} | Timeouts excluidos: n={len(all_to)}")

    print("\n--- Resumo Item 4.4 Revalidado (pares consecutivos limpos) ---")
    medias_rep: list[float] = []
    for res in resultados:
        r_limpas = res["razoes_limpas"]
        if r_limpas:
            m_rep = float(np.mean(r_limpas))
            medias_rep.append(m_rep)
            vals_str = ", ".join(f"{v:.3f}" for v in r_limpas)
            print(f"  {res['rep']}: {len(r_limpas)} ciclos limpos -> media = {m_rep:.4f}  [{vals_str}] "
                  f"(excluidos: {res['exclusoes_44']})")
        else:
            print(f"  {res['rep']}: 0 ciclos limpos (excluidos: {res['exclusoes_44']})")

    if medias_rep:
        media_g, dp_g, margem = ic95(medias_rep)
        print(f"\nRazao media por ciclo (R = {len(medias_rep)} repeticoes, corte > 2x piso):")
        print(f"  U_{{m+1}} / U_m = {media_g:.4f} +- {margem:.4f} (IC 95%, dp = {dp_g:.4f}) | Teoria Reno: 0.2500")

    print("\nSensibilidade ao corte do piso de ruido:")
    for mult in (1.0, 2.0, 4.0):
        todas = [v for res in resultados for v in res["razoes_por_limiar"][mult]]
        if todas:
            print(f"  corte > {mult:g}x piso ({mult * ref['piso_ruido']:.2e}): "
                  f"n_ciclos = {len(todas):2d}, media = {np.mean(todas):.4f}")
            
    print("\nSensibilidade a janela de agrupamento delta:")
    for d_test in (0.10, 0.16, 0.20, 0.25, 0.32):
        res_d = [analisa_rodada(d, delta_s=d_test, drop_frac=args.drop) for d in sorted(args.run_dirs)]
        evs_d = [e for r in res_d for e in r["eventos"] if not e["ambiguous"] and not e["timeout"]]
        n_sinc = sum(1 for e in evs_d if e["n_atingidos"] == ref["n"])
        n_assim = sum(1 for e in evs_d if e["n_atingidos"] < ref["n"])
        med_du = np.nanmedian([e["abs_delta_u"] for e in evs_d if e["n_atingidos"] == ref["n"]])
        print(f"  delta = {d_test:.2f}s: sinc={n_sinc:2d}, assim={n_assim:2d}, med(|dU|_sinc)={med_du:.4f}")
        
    print(f"\nCSVs exportados em: {out_dir}/backoff_events.csv e {out_dir}/backoff_candidates.csv")


if __name__ == "__main__":
    main()