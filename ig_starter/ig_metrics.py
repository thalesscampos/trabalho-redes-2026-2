"""Metricas da geometria da informacao do AIMD e leitura dos dados do dumbbell.py.

Notacao (Secao 3 do enunciado):
    x   vetor de taxas (ou janelas, se os RTTs forem iguais) dos n fluxos
    mu  direcao "justa" (mu = 1 quando todos os RTTs sao iguais)
    c   capacidade (na Parte 4: c = BDP + B, em pacotes)

    U(x) = n log(AM(z)/GM(z)),  z = x/mu                        (injustica)
    I(x) = n (rho - log rho - 1), rho = AM(z) sum(mu) / c        (ineficiencia)
    D_IS(x || x*) = U(x) + I(x),  x* = c mu / sum(mu)            (decomposicao pitagorica)

As funcoes marcadas com TODO fazem parte do trabalho:
    detect_backoffs  -> Parte 4 (pergunta 4.3)
    sync_estimate    -> Parte 6 (pergunta 6.1)
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------- metricas
def unfairness(x, mu) -> float:
    """U = n log(AM/GM) de z = x/mu. Zero sse x e paralelo a mu; invariante por escala."""
    z = np.asarray(x, float) / np.asarray(mu, float)
    return float(z.size * (np.log(z.mean()) - np.log(z).mean()))


def projected_utilization(x, mu, c: float) -> float:
    """rho = AM(x/mu) sum(mu) / c."""
    z = np.asarray(x, float) / np.asarray(mu, float)
    return float(z.mean() * np.sum(mu) / c)


def inefficiency(x, mu, c: float) -> float:
    """I = n (rho - log rho - 1)."""
    rho = projected_utilization(x, mu, c)
    return float(np.size(x) * (rho - np.log(rho) - 1.0))


def itakura_saito(x, y) -> float:
    """D_IS(x || y) = sum_r [x_r/y_r - log(x_r/y_r) - 1]."""
    r = np.asarray(x, float) / np.asarray(y, float)
    return float(np.sum(r - np.log(r) - 1.0))


def optimum(mu, c: float) -> np.ndarray:
    """x* = c mu / sum(mu)."""
    mu = np.asarray(mu, float)
    return c * mu / mu.sum()


def decompose_series(X: np.ndarray, mu, c: float) -> dict[str, np.ndarray]:
    """Aplica U, I e D_IS(x(t) || x*) a cada linha de X (T x n). Linhas com zeros viram NaN."""
    xs = optimum(mu, c)
    out = {"U": [], "I": [], "D": []}
    for x in X:
        if np.any(~np.isfinite(x)) or np.any(x <= 0):
            for k in out:
                out[k].append(np.nan)
            continue
        out["U"].append(unfairness(x, mu))
        out["I"].append(inefficiency(x, mu, c))
        out["D"].append(itakura_saito(x, xs))
    return {k: np.asarray(v) for k, v in out.items()}


# ----------------------------------------------------------------------------- dados
def load_run(run_dir: str) -> tuple[dict[str, pd.DataFrame], dict]:
    """Le flow*.csv e metadata.json de uma rodada do dumbbell.py."""
    flows = {}
    for path in sorted(glob.glob(os.path.join(run_dir, "flow*.csv")),
                       key=lambda p: int("".join(ch for ch in os.path.basename(p) if ch.isdigit()))):
        df = pd.read_csv(path)
        flows[os.path.basename(path)[:-4]] = df
    meta_path = os.path.join(run_dir, "metadata.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    return flows, meta


def aligned(flows: dict[str, pd.DataFrame], column: str = "cwnd_pkts",
            dt: float = 0.01) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Coloca os fluxos numa grade de tempo comum (passo dt), repetindo a ultima amostra.

    Devolve (t, X, nomes), com X de forma T x n. Antes do inicio de um fluxo, X = NaN.
    """
    names = list(flows)
    t_end = max(df["t_s"].max() for df in flows.values())
    t = np.arange(0.0, t_end, dt)
    X = np.full((t.size, len(names)), np.nan)
    for j, name in enumerate(names):
        df = flows[name].dropna(subset=[column])
        idx = np.searchsorted(df["t_s"].to_numpy(), t, side="right") - 1
        ok = idx >= 0
        X[ok, j] = df[column].to_numpy(float)[idx[ok]]
    return t, X, names


def throughput_mbps(df: pd.DataFrame, t_from: float | None = None, t_to: float | None = None) -> float:
    """Vazao media (Mb/s) a partir de bytes_acked entre t_from e t_to."""
    d = df.dropna(subset=["bytes_acked"])
    if t_from is not None:
        d = d[d["t_s"] >= t_from]
    if t_to is not None:
        d = d[d["t_s"] <= t_to]
    dt = d["t_s"].iloc[-1] - d["t_s"].iloc[0]
    return float(8e-6 * (d["bytes_acked"].iloc[-1] - d["bytes_acked"].iloc[0]) / dt)


# ----------------------------------------------------------------------------- TODO
# ----------------------------------------------------------------------------- deteccao de backoffs mais sofisticado pelo linux

# O script antigo media $Udepois num tempo fixo no meio da descida gradual do PRR do Linux
# usar razão Udepois / Uantes explode artificialmente quando Uantes está perto de zero por causa de 1 único pacote de diferença 
# faz mais sentido olhar pra DeltaU = Udepois - Uantes, o equivalente a Udepois / Uantes = 1 é DeltaU=0
SENTINEL_SSTHRESH = 2147483647  # 0x7fffffff (valor inicial do Linux antes do 1o backoff)


def threshold_changes(h: np.ndarray, sentinel: float = SENTINEL_SSTHRESH) -> np.ndarray:
    """Indices k > 0 onde h[k] != h[k-1], ambos finitos, positivos e nao sentinela."""
    h = np.asarray(h, dtype=float)
    valid = np.isfinite(h) & (h > 0) & (h < sentinel)
    return np.flatnonzero(valid[1:] & valid[:-1] & (h[1:] != h[:-1])) + 1


def cwnd_candidates(
    t: np.ndarray,
    w: np.ndarray,
    rtt: np.ndarray,
    drop: float = 0.25,
    max_gap: float = 0.10,
) -> list[dict]:
    """Detector complementar pico-vale para quedas acumuladas de cwnd (PRR / ssthresh constante)."""
    t, w, rtt = map(lambda a: np.asarray(a, dtype=float), (t, w, rtt))
    n = len(t)
    cands: list[dict] = []
    if n < 3:
        return cands

    dt = np.diff(t)
    i = 1
    while i < n - 1:
        if not (np.isfinite(rtt[i]) and rtt[i] > 0 and np.isfinite(w[i]) and w[i] > 0):
            i += 1
            continue
        if not (np.isfinite(w[i - 1]) and np.isfinite(w[i + 1])):
            i += 1
            continue
        if not (w[i] >= w[i - 1] and w[i] > w[i + 1]):
            i += 1
            continue

        j = int(np.searchsorted(t, t[i] + 2.0 * rtt[i], side="right"))
        if j <= i + 1:
            i += 1
            continue
        # Nao atravessa NaNs nem lacunas longas
        if not np.all(np.isfinite(w[i:j])) or np.any(dt[i : j - 1] > max_gap):
            i += 1
            continue

        k = i + int(np.argmin(w[i:j]))
        if k > i and w[k] <= (1.0 - drop) * w[i]:
            cands.append({
                "peak": i,
                "valley": k,
                "onset": i + 1,
                "t": float(t[i + 1]),
                "t_peak": float(t[i]),
                "t_valley": float(t[k]),
                "w_peak": float(w[i]),
                "w_valley": float(w[k]),
                "source": "cwnd",
            })
            # Avanca alem do vale para consolidar a mesma trajetoria de recuperacao
            i = max(i + 1, k)
        else:
            i += 1
    return cands


def detect_backoff_episodes(
    t,
    cwnd,
    ssthresh=None,
    rtt_s=None,
    drop_frac: float = 0.25,
    timeout_cwnd: int = 2,
    default_rtt_s: float = 0.04,
    max_gap: float = 0.10,
) -> tuple[list[dict], list[dict]]:
    """Detecta episodios detalhados de backoff e candidatos rejeitados de um fluxo.

    Preserva toda a rastreabilidade (fontes, picos, vales, sobreposicoes e rejeicoes).
    """
    t_arr = np.asarray(t, dtype=float)
    w_arr = np.asarray(cwnd, dtype=float)
    n = len(t_arr)
    if n < 2:
        return [], []

    if rtt_s is not None:
        rtt_arr = np.asarray(rtt_s, dtype=float)
        rtt_arr = np.where(np.isfinite(rtt_arr) & (rtt_arr > 0), rtt_arr, default_rtt_s)
    else:
        rtt_arr = np.full(n, default_rtt_s, dtype=float)

    ss_arr = (
        pd.to_numeric(pd.Series(ssthresh), errors="coerce").to_numpy(dtype=float)
        if ssthresh is not None
        else None
    )

    dt = np.diff(t_arr)
    raw_cands: list[dict] = []
    rejected: list[dict] = []

    # 1. Candidatos por mudanca de ssthresh
    if ss_arr is not None:
        # Registra a 1a definicao valida separadamente (nunca confirmada como perda)
        valid_ss = np.flatnonzero(np.isfinite(ss_arr) & (ss_arr > 0) & (ss_arr < SENTINEL_SSTHRESH))
        if valid_ss.size > 0 and valid_ss[0] > 0:
            idx0 = int(valid_ss[0])
            rejected.append({
                "t": float(t_arr[idx0]),
                "onset": idx0,
                "source": "ssthresh_init",
                "reason": "primeira_definicao_ssthresh",
            })

        for k in threshold_changes(ss_arr):
            k = int(k)
            # Checa continuidade na vizinhanca
            if k > 0 and dt[k - 1] > max_gap:
                rejected.append({
                    "t": float(t_arr[k]),
                    "onset": k,
                    "source": "ssthresh",
                    "reason": "lacuna_temporal_antes_ssthresh",
                })
                continue

            # Busca pico anterior (ate 1.5 RTT antes) e vale posterior (ate 2 RTT depois)
            i_start = int(np.searchsorted(t_arr, t_arr[k] - 1.5 * rtt_arr[k], side="left"))
            i_end = int(np.searchsorted(t_arr, t_arr[k] + 2.0 * rtt_arr[k], side="right"))
            i_start = max(0, i_start)
            i_end = min(n, max(k + 1, i_end))

            seg_pre = w_arr[i_start : k + 1]
            seg_post = w_arr[k:i_end]
            if not (np.any(np.isfinite(seg_pre)) and np.any(np.isfinite(seg_post))):
                rejected.append({
                    "t": float(t_arr[k]),
                    "onset": k,
                    "source": "ssthresh",
                    "reason": "nan_na_vizinhanca",
                })
                continue

            peak_idx = i_start + int(np.nanargmax(seg_pre))
            valley_idx = k + int(np.nanargmin(seg_post))
            w_peak = float(w_arr[peak_idx])
            w_valley = float(w_arr[valley_idx])

            # Valida se houve queda efetiva de cwnd corroborando a mudanca de ssthresh
            if w_peak > 0 and w_valley <= (1.0 - 0.15) * w_peak:
                # O inicio da queda ocorre apos o pico local (nunca antes do pico)
                onset_idx = min(n - 1, peak_idx + 1)
                raw_cands.append({
                    "peak": peak_idx,
                    "valley": valley_idx,
                    "onset": onset_idx,
                    "t": float(t_arr[onset_idx]),
                    "t_peak": float(t_arr[peak_idx]),
                    "t_valley": float(t_arr[valley_idx]),
                    "w_peak": w_peak,
                    "w_valley": w_valley,
                    "source": "ssthresh",
                })
            else:
                rejected.append({
                    "t": float(t_arr[k]),
                    "onset": k,
                    "source": "ssthresh",
                    "reason": "sem_queda_correspondente_cwnd",
                })

    # 2. Candidatos complementares por queda acumulada de cwnd (inclusive ssthresh constante)
    for c in cwnd_candidates(t_arr, w_arr, rtt_arr, drop=drop_frac, max_gap=max_gap):
        raw_cands.append(c)

    if not raw_cands:
        return [], rejected

    # 3. Consolidacao de candidatos que pertencem a mesma trajetoria pico-vale
    raw_cands.sort(key=lambda item: (item["t"], 0 if item["source"] == "ssthresh" else 1))
    episodes: list[dict] = []

    for cand in raw_cands:
        if not episodes:
            ep = dict(cand)
            ep["sources"] = {cand["source"]}
            ep["ambiguous"] = False
            ep["ambiguous_reason"] = ""
            episodes.append(ep)
            continue

        prev = episodes[-1]
        rtt_loc = float(rtt_arr[cand["onset"]])
        same_trajectory = (
            cand["onset"] <= prev["valley"]
            or (cand["peak"] == prev["peak"] and cand["valley"] == prev["valley"])
            or (cand["t"] - prev["t"]) <= 0.75 * rtt_loc
        )

        if same_trajectory:
            prev["sources"].add(cand["source"])
            # Mantem o inicio mais cedo e o vale mais profundo da mesma trajetoria
            if cand["onset"] < prev["onset"]:
                prev["onset"] = cand["onset"]
                prev["t"] = cand["t"]
            if cand["peak"] < prev["peak"] and cand["w_peak"] >= prev["w_peak"]:
                prev["peak"] = cand["peak"]
                prev["t_peak"] = cand["t_peak"]
                prev["w_peak"] = cand["w_peak"]
            if cand["w_valley"] < prev["w_valley"]:
                prev["valley"] = cand["valley"]
                prev["t_valley"] = cand["t_valley"]
                prev["w_valley"] = cand["w_valley"]
            rejected.append({
                "t": cand["t"],
                "onset": cand["onset"],
                "source": cand["source"],
                "reason": "consolidado_mesma_trajetoria",
            })
        else:
            ep = dict(cand)
            ep["sources"] = {cand["source"]}
            # Episodios distintos mas muito proximos (< 2 RTT) sao marcados como ambiguos
            if (cand["t"] - prev["t_valley"]) < 1.5 * rtt_loc:
                ep["ambiguous"] = True
                ep["ambiguous_reason"] = "episodios_proximos_sobrepostos"
                prev["ambiguous"] = True
                if not prev["ambiguous_reason"]:
                    prev["ambiguous_reason"] = "episodios_proximos_sobrepostos"
            else:
                ep["ambiguous"] = False
                ep["ambiguous_reason"] = ""
            episodes.append(ep)

    # 4. Classificacao de possiveis timeouts (cwnd <= timeout_cwnd apos o pico, fora do t~0)
    for ep in episodes:
        ep["source"] = "+".join(sorted(ep["sources"]))
        ep["is_timeout"] = bool(
            ep["t"] > 0.5
            and ep["w_peak"] > timeout_cwnd
            and ep["w_valley"] <= timeout_cwnd
        )

    return episodes, rejected


def detect_backoffs(
    t, cwnd, ssthresh=None, drop_frac: float = 0.25, timeout_cwnd: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Detecta reducoes de janela de UM fluxo (assinatura publica preservada)."""
    episodes, _ = detect_backoff_episodes(
        t=t,
        cwnd=cwnd,
        ssthresh=ssthresh,
        drop_frac=drop_frac,
        timeout_cwnd=timeout_cwnd,
    )
    t_reducoes = np.asarray([ep["t"] for ep in episodes if not ep["is_timeout"]], dtype=float)
    t_timeouts = np.asarray([ep["t"] for ep in episodes if ep["is_timeout"]], dtype=float)
    return t_reducoes, t_timeouts

def sync_estimate(backoffs: list[tuple[float, str]], n: int, delta: float) -> tuple[float, float]:
    """Estimador da sincronizacao de perdas, s_hat = (m_bar - 1)/(n - 1).

    backoffs: lista de (t, fluxo) com as reducoes de TODOS os fluxos.
    Agrupe as reducoes em eventos: um evento comeca na primeira reducao ainda nao
    agrupada e inclui as reducoes ate delta segundos depois. m e o numero de fluxos
    DISTINTOS atingidos no evento; m_bar e a media de m.

    Devolve (s_hat, m_bar).
    """
    # TODO (Parte 6, pergunta 6.1)
    raise NotImplementedError
