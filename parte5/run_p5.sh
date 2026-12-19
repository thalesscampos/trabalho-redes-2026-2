#!/bin/bash
# Parte 5: janela x perda. Um fluxo, perda aleatoria iid por pacote no gargalo.
# Uso:  sudo ./run_p5.sh                 (3 repeticoes de cada p; retoma de onde parou)
#       sudo REPS=5 ./run_p5.sh          (mais repeticoes)
#       sudo CC=cubic ./run_p5.sh        (outro algoritmo, para os bonus B11/B12)
set -e
AQUI="$(cd "$(dirname "$0")" && pwd)"
IG="${IG_DIR:-$AQUI/../ig_starter}"     # onde esta o dumbbell.py
OUT="${OUT_DIR:-$AQUI/dados/p5}"
REPS=${REPS:-3}
CC=${CC:-reno}
RTT=100; BW=50; BUF=2000; DUR=200       # ms, Mb/s, pacotes, s
# "perda em porcento (formato do netem) : rotulo da pasta" -> p = 2e-4, 1e-3, 5e-3, 2e-2
PS="0.02:2e-4 0.1:1e-3 0.5:5e-3 2:2e-2"

[ "$(id -u)" -eq 0 ] || { echo "rode com sudo"; exit 1; }
[ -f "$IG/dumbbell.py" ] || { echo "nao achei $IG/dumbbell.py (defina IG_DIR=...)"; exit 1; }
for c in mn tc iperf3 ss ethtool; do
  command -v "$c" >/dev/null || { echo "falta o comando: $c"; exit 1; }
done
modprobe sch_netem 2>/dev/null || true
sysctl -qw net.ipv4.tcp_no_metrics_save=1
trap 'mn -c >/dev/null 2>&1 || true' EXIT

echo "Parte 5: $CC, $REPS repeticoes x 4 valores de p, ~$(( REPS * 4 * (DUR + 15) / 60 )) min no total"
for rep in $(seq 1 "$REPS"); do          # repeticao por fora: se parar no meio, tem todos os p
  for item in $PS; do
    loss=${item%%:*}; label=${item##*:}
    out="$OUT/${CC}-p${label}/rep${rep}"
    if [ -f "$out/metadata.json" ]; then echo "pulando $out (ja feito)"; continue; fi
    echo "=== $CC  p=$label  rep=$rep ==="
    python3 "$IG/dumbbell.py" --n 1 --cc "$CC" --rtt-ms "$RTT" --bw "$BW" --buffer "$BUF" \
            --loss "$loss" --duration "$DUR" --qmon --out "$out"
    mn -c >/dev/null 2>&1 || true
  done
done
echo "ok. Agora: python3 analise_p5.py"