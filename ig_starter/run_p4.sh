#!/bin/bash
# Executa as repeticoes obrigatorias da Parte 4 (Reno, n=2, B=100) e gera os graficos.
# Uso: sudo ./run_p4.sh   (aceita overrides: REPS=5 CC_LIST="reno cubic" sudo -E ./run_p4.sh)
set -e
cd "$(dirname "$0")"

REPS=${REPS:-3}
CC_LIST=${CC_LIST:-"reno"}
N_LIST=${N_LIST:-"2"}
B_LIST=${B_LIST:-"100"}
RTT=40        # ms, igual para todos os fluxos
BW=10         # Mb/s
STAGGER=15    # s entre os inicios dos fluxos
DUR=120       # s apos o inicio do ultimo fluxo

for cc in $CC_LIST; do
  for n in $N_LIST; do
    for B in $B_LIST; do
      for rep in $(seq 1 "$REPS"); do
        out="dados/p4/${cc}-n${n}-B${B}/rep${rep}"
        [ -f "$out/metadata.json" ] && continue   # retoma de onde parou
        python3 dumbbell.py --n "$n" --cc "$cc" --rtt-ms "$RTT" --bw "$BW" \
                --buffer "$B" --stagger "$STAGGER" --duration "$DUR" --qmon --out "$out"
        mn -c >/dev/null 2>&1 || true
      done
    done
  done
done

mkdir -p ../parte4
python3 plot_cwnd.py dados/p4/reno-n2-B100/rep1 -o ../parte4/p4-cwnd-reno-n2-B100.png
python3 ../parte4/ex4_2.py dados/p4/reno-n2-B100/rep1 -o ../parte4/p4-decomp-reno-n2-B100.png
python3 ../parte4/ex4_3_4.py dados/p4/reno-n2-B100/rep*