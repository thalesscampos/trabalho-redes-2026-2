# Refaz os graficos e analises a partir dos dados brutos, sem rodar o Mininet.
# Precisa dos dados das Partes 2, 4 e 5 (as Partes 2 e 5 sao puladas se faltarem).
# Uso (na raiz do projeto): ./plot_all.sh

#!/bin/bash
set -e
cd "$(dirname "$0")"

# Parte 2 (se os dados existirem)
for q in 20 100; do
  if [ -f "ig_starter/dados/p2/q$q/metadata.json" ]; then
    python3 ig_starter/plot_cwnd.py "ig_starter/dados/p2/q$q" -o "p2-q$q.png"
  fi
done

# Parte 4 (4.1, 4.2, 4.3 e 4.4)
P4=ig_starter/dados/p4/reno-n2-B100
mkdir -p parte4
python3 ig_starter/plot_cwnd.py "$P4/rep1" -o parte4/p4-cwnd-reno-n2-B100.png
python3 parte4/ex4_2.py "$P4/rep1" -o parte4/p4-decomp-reno-n2-B100.png
python3 parte4/ex4_3_4.py "$P4"/rep*

# Parte 5
if [ -d parte5/dados/p5 ]; then
  python3 parte5/analise_p5.py
fi