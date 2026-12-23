#!/bin/bash

# Parte 2: bufferbloat com um fluxo TCP Reno (1,5 Mb/s, RTT de 20 ms).
# Roda duas vezes, com buffer de 100 e de 20 pacotes (200 s cada),
# medindo cwnd, fila e RTT.
# Uso (na raiz do projeto): sudo ./run_p2.sh
# Saida: ig_starter/dados/p2/q100 e q20 (sobrescreve dados existentes).


set -e
cd "$(dirname "$0")/../ig_starter"

# buffer de 100 pacotes
python3 dumbbell.py --n 1 --cc reno --rtt-ms 20 --bw 1.5 --buffer 100 \
  --duration 200 --qmon --ping --out dados/p2/q100

# buffer de 20 pacotes
python3 dumbbell.py --n 1 --cc reno --rtt-ms 20 --bw 1.5 --buffer 20 \
  --duration 200 --qmon --ping --out dados/p2/q20
