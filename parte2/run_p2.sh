#!/bin/bash
set -e
cd "$(dirname "$0")/../ig_starter"

# buffer de 100 pacotes
python3 dumbbell.py --n 1 --cc reno --rtt-ms 20 --bw 1.5 --buffer 100 \
  --duration 200 --qmon --ping --out dados/p2/q100

# buffer de 20 pacotes
python3 dumbbell.py --n 1 --cc reno --rtt-ms 20 --bw 1.5 --buffer 20 \
  --duration 200 --qmon --ping --out dados/p2/q20