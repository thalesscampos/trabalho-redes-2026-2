# Trabalho de Redes 2026/2 — IC/UFRJ

**Bufferbloat, controle de congestionamento e a geometria da informação do AIMD**
Prof. Daniel Menasché e Prof. Heudson Mirandola

**Grupo:** Thales Aragão Campos, Vinícius Siqueira da Silva Faro Nunes, Vinícius Leoni Gonçalves, Arthur Faria Azevedo, Eduardo Tavares Godinho e Ana Lu Tan

Usamos o Mininet para emular um roteador gargalo e medir, no kernel Linux real, a janela de congestionamento de fluxos TCP. Depois testamos previsões da geometria da informação do AIMD: a decomposição da divergência de Itakura–Saito em injustiça + ineficiência, a contração da injustiça por β² a cada ciclo e a lei de escala janela × perda.

Este repositório parte do código inicial [danielsadoc/trabalho-redes-ig](https://github.com/danielsadoc/trabalho-redes-ig).

## Sumário

- [Estrutura do repositório](#estrutura-do-repositório)
- [Preparação do ambiente (Parte 1)](#preparação-do-ambiente-parte-1)
- [Parte 2 — Bufferbloat e dente de serra](#parte-2--bufferbloat-e-o-dente-de-serra-do-reno)
- [Parte 3 — Aquecimento teórico](#parte-3--aquecimento-teórico-e-computacional)
- [Parte 4 — Decomposição pitagórica](#parte-4--decomposição-pitagórica)
- [Parte 5 — Janela × perda](#parte-5--leis-de-escala-janela--perda)
- [Regenerar os gráficos](#regenerar-os-gráficos-sem-o-mininet)
- [Formato dos dados](#formato-dos-dados)
- [Problemas comuns](#problemas-comuns)
- [Licenças](#licenças)

## Estrutura do repositório

| caminho | conteúdo |
|---|---|
| `enunciado/` | enunciado em LaTeX (`main.tex`) e PDF |
| `ig_starter/dumbbell.py` | topologia haltere; executa o experimento e grava CSVs e `metadata.json` |
| `ig_starter/cwnd_monitor.py` | amostra `ss -tin` em cada emissor |
| `ig_starter/ig_metrics.py` | métricas `U`, `I`, `D_IS`, leitura dos CSVs e detecção de *backoffs* |
| `ig_starter/plot_cwnd.py` | gráficos de cwnd, fila e RTT |
| `ig_starter/run_p4.sh` | rodadas e gráficos da Parte 4 |
| `ig_starter/simula_aimd.py`, `simula_cubic.py` | verificações numéricas da teoria |
| `parte2/run_p2.sh` | rodadas da Parte 2 (q = 100 e q = 20) |
| `parte3/ex3_1.py` | exercício 3.1 |
| `parte4/ex4_2.py` | item 4.2: `U(t)`, `I(t)`, `D_IS(t)` |
| `parte4/ex4_3_4.py` | itens 4.3 e 4.4 |
| `parte4/backoff_events.csv`, `backoff_candidates.csv` | eventos detectados e candidatos rejeitados |
| `parte5/run_p5.sh`, `analise_p5.py` | rodadas e análise da Parte 5 |
| `run_p2.sh`, `run_p4.sh`, `run_p5.sh` | atalhos na raiz para executar as Partes 2, 4 e 5 |
| `plot_all.sh` | regenera os gráficos das Partes 2, 4 e 5 |
| `reporte_pt4.txt` | saída salva da análise 4.3/4.4 |
| `report_pt4.txt` | dados brutos e métricas estatísticas da parte 4 |
| `LICENSE`, `LICENSE-DADOS.md` | licenças do código e dos dados |
| `backup/` | versão original do `run_p4.sh` |
| `ci/`, `.github/workflows/` | testes automáticos herdados do código inicial |

## Preparação do ambiente (Parte 1)

Ambiente de referência: **Ubuntu 24.04** (VM ou máquina própria).

```bash
sudo apt-get update
sudo apt install mininet openvswitch-switch openvswitch-testcontroller iperf iperf3 \
     ethtool git python3-numpy python3-pandas python3-matplotlib

git clone https://github.com/thalesscampos/trabalho-redes-2026-2
cd trabalho-redes-2026-2

sudo modprobe -a sch_netem sch_red   # se falhar: sudo apt install linux-modules-extra-$(uname -r)
sudo sysctl -w net.ipv4.tcp_no_metrics_save=1
```

Use o `python3` do sistema. Se houver um *virtualenv* ativo, rode `deactivate` antes.

**Todos os comandos abaixo partem da raiz do repositório.**

Teste rápido:

```bash
cd ig_starter
sudo python3 dumbbell.py --n 2 --cc reno --rtt-ms 40 --bw 10 --buffer 100 \
     --stagger 15 --duration 30 --qmon --out dados/teste
python3 plot_cwnd.py dados/teste -o teste.png
cd ..
```

## Parte 2 — Bufferbloat e o dente de serra do Reno

**Objetivo:** medir ao mesmo tempo a cwnd, a fila do gargalo e o RTT, comparando um buffer grande (100 pacotes) com um pequeno (20 pacotes).

**Topologia:** um emissor `h1`, gargalo de 1,5 Mb/s, RTT de propagação de 20 ms, um fluxo Reno por 200 s.

### Reproduzir `p2-q100.png` e `p2-q20.png`

Cerca de 7 minutos no total.

```bash
sudo ./run_p2.sh
python3 ig_starter/plot_cwnd.py ig_starter/dados/p2/q100 -o p2-q100.png
python3 ig_starter/plot_cwnd.py ig_starter/dados/p2/q20 -o p2-q20.png
```

O primeiro comando executa as duas rodadas (q = 100 e q = 20) e os outros dois geram os gráficos.

Cada gráfico tem três painéis (cwnd, fila e RTT). O `plot_cwnd.py` também imprime a média e o desvio padrão do RTT, usados na pergunta 2.2.

### Conferências antes de interpretar

| grandeza | q = 20 | q = 100 |
|---|---|---|
| RTT esperado (≈ 20 ms até 20 + 8q ms) | 20 a 180 ms | 20 a 820 ms |
| máximo da fila | ≈ 20 pacotes | ≈ 100 pacotes |
| BDP + q (pico esperado da janela) | ≈ 22,5 | ≈ 102,5 |

## Parte 3 — Aquecimento teórico e computacional

**Objetivo:** calcular à mão e em código as quantidades medidas na Parte 4.

### 3.1 — Exemplo numérico e invariância de escala

```bash
python3 parte3/ex3_1.py
```

| x (c = 10) | U | I | D_IS = U + I |
|---|---|---|---|
| (8, 2) | 0,4463 | 0,0000 | 0,4463 |
| (4, 1) | 0,4463 | 0,3863 | 0,8326 |

**Invariância:** `U(x) = n log(AM(x)/GM(x))`. Para λ > 0, `AM(λx) = λ·AM(x)` e `GM(λx) = λ·GM(x)`, então λ se cancela e `U(λx) = U(x)`. Uma perda que atinge todos os fluxos faz `x ↦ βx` e, portanto, não muda `U`.

### 3.2 — Por que a razão por ciclo é β²

Para x = (1+u, 1−u), `AM = 1` e `GM = √(1−u²)`, logo `U = −log(1−u²) ≈ u²`.

| u | U | u² |
|---|---|---|
| 0,20 | 0,040822 | 0,0400 |
| 0,10 | 0,010050 | 0,0100 |
| 0,05 | 0,002503 | 0,0025 |

Se o desvio passa de `u` para `βu`, então `U` passa de cerca de `u²` para `β²u²`. No Reno, β² = 0,25.

## Parte 4 — Decomposição pitagórica

**Objetivo:** verificar no Linux que `D_IS = U + I`, que a redução multiplicativa não muda `U` e que `U` cai por β² a cada ciclo.

**Configuração:** Reno, n = 2, C = 10 Mb/s, RTT = 40 ms, B = 100 pacotes, fluxos iniciados com 15 s de intervalo, 120 s após o último início, amostragem a cada 10 ms. Capacidade usada: c = BDP + B ≈ 133,3 pacotes.

### Reproduzir tudo com um comando

Três repetições, cerca de 7 minutos.

```bash
sudo ./run_p4.sh
```

O script pula repetições que já têm `metadata.json`. Para refazer uma rodada, apague a pasta correspondente. Para 5 repetições: `sudo REPS=5 ./run_p4.sh`.

Ele grava os dados em `ig_starter/dados/p4/reno-n2-B100/rep*/`, gera os gráficos abaixo e executa a análise 4.3/4.4.

### 4.1 — `parte4/p4-cwnd-reno-n2-B100.png`

cwnd dos dois fluxos (e fila do gargalo) na repetição 1.

```bash
python3 ig_starter/plot_cwnd.py ig_starter/dados/p4/reno-n2-B100/rep1 \
     -o parte4/p4-cwnd-reno-n2-B100.png
```

### 4.2 — `parte4/p4-decomp-reno-n2-B100.png`

`U(t)`, `I(t)` e `D_IS(t)` em escala logarítmica. O script também gera a versão `-linear.png` e imprime o erro máximo de `D_IS − (U + I)`.

```bash
python3 parte4/ex4_2.py ig_starter/dados/p4/reno-n2-B100/rep1 \
     -o parte4/p4-decomp-reno-n2-B100.png
```

### 4.3 e 4.4 — Detecção de perdas e razão por ciclo

```bash
python3 parte4/ex4_3_4.py ig_starter/dados/p4/reno-n2-B100/rep*
```

> Este comando **sobrescreve** `parte4/backoff_events.csv` e `backoff_candidates.csv`. Use `--out-dir` para gravar em outro lugar.

**Método:**

- A detecção combina mudanças de `ssthresh` com quedas acumuladas de `cwnd`, porque o PRR reduz a janela aos poucos.
- `U` é medido antes da queda e depois do fim da recuperação.
- Reduções próximas são agrupadas em um evento (`--delta`, padrão 0,25 s).
- No 4.3 usamos `ΔU = Udepois − Uantes`, pois a razão explode quando `Uantes` está perto de zero.
- No 4.4 só entram pares consecutivos de eventos sincronizados, sem ambiguidade, após o *slow start* e acima de 2× o piso de ruído (10⁻⁴).

## Parte 5 — Leis de escala janela × perda

**Objetivo:** estimar α em `w̄ ∝ p^(−1/α)`. Para o Reno, a teoria prevê α = 2 (lei de Mathis, `w̄ ≈ 1,22/√p`).

**Configuração:** um fluxo, RTT = 100 ms, C = 50 Mb/s, buffer de 2000 pacotes, perda aleatória no gargalo, p ∈ {2·10⁻⁴, 10⁻³, 5·10⁻³, 2·10⁻²}, 200 s por rodada, 3 repetições.

### Reproduzir `parte5/p5-scaling.png`

Cerca de 45 minutos.

```bash
sudo ./run_p5.sh
python3 parte5/analise_p5.py
```

- Para mais repetições: `sudo REPS=5 ./run_p5.sh`.
- Os dados ficam em `parte5/dados/p5/reno-p*/rep*/`. Rodadas completas são puladas.
- A análise descarta os primeiros 20 s (`--descarte`) e gera `p5-scaling.png`, `p5-rodadas.csv` e `p5-resumo.txt`.

### Janelas previstas por Mathis

| p | 2·10⁻⁴ | 10⁻³ | 5·10⁻³ | 2·10⁻² |
|---|---|---|---|---|
| `--loss` (em %) | 0,02 | 0,1 | 0,5 | 2 |
| w̄ (pacotes) | 86 | 39 | 17 | 8,6 |

Todas ficam bem abaixo do BDP (cerca de 417 pacotes), então o enlace não deve limitar a janela.

## Regenerar os gráficos sem o Mininet

Requer os dados brutos das rodadas.

```bash
./plot_all.sh   # Partes 2, 4 e 5
```

| gráfico | origem | onde é gravado |
|---|---|---|
| `p2-q100.png`, `p2-q20.png` | `ig_starter/dados/p2/` | raiz |
| `p4-cwnd-reno-n2-B100.png` | `.../p4/reno-n2-B100/rep1` | `parte4/` |
| `p4-decomp-reno-n2-B100.png` | `.../p4/reno-n2-B100/rep1` | `parte4/` |
| `p5-scaling.png` | `parte5/dados/p5/` | `parte5/` |

## Formato dos dados

Cada rodada grava em `--out`:

| arquivo | conteúdo |
|---|---|
| `flow<i>.csv` | `t_s, flow_id, cc, cwnd_pkts, ssthresh_pkts, srtt_ms, bytes_acked` |
| `iperf_flow<i>.json` | saída do iperf3 |
| `queue.csv` (`--qmon`) | `t_s, backlog_pkts, backlog_bytes, dropped` |
| `ping.txt` (`--ping`) | pings de `h1` para `r` a 10 Hz |
| `metadata.json` | parâmetros, comandos `tc`, versões, carga da CPU, data e commit |

Em cada rodada, confira que a CPU não saturou (`loadavg_fim` no `metadata.json`, `top` ou `mpstat`) e que a vazão é compatível com C.

## Problemas comuns

- **Mininet não inicia após erro ou Ctrl+C:** rode `sudo mn -c`.
- **Aviso `sch_htb: quantum of class ... is big`:** pode ser ignorado.
- **Open vSwitch indisponível:** adicione `--switch lxbr` ao `dumbbell.py`.
- **Vazão abaixo de C sem perdas:** verifique o uso de CPU da VM.
- **Ver todas as opções:** `python3 ig_starter/dumbbell.py -h`.

## Verificações da teoria e compilação do enunciado

```bash
python3 ig_starter/simula_aimd.py    # identidade pitagórica, β², expoentes
python3 ig_starter/simula_cubic.py   # expoente 4/3 do CUBIC
cd enunciado && pdflatex main.tex && pdflatex main.tex
```

Os workflows em `.github/workflows/` testam o `dumbbell.py` e rodam versões curtas de experimentos. Elas não substituem as rodadas descritas acima.

## Licenças

- **Código:** MIT ([`LICENSE`](LICENSE)).
- **Dados e gráficos:** CC BY 4.0 ([`LICENSE-DADOS.md`](LICENSE-DADOS.md)).

As licenças cobrem apenas as contribuições do grupo. O código inicial em `ig_starter/` foi fornecido pela disciplina.
