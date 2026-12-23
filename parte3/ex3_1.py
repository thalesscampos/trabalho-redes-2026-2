#!/usr/bin/env python3
"""Parte 3, item 3.1: confere o exemplo da Secao 3 do enunciado.

Calcula U, I e D_IS para x = (8, 2) e x = (4, 1), com c = 10, usando o
ig_metrics.py, verifica que D_IS = U + I e testa que U(lambda x) = U(x).

Uso (na raiz do projeto): python3 parte3/ex3_1.py
"""

#!/usr/bin/env python3
#!/usr/bin/env python3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ig_starter"))

from ig_metrics import inefficiency, itakura_saito, optimum, unfairness

C = 10
MU = np.ones(2)
TOL = 1e-3
CASOS = [
    ((8, 2), 0.446, 0.0),
    ((4, 1), 0.446, 0.386),
]
LAMBDAS = [0.1, 0.5, 3, 100]


def confere_exemplo(x, u_ref, i_ref):
    u = unfairness(x, MU)
    i = inefficiency(x, MU, C)
    d = itakura_saito(x, optimum(MU, C))
    ok = abs(u - u_ref) < TOL and abs(i - i_ref) < TOL and np.isclose(d, u + i)
    print(f"x={x}: U={u:.4f}  I={i:.4f}  D_IS={d:.4f}  U+I={u + i:.4f}  "
          f"{'OK' if ok else 'FALHOU'}")
    return ok


def confere_escala(x):
    u_base = unfairness(x, MU)
    resultados = []
    for lam in LAMBDAS:
        u = unfairness(lam * np.array(x), MU)
        ok = np.isclose(u, u_base)
        resultados.append(ok)
        print(f"lambda={lam}: U={u:.4f}  {'OK' if ok else 'FALHOU'}")
    return all(resultados)


def main():
    resultados = [confere_exemplo(*caso) for caso in CASOS]
    print()
    resultados.append(confere_escala((8, 2)))
    print()
    print("Tudo OK" if all(resultados) else "Há valores divergentes")


if __name__ == "__main__":
    main()