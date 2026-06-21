"""Exercício Prático 4 - RNN e LSTM com memória temporal.

O script usa uma sequência curta de medições normalizadas para mostrar como
um estado interno pode carregar informação dos instantes anteriores.
"""

from __future__ import annotations

import math
from typing import List


SEQUENCIA_SENSOR = [0.10, 0.20, 0.80, 0.90, 0.30]


def sigmoid(valor: float) -> float:
    return 1.0 / (1.0 + math.exp(-valor))


def rnn_simples(sequencia: List[float]) -> List[float]:
    estados: List[float] = []
    h = 0.0

    wx = 1.20
    wh = 0.70
    b = -0.20

    for x in sequencia:
        h = math.tanh(wx * x + wh * h + b)
        estados.append(h)

    return estados


def lstm_simplificada(sequencia: List[float]) -> list[dict[str, float]]:
    registros: list[dict[str, float]] = []

    h = 0.0
    c = 0.0

    for x in sequencia:
        # Portas escalares apenas para fins didáticos.
        f = sigmoid(1.0 * x + 0.5 * h + 0.2)   # esquecimento
        i = sigmoid(1.2 * x + 0.4 * h - 0.1)   # entrada
        o = sigmoid(0.8 * x + 0.3 * h)         # saída
        g = math.tanh(1.5 * x + 0.2 * h)       # conteúdo candidato

        c = f * c + i * g
        h = o * math.tanh(c)

        registros.append(
            {
                "x": x,
                "f": f,
                "i": i,
                "o": o,
                "g": g,
                "c": c,
                "h": h,
            }
        )

    return registros


def main() -> None:
    print("Exercício Prático 4 - RNN e LSTM com memória temporal")
    print(f"Sequência de entrada: {SEQUENCIA_SENSOR}\n")

    estados_rnn = rnn_simples(SEQUENCIA_SENSOR)

    print("=== RNN simples ===")
    for t, (x, h) in enumerate(zip(SEQUENCIA_SENSOR, estados_rnn), start=1):
        print(f"t={t}: x={x:.2f} -> h={h:.4f}")

    print("\n=== LSTM simplificada ===")
    registros_lstm = lstm_simplificada(SEQUENCIA_SENSOR)
    for t, registro in enumerate(registros_lstm, start=1):
        print(
            "t={}: x={:.2f}, f={:.3f}, i={:.3f}, o={:.3f}, c={:.4f}, h={:.4f}".format(
                t,
                registro["x"],
                registro["f"],
                registro["i"],
                registro["o"],
                registro["c"],
                registro["h"],
            )
        )

    print(
        "\nInterpretação: a RNN guarda informação no estado h; "
        "a LSTM separa memória c e saída h usando portas."
    )


if __name__ == "__main__":
    main()
