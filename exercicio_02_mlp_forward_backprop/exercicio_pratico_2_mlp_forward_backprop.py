"""Exercício Prático 2 - MLP com forward pass e backpropagation simplificado.

A rede possui duas entradas, dois neurônios ocultos e uma saída.
O objetivo é observar numericamente como o erro altera os pesos.
"""

from __future__ import annotations

import math
from typing import List


def sigmoid(valor: float) -> float:
    return 1.0 / (1.0 + math.exp(-valor))


def derivada_sigmoid(saida: float) -> float:
    return saida * (1.0 - saida)


def produto_escalar(a: List[float], b: List[float]) -> float:
    return sum(ai * bi for ai, bi in zip(a, b))


def forward(
    x: List[float],
    pesos_ocultos: List[List[float]],
    bias_ocultos: List[float],
    pesos_saida: List[float],
    bias_saida: float,
) -> tuple[List[float], float]:
    saidas_ocultas = []

    for pesos_neuronio, bias_neuronio in zip(pesos_ocultos, bias_ocultos):
        valor = produto_escalar(x, pesos_neuronio) + bias_neuronio
        saidas_ocultas.append(sigmoid(valor))

    valor_saida = produto_escalar(saidas_ocultas, pesos_saida) + bias_saida
    saida_final = sigmoid(valor_saida)

    return saidas_ocultas, saida_final


def erro_quadratico(alvo: float, previsto: float) -> float:
    return 0.5 * (alvo - previsto) ** 2


def main() -> None:
    x = [0.8, 0.4]
    alvo = 1.0
    taxa_aprendizado = 0.5

    pesos_ocultos = [
        [0.30, -0.20],
        [0.10, 0.40],
    ]
    bias_ocultos = [0.00, 0.10]

    pesos_saida = [0.20, -0.30]
    bias_saida = 0.05

    print("Exercício Prático 2 - MLP, erro e backpropagation simplificado")
    print(f"Entrada: {x}")
    print(f"Alvo esperado: {alvo}\n")

    saidas_ocultas, saida_final = forward(
        x,
        pesos_ocultos,
        bias_ocultos,
        pesos_saida,
        bias_saida,
    )

    print("=== Antes da atualização ===")
    print(f"Saídas da camada oculta: {[round(v, 4) for v in saidas_ocultas]}")
    print(f"Saída final: {saida_final:.4f}")
    print(f"Erro quadrático: {erro_quadratico(alvo, saida_final):.6f}\n")

    # Delta da camada de saída.
    # A derivada considera E = 0.5*(alvo-previsto)^2.
    delta_saida = (saida_final - alvo) * derivada_sigmoid(saida_final)

    # Deltas da camada oculta.
    deltas_ocultos = [
        delta_saida * peso_saida * derivada_sigmoid(saida_oculta)
        for peso_saida, saida_oculta in zip(pesos_saida, saidas_ocultas)
    ]

    # Atualização dos pesos entre camada oculta e saída.
    for i in range(len(pesos_saida)):
        gradiente = delta_saida * saidas_ocultas[i]
        pesos_saida[i] -= taxa_aprendizado * gradiente

    bias_saida -= taxa_aprendizado * delta_saida

    # Atualização dos pesos entre entrada e camada oculta.
    for j, delta_oculto in enumerate(deltas_ocultos):
        for i in range(len(x)):
            gradiente = delta_oculto * x[i]
            pesos_ocultos[j][i] -= taxa_aprendizado * gradiente
        bias_ocultos[j] -= taxa_aprendizado * delta_oculto

    novas_saidas_ocultas, nova_saida_final = forward(
        x,
        pesos_ocultos,
        bias_ocultos,
        pesos_saida,
        bias_saida,
    )

    print("=== Depois de uma atualização ===")
    print(f"Novas saídas ocultas: {[round(v, 4) for v in novas_saidas_ocultas]}")
    print(f"Nova saída final: {nova_saida_final:.4f}")
    print(f"Novo erro quadrático: {erro_quadratico(alvo, nova_saida_final):.6f}")
    print("\nInterpretação: a atualização moveu a saída da rede em direção ao alvo.")


if __name__ == "__main__":
    main()
