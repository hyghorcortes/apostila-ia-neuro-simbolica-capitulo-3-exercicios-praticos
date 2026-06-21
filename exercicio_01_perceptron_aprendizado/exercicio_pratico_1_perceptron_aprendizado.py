"""Exercício Prático 1 - Perceptron e atualização de pesos.

Este script demonstra a operação básica de um neurônio artificial:
soma ponderada, viés, função degrau, erro e atualização de pesos.
"""

from __future__ import annotations

from typing import List, Tuple

Amostra = Tuple[str, List[float], int]


AMOSTRAS: List[Amostra] = [
    ("Folha_A", [1.0, 1.0, 0.0, 0.0], 1),
    ("Folha_B", [0.0, 1.0, 0.0, 0.0], 0),
    ("Folha_C", [1.0, 1.0, 1.0, 0.0], 1),
    ("Folha_D", [0.0, 0.0, 0.0, 1.0], 0),
]

ATRIBUTOS = ["MANCHAS", "AMARELAMENTO", "MURCHA", "FUNGO"]


def soma_ponderada(x: List[float], w: List[float], b: float) -> float:
    return sum(xi * wi for xi, wi in zip(x, w)) + b


def funcao_degrau(valor: float) -> int:
    return 1 if valor >= 0 else 0


def atualizar_pesos(
    pesos: List[float],
    vies: float,
    x: List[float],
    erro: int,
    taxa_aprendizado: float,
) -> tuple[List[float], float]:
    novos_pesos = [
        wi + taxa_aprendizado * erro * xi
        for wi, xi in zip(pesos, x)
    ]
    novo_vies = vies + taxa_aprendizado * erro
    return novos_pesos, novo_vies


def main() -> None:
    pesos = [0.20, 0.30, 0.40, -0.20]
    vies = -0.50
    taxa_aprendizado = 0.20

    print("Exercício Prático 1 - Perceptron e atualização de pesos")
    print(f"Atributos: {', '.join(ATRIBUTOS)}")
    print(f"Pesos iniciais: {pesos}")
    print(f"Viés inicial: {vies:.2f}\n")

    for nome, entrada, alvo in AMOSTRAS:
        valor_liquido = soma_ponderada(entrada, pesos, vies)
        saida_prevista = funcao_degrau(valor_liquido)
        erro = alvo - saida_prevista

        print(f"=== {nome} ===")
        print(f"Entrada: {entrada}")
        print(f"Alvo esperado: {alvo}")
        print(f"S = soma(x_i*w_i) + b = {valor_liquido:.3f}")
        print(f"Saída prevista: {saida_prevista}")
        print(f"Erro = alvo - previsto = {erro}")

        pesos, vies = atualizar_pesos(
            pesos,
            vies,
            entrada,
            erro,
            taxa_aprendizado,
        )

        print(f"Pesos após atualização: {[round(p, 3) for p in pesos]}")
        print(f"Viés após atualização: {vies:.3f}\n")


if __name__ == "__main__":
    main()
