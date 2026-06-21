"""Exercício Prático 5 - Autoencoder e atenção simplificada.

Este script combina duas ideias fundamentais:
1) autoencoder: comprimir e reconstruir uma entrada;
2) atenção: calcular a importância relativa de elementos de uma sequência.
"""

from __future__ import annotations

import math
from typing import List

Vetor = List[float]
Matriz = List[List[float]]


def multiplicar_matriz_vetor(matriz: Matriz, vetor: Vetor) -> Vetor:
    return [sum(peso * valor for peso, valor in zip(linha, vetor)) for linha in matriz]


def mse(original: Vetor, reconstruido: Vetor) -> float:
    return sum((a - b) ** 2 for a, b in zip(original, reconstruido)) / len(original)


def produto_escalar(a: Vetor, b: Vetor) -> float:
    return sum(ai * bi for ai, bi in zip(a, b))


def softmax(valores: Vetor) -> Vetor:
    maior = max(valores)
    exp_valores = [math.exp(v - maior) for v in valores]
    soma = sum(exp_valores)
    return [v / soma for v in exp_valores]


def combinar_vetores(pesos: Vetor, vetores: Matriz) -> Vetor:
    dimensao = len(vetores[0])
    saida = [0.0] * dimensao

    for peso, vetor in zip(pesos, vetores):
        for i in range(dimensao):
            saida[i] += peso * vetor[i]

    return saida


def exemplo_autoencoder() -> None:
    entrada = [1.0, 0.8, 0.0, 0.0]

    encoder = [
        [0.7, 0.6, 0.1, 0.0],
        [0.0, 0.1, 0.6, 0.7],
    ]

    decoder = [
        [0.8, 0.1],
        [0.6, 0.1],
        [0.1, 0.6],
        [0.0, 0.8],
    ]

    codigo = multiplicar_matriz_vetor(encoder, entrada)
    reconstruido = multiplicar_matriz_vetor(decoder, codigo)
    erro = mse(entrada, reconstruido)

    print("=== Autoencoder simplificado ===")
    print(f"Entrada original: {[round(v, 3) for v in entrada]}")
    print(f"Código latente: {[round(v, 3) for v in codigo]}")
    print(f"Reconstrução: {[round(v, 3) for v in reconstruido]}")
    print(f"Erro quadrático médio: {erro:.6f}")

    if erro > 0.10:
        print("Interpretação: erro alto; a entrada pode ser incomum para o autoencoder.\n")
    else:
        print("Interpretação: erro baixo; a reconstrução foi próxima da entrada.\n")


def exemplo_atencao() -> None:
    tokens = ["sensor_normal", "sensor_alerta", "acao_inspecao"]

    consultas = [
        [0.2, 0.1],
        [0.9, 0.8],
        [0.4, 0.7],
    ]

    chaves = [
        [0.1, 0.2],
        [0.8, 0.9],
        [0.5, 0.6],
    ]

    valores = [
        [1.0, 0.0],
        [0.0, 1.0],
        [0.6, 0.6],
    ]

    indice_consulta = 1
    consulta = consultas[indice_consulta]
    escala = math.sqrt(len(consulta))

    pontuacoes = [
        produto_escalar(consulta, chave) / escala
        for chave in chaves
    ]

    pesos_atencao = softmax(pontuacoes)
    saida_contextual = combinar_vetores(pesos_atencao, valores)

    print("=== Atenção por produto escalar ===")
    print(f"Token consultante: {tokens[indice_consulta]}")

    for token, pontuacao, peso in zip(tokens, pontuacoes, pesos_atencao):
        print(f"{token}: pontuação={pontuacao:.4f}, peso de atenção={peso:.4f}")

    print(f"Saída contextual: {[round(v, 4) for v in saida_contextual]}")
    print("Interpretação: o maior peso indica qual token foi considerado mais relevante.")


def main() -> None:
    print("Exercício Prático 5 - Autoencoder e atenção simplificada\n")
    exemplo_autoencoder()
    exemplo_atencao()


if __name__ == "__main__":
    main()
