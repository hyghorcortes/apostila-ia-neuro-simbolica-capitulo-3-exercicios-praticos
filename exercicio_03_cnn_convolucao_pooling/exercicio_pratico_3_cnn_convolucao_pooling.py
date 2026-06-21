"""Exercício Prático 3 - Convolução 2D, ReLU e max pooling.

Este exemplo mostra as operações fundamentais de uma CNN sem usar bibliotecas externas.
"""

from __future__ import annotations

from typing import List

Matriz = List[List[float]]


IMAGEM: Matriz = [
    [0, 0, 1, 1, 1],
    [0, 0, 1, 1, 1],
    [0, 0, 1, 1, 1],
    [0, 0, 1, 1, 1],
    [0, 0, 1, 1, 1],
]

FILTRO_BORDA_VERTICAL: Matriz = [
    [-1, 0, 1],
    [-1, 0, 1],
    [-1, 0, 1],
]


def imprimir_matriz(titulo: str, matriz: Matriz) -> None:
    print(titulo)
    for linha in matriz:
        print("  " + " ".join(f"{valor:6.2f}" for valor in linha))
    print()


def convolucao_valida(imagem: Matriz, filtro: Matriz) -> Matriz:
    altura_saida = len(imagem) - len(filtro) + 1
    largura_saida = len(imagem[0]) - len(filtro[0]) + 1
    saida: Matriz = []

    for i in range(altura_saida):
        linha_saida = []
        for j in range(largura_saida):
            soma = 0.0
            for fi in range(len(filtro)):
                for fj in range(len(filtro[0])):
                    soma += imagem[i + fi][j + fj] * filtro[fi][fj]
            linha_saida.append(soma)
        saida.append(linha_saida)

    return saida


def relu(matriz: Matriz) -> Matriz:
    return [[max(0.0, valor) for valor in linha] for linha in matriz]


def max_pooling_2x2(matriz: Matriz, passo: int = 1) -> Matriz:
    saida: Matriz = []

    for i in range(0, len(matriz) - 1, passo):
        linha_saida = []
        for j in range(0, len(matriz[0]) - 1, passo):
            janela = [
                matriz[i][j],
                matriz[i][j + 1],
                matriz[i + 1][j],
                matriz[i + 1][j + 1],
            ]
            linha_saida.append(max(janela))
        saida.append(linha_saida)

    return saida


def main() -> None:
    print("Exercício Prático 3 - CNN: convolução, ReLU e max pooling\n")

    mapa_convolucional = convolucao_valida(IMAGEM, FILTRO_BORDA_VERTICAL)
    mapa_relu = relu(mapa_convolucional)
    mapa_pooling = max_pooling_2x2(mapa_relu, passo=1)

    imprimir_matriz("Imagem de entrada:", IMAGEM)
    imprimir_matriz("Filtro de borda vertical:", FILTRO_BORDA_VERTICAL)
    imprimir_matriz("Mapa após convolução válida:", mapa_convolucional)
    imprimir_matriz("Mapa após ReLU:", mapa_relu)
    imprimir_matriz("Saída após max pooling 2x2:", mapa_pooling)

    print("Interpretação: valores altos indicam regiões onde o filtro encontrou o padrão de borda.")


if __name__ == "__main__":
    main()
