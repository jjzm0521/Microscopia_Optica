# -*- coding: utf-8 -*-
"""
Módulo para la simulación de la propagación de campos ópticos a través
de sistemas descritos por matrices ABCD.
"""
import numpy as np

def propagar_abcd(
    campo_entrada: np.ndarray,
    dx_entrada: float,
    longitud_onda: float,
    A: float, B: float, C: float, D: float
) -> tuple:
    """
    Propaga un campo óptico 2D usando la matriz ABCD y la formulación FFT
    de la integral de Collins.

    Esta implementación es adecuada para sistemas ópticos paraxiales y se basa
    en la transformada de Fourier para modelar la difracción.

    Args:
        campo_entrada (np.ndarray): Matriz compleja NxN que representa el campo
                                    en el plano de entrada.
        dx_entrada (float): Tamaño del píxel (muestreo espacial) en el plano
                            de entrada (m).
        longitud_onda (float): Longitud de onda de la luz (m).
        A, B, C, D (float): Elementos de la matriz de transferencia ABCD del
                            sistema óptico.

    Returns:
        tuple[np.ndarray, float]: Una tupla conteniendo:
            - campo_salida (np.ndarray): Campo complejo propagado en el plano de salida.
            - dx_salida (float): Tamaño del píxel en el plano de salida (m).

    Notas:
        - El caso B=0 corresponde a un sistema de imagen perfecto (sin difracción),
          donde la propagación no se calcula y se retorna el campo original con
          una advertencia.
        - La magnificación del sistema está dada por M = A. El tamaño de la malla
          de salida es el mismo que el de entrada, pero la escala espacial (dx) cambia.
    """
    if not isinstance(campo_entrada, np.ndarray):
        raise TypeError("El campo de entrada debe ser un array de NumPy.")
    if campo_entrada.ndim != 2 or campo_entrada.shape[0] != campo_entrada.shape[1]:
        raise ValueError("El campo de entrada debe ser una matriz 2D cuadrada.")
    if B == 0:
        print("Advertencia: B=0 (sistema de imagen). "
              "Retornando campo original sin propagación difractiva.")
        # La magnificación es A en este caso.
        return campo_entrada, dx_entrada * A

    N = campo_entrada.shape[0]
    k = 2 * np.pi / longitud_onda

    # Coordenadas en el plano de entrada
    x_entrada = (np.arange(N) - N // 2) * dx_entrada
    X_in, Y_in = np.meshgrid(x_entrada, x_entrada)

    # Fase cuadrática de entrada
    fase_entrada = np.exp(1j * k / (2 * B) * A * (X_in**2 + Y_in**2))
    campo_modificado = campo_entrada * fase_entrada

    # Propagación al plano de Fourier (FFT)
    campo_fft = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(campo_modificado)))

    # Coordenadas en el plano de salida
    dx_salida = longitud_onda * abs(B) / (N * dx_entrada)
    x_salida = (np.arange(N) - N // 2) * dx_salida
    X_out, Y_out = np.meshgrid(x_salida, x_salida)

    # Fase cuadrática de salida
    fase_salida = np.exp(1j * k / (2 * B) * D * (X_out**2 + Y_out**2))

    # Factor de escala complejo
    factor_escala = 1 / (1j * longitud_onda * B)

    # Campo final en el plano de salida
    campo_salida = factor_escala * campo_fft * fase_salida * (dx_entrada**2)

    return campo_salida, dx_salida

def crear_pupila_circular(N: int, dx_pupila: float, radio_pupila: float) -> np.ndarray:
    """
    Genera una función de pupila circular binaria (abierta o cerrada).

    Args:
        N (int): Número de puntos de la malla (NxN).
        dx_pupila (float): Tamaño del píxel en el plano de la pupila (m).
        radio_pupila (float): Radio físico de la apertura circular (m).

    Returns:
        np.ndarray: Matriz compleja NxN que representa la pupila.
                    (1.0 dentro del radio, 0.0 fuera).
    """
    x = (np.arange(N) - N // 2) * dx_pupila
    X, Y = np.meshgrid(x, x)
    R = np.sqrt(X**2 + Y**2)

    pupila = np.zeros((N, N), dtype=complex)
    pupila[R <= radio_pupila] = 1.0 + 0.0j

    return pupila
