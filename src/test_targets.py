# -*- coding: utf-8 -*-
"""
Módulo para generar patrones de prueba estándar para la evaluación de
sistemas ópticos.
"""
import numpy as np

def crear_estrella_siemens(
    N: int,
    num_radios: int,
    radio_max_frac: float = 1.0
) -> np.ndarray:
    """
    Genera una imagen de una estrella de Siemens.

    La estrella de Siemens es un patrón de prueba radial que consiste en una
    serie de "radios" o "cuñas" que se alternan entre alta y baja
    transmitancia, convergiendo en el centro. Es excelente para visualizar
    la resolución de un sistema óptico en todas las orientaciones
    simultáneamente.

    Args:
        N (int): Dimensiones de la imagen de salida (NxN píxeles).
        num_radios (int): Número de radios (cuñas) en la estrella. Se recomienda
                          un número par para tener pares de alta/baja
                          transmitancia.
        radio_max_frac (float): Radio máximo de la estrella como una fracción
                                del semi-ancho de la imagen. Un valor de 1.0
                                hace que la estrella toque los bordes.

    Returns:
        np.ndarray: Matriz compleja NxN que representa el campo de transmitancia
                    del patrón. Los valores son 1.0 (transmitiendo) o 0.0 (opaco).
    """
    if num_radios <= 0:
        raise ValueError("El número de radios debe ser un entero positivo.")

    # Crear una malla de coordenadas cartesianas normalizadas de -1 a 1
    x = np.linspace(-1, 1, N)
    y = np.linspace(-1, 1, N)
    X, Y = np.meshgrid(x, y)

    # Convertir a coordenadas polares
    angulo = np.arctan2(Y, X)
    radio = np.sqrt(X**2 + Y**2)

    # El patrón se genera a partir de una función sinusoidal del ángulo.
    # El número de ciclos completos en 360 grados es num_radios / 2.
    valor_angular = np.cos(angulo * num_radios / 2)

    # Binarizar para obtener bordes nítidos (0 o 1)
    patron = (valor_angular > 0).astype(float)

    # Crear una máscara circular para limitar el tamaño de la estrella
    mascara_radio = radio <= radio_max_frac
    estrella = patron * mascara_radio

    # Retornar como campo complejo (objeto de transmitancia)
    return estrella.astype(complex)
