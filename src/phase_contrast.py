# -*- coding: utf-8 -*-
"""
Funciones para el diseño de la pupila de contraste de fase y la carga de
la muestra biológica para el Punto 3.

Autores:
Juan José Zapata Moreno (juazapatamo@unal.edu.co)
Alejandro Anaya (aanayal@unal.edu.co)
Esteban Celis Hincapié (ecelish@unal.edu.co)

Curso: Instrumentos Ópticos
"""

import numpy as np
import os

def disenar_pupila_contraste_fase(N_MALLA, dx, f_mo, na_mo, phase_shift=np.pi/2, annulus_width_fraction=0.1):
    """
    Diseña una función de pupila para contraste de fase tipo Zernike.

    Esta pupila consiste en una apertura circular (limitada por la NA del objetivo)
    y un pequeño disco en el centro que introduce un desfase.

    Args:
        N_MALLA (int): Número de puntos de la malla.
        dx (float): Tamaño del píxel en el plano de la pupila (m).
        f_mo (float): Distancia focal del objetivo (m).
        na_mo (float): Apertura numérica del objetivo.
        phase_shift (float): Desfase a introducir en el centro (default: pi/2 para contraste de fase positivo).
        annulus_width_fraction (float): Fracción del radio de la pupila que ocupará el disco de fase.

    Returns:
        np.ndarray: Matriz compleja NxN que representa la función de la pupila.
    """
    # Coordenadas en el plano de la pupila
    x = (np.arange(N_MALLA) - N_MALLA // 2) * dx
    X, Y = np.meshgrid(x, x)
    R = np.sqrt(X**2 + Y**2)

    # Radio de la pupila física, determinado por la NA del objetivo
    pupil_radius = f_mo * na_mo

    # Crear la apertura circular (transmisión 1 dentro del radio, 0 fuera)
    pupila = np.zeros((N_MALLA, N_MALLA), dtype=np.complex128)
    pupila[R <= pupil_radius] = 1.0

    # Definir el radio del disco de fase central
    annulus_radius = pupil_radius * annulus_width_fraction

    # Aplicar el desfase al disco central
    # Esto afecta a las bajas frecuencias (luz no difractada)
    pupila[R <= annulus_radius] *= np.exp(1j * phase_shift)

    print(f"Pupila de contraste de fase creada. Radio total: {pupil_radius:.2e} m, Radio del disco de fase: {annulus_radius:.2e} m")

    return pupila

def cargar_muestra_biologica(ruta_archivo, tamano_fisico, N_MALLA):
    """
    Carga una muestra biológica desde un archivo CSV o crea una de ejemplo si no existe.

    Args:
        ruta_archivo (str): Ruta al archivo CSV.
        tamano_fisico (float): Ancho físico de la muestra (m).
        N_MALLA (int): Número de puntos de la malla.

    Returns:
        tuple (np.ndarray, float): Campo complejo de la muestra y tamaño de píxel.
    """
    dx = tamano_fisico / N_MALLA

    if not os.path.exists(ruta_archivo):
        print(f"Advertencia: No se encontró el archivo '{ruta_archivo}'. Creando una muestra de prueba.")
        # Crear una muestra de prueba: un objeto de fase pura
        x = np.linspace(-tamano_fisico / 2, tamano_fisico / 2, N_MALLA)
        X, Y = np.meshgrid(x, x)

        # Simular una célula como un objeto de fase esférico
        radius = tamano_fisico / 4
        phase = np.zeros((N_MALLA, N_MALLA))
        mask = X**2 + Y**2 < radius**2
        phase[mask] = 0.5 * np.pi * (1 - (X[mask]**2 + Y[mask]**2) / radius**2)

        # Objeto de fase pura: amplitud constante, fase variable
        campo_complejo = 1.0 * np.exp(1j * phase)
        return campo_complejo, dx

    # Cargar desde CSV (asumiendo formato real,imag)
    try:
        data = np.loadtxt(ruta_archivo, delimiter=',', dtype=str)
        # Convertir a complejo, manejando el formato 'a+bj'
        data_complex = np.array([np.complex(d.replace('i', 'j')) for d in data.flatten()]).reshape((N_MALLA, N_MALLA))
        return data_complex, dx
    except Exception as e:
        print(f"Error al leer el archivo CSV '{ruta_archivo}': {e}")
        print("Creando muestra de prueba en su lugar.")
        # Fallback a la muestra de prueba
        x = np.linspace(-tamano_fisico / 2, tamano_fisico / 2, N_MALLA)
        X, Y = np.meshgrid(x, x)
        radius = tamano_fisico / 4
        phase = np.zeros((N_MALLA, N_MALLA))
        mask = X**2 + Y**2 < radius**2
        phase[mask] = 0.5 * np.pi * (1 - (X[mask]**2 + Y[mask]**2) / radius**2)
        campo_complejo = 1.0 * np.exp(1j * phase)
        return campo_complejo, dx
