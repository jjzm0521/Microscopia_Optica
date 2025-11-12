# -*- coding: utf-8 -*-
"""
Script principal para simular la formación de imágenes de una muestra biológica
utilizando un microscopio con contraste de fase (Punto 3).

Autores:
Juan José Zapata Moreno (juazapatamo@unal.edu.co)
Alejandro Anaya (aanayal@unal.edu.co)
Esteban Celis Hincapié (ecelish@unal.edu.co)

Curso: Instrumentos Ópticos
"""

import numpy as np
import matplotlib.pyplot as plt
from src.constants import (
    LONGITUD_ONDA, DISTANCIA_FOCAL_TL, DISTANCIA_FOCAL_MO, APERTURA_NUMERICA_MO,
    N_MALLA, ANCHO_MUESTRA_BIO
)
from src.optical_system import propagar_abcd
from src.phase_contrast import disenar_pupila_contraste_fase, cargar_muestra_biologica

def main():
    """
    Función principal para ejecutar la simulación del Punto 3.
    """
    # Cargar la muestra biológica
    ruta_muestra = 'data/MuestraBio_E01.csv'
    campo_entrada, dx_entrada = cargar_muestra_biologica(ruta_muestra, ANCHO_MUESTRA_BIO, N_MALLA)

    print(f"Muestra biológica cargada. dx_entrada = {dx_entrada:.2e} m")

    # --- Propagación hasta el plano de la pupila (Plano de Fourier) ---
    # Matriz ABCD para la primera parte del sistema 4f (hasta la pupila)
    A1, B1, C1, D1 = 0, DISTANCIA_FOCAL_MO, -1/DISTANCIA_FOCAL_MO, 1

    campo_intermedio, dx_intermedio = propagar_abcd(
        campo_entrada, dx_entrada, LONGITUD_ONDA, A1, B1, C1, D1
    )

    # --- Diseño y aplicación de la pupila de contraste de fase ---
    pupila_contraste = disenar_pupila_contraste_fase(N_MALLA, dx_intermedio, DISTANCIA_FOCAL_MO, APERTURA_NUMERICA_MO)

    campo_con_pupila = campo_intermedio * pupila_contraste

    # --- Propagación desde la pupila hasta el plano imagen ---
    # Matriz ABCD para la segunda parte del sistema 4f
    A2, B2, C2, D2 = 1, DISTANCIA_FOCAL_TL, -1/DISTANCIA_FOCAL_TL, 0

    campo_salida, dx_salida = propagar_abcd(
        campo_con_pupila, dx_intermedio, LONGITUD_ONDA, A2, B2, C2, D2
    )

    print(f"Propagación completada. dx_salida = {dx_salida:.2e} m")

    # --- Visualización de resultados ---
    # Extraer fase y amplitud del campo de entrada original
    fase_original = np.angle(campo_entrada)
    amplitud_original = np.abs(campo_entrada)

    # Calcular la intensidad de la imagen final
    intensidad_final = np.abs(campo_salida)**2

    # Coordenadas para los gráficos
    x_entrada_coords = np.linspace(-ANCHO_MUESTRA_BIO/2, ANCHO_MUESTRA_BIO/2, N_MALLA) * 1e6
    x_salida_coords = np.linspace(-dx_salida*N_MALLA/2, dx_salida*N_MALLA/2, N_MALLA) * 1e6

    # Crear figura para comparar resultados
    fig, axs = plt.subplots(1, 3, figsize=(18, 6))

    # 1. Mapa de Amplitud Original
    im1 = axs[0].imshow(amplitud_original, cmap='gray',
                        extent=[x_entrada_coords.min(), x_entrada_coords.max(), x_entrada_coords.min(), x_entrada_coords.max()])
    axs[0].set_title('Amplitud del Objeto Original')
    axs[0].set_xlabel('Posición (μm)')
    axs[0].set_ylabel('Posición (μm)')
    fig.colorbar(im1, ax=axs[0], orientation='horizontal', pad=0.15)

    # 2. Mapa de Fase Original (referencia)
    im2 = axs[1].imshow(fase_original, cmap='twilight',
                        extent=[x_entrada_coords.min(), x_entrada_coords.max(), x_entrada_coords.min(), x_entrada_coords.max()])
    axs[1].set_title('Fase del Objeto Original (Referencia)')
    axs[1].set_xlabel('Posición (μm)')
    fig.colorbar(im2, ax=axs[1], orientation='horizontal', pad=0.15)

    # 3. Imagen de Intensidad con Contraste de Fase
    im3 = axs[2].imshow(intensidad_final, cmap='gray',
                        extent=[x_salida_coords.min(), x_salida_coords.max(), x_salida_coords.min(), x_salida_coords.max()])
    axs[2].set_title('Imagen de Intensidad (Contraste de Fase)')
    axs[2].set_xlabel('Posición (μm)')
    fig.colorbar(im3, ax=axs[2], orientation='horizontal', pad=0.15)

    plt.suptitle('Resultados de la Simulación de Contraste de Fase (Punto 3)')
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])

    # Guardar la figura
    ruta_guardado = 'data/output/punto3_contraste_fase.png'
    plt.savefig(ruta_guardado, dpi=300)
    print(f"Figura de resultados guardada en: {ruta_guardado}")

    plt.show()

if __name__ == "__main__":
    main()
