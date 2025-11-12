# -*- coding: utf-8 -*-
"""
Módulo para almacenar las constantes físicas y de simulación del proyecto de
microscopía óptica.
"""

# =============================================================================
# Constantes Físicas y Ópticas
# =============================================================================

LONGITUD_ONDA = 533e-9  # Longitud de onda de la iluminación (λ = 533 nm)

# Parámetros del Microscopio
DISTANCIA_FOCAL_TL = 200e-3  # Distancia focal de la lente de tubo (TL) en metros
# La distancia focal del objetivo (MO) se calcula a partir de la magnificación nominal (20x)
# y la distancia focal de la lente de tubo: f_MO = f_TL / Magnificación
DISTANCIA_FOCAL_MO = DISTANCIA_FOCAL_TL / 20.0
APERTURA_NUMERICA_MO = 0.5  # Apertura numérica del objetivo (MO)

# =============================================================================
# Parámetros de la Cámara (Sensor)
# =============================================================================

# Características del sensor Alvium 1800 U-811m
CAM_PIXELES_X = 2848  # Número de píxeles en la dimensión X
CAM_PIXELES_Y = 2848  # Número de píxeles en la dimensión Y
TAMANO_PIXEL_CAM = 2.74e-6  # Lado de un píxel del sensor en metros (2.74 μm)

# =============================================================================
# Parámetros de la Simulación
# =============================================================================

# Número de puntos de la malla para las simulaciones FFT.
# Un número mayor ofrece mayor precisión a costa de mayor tiempo de cálculo.
# Debe ser una potencia de 2 para optimizar el rendimiento de la FFT.
N_MALLA = 1024

# Ancho físico de la muestra biológica (Punto 3)
ANCHO_MUESTRA_BIO = 390e-6  # 390 μm
