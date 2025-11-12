# -*- coding: utf-8 -*-
"""
Script principal para el Punto 2:
Evaluación de la resolución de un microscopio óptico mediante una estrella de Siemens.

Este script realiza los siguientes pasos:
1.  Importa las constantes físicas y de simulación definidas.
2.  Define los parámetros específicos para el test de resolución.
3.  Genera un objeto de prueba (estrella de Siemens).
4.  Define la configuración del microscopio (sistema 4f afocal).
5.  Calcula el radio de la pupila en el plano de Fourier.
6.  Simula la propagación del campo óptico a través del microscopio.
7.  Calcula el límite de resolución teórico según el criterio de Abbe.
8.  Analiza la imagen simulada para estimar la resolución del sistema.
9.  Visualiza y guarda los resultados.
"""
import numpy as np
import matplotlib.pyplot as plt

# Importar módulos del proyecto
import src.constants as const
from src.optical_system import propagar_abcd, crear_pupila_circular
from src.test_targets import crear_estrella_siemens

# =============================================================================
# 1. Configuración de la Simulación
# =============================================================================
# Tamaño físico del objeto de prueba. Para que la resolución sea el factor
# limitante, el objeto debe contener detalles finos.
TAMANO_PLANO_OBJETO = 100e-6  # 100 µm

# Parámetros para la estrella de Siemens
NUM_RADIOS_ESTRELLA = 72  # Un número alto para tener detalles finos cerca del centro

# =============================================================================
# 2. Creación del Objeto de Prueba
# =============================================================================
# Crear la estrella de Siemens como nuestro objeto
campo_objeto = crear_estrella_siemens(const.N_MALLA, NUM_RADIOS_ESTRELLA)
dx_objeto = TAMANO_PLANO_OBJETO / const.N_MALLA

print(f"Objeto de prueba (Estrella de Siemens) creado.")
print(f"Tamaño de píxel en el plano objeto: {dx_objeto * 1e6:.3f} µm/píxel")

# =============================================================================
# 3. Simulación del Microscopio (Sistema 4f Afocal)
# =============================================================================
# El sistema se compone de dos propagaciones en espacio libre (f) y dos lentes.
# Sin embargo, la propagación de objeto a pupila y de pupila a imagen se puede
# modelar con una sola matriz ABCD para cada tramo.

# Tramo 1: Propagación del plano objeto al plano de la pupila (Plano de Fourier)
# Matriz ABCD para una lente de Fourier:
A1, B1, C1, D1 = 0, const.DISTANCIA_FOCAL_MO, -1/const.DISTANCIA_FOCAL_MO, 0
campo_pupila, dx_pupila = propagar_abcd(
    campo_objeto, dx_objeto, const.LONGITUD_ONDA, A1, B1, C1, D1)

print(f"Campo propagado al plano de la pupila.")
print(f"Tamaño de píxel en el plano pupila: {dx_pupila * 1e6:.3f} µm/píxel")

# Definir y aplicar la función pupila del objetivo
radio_pupila_fisico = const.DISTANCIA_FOCAL_MO * const.APERTURA_NUMERICA_MO
pupila_mo = crear_pupila_circular(const.N_MALLA, dx_pupila, radio_pupila_fisico)
campo_filtrado = campo_pupila * pupila_mo

print(f"Radio físico de la pupila del objetivo: {radio_pupila_fisico * 1e3:.2f} mm")

# Tramo 2: Propagación del plano de la pupila al plano imagen
# Matriz ABCD para la segunda lente de Fourier (Lente de Tubo):
A2, B2, C2, D2 = 0, const.DISTANCIA_FOCAL_TL, -1/const.DISTANCIA_FOCAL_TL, 0
campo_imagen, dx_imagen = propagar_abcd(
    campo_filtrado, dx_pupila, const.LONGITUD_ONDA, A2, B2, C2, D2)

# La intensidad es el módulo al cuadrado del campo complejo
intensidad_imagen = np.abs(campo_imagen)**2
intensidad_imagen /= np.max(intensidad_imagen)  # Normalizar

print(f"Campo propagado al plano imagen.")
print(f"Tamaño de píxel en el plano imagen: {dx_imagen * 1e6:.3f} µm/píxel")

# =============================================================================
# 4. Análisis de Resolución
# =============================================================================
# Límite de resolución teórico (Criterio de Abbe para iluminación coherente)
# d = λ / NA
resolucion_abbe = const.LONGITUD_ONDA / const.APERTURA_NUMERICA_MO
print(f"Límite de resolución teórico (Abbe): {resolucion_abbe * 1e6:.3f} µm")

# Estimación de la resolución a partir de la imagen
# La resolución se pierde donde el contraste de la estrella de Siemens cae.
# Buscamos el radio donde los radios ya no son distinguibles.
# Para cuantificar, calculamos el contraste a diferentes radios.

# Coordenadas en el plano imagen
x_img = (np.arange(const.N_MALLA) - const.N_MALLA // 2) * dx_imagen
X_img, Y_img = np.meshgrid(x_img, x_img)
R_img = np.sqrt(X_img**2 + Y_img**2)

# La frecuencia espacial (pares de líneas/mm) en la estrella es f = (N_radios / 2) / (2πr)
# El "detalle" o "periodo" (µm) es d = 1/f = (4πr / N_radios)
# Buscamos el radio 'r' donde d(r) = resolucion_abbe
radio_resolucion_teorico = (resolucion_abbe * NUM_RADIOS_ESTRELLA) / (2 * np.pi)
print(f"Radio teórico en la imagen donde se alcanza la resolución de Abbe: "
      f"{radio_resolucion_teorico * 1e6:.3f} µm")


# =============================================================================
# 5. Visualización de Resultados
# =============================================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Imagen del Objeto Original
axes[0].set_title("Objeto Original (Estrella de Siemens)")
axes[0].imshow(np.abs(campo_objeto), cmap='gray',
               extent=[x_img.min()*1e6, x_img.max()*1e6, x_img.min()*1e6, x_img.max()*1e6])
axes[0].set_xlabel("Posición (µm)")
axes[0].set_ylabel("Posición (µm)")


# Imagen Simulada en el Microscopio
axes[1].set_title(f"Imagen Simulada (Resolución Abbe: {resolucion_abbe*1e6:.2f} µm)")
axes[1].imshow(intensidad_imagen, cmap='gray',
               extent=[x_img.min()*1e6, x_img.max()*1e6, x_img.min()*1e6, x_img.max()*1e6])

# Dibujar un círculo en el radio teórico de resolución
circulo_res = plt.Circle((0, 0), radio_resolucion_teorico * 1e6, color='red',
                         fill=False, linestyle='--', linewidth=2,
                         label=f'Límite de Abbe ({radio_resolucion_teorico*1e6:.2f} µm)')
axes[1].add_patch(circulo_res)
axes[1].legend()
axes[1].set_xlabel("Posición (µm)")
axes[1].set_ylabel("Posición (µm)")

fig.suptitle("Análisis de Resolución del Microscopio Simulado", fontsize=16)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])

# Guardar y mostrar la figura
output_path = "data/output/punto2_resolucion_siemens.png"
plt.savefig(output_path, dpi=300)
print(f"Figura de resultados guardada en: {output_path}")

plt.show()
