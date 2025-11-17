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
from numpy.fft import fft2, ifft2, fftshift, ifftshift, fftfreq

# Parámetros del microscopio
LAMBDA = 533e-9
NA = 0.5
MAG = 20
f_TL = 200e-3
f_MO = f_TL / MAG   

ANCHO_MUESTRA = 390e-6  # 390 micras

# Cargar muestra compleja desde CSV
def cargar_muestra(path):
    raw = open(path, 'r').read().replace('i', 'j')
    tokens = raw.replace(',', ' ').split()
    vals = np.array([complex(t) for t in tokens])
    N = int(np.sqrt(len(vals)))
    campo = vals.reshape(N, N)
    dx = ANCHO_MUESTRA / N
    return campo, dx

# Crear grilla de frecuencias
def freq_grid(N, dx):
    f = fftshift(fftfreq(N, dx))
    FX, FY = np.meshgrid(f, f)
    R = np.sqrt(FX**2 + FY**2)
    return FX, FY, R

# Pupilas

# Pupila de fase central
def pupila_central_phase(N, dx, NA, lam, frac=0.06):
    FX, FY, R = freq_grid(N, dx)
    f_cut = NA / lam
    P_amp = (R <= f_cut).astype(float)
    P_phase = np.zeros_like(R)
    P_phase[R <= frac * f_cut] = np.pi/2
    return P_amp * np.exp(1j * P_phase)

# Pupila de fase semiplanar
def pupila_halfplane(N, dx, NA, lam):
    FX, FY, R = freq_grid(N, dx)
    f_cut = NA / lam
    P_amp = (R <= f_cut).astype(float)
    P_phase = np.zeros_like(R)
    P_phase[FX < 0] = np.pi/2
    return P_amp * np.exp(1j * P_phase)

# Simulación FFT
def simular(campo, dx, pupila, f_TL, f_MO):
    N = campo.shape[0]
    F = fft2(campo)
    FP = F * ifftshift(pupila)
    img_field = ifft2(FP)
    dx_img = dx * (f_TL / f_MO)
    return img_field, dx_img

# ===========================================
# =============== MAIN =======================
# ===========================================

def main():
    # Cargar muestra
    campo, dx = cargar_muestra(r"C:\Users\esteb\Downloads\UNIVERSIDAD NACIONAL\UNIVERSIDAD NACIONAL\DÉCIMO SEMESTRE\ÓPTICA\INSTRUMENTOS ÓPTICOS\MuestraBio_E04.csv")
    print("Muestra cargada correctamente.")

    # Pupilas
    pupA = pupila_central_phase(campo.shape[0], dx, NA, LAMBDA)
    pupB = pupila_halfplane(campo.shape[0], dx, NA, LAMBDA)

    # Simulación
    imgA, dx_img = simular(campo, dx, pupA, f_TL, f_MO)
    imgB, _ = simular(campo, dx, pupB, f_TL, f_MO)

    amp = np.abs(campo)
    fase = np.angle(campo)
    intensidad_A = np.abs(imgA)**2
    intensidad_B = np.abs(imgB)**2

    # =====================================================
    #               VISUALIZACIÓN 2×2
    # =====================================================

    N = campo.shape[0]
    x = np.linspace(0, N*dx*1e6, N)  # en micras
    y = np.linspace(0, N*dx*1e6, N)

    plt.figure(figsize=(15, 10))

    # ---------------------------
    # Amplitud original
    # ---------------------------
    ax = plt.subplot(2,2,1)
    plt.imshow(amp, cmap="gray", extent=[x.min(), x.max(), y.max(), y.min()])
    plt.title("Amplitud original", pad=10)
    cbar = plt.colorbar()
    cbar.formatter.set_scientific(False)
    cbar.formatter.set_useOffset(False)
    cbar.update_ticks()
    plt.xlabel("x (µm)")
    plt.ylabel("y (µm)")

    # ---------------------------
    # Fase envuelta
    # ---------------------------
    ax = plt.subplot(2,2,2)
    plt.imshow(fase, cmap="twilight", extent=[x.min(), x.max(), y.max(), y.min()])
    plt.title("Fase envuelta", pad=10)
    cbar = plt.colorbar()
    cbar.formatter.set_scientific(False)
    cbar.formatter.set_useOffset(False)
    cbar.update_ticks()
    plt.xlabel("x (µm)")
    plt.ylabel("y (µm)")

    # ---------------------------
    # Pupila A
    # ---------------------------
    ax = plt.subplot(2,2,3)
    plt.imshow(intensidad_A, cmap="gray", extent=[x.min(), x.max(), y.max(), y.min()])
    plt.title("Imagen Pupila A (central phase)", pad=10)
    cbar = plt.colorbar()
    cbar.formatter.set_scientific(False)
    cbar.formatter.set_useOffset(False)
    cbar.update_ticks()
    plt.xlabel("x (µm)")
    plt.ylabel("y (µm)")

    # ---------------------------
    # Pupila B
    # ---------------------------
    ax = plt.subplot(2,2,4)
    plt.imshow(intensidad_B, cmap="gray", extent=[x.min(), x.max(), y.max(), y.min()])
    plt.title("Imagen Pupila B (half-plane)", pad=10)
    cbar = plt.colorbar()
    cbar.formatter.set_scientific(False)
    cbar.formatter.set_useOffset(False)
    cbar.update_ticks()
    plt.xlabel("x (µm)")
    plt.ylabel("y (µm)")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()




