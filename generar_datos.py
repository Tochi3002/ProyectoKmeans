"""
generar_datos.py
Genera archivos CSV con puntos aleatorios agrupados en "blobs"
(nubes de puntos), tanto en 2D como en 3D.

Uso:
    python generar_datos.py

Esto genera archivos como:
    100000_data_2d.csv   -> dos columnas: x,y
    100000_data_3d.csv   -> tres columnas: x,y,z
"""

from sklearn.datasets import make_blobs
import numpy as np
import os

TAMANIOS = [100_000, 200_000, 300_000, 400_000, 600_000, 800_000, 1_000_000]

# Número de clusters "reales" que tendrán los datos
NUM_CLUSTERS = 8

# Carpeta donde se guardarán los CSV
CARPETA_SALIDA = "data"
os.makedirs(CARPETA_SALIDA, exist_ok=True)


def generar_csv_2d(n_puntos):
    """
    Genera n_puntos en 2D agrupados en NUM_CLUSTERS nubes
    y los guarda como CSV con columnas: x,y
    """
    # make_blobs crea puntos artificialmente agrupados
    # center_box=(0,1) -> los centros de los clusters estarán entre 0 y 1
    # cluster_std=0.04 -> qué tan "apretados" están los puntos alrededor del centro
    puntos, _ = make_blobs(
        n_samples=n_puntos,
        centers=NUM_CLUSTERS,
        n_features=2,          # 2D
        cluster_std=0.04,
        random_state=7,
        center_box=(0, 1.0)
    )

    # Asegurarse de que todos los valores sean positivos
    puntos = np.round(np.abs(puntos), 3)

    # Guardar como CSV sin encabezado (el programa en C espera eso)
    ruta = os.path.join(CARPETA_SALIDA, f"{n_puntos}_data_2d.csv")
    np.savetxt(ruta, puntos, delimiter=",", fmt="%.3f")
    print(f"  ✓ Generado: {ruta}  ({n_puntos:,} puntos, 2D)")


def generar_csv_3d(n_puntos):
    """
    Igual que 2D pero con 3 columnas: x,y,z
    """
    puntos, _ = make_blobs(
        n_samples=n_puntos,
        centers=NUM_CLUSTERS,
        n_features=3,          # 3D
        cluster_std=0.04,
        random_state=7,
        center_box=(0, 1.0)
    )

    puntos = np.round(np.abs(puntos), 3)

    ruta = os.path.join(CARPETA_SALIDA, f"{n_puntos}_data_3d.csv")
    np.savetxt(ruta, puntos, delimiter=",", fmt="%.3f")
    print(f"  ✓ Generado: {ruta}  ({n_puntos:,} puntos, 3D)")

if __name__ == "__main__":
    print("Generando archivos de datos para K-means...\n")

    for n in TAMANIOS:
        generar_csv_2d(n)
        generar_csv_3d(n)

    print(f"\n¡Listo! Todos los CSV están en la carpeta '{CARPETA_SALIDA}/'")
