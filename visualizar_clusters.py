"""
visualizar_clusters.py
======================
Visualiza el CSV de salida de K-means (los puntos con su cluster asignado).
Funciona tanto para 2D como 3D (lo detecta automáticamente).

Uso:
    python visualizar_clusters.py resultados_paralelo.csv
"""

import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D   # necesario para plots 3D
import sys

if len(sys.argv) < 2:
    print("Uso: python visualizar_clusters.py <archivo_salida.csv>")
    sys.exit(1)

archivo = sys.argv[1]

# Leer el CSV de salida del K-means
df = pd.read_csv(archivo)

print(f"Cargados {len(df):,} puntos")
print(f"Columnas: {list(df.columns)}")
print(f"Clusters encontrados: {sorted(df['cluster'].unique())}")

# Paleta de colores para los clusters
COLORES = ["red", "blue", "orange", "black",
           "purple", "pink", "brown", "gray",
           "green", "cyan"]

# ============================================================
# Detectar si es 2D o 3D por las columnas del CSV
# ============================================================
es_3d = "z" in df.columns

if es_3d:
    # --- VISUALIZACIÓN 3D ---
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')

    for cluster_id in sorted(df["cluster"].unique()):
        pts = df[df["cluster"] == cluster_id]
        # Graficamos un subconjunto para que no tarde demasiado
        pts_muestra = pts.sample(min(5000, len(pts)), random_state=42)
        ax.scatter(
            pts_muestra["x"], pts_muestra["y"], pts_muestra["z"],
            s=2,
            color=COLORES[cluster_id % len(COLORES)],
            alpha=0.3,
            label=f"Cluster {cluster_id} ({len(pts):,} pts)"
        )

    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    ax.set_title(f"K-means 3D — {len(df):,} puntos", fontsize=14)
    ax.legend(fontsize=8, loc="upper left")

else:
    # --- VISUALIZACIÓN 2D ---
    fig, ax = plt.subplots(figsize=(10, 8))

    for cluster_id in sorted(df["cluster"].unique()):
        pts = df[df["cluster"] == cluster_id]
        pts_muestra = pts.sample(min(5000, len(pts)), random_state=42)
        ax.scatter(
            pts_muestra["x"], pts_muestra["y"],
            s=2,
            color=COLORES[cluster_id % len(COLORES)],
            alpha=0.3,
            label=f"Cluster {cluster_id} ({len(pts):,} pts)"
        )

    ax.set_xlabel("X"); ax.set_ylabel("Y")
    ax.set_title(f"K-means 2D — {len(df):,} puntos", fontsize=14)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("clusters_visualizacion.png", dpi=150)
print("Gráfica guardada: clusters_visualizacion.png")
plt.show()
