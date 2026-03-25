"""
graficar_speedup.py

Lee el CSV de resultados generado por experimentos.sh
y produce las gráficas que pide el proyecto:
  1. Speedup vs Número de puntos (para cada configuración de hilos)
  2. Tiempo serial vs paralelo

Uso:
    python graficar_speedup.py

"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import os

df_raw = pd.read_csv("resultados/tiempos.csv")

# Promediar las 10 repeticiones por configuración
df = (df_raw
      .groupby(["dims", "puntos", "hilos"])
      .agg(
          tiempo_serial   = ("tiempo_serial",   "mean"),
          tiempo_paralelo = ("tiempo_paralelo", "mean"),
          speedup         = ("speedup",         "mean")
      )
      .reset_index())

print("Resumen de experimentos:")
print(df.to_string(index=False))

os.makedirs("resultados/graficas", exist_ok=True)

# GRÁFICA 1: SPEEDUP vs NÚMERO DE PUNTOS
# Una línea por cada configuración de hilos
for dim in [2, 3]:
    fig, ax = plt.subplots(figsize=(10, 6))

    df_dim = df[df["dims"] == dim]
    hilos_unicos = sorted(df_dim["hilos"].unique())

    # Paleta de colores para cada configuración de hilos
    colores = cm.tab10(np.linspace(0, 0.8, len(hilos_unicos)))

    for i, t in enumerate(hilos_unicos):
        df_t = df_dim[df_dim["hilos"] == t].sort_values("puntos")

        ax.plot(
            df_t["puntos"] / 1_000_000,   # convertir a millones para legibilidad
            df_t["speedup"],
            marker="o",
            linewidth=2,
            color=colores[i],
            label=f"{t} hilos"
        )

        # Etiquetar el valor de speedup en el último punto
        ultimo = df_t.iloc[-1]
        ax.annotate(
            f"{ultimo['speedup']:.2f}x",
            xy=(ultimo["puntos"] / 1_000_000, ultimo["speedup"]),
            textcoords="offset points",
            xytext=(5, 3),
            fontsize=8
        )

    # Línea punteada en speedup=1 (referencia: igual que serial)
    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5, label="Serial (speedup=1)")

    # Línea en speedup=1.5 (mínimo requerido por el proyecto)
    ax.axhline(y=1.5, color="red", linestyle="--", alpha=0.5, label="Mínimo requerido (1.5x)")

    ax.set_xlabel("Número de puntos (millones)", fontsize=12)
    ax.set_ylabel("Speedup", fontsize=12)
    ax.set_title(f"Speedup vs Número de puntos — K-means {dim}D con OpenMP", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, None)   # el eje Y empieza en 0

    ruta = f"resultados/graficas/speedup_{dim}d.png"
    plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    print(f"Guardada: {ruta}")
    plt.close()


# GRÁFICA 2: TIEMPO DE EJECUCIÓN (serial vs paralelo)
for dim in [2, 3]:
    df_dim = df[df["dims"] == dim]
    hilos_max = df_dim["hilos"].max()   # graficar la config más rápida

    fig, ax = plt.subplots(figsize=(10, 6))

    # Versión serial (con 1 hilo, el tiempo serial es el mismo)
    df_1 = df_dim[df_dim["hilos"] == 1].sort_values("puntos")
    ax.plot(
        df_1["puntos"] / 1_000_000,
        df_1["tiempo_serial"],
        marker="s", linewidth=2, color="steelblue", label="Serial"
    )

    # Versión paralela con la configuración óptima
    df_max = df_dim[df_dim["hilos"] == hilos_max].sort_values("puntos")
    ax.plot(
        df_max["puntos"] / 1_000_000,
        df_max["tiempo_paralelo"],
        marker="o", linewidth=2, color="darkorange", label=f"Paralelo ({hilos_max} hilos)"
    )

    ax.set_xlabel("Número de puntos (millones)", fontsize=12)
    ax.set_ylabel("Tiempo de ejecución (segundos)", fontsize=12)
    ax.set_title(f"Tiempo serial vs paralelo — K-means {dim}D", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    ruta = f"resultados/graficas/tiempos_{dim}d.png"
    plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    print(f"Guardada: {ruta}")
    plt.close()


print("\n¡Gráficas generadas en resultados/graficas/!")
