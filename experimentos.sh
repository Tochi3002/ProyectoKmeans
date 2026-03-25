#!/bin/bash
CORES=$(nproc)
echo "Cores virtuales detectados: $CORES"

PUNTOS=(100000 200000 300000 400000 600000 800000 1000000)
HILOS=(1 $((CORES / 2)) $CORES $((CORES * 2)))
DIMS=(2 3)
REPETICIONES=10
K=8
MAX_ITER=100

mkdir -p resultados
ARCHIVO_CSV="resultados/tiempos.csv"
echo "dims,puntos,hilos,repeticion,tiempo_serial,tiempo_paralelo,speedup" > $ARCHIVO_CSV

echo "================================================"
echo "Iniciando experimentos..."
echo "================================================"

for DIM in "${DIMS[@]}"; do
  for N in "${PUNTOS[@]}"; do
    for T in "${HILOS[@]}"; do

      echo ""
      echo ">>> dims=$DIM  puntos=$N  hilos=$T"

      SUMA_SERIAL=0
      SUMA_PARALELO=0

      for REP in $(seq 1 $REPETICIONES); do

        T_SERIAL=$(./kmeans_serial \
          data/${N}_data_${DIM}d.csv /dev/null $K $MAX_ITER $DIM \
          | grep "Tiempo de ejecución" | awk '{print $(NF-1)}')

        T_PARALELO=$(./kmeans_paralelo \
          data/${N}_data_${DIM}d.csv /dev/null $K $MAX_ITER $DIM $T \
          | grep "Tiempo:" | awk '{print $2}')

        if [ -z "$T_SERIAL" ] || [ -z "$T_PARALELO" ]; then
          echo "  WARN: no se obtuvo tiempo en rep $REP"
          continue
        fi

        SPEEDUP=$(python3 -c "print(round($T_SERIAL / $T_PARALELO, 4))")
        echo "  Rep $REP: serial=${T_SERIAL}s  paralelo=${T_PARALELO}s  speedup=${SPEEDUP}"
        echo "$DIM,$N,$T,$REP,$T_SERIAL,$T_PARALELO,$SPEEDUP" >> $ARCHIVO_CSV

        SUMA_SERIAL=$(python3 -c "print($SUMA_SERIAL + $T_SERIAL)")
        SUMA_PARALELO=$(python3 -c "print($SUMA_PARALELO + $T_PARALELO)")
      done

      PROM_SERIAL=$(python3 -c "print(round($SUMA_SERIAL / $REPETICIONES, 4))")
      PROM_PARALELO=$(python3 -c "print(round($SUMA_PARALELO / $REPETICIONES, 4))")
      PROM_SPEEDUP=$(python3 -c "print(round($PROM_SERIAL / $PROM_PARALELO, 4))")
      echo "  → PROMEDIO: serial=${PROM_SERIAL}s  paralelo=${PROM_PARALELO}s  speedup=${PROM_SPEEDUP}"

    done
  done
done

echo ""
echo "¡Experimentos terminados! Revisa: $ARCHIVO_CSV"
