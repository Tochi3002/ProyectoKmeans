/*
 * kmeans_paralelo.c
 * Implementación PARALELA del algoritmo K-means usando OpenMP.
 * OpenMP: API que nos permite decirle al compilador "este bucle
 * lo quiero dividir entre varios hilos". Con una sola línea de código
 * (#pragma omp parallel for) podemos paralelizar un ciclo for.
 * ¿Qué paralelizamos en K-means?
 *   1. ASIGNACIÓN: Cada punto es INDEPENDIENTE de los demás.
 *      Ideal para paralelizar. N puntos se dividen entre T hilos.
 *      Cada hilo procesa n/T puntos simultáneamente.
 *   2. ACTUALIZACIÓN: Acumular sumas por cluster es problemático
 *      porque varios hilos podrían escribir al mismo tiempo (race condition).
 *      Usamos "reduction" para que cada hilo tenga su propia copia
 *      y al final OpenMP las une automáticamente.
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include <string.h>
#include <time.h>
#include <omp.h>      

#define MAX_DIMS  3
#define MAX_LINEA 256


// FUNCIÓN: distancia_euclidiana (idéntica a la versión serial — los hilos la llaman en paralelo)

double distancia_euclidiana(double *punto, double *centroide, int dims) {
    double suma = 0.0;
    for (int d = 0; d < dims; d++) {
        double diff = punto[d] - centroide[d];
        suma += diff * diff;
    }
    return sqrt(suma);
}


//main
int main(int argc, char *argv[]) {

    if (argc < 6 || argc > 7) {
        fprintf(stderr, "Uso: %s <entrada.csv> <salida.csv> <k> <max_iter> <dims> [num_hilos]\n", argv[0]);
        return 1;
    }

    // Argumentos
    char *archivo_entrada = argv[1];
    char *archivo_salida  = argv[2];
    int k        = atoi(argv[3]);   // clusters k
    int max_iter = atoi(argv[4]);   // max de iteraciones
    int dims     = atoi(argv[5]);
    if (argc == 7) {
        int num_hilos = atoi(argv[6]);    // numero de hilos
        omp_set_num_threads(num_hilos);   // OpenMP: fijar número de hilos 
    }

    printf("========================================\n");
    printf("K-means PARALELO (OpenMP)\n");
    printf("Entrada: %s\n", archivo_entrada);
    printf("k=%d  max_iter=%d  dims=%d\n", k, max_iter, dims);


    // LEER DATOS E INICIALIZAR CENTROIDES

    // contar puntos
    FILE *f = fopen(archivo_entrada, "r");
    if (!f) { fprintf(stderr, "Error abriendo %s\n", archivo_entrada); return 1; }

    int n = 0;
    char linea[MAX_LINEA];
    while (fgets(linea, MAX_LINEA, f)) {
        if (linea[0] != '\n' && linea[0] != '\0') n++;
    }
    rewind(f);

    printf("Puntos: %d\n", n);

    // Reservar memoria
    /* 
    Como este for no es anidado tardaríamos más en abrir los hilos de cada 
    for y en correrlos, por eso este no se paraleliza
    */
    double **puntos = (double **)malloc(n * sizeof(double *));
    for (int i = 0; i < n; i++) {
        puntos[i] = (double *)malloc(dims * sizeof(double));
    }
    int *asignaciones = (int *)calloc(n, sizeof(int));

    double **centroides = (double **)malloc(k * sizeof(double *));
    for (int j = 0; j < k; j++) {
        centroides[j] = (double *)calloc(dims, sizeof(double));
    }

    // Leer CSV 
    int idx = 0;
    while (fgets(linea, MAX_LINEA, f) && idx < n) {
        char *token = strtok(linea, ",");
        for (int d = 0; d < dims && token != NULL; d++) {
            puntos[idx][d] = atof(token);
            token = strtok(NULL, ",");
        }
        idx++;
    }
    fclose(f);

    // Inicializar centroides aleatoriamente (muestreo sin reemplazo)
    srand((unsigned int)time(NULL));
    int *elegidos = (int *)calloc(n, sizeof(int));
    for (int j = 0; j < k; j++) {
        int idx_rand;
        do {
            idx_rand = rand() % n;
        } while (elegidos[idx_rand]);
        elegidos[idx_rand] = 1;
        for (int d = 0; d < dims; d++) {
            centroides[j][d] = puntos[idx_rand][d];
        }
    }
    free(elegidos);


    /* BUCLE PRINCIPAL PARALELO
       Aquí está la DIFERENCIA CLAVE con la versión serial.
    */

    // Iniciar cronómetro usando omp_get_wtime() es más preciso que clock()
    double t_inicio = omp_get_wtime();

    int cambios;
    int iteracion = 0;

    /* Arreglos para acumular sumas en la fase de actualización.
       Los declaramos fuera del loop para no re-alojar memoria en cada iteración. */
    double *suma_x = (double *)calloc(k, sizeof(double));
    double *suma_y = (double *)calloc(k, sizeof(double));
    double *suma_z = (double *)calloc(k, sizeof(double));  // solo para 3D 
    int    *conteo = (int    *)calloc(k, sizeof(int));

    do {
        cambios = 0;

        /* ASIGNACIÓN PARALELA
           #pragma omp parallel for: divide el for entre los hilos
           reduction(+ cambios): cada hilo cuenta sus cambios, al final OpenMP los suma todos
            divide las iteraciones en bloques iguales entre hilos 
            (bueno cuando cada iteración tarda lo mismo)
           schedule(static)                 
                                            
                                            
        */
        #pragma omp parallel for \
                schedule(static) \
                reduction(+:cambios) \
                shared(puntos, centroides, asignaciones)
        for (int i = 0; i < n; i++) { //cada hilo calcula la distancia entre sus puntos

            double dist_minima = DBL_MAX;
            int cluster_cercano = 0;

            /* Comparar con cada centroide esto lo hace cada hilo
               para sus n/T puntos asignados */
            for (int j = 0; j < k; j++) {
                double dist = distancia_euclidiana(puntos[i], centroides[j], dims);
                if (dist < dist_minima) {
                    dist_minima   = dist;
                    cluster_cercano = j;
                }
            }

            if (asignaciones[i] != cluster_cercano) {
                asignaciones[i] = cluster_cercano;
                cambios++;   // la "reduction" maneja la suma de esto 
            }
        }
        /* Al salir del pragma, todos los hilos sincronizaron sus resultados */


        /* 
        ACTUALIZACIÓN DE CENTROIDES PARALELA
           El problema es que varios hilos quieren sumar al mismo arreglo
           al mismo tiempo: RACE CONDITION (datos corruptos).
           Lo solucionamos con reduction
           - Cada hilo tiene su PROPIA COPIA de los arreglos de suma
           - Al terminar el loop, OpenMP suma todas las copias
           -- reduction no funciona directamente con arreglos en
           versiones antiguas de OpenMP usamos variables separadas
           por dimensión (suma_x, suma_y, suma_z) o un enfoque manual.
           
           Aquí usamos una sección crítica para la robustez:
        */

        /* Reiniciar acumuladores */
        memset(suma_x, 0, k * sizeof(double));
        memset(suma_y, 0, k * sizeof(double));
        memset(suma_z, 0, k * sizeof(double));
        memset(conteo, 0, k * sizeof(int));

        /* Cada hilo acumula sumas para sus puntos.
           #pragma omp parallel for con reduction en arreglos
           (OpenMP 4.5+ soporta reduction de arreglos directamente) */
        #pragma omp parallel for \
                schedule(static) \
                reduction(+:suma_x[:k], suma_y[:k], suma_z[:k], conteo[:k])
        for (int i = 0; i < n; i++) {
            int j = asignaciones[i];   // cluster de este punto
            suma_x[j] += puntos[i][0];
            suma_y[j] += puntos[i][1];
            if (dims == 3) suma_z[j] += puntos[i][2];
            conteo[j]++;
        }

        /* Calcular nuevos centroides (esto es O(k*dims), 
            muy rápido, no necesita paralelo)               */
        for (int j = 0; j < k; j++) {
            if (conteo[j] > 0) {
                centroides[j][0] = suma_x[j] / conteo[j];
                centroides[j][1] = suma_y[j] / conteo[j];
                if (dims == 3) centroides[j][2] = suma_z[j] / conteo[j];
            }
        }

        iteracion++;

    } while (cambios > 0 && iteracion < max_iter); 

    /* Detener cronómetro */
    double t_fin = omp_get_wtime();
    double tiempo_segundos = t_fin - t_inicio;

    /* Mostrar cuántos hilos se usaron realmente */
    int hilos_usados;
    #pragma omp parallel
    {
        #pragma omp single
        hilos_usados = omp_get_num_threads();
    }

    printf("Hilos usados:  %d\n", hilos_usados);
    printf("Iteraciones:   %d\n", iteracion);
    printf("Tiempo:        %.4f segundos\n", tiempo_segundos);
    printf("========================================\n");


    // guardar resultados 
    FILE *fout = fopen(archivo_salida, "w");
    if (!fout) { fprintf(stderr, "Error creando salida\n"); return 1; }

    if (dims == 2) fprintf(fout, "x,y,cluster\n");
    else           fprintf(fout, "x,y,z,cluster\n");

    for (int i = 0; i < n; i++) {
        for (int d = 0; d < dims; d++) fprintf(fout, "%.3f,", puntos[i][d]);
        fprintf(fout, "%d\n", asignaciones[i]);
    }
    fclose(fout);

    printf("Resultados guardados en: %s\n", archivo_salida);


    // Liberar memoria
    for (int i = 0; i < n; i++) free(puntos[i]);
    free(puntos);
    free(asignaciones);
    for (int j = 0; j < k; j++) free(centroides[j]);
    free(centroides);
    free(suma_x); free(suma_y); free(suma_z); free(conteo);

    return 0;
}
