/*
 * kmeans_serial.c
 * Implementación SERIAL del algoritmo K-means.
 * Esta versión es la línea base: un solo hilo, sin paralelismo.
 * La usamos para comparar contra la versión paralela y calcular el speedup.
 *
 * Compilar:
 *   gcc -O2 -o kmeans_serial kmeans_serial.c -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>          // DBL_MAX — el número float más grande posible
#include <string.h>         // memset
#include <time.h>           // para medir el tiempo de ejecución 
#define MAX_DIMS    3       // Máximo de dimensiones soportadas (2D o 3D)
#define MAX_LINEA   256     // Longitud máxima de una línea del CSV 


/* 
   FUNCIÓN: distancia_euclidiana
   
   Calcula la distancia entre un punto y un centroide.
   Funciona tanto para 2D como para 3D.
   
   Fórmula (2D): sqrt((x2-x1)^2 + (y2-y1)^2)
   Fórmula (3D): sqrt((x2-x1)^2 + (y2-y1)^2 + (z2-z1)^2)
*/
double distancia_euclidiana(double *punto, double *centroide, int dims) {
    double suma = 0.0;
    for (int d = 0; d < dims; d++) {
        double diff = punto[d] - centroide[d];
        suma += diff * diff;   /* diff^2 */
    }
    return sqrt(suma);
}


// main
int main(int argc, char *argv[]) {

    // Verificar que nos pasaron los argumentos correctos
    if (argc != 6) {
        fprintf(stderr, "Uso: %s <entrada.csv> <salida.csv> <k> <max_iter> <dims>\n", argv[0]);
        return 1;
    }

    /* Leer argumentos de la línea de comandos */
    char *archivo_entrada = argv[1];
    char *archivo_salida  = argv[2];
    int k          = atoi(argv[3]);   //número de clusters k
    int max_iter   = atoi(argv[4]);   //máximo de iteraciones
    int dims       = atoi(argv[5]);   //dimensiones: 2 o 3

    printf("========================================\n");
    printf("K-means SERIAL\n");
    printf("Entrada:   %s\n", archivo_entrada);
    printf("k=%d  max_iter=%d  dims=%d\n", k, max_iter, dims);
    printf("========================================\n");


    /* 
       CONTAR CUÁNTOS PUNTOS HAY EN EL CSV
       (necesitamos saber el tamaño para reservar memoria)
    */
    FILE *f = fopen(archivo_entrada, "r");
    if (!f) {
        fprintf(stderr, "Error: no se pudo abrir %s\n", archivo_entrada);
        return 1;
    }

    int n = 0;                     // n=contador de puntos
    char linea[MAX_LINEA];
    while (fgets(linea, MAX_LINEA, f)) {
        if (linea[0] != '\n' && linea[0] != '\0') n++;   // contar líneas no vacías
    }
    rewind(f);   // volver al inicio del archivo 

    printf("Puntos leídos: %d\n", n);


    /* 
       RESERVAR MEMORIA
    puntos[n][dims]: todos los puntos de entrada
    asignaciones[n]: a qué cluster pertenece cada punto
    centroides[k][dims]: posición de cada centroide
    */
    
    // Reservar arreglo de puntos: n filas, dims columnas
    double **puntos = (double **)malloc(n * sizeof(double *));
    for (int i = 0; i < n; i++) {
        puntos[i] = (double *)malloc(dims * sizeof(double));
    }

    int *asignaciones = (int *)malloc(n * sizeof(int));

    // Reservar arreglo de centroides
    double **centroides = (double **)malloc(k * sizeof(double *));
    for (int j = 0; j < k; j++) {
        centroides[j] = (double *)calloc(dims, sizeof(double));  /* inicializar en 0 */
    }


    /* 
       LEER LOS PUNTOS DEL CSV
    */
    int idx = 0;
    while (fgets(linea, MAX_LINEA, f) && idx < n) {
        char *token = strtok(linea, ",");
        for (int d = 0; d < dims && token != NULL; d++) {
            puntos[idx][d] = atof(token);   /* convertir string a double */
            token = strtok(NULL, ",");
        }
        idx++;
    }
    fclose(f);


    /* 
    INICIALIZAR CENTROIDES ALEATORIAMENTE
    Seleccionamos k puntos al azar del dataset como centroides.
    Usamos muestreo sin reemplazo para que ningún centroide
    se repita. srand(time(NULL)) garantiza que cada ejecución
    elija puntos distintos.
    */
    srand((unsigned int)time(NULL)); //para no repetir 

    // Arreglo para registrar índices ya elegidos (0=libre, 1=usado) 
    int *elegidos = (int *)calloc(n, sizeof(int));

    printf("Inicializando %d centroides aleatoriamente...\n", k);
    for (int j = 0; j < k; j++) {
        int idx_rand;
        do {
            idx_rand = rand() % n;   // índice aleatorio entre 0 y n-1 
        } while (elegidos[idx_rand]); // repetir si ya fue elegido 
        elegidos[idx_rand] = 1;
        for (int d = 0; d < dims; d++) {
            centroides[j][d] = puntos[idx_rand][d];
        }
    }
    free(elegidos);


    /* 
       BUCLE PRINCIPAL DE K-MEANS
       Repetimos hasta que:
         a) Ningún punto cambie de cluster (convergencia), O
         b) Alcancemos el máximo de iteraciones
    */

    // Iniciar cronómetro
    struct timespec inicio, fin;
    clock_gettime(CLOCK_MONOTONIC, &inicio);

    int cambios;        // cuántos puntos cambiaron de cluster en esta iteración 
    int iteracion = 0;

    do {
        cambios = 0;   // reiniciar contador de cambios 
        /* 
           Asignación: para cada punto, encontrar el centroide más cercano.
           Esta es la parte más costosa computacionalmente: O(n * k * dims) por iteración.
        */
        for (int i = 0; i < n; i++) {
            
            double dist_minima = DBL_MAX;    // iniciar con el máximo posible
            int cluster_cercano = 0;

            // Comparar con cada centroide
            for (int j = 0; j < k; j++) {
                double dist = distancia_euclidiana(puntos[i], centroides[j], dims);
                if (dist < dist_minima) {
                    dist_minima   = dist;
                    cluster_cercano = j;
                }
            }

            // Si el punto cambió de cluster, registrarlo
            if (asignaciones[i] != cluster_cercano) {
                asignaciones[i] = cluster_cercano;
                cambios++;
            }
        }

        /* ACTUALIZACIÓN DE CENTROIDES
           El nuevo centroide de cada cluster = promedio de todos sus puntos. Matemáticamente:
             centroide_j = (1/|C_j|) * suma(puntos en C_j)                                  */
        // Arreglos temporales para acumular sumas por cluster 
        double suma[k][MAX_DIMS];
        int conteo[k];
        // Inicializar todo en cero
        memset(suma,   0, sizeof(suma));
        memset(conteo, 0, sizeof(conteo));
        // Sumar coordenadas de todos los puntos de cada cluster
        for (int i = 0; i < n; i++) {
            int j = asignaciones[i];   // cluster al que pertenece el punto i 
            for (int d = 0; d < dims; d++) {
                suma[j][d] += puntos[i][d];
            }
            conteo[j]++;
        }

        // Calcular el promedio (nuevo centroide)
        for (int j = 0; j < k; j++) {
            if (conteo[j] > 0) {   // evitar división por cero
                for (int d = 0; d < dims; d++) {
                    centroides[j][d] = suma[j][d] / conteo[j];
                }
            }
        }

        iteracion++;
        if (iteracion % 10 == 0) {
            printf("  Iteración %3d: %d cambios\n", iteracion, cambios);
        }

    } while (cambios > 0 && iteracion < max_iter);

    // Detener cronómetro
    clock_gettime(CLOCK_MONOTONIC, &fin);
    double tiempo_segundos = (fin.tv_sec - inicio.tv_sec)
                           + (fin.tv_nsec - inicio.tv_nsec) / 1e9;

    printf("\nConvegió en %d iteraciones\n", iteracion);
    printf("Tiempo de ejecución: %.4f segundos\n", tiempo_segundos);


    /* 
       GUARDAR RESULTADOS EN CSV
       
       Formato de salida: x,y,cluster  (2D)  o  x,y,z,cluster  (3D)
       Esto nos sirve para visualizarlo después con Python.
    */
    FILE *fout = fopen(archivo_salida, "w");
    if (!fout) {
        fprintf(stderr, "Error: no se pudo crear %s\n", archivo_salida);
        return 1;
    }

    // Encabezado del CSV 
    if (dims == 2) fprintf(fout, "x,y,cluster\n");
    else           fprintf(fout, "x,y,z,cluster\n");

    // Escribir cada punto con su cluster asignado 
    for (int i = 0; i < n; i++) {
        for (int d = 0; d < dims; d++) {
            fprintf(fout, "%.3f,", puntos[i][d]);
        }
        fprintf(fout, "%d\n", asignaciones[i]);
    }
    fclose(fout);

    printf("Resultados guardados en: %s\n", archivo_salida);


    // liberamos memoria (lo que reservamos en malloc)
    for (int i = 0; i < n; i++) free(puntos[i]);
    free(puntos);
    free(asignaciones);
    for (int j = 0; j < k; j++) free(centroides[j]);
    free(centroides);

    return 0;
}
