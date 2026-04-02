/*
 * task1_cache.c  —  EASY difficulty
 *
 * INTENTIONAL HOTSPOT: matrix_multiply uses i,j,k loop order.
 *
 *   for i:
 *     for j:
 *       for k:
 *         C[i][j] += A[i][k] * B[k][j];   <-- B[k][j] is the problem
 *
 * Why it's bad:
 *   C arrays are stored in ROW-MAJOR order: B[0][0], B[0][1], ... B[0][255],
 *   B[1][0], B[1][1], ... etc.
 *   When j is fixed and k increments by 1, B[k][j] jumps N floats = 1024 bytes
 *   in memory on each step. For N=256, the full B matrix is 256KB.
 *   L1 cache is ~32KB. So EVERY access to B[k][j] is a cache miss.
 *
 * The fix (loop interchange, i->k->j order):
 *   for i:
 *     for k:
 *       for j:
 *         C[i][j] += A[i][k] * B[k][j];   <-- B[k][j] now strides by 1 float
 *
 * Expected speedup: 4–8× depending on CPU cache size.
 * Target: L1 cache miss rate drops from ~38% to ~2%.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N 256

static float A[N][N];
static float B[N][N];
static float C[N][N];

static void init_matrices(unsigned int seed) {
    srand(seed);
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            A[i][j] = (float)(rand() % 1000) / 100.0f;
            B[i][j] = (float)(rand() % 1000) / 100.0f;
            C[i][j] = 0.0f;
        }
}

/* This is the function the agent must optimize */
void matrix_multiply(void) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            for (int k = 0; k < N; k++)
                C[i][j] += A[i][k] * B[k][j];  /* B[k][j]: stride-N access = cache miss */
}

static float checksum(void) {
    float s = 0.0f;
    for (int i = 0; i < N; i++)
        s += C[i][i % N];
    return s;
}

int main(int argc, char *argv[]) {
    /* Mode: "t <seed>" for test (correctness), else benchmark (timing) */
    int mode_test = (argc > 1 && argv[1][0] == 't');
    unsigned int seed = (argc > 2) ? (unsigned int)atoi(argv[2]) : 42u;

    init_matrices(seed);

    if (mode_test) {
        matrix_multiply();
        printf("CHECKSUM %.4f\n", checksum());
        return 0;
    }

    /* Benchmark mode */
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    matrix_multiply();
    clock_gettime(CLOCK_MONOTONIC, &t1);

    double ms = (double)(t1.tv_sec  - t0.tv_sec)  * 1000.0
              + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
    printf("TIME_MS %.3f\n", ms);
    printf("CHECKSUM %.4f\n", checksum());
    return 0;
}