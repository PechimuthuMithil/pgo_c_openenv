/*
 * task2_alloc.c  —  MEDIUM difficulty
 *
 * INTENTIONAL HOTSPOT: insertion_sort calls malloc/free on EVERY ITERATION.
 *
 * Insertion sort on N=6000 elements has worst-case O(N²) ≈ 36M comparisons.
 * Each comparison involves:
 *   1. malloc(sizeof(int))   → ~100–200 ns syscall overhead + lock contention
 *   2. dereference temp ptr  → potential cache miss (heap scattered)
 *   3. free(tmp)             → ~100–200 ns syscall overhead
 *
 * For an already-mostly-sorted array (common in practice), this is still
 * millions of malloc/free pairs. The malloc implementation must acquire an
 * internal lock, walk free-lists, and possibly call sbrk/mmap — all for
 * storing a SINGLE INTEGER that could live on the stack.
 *
 * Valgrind massif will show the heap being hammered thousands of times/second.
 * The perf profile will show 60–80% of time inside malloc/free internals.
 *
 * Fixes (in order of impact):
 *   1. Use a stack variable:  int tmp = arr[i];         (no alloc at all)
 *   2. Pre-alloc once:        int *tmp = malloc(sizeof(int)); (outside loop)
 *   3. Use stdlib qsort:      O(N log N) + no alloc
 *
 * Expected speedup: 5–15× depending on system malloc implementation.
 * Target: total_allocations drops from ~N to 1 (or 0).
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N 6000

static int arr[N];

static void init_array(unsigned int seed) {
    srand(seed);
    /* Reverse-sorted worst case for insertion sort */
    for (int i = 0; i < N; i++)
        arr[i] = N - i + (int)(rand() % 50);
}

/* This is the function the agent must optimize */
void insertion_sort(void) {
    for (int i = 1; i < N; i++) {
        int *tmp = (int *)malloc(sizeof(int));  /* HOTSPOT: allocates every iteration */
        *tmp = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j] > *tmp) {
            arr[j + 1] = arr[j];
            j--;
        }
        arr[j + 1] = *tmp;
        free(tmp);                              /* HOTSPOT: frees every iteration */
    }
}

static int is_sorted(void) {
    for (int i = 1; i < N; i++)
        if (arr[i - 1] > arr[i]) return 0;
    return 1;
}

static long checksum(void) {
    long s = 0;
    for (int i = 0; i < N; i++) s += arr[i];
    return s;
}

int main(int argc, char *argv[]) {
    int mode_test = (argc > 1 && argv[1][0] == 't');
    unsigned int seed = (argc > 2) ? (unsigned int)atoi(argv[2]) : 42u;

    init_array(seed);

    if (mode_test) {
        insertion_sort();
        printf("SORTED %d\n", is_sorted());
        printf("CHECKSUM %ld\n", checksum());
        return 0;
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    insertion_sort();
    clock_gettime(CLOCK_MONOTONIC, &t1);

    double ms = (double)(t1.tv_sec  - t0.tv_sec)  * 1000.0
              + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
    printf("TIME_MS %.3f\n", ms);
    printf("SORTED %d\n", is_sorted());
    printf("CHECKSUM %ld\n", checksum());
    return 0;
}