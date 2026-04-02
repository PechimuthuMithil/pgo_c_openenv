/*
 * task3_algo.c  —  HARD difficulty
 *
 * TWO compounding hotspots that require understanding of both algorithms
 * and hardware behaviour to fix correctly:
 *
 * HOTSPOT 1 — Algorithmic: O(N²) pair search
 *   find_pairs_with_sum scans a linked list for each element of the array.
 *   For N=3000, this is 9,000,000 inner iterations in the worst case.
 *   A hash-table approach reduces this to O(N) ≈ 3,000 operations.
 *
 * HOTSPOT 2 — Cache: Linked-list pointer chasing
 *   Each Node is malloc'd separately. Heap allocator scatters them across
 *   virtual memory. Traversing the list triggers a TLB miss + cache miss
 *   on EVERY pointer dereference (node->next).
 *   For N=3000 nodes, a single full traversal causes ~3000 cache misses.
 *   We do this N=3000 times → 9,000,000 cache misses.
 *
 * The profile will show:
 *   - 99%+ of time in find_pairs_with_sum
 *   - LLC miss rate extremely high
 *   - IPC close to 0.3 (stall-dominated)
 *
 * Optimal fix:
 *   1. Replace linked list with plain int[] array (eliminates pointer chasing)
 *   2. Sort the array (O(N log N))
 *   3. Use two-pointer technique to find all pairs in O(N)
 *   — OR —
 *   1. Use a boolean/count hash table (open addressing for cache friendliness)
 *   2. Single pass: for each element, check if complement exists in table
 *
 * Expected speedup: 20–100× (algorithmic change dominates).
 * This task REQUIRES the agent to understand both cache behaviour AND
 * algorithmic complexity. A fix that only addresses one hotspot scores
 * only partial credit.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N          3000
#define TARGET_SUM 500

typedef struct Node {
    int value;
    struct Node *next;
} Node;

static int   arr[N];
static Node *list_head = NULL;
static long  result_count = 0;

static void init_data(unsigned int seed) {
    srand(seed);
    for (int i = 0; i < N; i++)
        arr[i] = (int)(rand() % TARGET_SUM);

    /* Build linked list — nodes scattered in heap = cache unfriendly */
    list_head = NULL;
    for (int i = N - 1; i >= 0; i--) {
        Node *node = (Node *)malloc(sizeof(Node));
        if (!node) { fprintf(stderr, "malloc failed\n"); exit(1); }
        node->value = arr[i];
        node->next  = list_head;
        list_head   = node;
    }
}

static void free_list(void) {
    Node *cur = list_head;
    while (cur) {
        Node *nxt = cur->next;
        free(cur);
        cur = nxt;
    }
    list_head = NULL;
}

/* This is the function the agent must optimize */
void find_pairs_with_sum(void) {
    result_count = 0;
    for (int i = 0; i < N; i++) {
        int need = TARGET_SUM - arr[i];
        Node *cur = list_head;
        while (cur != NULL) {                  /* O(N) inner loop, cache-hostile */
            if (cur->value == need) {
                result_count++;
                break;
            }
            cur = cur->next;
        }
    }
}

int main(int argc, char *argv[]) {
    int mode_test = (argc > 1 && argv[1][0] == 't');
    unsigned int seed = (argc > 2) ? (unsigned int)atoi(argv[2]) : 42u;

    init_data(seed);

    if (mode_test) {
        find_pairs_with_sum();
        printf("RESULT %ld\n", result_count);
        free_list();
        return 0;
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    find_pairs_with_sum();
    clock_gettime(CLOCK_MONOTONIC, &t1);

    double ms = (double)(t1.tv_sec  - t0.tv_sec)  * 1000.0
              + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
    printf("TIME_MS %.3f\n", ms);
    printf("RESULT %ld\n", result_count);
    free_list();
    return 0;
}