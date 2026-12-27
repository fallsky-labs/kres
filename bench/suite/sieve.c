// bench/suite/sieve.c — Sieve of Eratosthenes up to N = 2,000,000 (C)
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define SIEVE_N 2000000u

int main(void) {
    uint8_t *comp = (uint8_t *)calloc(SIEVE_N, 1u);
    if (!comp) {
        return 1;
    }

    for (uint64_t p = 2; p * p < SIEVE_N; p++) {
        if (comp[p] == 0) {
            for (uint64_t m = p * p; m < SIEVE_N; m += p) {
                comp[m] = 1;
            }
        }
    }

    uint64_t count = 0;
    uint64_t sum = 0;
    for (uint64_t i = 2; i < SIEVE_N; i++) {
        if (comp[i] == 0) {
            count++;
            sum += i;
        }
    }

    free(comp);
    printf("%" PRIu64 "\n%" PRIu64 "\n", count, sum);
    return 0;
}
