// bench/suite/chacha.c — RFC 8439 ChaCha20, 65,536 blocks = 4 MiB (C)
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

static inline uint32_t rotl32(uint32_t x, unsigned n) {
    return (x << n) | (x >> (32u - n));
}

#define QR(a, b, c, d)          \
    do {                        \
        a += b; d ^= a; d = rotl32(d, 16); \
        c += d; b ^= c; b = rotl32(b, 12); \
        a += b; d ^= a; d = rotl32(d, 8);  \
        c += d; b ^= c; b = rotl32(b, 7);  \
    } while (0)

int main(void) {
    const uint32_t init[16] = {
        0x61707865u, 0x3320646eu, 0x79622d32u, 0x6b206574u,
        0x03020100u, 0x07060504u, 0x0b0a0908u, 0x0f0e0d0cu,
        0x13121110u, 0x17161514u, 0x1b1a1918u, 0x1f1e1d1cu,
        0x00000000u, 0x00000000u, 0x4a000000u, 0x00000000u
    };

    uint64_t checksum = 0;
    for (uint32_t ctr = 0; ctr < 65536u; ctr++) {
        uint32_t x0  = init[0],  x1  = init[1],  x2  = init[2],  x3  = init[3];
        uint32_t x4  = init[4],  x5  = init[5],  x6  = init[6],  x7  = init[7];
        uint32_t x8  = init[8],  x9  = init[9],  x10 = init[10], x11 = init[11];
        uint32_t x12 = ctr,      x13 = init[13], x14 = init[14], x15 = init[15];

        for (int r = 0; r < 10; r++) {
            QR(x0, x4, x8,  x12);
            QR(x1, x5, x9,  x13);
            QR(x2, x6, x10, x14);
            QR(x3, x7, x11, x15);
            QR(x0, x5, x10, x15);
            QR(x1, x6, x11, x12);
            QR(x2, x7, x8,  x13);
            QR(x3, x4, x9,  x14);
        }

        uint32_t w;
        w = x0  + init[0];  checksum = (checksum ^ w) + w;
        w = x1  + init[1];  checksum = (checksum ^ w) + w;
        w = x2  + init[2];  checksum = (checksum ^ w) + w;
        w = x3  + init[3];  checksum = (checksum ^ w) + w;
        w = x4  + init[4];  checksum = (checksum ^ w) + w;
        w = x5  + init[5];  checksum = (checksum ^ w) + w;
        w = x6  + init[6];  checksum = (checksum ^ w) + w;
        w = x7  + init[7];  checksum = (checksum ^ w) + w;
        w = x8  + init[8];  checksum = (checksum ^ w) + w;
        w = x9  + init[9];  checksum = (checksum ^ w) + w;
        w = x10 + init[10]; checksum = (checksum ^ w) + w;
        w = x11 + init[11]; checksum = (checksum ^ w) + w;
        w = x12 + ctr;      checksum = (checksum ^ w) + w;
        w = x13 + init[13]; checksum = (checksum ^ w) + w;
        w = x14 + init[14]; checksum = (checksum ^ w) + w;
        w = x15 + init[15]; checksum = (checksum ^ w) + w;
    }

    printf("%" PRIu64 "\n", checksum);
    return 0;
}
