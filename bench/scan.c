// bench/scan.c — Byte/line/rolling-hash scanner benchmark (C)

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#define MAX_BYTES (3u * 1024u * 1024u)
#define HASH_MOD  1000000007ULL

static uint8_t buf[MAX_BYTES];

int main(int argc, char **argv) {
    if (argc < 2) {
        fputs("usage: scan <input_file>\n", stderr);
        return 2;
    }

    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) {
        fputs("error: file not found\n", stderr);
        return 1;
    }

    size_t total = 0;
    while (total < MAX_BYTES) {
        ssize_t n = read(fd, buf + total, MAX_BYTES - total);
        if (n == 0) {
            break;
        }
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            close(fd);
            fputs("error: read failed\n", stderr);
            return 1;
        }
        total += (size_t)n;
    }
    close(fd);

    uint64_t lines = 0;
    uint64_t h = 0;
    for (size_t i = 0; i < total; i++) {
        uint8_t b = buf[i];
        if (b == 0x0A) {
            lines++;
        }
        h = (h * 31ULL + (uint64_t)b) % HASH_MOD;
    }

    printf("%" PRIu64 "\n%" PRIu64 "\n%" PRIu64 "\n", (uint64_t)total, lines, h);
    return 0;
}
