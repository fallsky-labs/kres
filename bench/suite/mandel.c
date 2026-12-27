// bench/suite/mandel.c — IEEE-754 f64 Mandelbrot 512x512, max_iter=100 (C)
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

int main(void) {
    const double step = 3.0 / 512.0;
    uint64_t total = 0;

    for (uint64_t py = 0; py < 512; py++) {
        double cy = -1.5 + (double)py * step;
        for (uint64_t px = 0; px < 512; px++) {
            double cx = -2.0 + (double)px * step;
            double zx = 0.0;
            double zy = 0.0;
            uint64_t iter = 0;
            while (iter < 100) {
                double zx2 = zx * zx;
                double zy2 = zy * zy;
                if (zx2 + zy2 > 4.0) {
                    break;
                }
                double ny = 2.0 * zx * zy + cy;
                zx = zx2 - zy2 + cx;
                zy = ny;
                iter++;
            }
            total += iter;
        }
    }

    printf("%" PRIu64 "\n", total);
    return 0;
}
