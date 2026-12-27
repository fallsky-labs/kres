// bench/suite/mandel.rs — IEEE-754 f64 Mandelbrot 512x512, max_iter=100 (Rust)

fn main() {
    let step: f64 = 3.0 / 512.0;
    let mut total: u64 = 0;

    for py in 0u64..512 {
        let cy = -1.5 + (py as f64) * step;
        for px in 0u64..512 {
            let cx = -2.0 + (px as f64) * step;
            let mut zx = 0.0f64;
            let mut zy = 0.0f64;
            let mut iter: u64 = 0;
            while iter < 100 {
                let zx2 = zx * zx;
                let zy2 = zy * zy;
                if zx2 + zy2 > 4.0 {
                    break;
                }
                let ny = 2.0 * zx * zy + cy;
                zx = zx2 - zy2 + cx;
                zy = ny;
                iter += 1;
            }
            total += iter;
        }
    }

    println!("{total}");
}
