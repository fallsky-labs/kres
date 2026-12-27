// bench/suite/sieve.rs — Sieve of Eratosthenes up to N = 2,000,000 (Rust)

const SIEVE_N: usize = 2_000_000;

fn main() {
    let mut comp = vec![0u8; SIEVE_N];

    let mut p: usize = 2;
    while p * p < SIEVE_N {
        if comp[p] == 0 {
            let mut m = p * p;
            while m < SIEVE_N {
                comp[m] = 1;
                m += p;
            }
        }
        p += 1;
    }

    let mut count: u64 = 0;
    let mut sum: u64 = 0;
    let mut i: usize = 2;
    while i < SIEVE_N {
        if comp[i] == 0 {
            count += 1;
            sum += i as u64;
        }
        i += 1;
    }

    println!("{count}\n{sum}");
}
