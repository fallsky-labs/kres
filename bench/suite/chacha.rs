// bench/suite/chacha.rs — RFC 8439 ChaCha20, 65,536 blocks = 4 MiB (Rust)

#[inline(always)]
fn qr(a: &mut u32, b: &mut u32, c: &mut u32, d: &mut u32) {
    *a = a.wrapping_add(*b); *d ^= *a; *d = d.rotate_left(16);
    *c = c.wrapping_add(*d); *b ^= *c; *b = b.rotate_left(12);
    *a = a.wrapping_add(*b); *d ^= *a; *d = d.rotate_left(8);
    *c = c.wrapping_add(*d); *b ^= *c; *b = b.rotate_left(7);
}

fn main() {
    const INIT: [u32; 16] = [
        0x61707865, 0x3320646e, 0x79622d32, 0x6b206574,
        0x03020100, 0x07060504, 0x0b0a0908, 0x0f0e0d0c,
        0x13121110, 0x17161514, 0x1b1a1918, 0x1f1e1d1c,
        0x00000000, 0x00000000, 0x4a000000, 0x00000000,
    ];

    let mut checksum: u64 = 0;
    for ctr in 0u32..65_536 {
        let mut x0 = INIT[0];
        let mut x1 = INIT[1];
        let mut x2 = INIT[2];
        let mut x3 = INIT[3];
        let mut x4 = INIT[4];
        let mut x5 = INIT[5];
        let mut x6 = INIT[6];
        let mut x7 = INIT[7];
        let mut x8 = INIT[8];
        let mut x9 = INIT[9];
        let mut x10 = INIT[10];
        let mut x11 = INIT[11];
        let mut x12 = ctr;
        let mut x13 = INIT[13];
        let mut x14 = INIT[14];
        let mut x15 = INIT[15];

        for _ in 0..10 {
            qr(&mut x0, &mut x4, &mut x8, &mut x12);
            qr(&mut x1, &mut x5, &mut x9, &mut x13);
            qr(&mut x2, &mut x6, &mut x10, &mut x14);
            qr(&mut x3, &mut x7, &mut x11, &mut x15);
            qr(&mut x0, &mut x5, &mut x10, &mut x15);
            qr(&mut x1, &mut x6, &mut x11, &mut x12);
            qr(&mut x2, &mut x7, &mut x8, &mut x13);
            qr(&mut x3, &mut x4, &mut x9, &mut x14);
        }

        let words = [
            x0.wrapping_add(INIT[0]),
            x1.wrapping_add(INIT[1]),
            x2.wrapping_add(INIT[2]),
            x3.wrapping_add(INIT[3]),
            x4.wrapping_add(INIT[4]),
            x5.wrapping_add(INIT[5]),
            x6.wrapping_add(INIT[6]),
            x7.wrapping_add(INIT[7]),
            x8.wrapping_add(INIT[8]),
            x9.wrapping_add(INIT[9]),
            x10.wrapping_add(INIT[10]),
            x11.wrapping_add(INIT[11]),
            x12.wrapping_add(ctr),
            x13.wrapping_add(INIT[13]),
            x14.wrapping_add(INIT[14]),
            x15.wrapping_add(INIT[15]),
        ];
        for w in words {
            let wu = u64::from(w);
            checksum = (checksum ^ wu) + wu;
        }
    }

    println!("{checksum}");
}
