#![forbid(unsafe_code)]

// ============================================================================
// 1. Capability Port Traits (`via` Boundary — Invariant I-4)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PeerId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageError {
    OutOfBounds,
    UnalignedBuffer,
    TornWrite,
    ChecksumMismatch,
    IoStalled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NetError {
    PeerUnreachable,
    FrameTooLarge,
    QueueFull,
}

/// `via clock`: Monotonic virtual ticks (never wall-clock time).
pub trait Clock {
    fn now_ticks(&self) -> u64;
}

/// `via rng`: Seeded deterministic entropy port (integer-only probability).
pub trait Rng {
    fn seed(&self) -> u64;
    fn next_u64(&mut self) -> u64;

    /// Returns true with probability `numerator / denominator` (zero floats).
    #[inline]
    fn chance(&mut self, numerator: u32, denominator: u32) -> bool {
        assert!(
            denominator > 0 && numerator <= denominator,
            "invalid probability ratio"
        );
        if numerator == 0 {
            return false;
        }
        if numerator == denominator {
            return true;
        }
        (self.next_u64() % u64::from(denominator)) < u64::from(numerator)
    }
}

/// `via storage`: Fixed-sector block device port (maps to O_DIRECT or hostile sim disk).
pub trait BlockStore {
    fn sector_size(&self) -> usize;
    fn sector_count(&self) -> u64;
    fn read_sector(&mut self, lba: u64, out: &mut [u8]) -> Result<(), StorageError>;
    fn write_sector(&mut self, lba: u64, data: &[u8]) -> Result<(), StorageError>;
    fn sync(&mut self) -> Result<(), StorageError>;
}

/// `via net`: Non-blocking bounded frame transport writing directly into caller arena slices.
pub trait Transport {
    fn max_frame_bytes(&self) -> usize;
    fn send(&mut self, to: PeerId, frame: &[u8]) -> Result<(), NetError>;
    fn recv(&mut self, out: &mut [u8]) -> Result<Option<(PeerId, usize)>, NetError>;
}

/// Composite capability bundle injected at shard entry.
pub trait Env {
    type Clock: Clock;
    type Rng: Rng;
    type Storage: BlockStore;
    type Net: Transport;

    fn clock(&self) -> &Self::Clock;
    fn rng(&mut self) -> &mut Self::Rng;
    fn storage(&mut self) -> &mut Self::Storage;
    fn net(&mut self) -> &mut Self::Net;

    /// Simultaneous disjoint access to all four capability ports.
    fn split_caps(
        &mut self,
    ) -> (
        &Self::Clock,
        &mut Self::Rng,
        &mut Self::Storage,
        &mut Self::Net,
    );
}

// ============================================================================
// 2. Zero-Dependency Seeded PRNG (WyRand)
// ============================================================================

#[derive(Debug, Clone)]
pub struct WyRand {
    seed: u64,
    state: u64,
}

impl WyRand {
    pub const fn from_seed(seed: u64) -> Self {
        Self { seed, state: seed }
    }
}

impl Rng for WyRand {
    #[inline]
    fn seed(&self) -> u64 {
        self.seed
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0xa076_1d64_78bd_642f);
        let wide = u128::from(self.state) * u128::from(self.state ^ 0xe703_7ed1_a0b4_28db);
        (wide as u64) ^ ((wide >> 64) as u64)
    }
}

// ============================================================================
// 3. Deterministic BUGGIFY! Fault-Injection Macro (FoundationDB Pattern)
// ============================================================================

/// Compile-time FNV-1a hash of a source call-site (`file!()`, `line!()`, `column!()`).
pub const fn fnv1a_site(file: &str, line: u32, col: u32) -> u64 {
    let bytes = file.as_bytes();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
        i += 1;
    }
    h ^= line as u64;
    h = h.wrapping_mul(0x0100_0000_01b3);
    h ^= col as u64;
    h = h.wrapping_mul(0x0100_0000_01b3);
    h
}

/// Pure, stateless two-stage fault gate:
/// 1. Mixes `(rng.seed(), site_hash)` to enable ~25% of call sites per simulation seed.
/// 2. If active for this seed, fires with probability `fire_num / fire_den`.
#[inline]
pub fn buggify_hit<R: Rng>(rng: &mut R, site_hash: u64, fire_num: u32, fire_den: u32) -> bool {
    let mut z = rng.seed() ^ site_hash;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;

    if (z & 0b11) != 0 {
        return false;
    }
    rng.chance(fire_num, fire_den)
}

/// Injects deterministic rare faults in `sim` / `test` builds.
/// Compiles to literal `false` in release builds (zero runtime cost).
#[cfg(any(test, feature = "sim"))]
#[macro_export]
macro_rules! buggify {
    ($rng:expr) => {
        $crate::buggify!($rng, 1, 20)
    };
    ($rng:expr, $num:expr, $den:expr) => {{
        const SITE_HASH: u64 = $crate::fnv1a_site(file!(), line!(), column!());
        $crate::buggify_hit($rng, SITE_HASH, $num, $den)
    }};
}

#[cfg(not(any(test, feature = "sim")))]
#[macro_export]
macro_rules! buggify {
    ($rng:expr) => {
        false
    };
    ($rng:expr, $num:expr, $den:expr) => {
        false
    };
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wyrand_is_strictly_deterministic() {
        let mut a = WyRand::from_seed(0xDEAD_BEEF_CAFE_BABEu64);
        let mut b = WyRand::from_seed(0xDEAD_BEEF_CAFE_BABEu64);
        for _ in 0..1_000 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn buggify_reproduces_identically_from_one_seed() {
        fn run_trace(seed: u64) -> Vec<bool> {
            let mut rng = WyRand::from_seed(seed);
            let mut hits = Vec::with_capacity(64);
            for _ in 0..64 {
                hits.push(buggify!(&mut rng, 1, 2));
            }
            hits
        }

        let mut active_seed = None;
        for seed in 0..100u64 {
            let trace = run_trace(seed);
            if trace.iter().any(|&hit| hit) {
                assert_eq!(trace, run_trace(seed));
                active_seed = Some(seed);
                break;
            }
        }
        assert!(active_seed.is_some(), "buggify never activated across 100 seeds");
    }
}
