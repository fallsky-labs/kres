#![forbid(unsafe_code)]

use kres_arena::{Fuel, FuelExhausted};
use kres_env::{BlockStore, StorageError};

pub const SECTOR_SIZE: usize = 512;
pub const SUPERBLOCK_A_LBA: u64 = 0;
pub const SUPERBLOCK_B_LBA: u64 = 1;
pub const WAL_START_LBA: u64 = 2;

pub const STRIPE_DATA_SECTORS: u64 = 4;
pub const STRIPE_STRIDE: u64 = 5; // 4 data sectors + 1 XOR parity sector

/// 112-byte authenticated header for SHA-256 hash-chained data sectors:
/// - `0..4`:   magic `"KWAL"`
/// - `4..6`:   frame kind (`1u16` LE)
/// - `6..8`:   payload_len (`u16` LE, `<= MAX_PAYLOAD_BYTES`)
/// - `8..16`:  epoch_id (`u64` LE)
/// - `16..24`: seq (`u64` LE)
/// - `24..32`: lba (`u64` LE, authenticated inside SHA-256 digest)
/// - `32..64`: prev_hash (`[u8; 32]`)
/// - `64..96`: digest (`[u8; 32]`, SHA-256 of `0..64` || `112..448`)
/// - `96..112`: reserved zero padding
pub const DATA_HEADER_BYTES: usize = 112;
pub const MAX_PAYLOAD_BYTES: usize = 336;
/// Active region covered by stripe XOR parity: 112-byte header + 336-byte payload = 448 bytes.
pub const DATA_ACTIVE_BYTES: usize = DATA_HEADER_BYTES + MAX_PAYLOAD_BYTES;

const FORMAT_VERSION: u32 = 2;
const MAGIC_SUPER: [u8; 4] = *b"KSUP";
const MAGIC_DATA: [u8; 4] = *b"KWAL";
const MAGIC_PARITY: [u8; 4] = *b"KPAR";

/// Fixed 256-bit genesis link for `seq == 1` (SHA-256("BOUNDED_KERNEL_WAL_GENESIS_V2")).
pub const GENESIS_HASH: [u8; 32] = [
    0x42, 0x4F, 0x55, 0x4E, 0x44, 0x45, 0x44, 0x5F, 0x4B, 0x45, 0x52, 0x4E, 0x45, 0x4C, 0x5F, 0x57,
    0x41, 0x4C, 0x5F, 0x47, 0x45, 0x4E, 0x45, 0x53, 0x49, 0x53, 0x5F, 0x56, 0x30, 0x30, 0x30, 0x32,
];

// ============================================================================
// 1. Pure-Rust Zero-Dependency SHA-256 (FIPS 180-4)
// ============================================================================

const SHA256_INIT: [u32; 8] = [
    0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a,
    0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
    0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
    0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
    0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7, 0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
    0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
    0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
    0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
];

struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
    const fn new() -> Self {
        Self {
            state: SHA256_INIT,
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, slot) in w.iter_mut().enumerate().take(16) {
            let j = i * 4;
            *slot = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self
            .total_bits
            .checked_add((data.len() as u64) * 8)
            .expect("sha256 length overflow");

        while !data.is_empty() {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];

            if self.buf_len == 64 {
                Self::compress(&mut self.state, &self.buf);
                self.buf_len = 0;
            }
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let total_bits = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            Self::compress(&mut self.state, &self.buf);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
        Self::compress(&mut self.state, &self.buf);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

/// Computes a pure-Rust FIPS 180-4 SHA-256 digest over disjoint slices with zero allocation.
pub fn sha256_slices(parts: &[&[u8]]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for &part in parts {
        hasher.update(part);
    }
    hasher.finalize()
}

/// Constant-time 256-bit equality comparison (no early-exit timing leak).
#[inline]
pub fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    let mut i = 0usize;
    while i < 32 {
        diff |= a[i] ^ b[i];
        i += 1;
    }
    diff == 0
}

#[inline]
fn is_all_zero(buf: &[u8]) -> bool {
    let mut acc = 0u8;
    for &b in buf {
        acc |= b;
    }
    acc == 0
}

// ============================================================================
// 2. Deterministic Stripe Geometry
// ============================================================================

#[inline]
pub fn data_lba_for_seq(seq: u64) -> u64 {
    assert!(seq >= 1, "WAL sequence numbers are 1-based");
    let zero = seq - 1;
    let stripe = zero / STRIPE_DATA_SECTORS;
    let offset = zero % STRIPE_DATA_SECTORS;
    WAL_START_LBA + stripe * STRIPE_STRIDE + offset
}

#[inline]
pub fn parity_lba_for_stripe(stripe: u64) -> u64 {
    WAL_START_LBA + stripe * STRIPE_STRIDE + STRIPE_DATA_SECTORS
}

#[inline]
pub fn max_data_seqs_for_disk(sector_count: u64) -> u64 {
    let wal_sectors = sector_count.saturating_sub(WAL_START_LBA);
    (wal_sectors / STRIPE_STRIDE) * STRIPE_DATA_SECTORS
}

// ============================================================================
// 3. Sector Encoding & Verification (Authenticated LBA + SHA-256)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Superblock {
    epoch_id: u64,
    sb_gen: u64,
    durable_seq: u64,
    durable_hash: [u8; 32],
}

fn encode_superblock(sb: Superblock, lba: u64, out: &mut [u8; SECTOR_SIZE]) {
    out.fill(0);
    out[0..4].copy_from_slice(&MAGIC_SUPER);
    out[4..8].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    out[8..16].copy_from_slice(&lba.to_le_bytes());
    out[16..24].copy_from_slice(&sb.epoch_id.to_le_bytes());
    out[24..32].copy_from_slice(&sb.sb_gen.to_le_bytes());
    out[32..40].copy_from_slice(&sb.durable_seq.to_le_bytes());
    out[40..72].copy_from_slice(&sb.durable_hash);
    let digest = sha256_slices(&[&out[0..72]]);
    out[72..104].copy_from_slice(&digest);
}

fn decode_superblock(raw: &[u8; SECTOR_SIZE], expected_lba: u64) -> Option<Superblock> {
    if raw[0..4] != MAGIC_SUPER {
        return None;
    }
    let version = u32::from_le_bytes(raw[4..8].try_into().ok()?);
    if version != FORMAT_VERSION {
        return None;
    }
    let stored_lba = u64::from_le_bytes(raw[8..16].try_into().ok()?);
    if stored_lba != expected_lba {
        return None;
    }
    let stored_digest: [u8; 32] = raw[72..104].try_into().ok()?;
    let calc_digest = sha256_slices(&[&raw[0..72]]);
    if !ct_eq_32(&stored_digest, &calc_digest) {
        return None;
    }
    Some(Superblock {
        epoch_id: u64::from_le_bytes(raw[16..24].try_into().ok()?),
        sb_gen: u64::from_le_bytes(raw[24..32].try_into().ok()?),
        durable_seq: u64::from_le_bytes(raw[32..40].try_into().ok()?),
        durable_hash: raw[40..72].try_into().ok()?,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DataHeader {
    payload_len: u16,
    epoch_id: u64,
    seq: u64,
    lba: u64,
    prev_hash: [u8; 32],
    checksum: [u8; 32],
}

fn encode_data_sector(
    epoch_id: u64,
    seq: u64,
    lba: u64,
    prev_hash: [u8; 32],
    payload: &[u8],
    out: &mut [u8; SECTOR_SIZE],
) -> [u8; 32] {
    assert!(payload.len() <= MAX_PAYLOAD_BYTES);
    out.fill(0);
    out[0..4].copy_from_slice(&MAGIC_DATA);
    out[4..6].copy_from_slice(&1u16.to_le_bytes()); // frame kind = 1 (Data)
    out[6..8].copy_from_slice(&(payload.len() as u16).to_le_bytes());
    out[8..16].copy_from_slice(&epoch_id.to_le_bytes());
    out[16..24].copy_from_slice(&seq.to_le_bytes());
    out[24..32].copy_from_slice(&lba.to_le_bytes());
    out[32..64].copy_from_slice(&prev_hash);
    out[DATA_HEADER_BYTES..DATA_HEADER_BYTES + payload.len()].copy_from_slice(payload);

    // SHA-256 covers 0..64 (magic, kind, len, epoch, seq, authenticated lba, prev_hash)
    // and 112..448 (full payload slot).
    let digest = sha256_slices(&[&out[0..64], &out[DATA_HEADER_BYTES..DATA_ACTIVE_BYTES]]);
    out[64..96].copy_from_slice(&digest);
    digest
}

fn decode_data_sector(raw: &[u8; SECTOR_SIZE], expected_lba: u64) -> Option<DataHeader> {
    if raw[0..4] != MAGIC_DATA {
        return None;
    }
    let kind = u16::from_le_bytes(raw[4..6].try_into().ok()?);
    if kind != 1 {
        return None;
    }
    let payload_len = u16::from_le_bytes(raw[6..8].try_into().ok()?);
    if (payload_len as usize) > MAX_PAYLOAD_BYTES {
        return None;
    }
    let stored_lba = u64::from_le_bytes(raw[24..32].try_into().ok()?);
    if stored_lba != expected_lba {
        return None;
    }
    let stored_digest: [u8; 32] = raw[64..96].try_into().ok()?;
    let calc_digest = sha256_slices(&[&raw[0..64], &raw[DATA_HEADER_BYTES..DATA_ACTIVE_BYTES]]);
    if !ct_eq_32(&stored_digest, &calc_digest) {
        return None;
    }
    Some(DataHeader {
        payload_len,
        epoch_id: u64::from_le_bytes(raw[8..16].try_into().ok()?),
        seq: u64::from_le_bytes(raw[16..24].try_into().ok()?),
        lba: stored_lba,
        prev_hash: raw[32..64].try_into().ok()?,
        checksum: stored_digest,
    })
}

fn encode_parity_sector(
    stripe_id: u64,
    lba: u64,
    xor_blob: &[u8; DATA_ACTIVE_BYTES],
    out: &mut [u8; SECTOR_SIZE],
) {
    out.fill(0);
    out[0..4].copy_from_slice(&MAGIC_PARITY);
    out[4..8].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    out[8..16].copy_from_slice(&stripe_id.to_le_bytes());
    out[16..24].copy_from_slice(&lba.to_le_bytes());
    out[64..SECTOR_SIZE].copy_from_slice(xor_blob);
    let digest = sha256_slices(&[&out[0..24], &out[64..SECTOR_SIZE]]);
    out[24..56].copy_from_slice(&digest);
}

fn decode_parity_sector(
    raw: &[u8; SECTOR_SIZE],
    expected_stripe: u64,
    expected_lba: u64,
) -> Option<&[u8]> {
    if raw[0..4] != MAGIC_PARITY {
        return None;
    }
    let version = u32::from_le_bytes(raw[4..8].try_into().ok()?);
    if version != FORMAT_VERSION {
        return None;
    }
    let stripe_id = u64::from_le_bytes(raw[8..16].try_into().ok()?);
    let stored_lba = u64::from_le_bytes(raw[16..24].try_into().ok()?);
    if stripe_id != expected_stripe || stored_lba != expected_lba {
        return None;
    }
    let stored_digest: [u8; 32] = raw[24..56].try_into().ok()?;
    let calc_digest = sha256_slices(&[&raw[0..24], &raw[64..SECTOR_SIZE]]);
    if !ct_eq_32(&stored_digest, &calc_digest) {
        return None;
    }
    Some(&raw[64..SECTOR_SIZE])
}

#[inline]
fn xor_into(dst: &mut [u8; DATA_ACTIVE_BYTES], src: &[u8]) {
    let mut i = 0usize;
    while i < DATA_ACTIVE_BYTES {
        dst[i] ^= src[i];
        i += 1;
    }
}

// ============================================================================
// 4. WAL State Machine & Crash-Only Epoch Recovery
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalError {
    InvalidGeometry,
    PayloadTooLarge,
    LogFull,
    FuelExhausted,
    Storage(StorageError),
    /// Disk is completely zeroed and has not been initialized with `Wal::format_empty()`.
    UnformattedDisk,
    /// Binary fail-stop: committed history or dual superblocks are corrupted beyond recovery.
    UnrecoverableCorruption { seq: u64, lba: u64 },
    /// Binary fail-stop: recovered chain hash disagrees with the verified Superblock checkpoint.
    SuperblockHashMismatch { seq: u64 },
}

impl From<FuelExhausted> for WalError {
    fn from(_: FuelExhausted) -> Self {
        WalError::FuelExhausted
    }
}

impl From<StorageError> for WalError {
    fn from(err: StorageError) -> Self {
        WalError::Storage(err)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecoveryReport {
    pub new_epoch: u64,
    pub known_durable_seq: u64,
    pub recovered_seq: u64,
    pub healed_data_sectors: u64,
    pub healed_parity_sectors: u64,
    pub truncated_tail_sectors: u64,
}

/// SHA-256 hash-chained WAL with authenticated-LBA binding and 4+1 XOR stripe parity.
pub struct Wal {
    max_seqs: u64,
    epoch_id: u64,
    sb_gen: u64,
    last_seq: u64,
    last_hash: [u8; 32],
    durable_seq: u64,
    stripe_xor: [u8; DATA_ACTIVE_BYTES],
    scratch: [u8; SECTOR_SIZE],
}

impl core::fmt::Debug for Wal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Wal")
            .field("max_seqs", &self.max_seqs)
            .field("epoch_id", &self.epoch_id)
            .field("sb_gen", &self.sb_gen)
            .field("last_seq", &self.last_seq)
            .field("durable_seq", &self.durable_seq)
            .finish_non_exhaustive()
    }
}

impl Wal {
    /// Explicitly formats an empty WAL by writing valid `seq=0` superblocks to
    /// BOTH LBA 0 and LBA 1 (and syncing). Strictly separated from `Wal::recover()`.
    pub fn format_empty<S: BlockStore>(
        storage: &mut S,
        fuel: &mut Fuel,
    ) -> Result<Self, WalError> {
        if storage.sector_size() != SECTOR_SIZE {
            return Err(WalError::InvalidGeometry);
        }
        let max_seqs = max_data_seqs_for_disk(storage.sector_count());
        if max_seqs == 0 {
            return Err(WalError::InvalidGeometry);
        }
        fuel.tick()?;

        let mut scratch = [0u8; SECTOR_SIZE];
        let initial_sb = Superblock {
            epoch_id: 0,
            sb_gen: 0,
            durable_seq: 0,
            durable_hash: GENESIS_HASH,
        };

        encode_superblock(initial_sb, SUPERBLOCK_A_LBA, &mut scratch);
        storage.write_sector(SUPERBLOCK_A_LBA, &scratch)?;
        encode_superblock(initial_sb, SUPERBLOCK_B_LBA, &mut scratch);
        storage.write_sector(SUPERBLOCK_B_LBA, &scratch)?;
        storage.sync()?;

        Ok(Self {
            max_seqs,
            epoch_id: 1,
            sb_gen: 0,
            last_seq: 0,
            last_hash: GENESIS_HASH,
            durable_seq: 0,
            stripe_xor: [0u8; DATA_ACTIVE_BYTES],
            scratch: [0u8; SECTOR_SIZE],
        })
    }

    /// Crash-only unified epoch recovery.
    ///
    /// If BOTH superblocks fail decode, scans the entire disk:
    /// - If ANY byte anywhere is non-zero -> immediately fail-stop with `UnrecoverableCorruption`.
    /// - If the entire disk is all zeros -> return `UnformattedDisk` (never silently auto-format).
    pub fn recover<S: BlockStore>(
        storage: &mut S,
        fuel: &mut Fuel,
    ) -> Result<(Self, RecoveryReport), WalError> {
        if storage.sector_size() != SECTOR_SIZE {
            return Err(WalError::InvalidGeometry);
        }
        let sector_count = storage.sector_count();
        let max_seqs = max_data_seqs_for_disk(sector_count);
        if max_seqs == 0 {
            return Err(WalError::InvalidGeometry);
        }

        // 1. Decode dual ping-pong superblocks.
        let mut sb_buf = [0u8; SECTOR_SIZE];
        storage.read_sector(SUPERBLOCK_A_LBA, &mut sb_buf)?;
        let sb_a = decode_superblock(&sb_buf, SUPERBLOCK_A_LBA);

        storage.read_sector(SUPERBLOCK_B_LBA, &mut sb_buf)?;
        let sb_b = decode_superblock(&sb_buf, SUPERBLOCK_B_LBA);

        let active_sb = match (sb_a, sb_b) {
            (Some(a), Some(b)) => {
                if (b.epoch_id, b.sb_gen, b.durable_seq) > (a.epoch_id, a.sb_gen, a.durable_seq) {
                    b
                } else {
                    a
                }
            }
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => {
                // Both superblocks failed decode: scan entire disk for ANY non-zero byte.
                let mut scan_buf = [0u8; SECTOR_SIZE];
                let mut lba = 0u64;
                while lba < sector_count {
                    fuel.tick()?;
                    storage.read_sector(lba, &mut scan_buf)?;
                    if !is_all_zero(&scan_buf) {
                        return Err(WalError::UnrecoverableCorruption { seq: 0, lba });
                    }
                    lba += 1;
                }
                return Err(WalError::UnformattedDisk);
            }
        };

        let (sb_epoch, sb_gen, known_durable_seq, known_durable_hash) = (
            active_sb.epoch_id,
            active_sb.sb_gen,
            active_sb.durable_seq,
            active_sb.durable_hash,
        );

        // 2. Scan SHA-256 hash-chained data sectors under Fuel budget.
        let mut last_seq = 0u64;
        let mut last_hash = GENESIS_HASH;
        let mut last_epoch = 0u64;
        let mut stripe_xor = [0u8; DATA_ACTIVE_BYTES];
        let mut sector = [0u8; SECTOR_SIZE];

        let mut healed_data_sectors = 0u64;
        let mut healed_parity_sectors = 0u64;
        let mut truncated_tail_sectors = 0u64;

        let mut seq = 1u64;
        while seq <= max_seqs {
            fuel.tick()?;
            let lba = data_lba_for_seq(seq);
            let stripe = (seq - 1) / STRIPE_DATA_SECTORS;
            let offset = (seq - 1) % STRIPE_DATA_SECTORS;

            if offset == 0 {
                stripe_xor.fill(0);
            }

            storage.read_sector(lba, &mut sector)?;

            let valid_header = decode_data_sector(&sector, lba).filter(|h| {
                h.seq == seq
                    && ct_eq_32(&h.prev_hash, &last_hash)
                    && h.epoch_id >= last_epoch
                    && h.epoch_id >= 1
            });

            let header = match valid_header {
                Some(h) => h,
                None => {
                    match try_heal_data_sector(
                        storage,
                        stripe,
                        offset,
                        seq,
                        last_hash,
                        last_epoch,
                        fuel,
                        &mut sector,
                    )? {
                        Some(healed) => {
                            storage.write_sector(lba, &sector)?;
                            storage.sync()?;
                            healed_data_sectors += 1;
                            healed
                        }
                        None => {
                            if seq <= known_durable_seq {
                                return Err(WalError::UnrecoverableCorruption { seq, lba });
                            }
                            if !is_all_zero(&sector) {
                                sector.fill(0);
                                storage.write_sector(lba, &sector)?;
                                storage.sync()?;
                                truncated_tail_sectors += 1;
                            }
                            break;
                        }
                    }
                }
            };

            xor_into(&mut stripe_xor, &sector[0..DATA_ACTIVE_BYTES]);
            last_seq = seq;
            last_hash = header.checksum;
            last_epoch = header.epoch_id;

            if seq == known_durable_seq && !ct_eq_32(&last_hash, &known_durable_hash) {
                return Err(WalError::SuperblockHashMismatch { seq });
            }

            if offset == STRIPE_DATA_SECTORS - 1 {
                let p_lba = parity_lba_for_stripe(stripe);
                let mut p_buf = [0u8; SECTOR_SIZE];
                storage.read_sector(p_lba, &mut p_buf)?;
                let parity_ok = decode_parity_sector(&p_buf, stripe, p_lba)
                    .map(|blob| blob == &stripe_xor[..])
                    .unwrap_or(false);
                if !parity_ok {
                    encode_parity_sector(stripe, p_lba, &stripe_xor, &mut p_buf);
                    storage.write_sector(p_lba, &p_buf)?;
                    storage.sync()?;
                    healed_parity_sectors += 1;
                }
            }

            seq += 1;
        }

        if last_seq < known_durable_seq {
            let missing_seq = last_seq + 1;
            return Err(WalError::UnrecoverableCorruption {
                seq: missing_seq,
                lba: data_lba_for_seq(missing_seq),
            });
        }

        let new_epoch = sb_epoch
            .max(last_epoch)
            .checked_add(1)
            .expect("invariant I-5: epoch_id overflow");
        let new_sb_gen = sb_gen
            .checked_add(1)
            .expect("invariant I-5: sb_gen overflow");

        let mut wal = Self {
            max_seqs,
            epoch_id: new_epoch,
            sb_gen: new_sb_gen,
            last_seq,
            last_hash,
            durable_seq: last_seq,
            stripe_xor,
            scratch: [0u8; SECTOR_SIZE],
        };

        wal.write_superblock_and_sync(storage)?;

        Ok((
            wal,
            RecoveryReport {
                new_epoch,
                known_durable_seq,
                recovered_seq: last_seq,
                healed_data_sectors,
                healed_parity_sectors,
                truncated_tail_sectors,
            },
        ))
    }

    #[inline]
    pub const fn epoch_id(&self) -> u64 {
        self.epoch_id
    }

    #[inline]
    pub const fn last_seq(&self) -> u64 {
        self.last_seq
    }

    #[inline]
    pub const fn durable_seq(&self) -> u64 {
        self.durable_seq
    }

    #[inline]
    pub const fn last_hash(&self) -> [u8; 32] {
        self.last_hash
    }

    #[inline]
    pub const fn max_seqs(&self) -> u64 {
        self.max_seqs
    }

    #[inline]
    pub const fn has_unsynced_writes(&self) -> bool {
        self.last_seq > self.durable_seq
    }

    pub fn append<S: BlockStore>(
        &mut self,
        storage: &mut S,
        payload: &[u8],
        fuel: &mut Fuel,
    ) -> Result<u64, WalError> {
        fuel.tick()?;
        if payload.len() > MAX_PAYLOAD_BYTES {
            return Err(WalError::PayloadTooLarge);
        }
        let next_seq = self
            .last_seq
            .checked_add(1)
            .expect("invariant I-5: seq overflow");
        if next_seq > self.max_seqs {
            return Err(WalError::LogFull);
        }

        let stripe = (next_seq - 1) / STRIPE_DATA_SECTORS;
        let offset = (next_seq - 1) % STRIPE_DATA_SECTORS;
        let lba = data_lba_for_seq(next_seq);

        let digest = encode_data_sector(
            self.epoch_id,
            next_seq,
            lba,
            self.last_hash,
            payload,
            &mut self.scratch,
        );
        storage.write_sector(lba, &self.scratch)?;

        let mut next_xor = if offset == 0 {
            [0u8; DATA_ACTIVE_BYTES]
        } else {
            self.stripe_xor
        };
        xor_into(&mut next_xor, &self.scratch[0..DATA_ACTIVE_BYTES]);

        if offset == STRIPE_DATA_SECTORS - 1 {
            let p_lba = parity_lba_for_stripe(stripe);
            encode_parity_sector(stripe, p_lba, &next_xor, &mut self.scratch);
            storage.write_sector(p_lba, &self.scratch)?;
        }

        self.stripe_xor = next_xor;
        self.last_seq = next_seq;
        self.last_hash = digest;
        Ok(next_seq)
    }

    pub fn commit_sync<S: BlockStore>(
        &mut self,
        storage: &mut S,
        fuel: &mut Fuel,
    ) -> Result<u64, WalError> {
        fuel.tick()?;
        if !self.has_unsynced_writes() {
            return Ok(self.durable_seq);
        }

        storage.sync()?;
        self.sb_gen = self
            .sb_gen
            .checked_add(1)
            .expect("invariant I-5: sb_gen overflow");
        self.durable_seq = self.last_seq;
        self.write_superblock_and_sync(storage)?;
        Ok(self.durable_seq)
    }

    fn write_superblock_and_sync<S: BlockStore>(&mut self, storage: &mut S) -> Result<(), WalError> {
        let sb_lba = if self.sb_gen.is_multiple_of(2) {
            SUPERBLOCK_A_LBA
        } else {
            SUPERBLOCK_B_LBA
        };
        let sb = Superblock {
            epoch_id: self.epoch_id,
            sb_gen: self.sb_gen,
            durable_seq: self.durable_seq,
            durable_hash: self.last_hash,
        };
        encode_superblock(sb, sb_lba, &mut self.scratch);
        storage.write_sector(sb_lba, &self.scratch)?;
        storage.sync()?;
        Ok(())
    }

    pub fn replay<S: BlockStore, F>(
        &self,
        storage: &mut S,
        fuel: &mut Fuel,
        mut on_record: F,
    ) -> Result<(), WalError>
    where
        F: FnMut(u64, u64, &[u8]),
    {
        let mut expected_prev = GENESIS_HASH;
        let mut buf = [0u8; SECTOR_SIZE];

        let mut seq = 1u64;
        while seq <= self.durable_seq {
            fuel.tick()?;
            let lba = data_lba_for_seq(seq);
            storage.read_sector(lba, &mut buf)?;
            let hdr =
                decode_data_sector(&buf, lba).ok_or(WalError::UnrecoverableCorruption { seq, lba })?;
            if hdr.seq != seq || !ct_eq_32(&hdr.prev_hash, &expected_prev) {
                return Err(WalError::UnrecoverableCorruption { seq, lba });
            }
            let end = DATA_HEADER_BYTES + (hdr.payload_len as usize);
            on_record(hdr.seq, hdr.epoch_id, &buf[DATA_HEADER_BYTES..end]);
            expected_prev = hdr.checksum;
            seq += 1;
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn try_heal_data_sector<S: BlockStore>(
    storage: &mut S,
    stripe: u64,
    bad_offset: u64,
    expected_seq: u64,
    expected_prev_hash: [u8; 32],
    min_epoch: u64,
    fuel: &mut Fuel,
    out_healed: &mut [u8; SECTOR_SIZE],
) -> Result<Option<DataHeader>, WalError> {
    fuel.tick()?;
    let p_lba = parity_lba_for_stripe(stripe);
    let mut p_buf = [0u8; SECTOR_SIZE];
    storage.read_sector(p_lba, &mut p_buf)?;

    let Some(parity_blob) = decode_parity_sector(&p_buf, stripe, p_lba) else {
        return Ok(None);
    };

    let mut recon = [0u8; DATA_ACTIVE_BYTES];
    recon.copy_from_slice(parity_blob);

    let mut sib_buf = [0u8; SECTOR_SIZE];
    let mut off = 0u64;
    while off < STRIPE_DATA_SECTORS {
        if off != bad_offset {
            fuel.tick()?;
            let sib_seq = stripe * STRIPE_DATA_SECTORS + off + 1;
            let sib_lba = data_lba_for_seq(sib_seq);
            storage.read_sector(sib_lba, &mut sib_buf)?;
            if decode_data_sector(&sib_buf, sib_lba).is_none() {
                return Ok(None);
            }
            xor_into(&mut recon, &sib_buf[0..DATA_ACTIVE_BYTES]);
        }
        off += 1;
    }

    out_healed.fill(0);
    out_healed[0..DATA_ACTIVE_BYTES].copy_from_slice(&recon);

    let target_lba = data_lba_for_seq(expected_seq);
    let hdr = decode_data_sector(out_healed, target_lba).filter(|h| {
        h.seq == expected_seq
            && ct_eq_32(&h.prev_hash, &expected_prev_hash)
            && h.epoch_id >= min_epoch
            && h.epoch_id >= 1
    });
    Ok(hdr)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MemDisk {
        sectors: Vec<[u8; SECTOR_SIZE]>,
    }

    impl MemDisk {
        fn new(count: usize) -> Self {
            Self {
                sectors: vec![[0u8; SECTOR_SIZE]; count],
            }
        }
    }

    impl BlockStore for MemDisk {
        fn sector_size(&self) -> usize {
            SECTOR_SIZE
        }
        fn sector_count(&self) -> u64 {
            self.sectors.len() as u64
        }
        fn read_sector(&mut self, lba: u64, out: &mut [u8]) -> Result<(), StorageError> {
            out.copy_from_slice(&self.sectors[lba as usize]);
            Ok(())
        }
        fn write_sector(&mut self, lba: u64, data: &[u8]) -> Result<(), StorageError> {
            self.sectors[lba as usize].copy_from_slice(data);
            Ok(())
        }
        fn sync(&mut self) -> Result<(), StorageError> {
            Ok(())
        }
    }

    fn hex(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for b in bytes {
            use core::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }

    #[test]
    fn sha256_matches_nist_fips_180_4_vectors() {
        assert_eq!(
            hex(&sha256_slices(&[b""])),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(&sha256_slices(&[b"abc"])),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex(&sha256_slices(&[
                b"abcdbcdecdefdefgefgh",
                b"fghighijhijkijkljklmklmnlmnomnopnopq"
            ])),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn recover_rejects_unformatted_zero_disk_and_corrupted_dual_superblocks() {
        let mut disk = MemDisk::new(16);
        let mut fuel = Fuel::new(1_000);

        // 1. All-zero disk is strictly rejected as UnformattedDisk.
        assert_eq!(
            Wal::recover(&mut disk, &mut fuel).err(),
            Some(WalError::UnformattedDisk)
        );

        // 2. Explicit format_empty writes valid seq=0 superblocks to LBA 0 and LBA 1.
        let _ = Wal::format_empty(&mut disk, &mut fuel).unwrap();
        let (mut wal, report) = Wal::recover(&mut disk, &mut fuel).unwrap();
        assert_eq!(report.recovered_seq, 0);

        wal.append(&mut disk, b"durable_payload", &mut fuel).unwrap();
        wal.commit_sync(&mut disk, &mut fuel).unwrap();

        // 3. Corrupt BOTH superblocks -> MUST fail-stop with UnrecoverableCorruption,
        // NEVER silently treat the disk as empty!
        disk.sectors[SUPERBLOCK_A_LBA as usize][10] ^= 0xFF;
        disk.sectors[SUPERBLOCK_B_LBA as usize][10] ^= 0xFF;

        assert!(matches!(
            Wal::recover(&mut disk, &mut fuel),
            Err(WalError::UnrecoverableCorruption { seq: 0, .. })
        ));
    }

    #[test]
    fn authenticated_lba_sha256_rejects_swapped_or_misdirected_sector() {
        let mut disk = MemDisk::new(16);
        let mut fuel = Fuel::new(1_000);

        let mut wal = Wal::format_empty(&mut disk, &mut fuel).unwrap();
        wal.append(&mut disk, b"record_one", &mut fuel).unwrap();
        wal.append(&mut disk, b"record_two", &mut fuel).unwrap();
        wal.commit_sync(&mut disk, &mut fuel).unwrap();

        // Copy valid SHA-256 sector of seq=1 (LBA 2) onto seq=2 (LBA 3) — simulates misdirected write.
        let src = disk.sectors[data_lba_for_seq(1) as usize];
        disk.sectors[data_lba_for_seq(2) as usize] = src;

        let err = wal
            .replay(&mut disk, &mut fuel, |_seq, _ep, _data| {})
            .unwrap_err();
        assert_eq!(
            err,
            WalError::UnrecoverableCorruption {
                seq: 2,
                lba: data_lba_for_seq(2),
            }
        );
    }
}
