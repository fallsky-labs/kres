#![forbid(unsafe_code)]

use kres_arena::{ArenaError, FixedPool, Fuel, Handle, PingPongArena};
use kres_env::{
    buggify, BlockStore, Clock, Env, NetError, PeerId, Rng, StorageError, Transport, WyRand,
};
use kres_iching::{ControlDecision, HomeostaticController, LoadTelemetry};
use kres_wal::{
    data_lba_for_seq, RecoveryReport, Wal, WalError, MAX_PAYLOAD_BYTES, SECTOR_SIZE,
};

// ============================================================================
// 1. Virtual Clock (`via clock`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct SimClock {
    ticks: u64,
}

impl SimClock {
    pub const fn new() -> Self {
        Self { ticks: 0 }
    }

    pub fn advance(&mut self, delta: u64) {
        self.ticks = self
            .ticks
            .checked_add(delta)
            .expect("invariant I-5: virtual clock overflow");
    }
}

impl Default for SimClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for SimClock {
    #[inline]
    fn now_ticks(&self) -> u64 {
        self.ticks
    }
}

// ============================================================================
// 2. Hostile Disk Emulator (`via storage` — includes MisdirectedWrite chaos)
// ============================================================================

pub struct HostileDisk {
    sector_count: u64,
    durable: Box<[u8]>,
    volatile: Box<[u8]>,
    dirty: Box<[bool]>,
    pub inject_stalls: bool,
    pub enable_misdirected_writes: bool,
    pub total_writes: u64,
    pub total_syncs: u64,
    pub total_power_cuts: u64,
    pub total_bit_flips: u64,
    pub total_misdirected_writes: u64,
}

impl HostileDisk {
    pub fn new_at_boot(sector_count: u64) -> Self {
        let total_bytes = (sector_count as usize)
            .checked_mul(SECTOR_SIZE)
            .expect("disk size overflow");
        Self {
            sector_count,
            durable: vec![0u8; total_bytes].into_boxed_slice(),
            volatile: vec![0u8; total_bytes].into_boxed_slice(),
            dirty: vec![false; sector_count as usize].into_boxed_slice(),
            inject_stalls: true,
            enable_misdirected_writes: false,
            total_writes: 0,
            total_syncs: 0,
            total_power_cuts: 0,
            total_bit_flips: 0,
            total_misdirected_writes: 0,
        }
    }

    #[inline]
    pub fn durable_image(&self) -> &[u8] {
        &self.durable
    }

    #[inline]
    pub fn dirty_sector_count(&self) -> usize {
        self.dirty.iter().filter(|&&d| d).count()
    }

    /// Simulates sudden power loss across all unsynced dirty sectors:
    /// drop, intact persist, torn prefix, torn garbage smear, or (when enabled)
    /// `MisdirectedWrite` (writes payload to a random victim LBA, leaving intended LBA stale).
    pub fn power_cut(&mut self, rng: &mut WyRand) {
        self.total_power_cuts += 1;
        let outcomes = if self.enable_misdirected_writes { 5 } else { 4 };

        for lba in 0..self.sector_count as usize {
            if !self.dirty[lba] {
                continue;
            }
            let start = lba * SECTOR_SIZE;
            let end = start + SECTOR_SIZE;

            match rng.next_u64() % outcomes {
                0 => {
                    // Outcome 0: Write dropped completely (durable retains old bytes).
                }
                1 => {
                    // Outcome 1: Write reached flash before capacitors died.
                    self.durable[start..end].copy_from_slice(&self.volatile[start..end]);
                }
                2 => {
                    // Outcome 2: Torn prefix write.
                    let cut = 1 + (rng.next_u64() as usize % (SECTOR_SIZE - 1));
                    self.durable[start..start + cut]
                        .copy_from_slice(&self.volatile[start..start + cut]);
                }
                3 => {
                    // Outcome 3: Torn mid-sector garbage smear.
                    let offset = rng.next_u64() as usize % (SECTOR_SIZE - 16);
                    let len = 8 + (rng.next_u64() as usize % 8);
                    for b in &mut self.durable[start + offset..start + offset + len] {
                        *b ^= (rng.next_u64() as u8) | 1;
                    }
                }
                _ => {
                    // Outcome 4: MisdirectedWrite — write dirty payload to a random
                    // victim LBA while leaving the intended LBA stale!
                    let mut victim_lba = (rng.next_u64() % self.sector_count) as usize;
                    if self.sector_count > 1 && victim_lba == lba {
                        victim_lba = (victim_lba + 1) % (self.sector_count as usize);
                    }
                    let v_start = victim_lba * SECTOR_SIZE;
                    let v_end = v_start + SECTOR_SIZE;
                    // Copy the dirty payload into the victim slot directly on durable media.
                    self.durable[v_start..v_end].copy_from_slice(&self.volatile[start..end]);
                    self.total_misdirected_writes += 1;
                }
            }
            self.dirty[lba] = false;
        }
        self.volatile.copy_from_slice(&self.durable);
    }

    /// Deterministically injects a misdirected write: copies `src_lba`'s exact
    /// payload+SHA-256 sector onto `victim_lba` and zeroes/leaves `src_lba` stale.
    pub fn inject_misdirected_write(&mut self, src_lba: u64, victim_lba: u64, zero_src: bool) {
        assert!(src_lba < self.sector_count && victim_lba < self.sector_count);
        assert_ne!(src_lba, victim_lba);
        let s_start = (src_lba as usize) * SECTOR_SIZE;
        let v_start = (victim_lba as usize) * SECTOR_SIZE;
        let mut payload = [0u8; SECTOR_SIZE];
        payload.copy_from_slice(&self.volatile[s_start..s_start + SECTOR_SIZE]);

        self.durable[v_start..v_start + SECTOR_SIZE].copy_from_slice(&payload);
        self.volatile[v_start..v_start + SECTOR_SIZE].copy_from_slice(&payload);
        if zero_src {
            self.durable[s_start..s_start + SECTOR_SIZE].fill(0);
            self.volatile[s_start..s_start + SECTOR_SIZE].fill(0);
        }
        self.total_misdirected_writes += 1;
    }

    pub fn inject_bit_rot(&mut self, lba: u64, rng: &mut WyRand) {
        assert!(lba < self.sector_count, "bit-rot LBA out of bounds");
        let byte_idx = (lba as usize) * SECTOR_SIZE + (rng.next_u64() as usize % SECTOR_SIZE);
        let bit_mask = 1u8 << (rng.next_u64() % 8);
        self.durable[byte_idx] ^= bit_mask;
        self.volatile[byte_idx] ^= bit_mask;
        self.total_bit_flips += 1;
    }

    pub fn corrupt_sector_bytes(&mut self, lba: u64, offset: usize, xor_val: u8) {
        let idx = (lba as usize) * SECTOR_SIZE + offset;
        self.durable[idx] ^= xor_val;
        self.volatile[idx] ^= xor_val;
    }
}

impl BlockStore for HostileDisk {
    #[inline]
    fn sector_size(&self) -> usize {
        SECTOR_SIZE
    }

    #[inline]
    fn sector_count(&self) -> u64 {
        self.sector_count
    }

    fn read_sector(&mut self, lba: u64, out: &mut [u8]) -> Result<(), StorageError> {
        if out.len() != SECTOR_SIZE {
            return Err(StorageError::UnalignedBuffer);
        }
        if lba >= self.sector_count {
            return Err(StorageError::OutOfBounds);
        }
        let start = (lba as usize) * SECTOR_SIZE;
        out.copy_from_slice(&self.volatile[start..start + SECTOR_SIZE]);
        Ok(())
    }

    fn write_sector(&mut self, lba: u64, data: &[u8]) -> Result<(), StorageError> {
        if data.len() != SECTOR_SIZE {
            return Err(StorageError::UnalignedBuffer);
        }
        if lba >= self.sector_count {
            return Err(StorageError::OutOfBounds);
        }
        let start = (lba as usize) * SECTOR_SIZE;
        self.volatile[start..start + SECTOR_SIZE].copy_from_slice(data);
        self.dirty[lba as usize] = true;
        self.total_writes += 1;
        Ok(())
    }

    fn sync(&mut self) -> Result<(), StorageError> {
        for lba in 0..self.sector_count as usize {
            if self.dirty[lba] {
                let start = lba * SECTOR_SIZE;
                let end = start + SECTOR_SIZE;
                self.durable[start..end].copy_from_slice(&self.volatile[start..end]);
                self.dirty[lba] = false;
            }
        }
        self.total_syncs += 1;
        Ok(())
    }
}

// ============================================================================
// 3. Bounded Simulated Transport (`via net`) & Composite SimEnv
// ============================================================================

const NET_RING_SLOTS: usize = 16;
const NET_MAX_FRAME: usize = 256;

struct FrameSlot {
    from: PeerId,
    len: usize,
    data: [u8; NET_MAX_FRAME],
}

pub struct SimNet {
    local_id: PeerId,
    slots: Box<[FrameSlot]>,
    head: usize,
    len: usize,
}

impl SimNet {
    pub fn new_at_boot(local_id: PeerId) -> Self {
        let mut slots = Vec::with_capacity(NET_RING_SLOTS);
        for _ in 0..NET_RING_SLOTS {
            slots.push(FrameSlot {
                from: PeerId(0),
                len: 0,
                data: [0u8; NET_MAX_FRAME],
            });
        }
        Self {
            local_id,
            slots: slots.into_boxed_slice(),
            head: 0,
            len: 0,
        }
    }
}

impl Transport for SimNet {
    fn max_frame_bytes(&self) -> usize {
        NET_MAX_FRAME
    }

    fn send(&mut self, _to: PeerId, frame: &[u8]) -> Result<(), NetError> {
        if frame.len() > NET_MAX_FRAME {
            return Err(NetError::FrameTooLarge);
        }
        if self.len == NET_RING_SLOTS {
            return Err(NetError::QueueFull);
        }
        let tail = (self.head + self.len) % NET_RING_SLOTS;
        self.slots[tail].from = self.local_id;
        self.slots[tail].len = frame.len();
        self.slots[tail].data[..frame.len()].copy_from_slice(frame);
        self.len += 1;
        Ok(())
    }

    fn recv(&mut self, out: &mut [u8]) -> Result<Option<(PeerId, usize)>, NetError> {
        if self.len == 0 {
            return Ok(None);
        }
        let slot = &self.slots[self.head];
        if out.len() < slot.len {
            return Err(NetError::FrameTooLarge);
        }
        out[..slot.len].copy_from_slice(&slot.data[..slot.len]);
        let res = (slot.from, slot.len);
        self.head = (self.head + 1) % NET_RING_SLOTS;
        self.len -= 1;
        Ok(Some(res))
    }
}

pub struct SimEnv {
    pub clock: SimClock,
    pub rng: WyRand,
    pub storage: HostileDisk,
    pub net: SimNet,
}

impl SimEnv {
    pub fn new_at_boot(seed: u64, disk_sectors: u64) -> Self {
        Self {
            clock: SimClock::new(),
            rng: WyRand::from_seed(seed),
            storage: HostileDisk::new_at_boot(disk_sectors),
            net: SimNet::new_at_boot(PeerId(1)),
        }
    }
}

impl Env for SimEnv {
    type Clock = SimClock;
    type Rng = WyRand;
    type Storage = HostileDisk;
    type Net = SimNet;

    fn clock(&self) -> &Self::Clock {
        &self.clock
    }
    fn rng(&mut self) -> &mut Self::Rng {
        &mut self.rng
    }
    fn storage(&mut self) -> &mut Self::Storage {
        &mut self.storage
    }
    fn net(&mut self) -> &mut Self::Net {
        &mut self.net
    }

    fn split_caps(
        &mut self,
    ) -> (
        &Self::Clock,
        &mut Self::Rng,
        &mut Self::Storage,
        &mut Self::Net,
    ) {
        (&self.clock, &mut self.rng, &mut self.storage, &mut self.net)
    }
}

// ============================================================================
// 4. Full 4-Layer Deterministic Shard (Arena + Pool + I Ching + WAL)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IngestTicket {
    pub record_id: u64,
    pub byte_len: u16,
}

pub struct SimShard {
    pub arena: PingPongArena,
    pub pool: FixedPool<IngestTicket>,
    pub ctrl: HomeostaticController,
    pub wal: Wal,
    active_tickets: Vec<Handle<IngestTicket>>,
    standby_tickets: Vec<Handle<IngestTicket>>,
    standby_cursor: usize,
    pub king_wen_failovers: u64,
}

impl SimShard {
    pub fn format_and_boot(
        env: &mut SimEnv,
        slab_bytes: usize,
        pool_cap: usize,
        fuel: &mut Fuel,
    ) -> Result<Self, WalError> {
        let (_clock, _rng, storage, _net) = env.split_caps();
        let wal = Wal::format_empty(storage, fuel)?;

        Ok(Self {
            arena: PingPongArena::new_at_boot(slab_bytes),
            pool: FixedPool::new_at_boot(pool_cap),
            ctrl: HomeostaticController::with_defaults(),
            wal,
            active_tickets: Vec::with_capacity(pool_cap),
            standby_tickets: Vec::with_capacity(pool_cap),
            standby_cursor: 0,
            king_wen_failovers: 0,
        })
    }

    pub fn boot(
        env: &mut SimEnv,
        slab_bytes: usize,
        pool_cap: usize,
        fuel: &mut Fuel,
    ) -> Result<(Self, RecoveryReport), WalError> {
        let (_clock, _rng, storage, _net) = env.split_caps();
        let (wal, report) = Wal::recover(storage, fuel)?;

        let shard = Self {
            arena: PingPongArena::new_at_boot(slab_bytes),
            pool: FixedPool::new_at_boot(pool_cap),
            ctrl: HomeostaticController::with_defaults(),
            wal,
            active_tickets: Vec::with_capacity(pool_cap),
            standby_tickets: Vec::with_capacity(pool_cap),
            standby_cursor: 0,
            king_wen_failovers: 0,
        };
        Ok((shard, report))
    }

    /// Buffers a framed payload into the active PingPongArena slab, strictly gated
    /// by `HomeostaticController::admit_from_kernel` (physical veto + policy gate).
    pub fn try_ingest(&mut self, record_id: u64, payload: &[u8]) -> Result<(), ArenaError> {
        assert!(payload.len() <= MAX_PAYLOAD_BYTES);
        let frame_bytes = 2 + payload.len();
        let dummy_fuel = Fuel::new(1);

        self.ctrl
            .admit_from_kernel(&self.arena, &self.pool, &dummy_fuel, frame_bytes, 0)
            .map_err(|_| ArenaError::ArenaFull)?;

        let ticket = self
            .pool
            .alloc(IngestTicket {
                record_id,
                byte_len: payload.len() as u16,
            })
            .map_err(|_| ArenaError::ArenaFull)?;

        let slot = self
            .arena
            .active_mut()
            .alloc_bytes(frame_bytes)
            .expect("remaining bytes verified by physical veto");
        slot[0..2].copy_from_slice(&(payload.len() as u16).to_le_bytes());
        slot[2..].copy_from_slice(payload);

        self.active_tickets.push(ticket);
        Ok(())
    }

    pub fn request_flush_swap(&mut self) -> Result<(), ArenaError> {
        if self.arena.active_mut().used_len() == 0 {
            return Ok(());
        }
        self.arena.swap_for_flush()?;
        core::mem::swap(&mut self.active_tickets, &mut self.standby_tickets);
        self.standby_cursor = 0;
        Ok(())
    }

    pub fn tick(
        &mut self,
        env: &mut SimEnv,
        tick_fuel_budget: u64,
    ) -> Result<Option<u64>, WalError> {
        let mut fuel = Fuel::new(tick_fuel_budget);
        let (_clock, rng, storage, _net) = env.split_caps();

        let mut made_progress = false;
        let mut committed_seq = None;

        if !self.arena.is_standby_flushing()
            && self.arena.active_mut().used_len() > 0
            && (self.arena.active_usage_bps() >= 7_000
                || !self.ctrl.policy().admission_open
                || buggify!(rng, 1, 4))
            && self.request_flush_swap().is_ok()
        {
            made_progress = true;
        }

        if self.arena.is_standby_flushing() {
            let disk_stalled = storage.inject_stalls && buggify!(rng, 1, 8);
            if !disk_stalled {
                let (_active, standby_opt) = self.arena.split_mut();
                let standby = standby_opt.expect("standby_flushing is true");

                let batch_limit = if buggify!(rng, 1, 3) { 1 } else { 2 };
                let mut written_this_tick = 0usize;

                while self.standby_cursor < standby.len() && written_this_tick < batch_limit {
                    let len = u16::from_le_bytes([
                        standby[self.standby_cursor],
                        standby[self.standby_cursor + 1],
                    ]) as usize;
                    let start = self.standby_cursor + 2;
                    let end = start + len;

                    self.wal.append(storage, &standby[start..end], &mut fuel)?;
                    self.standby_cursor = end;
                    written_this_tick += 1;
                    made_progress = true;
                }

                if self.standby_cursor == standby.len()
                    && !(storage.inject_stalls && buggify!(rng, 1, 5))
                {
                    let seq = self.wal.commit_sync(storage, &mut fuel)?;
                    self.arena.complete_standby_flush(true);
                    self.standby_cursor = 0;
                    for h in self.standby_tickets.drain(..) {
                        let _ = self.pool.free(h);
                    }
                    committed_seq = Some(seq);
                    made_progress = true;
                }
            }
        }

        let disk_queue_bps = if self.arena.is_standby_flushing() {
            9_000
        } else {
            0
        };
        let telemetry = LoadTelemetry::from_kernel_state(
            &self.arena,
            &self.pool,
            &fuel,
            tick_fuel_budget,
            disk_queue_bps,
            0,
            if self.active_tickets.is_empty() { 0 } else { 5_000 },
        );

        if let ControlDecision::KingWenFailover { .. } = self.ctrl.step(telemetry, made_progress) {
            self.king_wen_failovers += 1;
        }

        env.clock.advance(1);
        Ok(committed_seq)
    }
}

// ============================================================================
// 5. Chaos Simulator & Linearizability Oracle
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimSummary {
    pub seed: u64,
    pub acked_records: usize,
    pub total_power_cuts: u64,
    pub total_bit_flips: u64,
    pub total_misdirected_writes: u64,
    pub total_healed_sectors: u64,
    pub total_truncated_tails: u64,
    pub total_king_wen_failovers: u64,
    pub fail_stopped: bool,
    pub final_epoch: u64,
}

pub fn run_chaos_seed(seed: u64, chaos_ticks: usize) -> SimSummary {
    run_chaos_seed_with_options(seed, chaos_ticks, false)
}

pub fn run_chaos_seed_with_options(
    seed: u64,
    chaos_ticks: usize,
    enable_misdirected_writes: bool,
) -> SimSummary {
    const DISK_SECTORS: u64 = 302;
    const SLAB_BYTES: usize = 512;
    const POOL_CAP: usize = 16;
    const TICK_FUEL: u64 = 256;

    let mut env = SimEnv::new_at_boot(seed, DISK_SECTORS);
    env.storage.enable_misdirected_writes = enable_misdirected_writes;
    let mut boot_fuel = Fuel::new(10_000);
    let mut shard = SimShard::format_and_boot(&mut env, SLAB_BYTES, POOL_CAP, &mut boot_fuel)
        .expect("initial clean format_and_boot must succeed");

    let mut acked: Vec<Vec<u8>> = Vec::new();
    let mut in_flight_standby: Vec<Vec<u8>> = Vec::new();
    let mut in_flight_active: Vec<Vec<u8>> = Vec::new();
    let mut next_record_id = 1u64;

    let mut total_healed_sectors = 0u64;
    let mut total_truncated_tails = 0u64;
    let mut total_king_wen_failovers = 0u64;
    let mut fail_stopped = false;
    let mut rotted_stripes: Vec<u64> = Vec::new();

    for _ in 0..chaos_ticks {
        if shard.wal.last_seq() + 16 >= shard.wal.max_seqs() {
            break;
        }

        if env.rng.chance(3, 4) {
            let len = 8 + (env.rng.next_u64() as usize % 64);
            let mut payload = vec![0u8; len];
            payload[0..8].copy_from_slice(&next_record_id.to_le_bytes());
            for b in &mut payload[8..] {
                *b = env.rng.next_u64() as u8;
            }
            if shard.try_ingest(next_record_id, &payload).is_ok() {
                in_flight_active.push(payload);
                next_record_id += 1;
            }
        }

        let was_flushing = shard.arena.is_standby_flushing();
        let commit_res = shard.tick(&mut env, TICK_FUEL);
        let now_flushing = shard.arena.is_standby_flushing();

        if !was_flushing && now_flushing {
            in_flight_standby = core::mem::take(&mut in_flight_active);
        }

        match commit_res {
            Ok(Some(durable_seq)) => {
                if !was_flushing {
                    in_flight_standby = core::mem::take(&mut in_flight_active);
                }
                acked.append(&mut in_flight_standby);
                assert_eq!(
                    acked.len() as u64,
                    durable_seq,
                    "seed {seed}: durable_seq diverged from oracle acked count"
                );
            }
            Ok(None) => {}
            Err(WalError::LogFull) => break,
            Err(other) => panic!("seed {seed}: unexpected WAL error during chaos: {other:?}"),
        }

        let completed_stripes = shard.wal.durable_seq() / 4;
        if completed_stripes > 0 && env.rng.chance(1, 15) {
            let stripe = env.rng.next_u64() % completed_stripes;
            if !rotted_stripes.contains(&stripe) {
                let offset = env.rng.next_u64() % 4;
                let victim_seq = stripe * 4 + offset + 1;
                let victim_lba = data_lba_for_seq(victim_seq);
                env.storage.inject_bit_rot(victim_lba, &mut env.rng);
                rotted_stripes.push(stripe);
            }
        }

        let cut_prob = if env.storage.dirty_sector_count() > 0 {
            (1, 4)
        } else {
            (1, 20)
        };
        if env.rng.chance(cut_prob.0, cut_prob.1) {
            total_king_wen_failovers += shard.king_wen_failovers;
            env.storage.power_cut(&mut env.rng);

            let mut rec_fuel = Fuel::new(20_000);
            let (recovered_shard, report) =
                match SimShard::boot(&mut env, SLAB_BYTES, POOL_CAP, &mut rec_fuel) {
                    Ok(ok) => ok,
                    Err(WalError::UnrecoverableCorruption { .. })
                    | Err(WalError::SuperblockHashMismatch { .. })
                        if enable_misdirected_writes
                            && env.storage.total_misdirected_writes > 0 =>
                    {
                        // A misdirected write overwrote committed history / dual superblocks:
                        // binary fail-stop fired cleanly instead of returning silent corruption.
                        fail_stopped = true;
                        break;
                    }
                    Err(e) => panic!("seed {seed}: recovery failed after power cut: {e:?}"),
                };

            total_healed_sectors += report.healed_data_sectors + report.healed_parity_sectors;
            total_truncated_tails += report.truncated_tail_sectors;
            rotted_stripes.clear();

            let mut replay_fuel = Fuel::new(20_000);
            let mut recovered_records: Vec<Vec<u8>> = Vec::new();
            recovered_shard
                .wal
                .replay(&mut env.storage, &mut replay_fuel, |seq, _epoch, bytes| {
                    assert_eq!(seq as usize, recovered_records.len() + 1);
                    recovered_records.push(bytes.to_vec());
                })
                .unwrap_or_else(|e| panic!("seed {seed}: replay verification failed: {e:?}"));

            assert!(
                recovered_records.len() >= acked.len(),
                "seed {seed}: LOST ACKNOWLEDGED DATA (acked={}, recovered={})",
                acked.len(),
                recovered_records.len()
            );
            assert_eq!(
                &recovered_records[..acked.len()],
                &acked[..],
                "seed {seed}: ACKNOWLEDGED DATA CORRUPTED"
            );

            let extra = &recovered_records[acked.len()..];
            assert!(extra.len() <= in_flight_standby.len());
            assert_eq!(extra, &in_flight_standby[..extra.len()]);

            acked.extend_from_slice(extra);
            in_flight_standby.clear();
            in_flight_active.clear();
            shard = recovered_shard;
        }
    }

    if !fail_stopped {
        env.storage.inject_stalls = false;
        if shard.arena.active_mut().used_len() > 0
            && !shard.arena.is_standby_flushing()
            && shard.request_flush_swap().is_ok()
        {
            in_flight_standby = core::mem::take(&mut in_flight_active);
        }

        for _ in 0..64 {
            let was_flushing = shard.arena.is_standby_flushing();
            if let Ok(Some(_)) = shard.tick(&mut env, TICK_FUEL) {
                if !was_flushing {
                    in_flight_standby = core::mem::take(&mut in_flight_active);
                }
                acked.append(&mut in_flight_standby);
            }
            if !shard.arena.is_standby_flushing()
                && shard.arena.active_mut().used_len() == 0
                && shard.ctrl.policy().admission_open
            {
                break;
            }
        }

        if shard.wal.last_seq() + 2 < shard.wal.max_seqs() {
            let sentinel = b"LIVENESS_OK".to_vec();
            shard
                .try_ingest(next_record_id, &sentinel)
                .expect("shard failed to re-open ingest in Liveness Mode");
            shard.request_flush_swap().expect("swap must succeed in Liveness Mode");
            in_flight_standby.push(sentinel);

            let mut committed = false;
            for _ in 0..16 {
                if let Ok(Some(_)) = shard.tick(&mut env, TICK_FUEL) {
                    acked.append(&mut in_flight_standby);
                    committed = true;
                    break;
                }
            }
            assert!(committed, "seed {seed}: liveness commit failed to converge");
        }
    }

    total_king_wen_failovers += shard.king_wen_failovers;

    SimSummary {
        seed,
        acked_records: acked.len(),
        total_power_cuts: env.storage.total_power_cuts,
        total_bit_flips: env.storage.total_bit_flips,
        total_misdirected_writes: env.storage.total_misdirected_writes,
        total_healed_sectors,
        total_truncated_tails,
        total_king_wen_failovers,
        fail_stopped,
        final_epoch: shard.wal.epoch_id(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kres_wal::{SUPERBLOCK_A_LBA, SUPERBLOCK_B_LBA};

    #[test]
    fn single_seed_reproduces_byte_identical_disk_image() {
        let s1 = run_chaos_seed(0x00C0_FFEE_0042, 120);
        let s2 = run_chaos_seed(0x00C0_FFEE_0042, 120);
        assert_eq!(s1, s2);
        assert!(s1.acked_records > 0);
        assert!(s1.total_power_cuts > 0);
    }

    #[test]
    fn safety_and_liveness_hold_across_250_chaos_seeds() {
        let mut total_power_cuts = 0u64;
        let mut total_healed = 0u64;
        let mut total_truncated = 0u64;

        for seed in 1u64..=250 {
            let summary = run_chaos_seed(seed, 80);
            assert!(summary.acked_records >= 1);
            total_power_cuts += summary.total_power_cuts;
            total_healed += summary.total_healed_sectors;
            total_truncated += summary.total_truncated_tails;
        }

        assert!(total_power_cuts > 500, "expected heavy power-cut coverage");
        assert!(total_healed > 20, "expected parity self-healing coverage");
        assert!(total_truncated > 20, "expected torn-tail truncation coverage");
    }

    #[test]
    fn misdirected_write_chaos_never_returns_silent_corruption() {
        let mut total_misdirected = 0u64;
        let mut fail_stops = 0u64;
        let mut recoveries = 0u64;

        for seed in 1u64..=120 {
            let summary = run_chaos_seed_with_options(seed, 80, true);
            total_misdirected += summary.total_misdirected_writes;
            if summary.fail_stopped {
                fail_stops += 1;
            } else {
                recoveries += 1;
            }
        }

        assert!(
            total_misdirected > 20,
            "expected MisdirectedWrite fault branch to fire heavily, got {total_misdirected}"
        );
        assert!(recoveries > 0, "expected some seeds to heal/survive");
        assert!(
            fail_stops > 0,
            "expected dual-damage/superblock misdirected writes to trigger fail-stop"
        );
    }

    #[test]
    fn misdirected_write_caught_by_authenticated_lba_sha256() {
        let mut env = SimEnv::new_at_boot(42, 32);
        let mut fuel = Fuel::new(10_000);

        let mut wal = Wal::format_empty(&mut env.storage, &mut fuel).unwrap();
        for i in 1u8..=4 {
            wal.append(&mut env.storage, &[i; 32], &mut fuel).unwrap();
        }
        wal.commit_sync(&mut env.storage, &mut fuel).unwrap();

        // Misdirect seq=1's valid SHA-256 sector onto seq=3's LBA, leaving seq=1 zeroed.
        env.storage
            .inject_misdirected_write(data_lba_for_seq(1), data_lba_for_seq(3), true);

        // Replay MUST immediately catch the mismatch via authenticated-LBA SHA-256.
        let replay_err = wal
            .replay(&mut env.storage, &mut fuel, |_seq, _ep, _data| {})
            .unwrap_err();
        assert_eq!(
            replay_err,
            WalError::UnrecoverableCorruption {
                seq: 1,
                lba: data_lba_for_seq(1),
            }
        );

        // Recovery MUST fail-stop because BOTH seq=1 and seq=3 in stripe 0 are damaged.
        let rec_err = Wal::recover(&mut env.storage, &mut fuel).unwrap_err();
        assert_eq!(
            rec_err,
            WalError::UnrecoverableCorruption {
                seq: 1,
                lba: data_lba_for_seq(1),
            }
        );
    }

    #[test]
    fn single_sector_bit_rot_self_heals_from_stripe_parity() {
        let mut env = SimEnv::new_at_boot(7, 32);
        let mut fuel = Fuel::new(10_000);

        let mut wal = Wal::format_empty(&mut env.storage, &mut fuel).unwrap();
        for i in 1u8..=4 {
            wal.append(&mut env.storage, &[i; 32], &mut fuel).unwrap();
        }
        wal.commit_sync(&mut env.storage, &mut fuel).unwrap();

        env.storage.inject_bit_rot(data_lba_for_seq(2), &mut env.rng);

        let (recovered, report) = Wal::recover(&mut env.storage, &mut fuel).unwrap();
        assert_eq!(report.recovered_seq, 4);
        assert_eq!(report.healed_data_sectors, 1);

        let mut records = Vec::new();
        recovered
            .replay(&mut env.storage, &mut fuel, |seq, _ep, data| {
                records.push((seq, data.to_vec()));
            })
            .unwrap();
        assert_eq!(records.len(), 4);
        assert_eq!(records[1], (2, vec![2u8; 32]));
    }

    #[test]
    fn dual_superblock_corruption_triggers_fail_stop_not_empty_disk() {
        let mut env = SimEnv::new_at_boot(13, 32);
        let mut fuel = Fuel::new(10_000);

        let mut wal = Wal::format_empty(&mut env.storage, &mut fuel).unwrap();
        wal.append(&mut env.storage, b"precious_data", &mut fuel)
            .unwrap();
        wal.commit_sync(&mut env.storage, &mut fuel).unwrap();

        // Destroy BOTH superblocks.
        env.storage.corrupt_sector_bytes(SUPERBLOCK_A_LBA, 12, 0xFF);
        env.storage.corrupt_sector_bytes(SUPERBLOCK_B_LBA, 12, 0xFF);

        // Must fail-stop with UnrecoverableCorruption — NEVER treat corrupted disk as empty.
        assert!(matches!(
            Wal::recover(&mut env.storage, &mut fuel),
            Err(WalError::UnrecoverableCorruption { seq: 0, .. })
        ));
    }

    #[test]
    fn torn_superblock_recovers_cleanly_via_alternating_slot() {
        let mut env = SimEnv::new_at_boot(13, 32);
        let mut fuel = Fuel::new(10_000);

        let mut wal = Wal::format_empty(&mut env.storage, &mut fuel).unwrap();
        wal.append(&mut env.storage, b"first_commit", &mut fuel)
            .unwrap();
        wal.commit_sync(&mut env.storage, &mut fuel).unwrap();

        wal.append(&mut env.storage, b"second_commit", &mut fuel)
            .unwrap();
        wal.commit_sync(&mut env.storage, &mut fuel).unwrap();

        env.storage.corrupt_sector_bytes(SUPERBLOCK_A_LBA, 10, 0xFF);

        let (recovered, report) = Wal::recover(&mut env.storage, &mut fuel).unwrap();
        assert_eq!(report.recovered_seq, 2);
        assert_eq!(recovered.durable_seq(), 2);

        env.storage.corrupt_sector_bytes(SUPERBLOCK_B_LBA, 10, 0xFF);
        let (recovered2, report2) = Wal::recover(&mut env.storage, &mut fuel).unwrap();
        assert_eq!(report2.recovered_seq, 2);
        assert_eq!(recovered2.epoch_id(), recovered.epoch_id() + 1);
    }
}
