#![forbid(unsafe_code)]

use kres_arena::{FixedPool, Fuel, PingPongArena};

/// Mask restricting hexagram values strictly to the low 6 bits (0..=63).
pub const MASK_6: u8 = 0b0011_1111;
/// Full saturation in integer basis points (100.00%).
pub const MAX_BPS: u16 = 10_000;
/// Total number of 6-bit hexagram states (2^6).
pub const STATE_COUNT: usize = 64;
/// Total number of canonical orbits under the Klein Four-Group V_4.
pub const ORBIT_COUNT: usize = 20;

// ============================================================================
// 1. Hexagram Lines & 4-Valued Tipping Logic (6, 7, 8, 9)
// ============================================================================

/// The 6 physical pressure axes mapped onto Lower (Internal) and Upper (External) trigrams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Line {
    /// Line 1 (Internal Init): PingPongArena active slab saturation.
    ScratchArena = 0,
    /// Line 2 (Internal Core): FixedPool slot occupancy.
    PoolDepth = 1,
    /// Line 3 (Internal Fault Line): Step Fuel depletion pressure.
    FuelPressure = 2,
    /// Line 4 (External Border): Disk / WAL flush queue saturation.
    DiskQueue = 3,
    /// Line 5 (External Peak): Peer / network replication lag.
    PeerLag = 4,
    /// Line 6 (External Overshoot): Incoming client ingest rate.
    ClientIngest = 5,
}

impl Line {
    pub const ALL: [Line; 6] = [
        Line::ScratchArena,
        Line::PoolDepth,
        Line::FuelPressure,
        Line::DiskQueue,
        Line::PeerLag,
        Line::ClientIngest,
    ];

    #[inline]
    pub const fn bit_mask(self) -> u8 {
        1u8 << (self as u8)
    }
}

/// Classical 4-valued I Ching line state encoding polarity and transition momentum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum LineState {
    /// Depleted / cooled to floor (`state = 0, tipping = 1`) -> flips to Yang (1) on next tick.
    OldYin = 6,
    /// Active / healthy (`state = 1, tipping = 0`) -> stays Yang (1).
    YoungYang = 7,
    /// Draining / backpressure and healthy (`state = 0, tipping = 0`) -> stays Yin (0).
    YoungYin = 8,
    /// Saturated past ceiling (`state = 1, tipping = 1`) -> flips to Yin (0) on next tick.
    OldYang = 9,
}

impl LineState {
    #[inline]
    pub const fn is_active_yang(self) -> bool {
        matches!(self, LineState::YoungYang | LineState::OldYang)
    }

    #[inline]
    pub const fn is_tipping(self) -> bool {
        matches!(self, LineState::OldYin | LineState::OldYang)
    }
}

// ============================================================================
// 2. 12-Bit LoadRegister (6-Bit State + 6-Bit Tipping Mask)
// ============================================================================

/// Closed-world 12-bit register:
/// - Low 6 bits (`state`):   1 = Yang (Active/Open), 0 = Yin (Drain/Backpressure)
/// - High 6 bits (`tipping`): 1 = Old Line (crossed hysteresis threshold -> must invert via XOR)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadRegister {
    state: u8,
    tipping: u8,
}

impl LoadRegister {
    pub const ALL_ACTIVE: Self = Self {
        state: MASK_6,
        tipping: 0,
    };

    pub const ALL_DRAIN: Self = Self {
        state: 0,
        tipping: 0,
    };

    #[inline]
    pub const fn new(state: u8, tipping: u8) -> Self {
        Self {
            state: state & MASK_6,
            tipping: tipping & MASK_6,
        }
    }

    #[inline]
    pub const fn pack_u12(self) -> u16 {
        (self.state as u16) | ((self.tipping as u16) << 6)
    }

    #[inline]
    pub const fn unpack_u12(raw: u16) -> Self {
        Self {
            state: (raw as u8) & MASK_6,
            tipping: ((raw >> 6) as u8) & MASK_6,
        }
    }

    #[inline]
    pub const fn state(self) -> u8 {
        self.state
    }

    #[inline]
    pub const fn tipping(self) -> u8 {
        self.tipping
    }

    #[inline]
    pub const fn lower_trigram(self) -> u8 {
        self.state & 0b0000_0111
    }

    #[inline]
    pub const fn upper_trigram(self) -> u8 {
        (self.state >> 3) & 0b0000_0111
    }

    #[inline]
    pub const fn next_state(self) -> u8 {
        (self.state ^ self.tipping) & MASK_6
    }

    #[inline]
    pub const fn advance(self) -> Self {
        Self {
            state: self.next_state(),
            tipping: 0,
        }
    }

    #[inline]
    pub const fn line_state(self, line: Line) -> LineState {
        let mask = line.bit_mask();
        let is_yang = (self.state & mask) != 0;
        let is_old = (self.tipping & mask) != 0;
        match (is_yang, is_old) {
            (false, true) => LineState::OldYin,
            (true, false) => LineState::YoungYang,
            (false, false) => LineState::YoungYin,
            (true, true) => LineState::OldYang,
        }
    }

    #[inline]
    pub const fn is_active(self, line: Line) -> bool {
        (self.state & line.bit_mask()) != 0
    }

    #[inline]
    pub const fn boundary_tension(self) -> u8 {
        (self.state >> 1) & 0b0000_1111
    }

    #[inline]
    pub const fn nuclear_hexagram(self) -> u8 {
        let lower_nuc = (self.state >> 1) & 0b0000_0111;
        let upper_nuc = (self.state >> 2) & 0b0000_0111;
        lower_nuc | (upper_nuc << 3)
    }

    #[inline]
    pub const fn correspondence_xor(self) -> u8 {
        (self.lower_trigram() ^ self.upper_trigram()) & 0b0000_0111
    }
}

// ============================================================================
// 3. Klein Four-Group (V_4) Symmetry Operators & King Wen Failover
// ============================================================================

#[inline]
pub const fn cuo(state: u8) -> u8 {
    (!state) & MASK_6
}

#[inline]
pub const fn zong(state: u8) -> u8 {
    (state & MASK_6).reverse_bits() >> 2
}

#[inline]
pub const fn cuo_zong(state: u8) -> u8 {
    cuo(zong(state))
}

#[inline]
pub const fn is_palindrome(state: u8) -> bool {
    let s = state & MASK_6;
    zong(s) == s
}

#[inline]
pub const fn is_anti_palindrome(state: u8) -> bool {
    let s = state & MASK_6;
    zong(s) == cuo(s)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KingWenAction {
    /// Tier 1 (28 pairs): Load-conserving scheduling swap (`Zong`).
    ZongSwap(u8),
    /// Tier 2 (4 palindrome traps): Full posture inversion (`Cuo`) to break deadlock.
    CuoReset(u8),
}

impl KingWenAction {
    #[inline]
    pub const fn target_state(self) -> u8 {
        match self {
            KingWenAction::ZongSwap(s) | KingWenAction::CuoReset(s) => s,
        }
    }
}

#[inline]
pub const fn king_wen_recover(state: u8) -> KingWenAction {
    let s = state & MASK_6;
    let swapped = zong(s);
    if swapped != s {
        KingWenAction::ZongSwap(swapped)
    } else {
        KingWenAction::CuoReset(cuo(s))
    }
}

#[inline]
pub const fn king_wen_partner(state: u8) -> u8 {
    king_wen_recover(state).target_state()
}

// ============================================================================
// 4. Compile-Time 20-Orbit V_4 Canonicalization
// ============================================================================

#[inline]
pub const fn canonical_rep(state: u8) -> u8 {
    let a = state & MASK_6;
    let b = zong(a);
    let c = cuo(a);
    let d = cuo(b);
    let m1 = if a < b { a } else { b };
    let m2 = if c < d { c } else { d };
    if m1 < m2 { m1 } else { m2 }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrbitKind {
    Generic4,
    Palindrome2,
    AntiPalindrome2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OrbitId(u8);

impl OrbitId {
    #[inline]
    pub const fn from_state(state: u8) -> Self {
        Self(STATE_TO_ORBIT[(state & MASK_6) as usize])
    }

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub const fn representative(self) -> u8 {
        ORBIT_REPS[self.0 as usize]
    }

    #[inline]
    pub const fn kind(self) -> OrbitKind {
        let rep = self.representative();
        if is_palindrome(rep) {
            OrbitKind::Palindrome2
        } else if is_anti_palindrome(rep) {
            OrbitKind::AntiPalindrome2
        } else {
            OrbitKind::Generic4
        }
    }

    #[inline]
    pub const fn size(self) -> u8 {
        match self.kind() {
            OrbitKind::Generic4 => 4,
            OrbitKind::Palindrome2 | OrbitKind::AntiPalindrome2 => 2,
        }
    }
}

const fn build_orbit_tables() -> ([u8; ORBIT_COUNT], [u8; STATE_COUNT]) {
    let mut reps = [0u8; ORBIT_COUNT];
    let mut state_to_orbit = [0u8; STATE_COUNT];
    let mut count = 0usize;

    let mut s = 0u8;
    while s < STATE_COUNT as u8 {
        let rep = canonical_rep(s);
        let mut found = None;
        let mut i = 0usize;
        while i < count {
            if reps[i] == rep {
                found = Some(i);
                break;
            }
            i += 1;
        }

        let orbit_idx = match found {
            Some(idx) => idx,
            None => {
                reps[count] = rep;
                let idx = count;
                count += 1;
                idx
            }
        };

        state_to_orbit[s as usize] = orbit_idx as u8;
        s += 1;
    }

    assert!(
        count == ORBIT_COUNT,
        "Burnside V_4 invariant: must produce exactly 20 orbits"
    );
    (reps, state_to_orbit)
}

const ORBIT_TABLES: ([u8; ORBIT_COUNT], [u8; STATE_COUNT]) = build_orbit_tables();
pub const ORBIT_REPS: [u8; ORBIT_COUNT] = ORBIT_TABLES.0;
pub const STATE_TO_ORBIT: [u8; STATE_COUNT] = ORBIT_TABLES.1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OrbitPolicyTable<P> {
    entries: [P; ORBIT_COUNT],
}

impl<P> OrbitPolicyTable<P> {
    pub const fn new(entries: [P; ORBIT_COUNT]) -> Self {
        Self { entries }
    }

    #[inline]
    pub const fn get(&self, state: u8) -> &P {
        &self.entries[OrbitId::from_state(state).index()]
    }

    #[inline]
    pub fn get_mut(&mut self, state: u8) -> &mut P {
        &mut self.entries[OrbitId::from_state(state).index()]
    }
}

// ============================================================================
// 5. Sensor (`obs`) vs. Actuator (`policy`) Split Registers
// ============================================================================

/// Read-only hardware telemetry register classified into the 20 V_4 orbits.
///
/// `Zong`/`Cuo` failover NEVER mutates `obs`; only measured hardware telemetry
/// advancing through hysteresis bands updates it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SensorState {
    reg: LoadRegister,
}

impl SensorState {
    pub const ALL_CLEAR: Self = Self {
        reg: LoadRegister::ALL_ACTIVE,
    };

    #[inline]
    pub const fn new(state: u8, tipping: u8) -> Self {
        Self {
            reg: LoadRegister::new(state, tipping),
        }
    }

    #[inline]
    pub const fn register(&self) -> LoadRegister {
        self.reg
    }

    #[inline]
    pub const fn state(&self) -> u8 {
        self.reg.state()
    }

    #[inline]
    pub const fn tipping(&self) -> u8 {
        self.reg.tipping()
    }

    #[inline]
    pub const fn orbit(&self) -> OrbitId {
        OrbitId::from_state(self.reg.state())
    }

    #[inline]
    pub const fn line_state(&self, line: Line) -> LineState {
        self.reg.line_state(line)
    }

    #[inline]
    pub const fn is_healthy(&self, line: Line) -> bool {
        self.reg.is_active(line)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum FlushPriority {
    Normal = 0,
    High = 1,
    Urgent = 2,
}

/// Controllable actuator posture register (`policy`).
///
/// Only controllable scheduling levers live here: admission gate, flush priority,
/// batch size, and backoff. `Zong`/`Cuo` failover swaps scheduling priority or trips
/// intake circuit-breakers purely within this register.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActuatorPosture {
    bits: u8,
    pub admission_open: bool,
    pub flush_priority: FlushPriority,
    pub batch_size: u16,
    pub backoff_ticks: u16,
}

impl ActuatorPosture {
    pub const OPEN_ALL: Self = Self::from_bits(MASK_6);

    /// Derives concrete actuator levers strictly from a 6-bit policy word:
    /// - Lower trigram (bits 0..3): internal capacity gates (arena, pool, fuel)
    /// - Upper trigram (bits 3..6): external/intake gates (disk, peer, ingest)
    #[inline]
    pub const fn from_bits(raw: u8) -> Self {
        let bits = raw & MASK_6;
        let arena_gate = (bits & Line::ScratchArena.bit_mask()) != 0;
        let pool_gate = (bits & Line::PoolDepth.bit_mask()) != 0;
        let disk_gate = (bits & Line::DiskQueue.bit_mask()) != 0;
        let ingest_gate = (bits & Line::ClientIngest.bit_mask()) != 0;

        let admission_open = arena_gate && pool_gate && ingest_gate;
        let flush_priority = if !arena_gate && !disk_gate {
            FlushPriority::Urgent
        } else if !disk_gate || !arena_gate {
            FlushPriority::High
        } else {
            FlushPriority::Normal
        };

        let active_count = bits.count_ones() as u16;
        let batch_size = if active_count >= 5 {
            8
        } else if active_count >= 3 {
            4
        } else if active_count >= 1 {
            2
        } else {
            1
        };

        let backoff_ticks = match flush_priority {
            FlushPriority::Normal => 0,
            FlushPriority::High => 1,
            FlushPriority::Urgent => 4,
        };

        Self {
            bits,
            admission_open,
            flush_priority,
            batch_size,
            backoff_ticks,
        }
    }

    #[inline]
    pub const fn bits(&self) -> u8 {
        self.bits
    }

    #[inline]
    pub const fn is_gate_open(&self, line: Line) -> bool {
        (self.bits & line.bit_mask()) != 0
    }
}

// ============================================================================
// 6. Hard Physical Veto Layer (Cannot Be Overridden by Posture Flips)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysicalSnapshot {
    pub arena_remaining: usize,
    pub standby_flushing: bool,
    pub pool_active: usize,
    pub pool_retired: usize,
    pub pool_capacity: usize,
    pub fuel_remaining: u64,
}

impl PhysicalSnapshot {
    pub fn from_kernel<T>(arena: &PingPongArena, pool: &FixedPool<T>, fuel: &Fuel) -> Self {
        Self {
            arena_remaining: arena.active_remaining(),
            standby_flushing: arena.is_standby_flushing(),
            pool_active: pool.active_count(),
            pool_retired: pool.retired_count(),
            pool_capacity: pool.capacity(),
            fuel_remaining: fuel.remaining(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdmissionVeto {
    /// Physical hardware veto: active arena slab lacks space.
    ArenaFull { remaining: usize, needed: usize },
    /// Physical hardware veto: pool has zero free slots (active + retired == capacity).
    PoolFull {
        active: usize,
        retired: usize,
        capacity: usize,
    },
    /// Physical hardware veto: fuel tank lacks required budget.
    FuelEmpty { remaining: u64, needed: u64 },
    /// Actuator posture closed the intake circuit-breaker.
    PolicyClosed,
}

// ============================================================================
// 7. Hysteresis Bands, Telemetry & Homeostatic Controller
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HysteresisBand {
    pub low_bps: u16,
    pub high_bps: u16,
}

impl HysteresisBand {
    pub const DEFAULT: Self = Self::new(4_000, 8_500);

    pub const fn new(low_bps: u16, high_bps: u16) -> Self {
        assert!(low_bps < high_bps, "hysteresis requires low_bps < high_bps");
        assert!(high_bps <= MAX_BPS, "high_bps cannot exceed 10_000 (100%)");
        Self { low_bps, high_bps }
    }

    #[inline]
    pub const fn is_tipping(self, currently_yang: bool, usage_bps: u16) -> bool {
        if currently_yang {
            usage_bps >= self.high_bps
        } else {
            usage_bps <= self.low_bps
        }
    }
}

#[inline]
pub const fn fuel_usage_bps(fuel: &Fuel, tick_budget: u64) -> u16 {
    if tick_budget == 0 {
        return MAX_BPS;
    }
    let remaining = fuel.remaining();
    let spent = tick_budget.saturating_sub(remaining);
    let bps = ((spent as u128) * (MAX_BPS as u128)) / (tick_budget as u128);
    if bps > MAX_BPS as u128 {
        MAX_BPS
    } else {
        bps as u16
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadTelemetry {
    pub usage_bps: [u16; 6],
}

impl LoadTelemetry {
    pub const ZERO: Self = Self { usage_bps: [0; 6] };

    pub const fn new(usage_bps: [u16; 6]) -> Self {
        Self { usage_bps }
    }

    pub fn from_kernel_state<T>(
        arena: &PingPongArena,
        pool: &FixedPool<T>,
        fuel: &Fuel,
        fuel_tick_budget: u64,
        disk_queue_bps: u16,
        peer_lag_bps: u16,
        client_ingest_bps: u16,
    ) -> Self {
        let mut arena_bps = arena.active_usage_bps();
        if arena.is_standby_flushing() && arena_bps >= 8_500 {
            arena_bps = MAX_BPS;
        }

        Self {
            usage_bps: [
                arena_bps.min(MAX_BPS),
                pool.usage_bps().min(MAX_BPS),
                fuel_usage_bps(fuel, fuel_tick_budget),
                disk_queue_bps.min(MAX_BPS),
                peer_lag_bps.min(MAX_BPS),
                client_ingest_bps.min(MAX_BPS),
            ],
        }
    }

    #[inline]
    pub const fn get(&self, line: Line) -> u16 {
        self.usage_bps[line as usize]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlDecision {
    /// No hysteresis thresholds crossed and shard is making progress.
    Hold { obs_state: u8, policy_bits: u8 },
    /// Sensor state crossed hysteresis bands; `obs` advanced via XOR and posture updated.
    XorTransition {
        prev: u8,
        tipping_mask: u8,
        next: u8,
    },
    /// Stall threshold reached; King Wen mutated `policy` ONLY (`obs` preserved).
    KingWenFailover {
        obs_state: u8,
        prev_policy: u8,
        action: KingWenAction,
    },
}

/// Zero-allocation controller with strict Sensor (`obs`) / Actuator (`policy`) separation
/// and an unoverrideable physical veto gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HomeostaticController {
    obs: SensorState,
    policy: ActuatorPosture,
    bands: [HysteresisBand; 6],
    stall_ticks: u16,
    stall_limit: u16,
}

impl HomeostaticController {
    pub const fn new(initial_state: u8, bands: [HysteresisBand; 6], stall_limit: u16) -> Self {
        assert!(stall_limit > 0, "stall_limit must be at least 1 tick");
        Self {
            obs: SensorState::new(initial_state, 0),
            policy: ActuatorPosture::from_bits(initial_state),
            bands,
            stall_ticks: 0,
            stall_limit,
        }
    }

    pub const fn with_defaults() -> Self {
        Self::new(MASK_6, [HysteresisBand::DEFAULT; 6], 4)
    }

    /// Read-only hardware telemetry register (`obs`).
    #[inline]
    pub const fn obs(&self) -> SensorState {
        self.obs
    }

    /// Controllable actuator posture register (`policy`).
    #[inline]
    pub const fn policy(&self) -> ActuatorPosture {
        self.policy
    }

    #[inline]
    pub const fn orbit(&self) -> OrbitId {
        self.obs.orbit()
    }

    #[inline]
    pub const fn stall_ticks(&self) -> u16 {
        self.stall_ticks
    }

    /// Hard physical veto gate: physical capacity checks ALWAYS run first and
    /// can NEVER be overridden by `Zong`/`Cuo` posture flips.
    pub const fn admit(
        &self,
        need_bytes: usize,
        need_fuel: u64,
        phys: PhysicalSnapshot,
    ) -> Result<(), AdmissionVeto> {
        // 1. Physical arena ceiling veto (unoverrideable).
        if phys.arena_remaining < need_bytes {
            return Err(AdmissionVeto::ArenaFull {
                remaining: phys.arena_remaining,
                needed: need_bytes,
            });
        }
        // 2. Physical pool capacity veto (unoverrideable).
        let occupied = phys.pool_active.saturating_add(phys.pool_retired);
        if occupied >= phys.pool_capacity {
            return Err(AdmissionVeto::PoolFull {
                active: phys.pool_active,
                retired: phys.pool_retired,
                capacity: phys.pool_capacity,
            });
        }
        // 3. Physical fuel veto (unoverrideable).
        if phys.fuel_remaining < need_fuel {
            return Err(AdmissionVeto::FuelEmpty {
                remaining: phys.fuel_remaining,
                needed: need_fuel,
            });
        }
        // 4. Actuator posture circuit-breaker.
        if !self.policy.admission_open {
            return Err(AdmissionVeto::PolicyClosed);
        }
        Ok(())
    }

    pub fn admit_from_kernel<T>(
        &self,
        arena: &PingPongArena,
        pool: &FixedPool<T>,
        fuel: &Fuel,
        need_bytes: usize,
        need_fuel: u64,
    ) -> Result<(), AdmissionVeto> {
        let phys = PhysicalSnapshot::from_kernel(arena, pool, fuel);
        self.admit(need_bytes, need_fuel, phys)
    }

    /// Evaluates telemetry against hysteresis bands without committing the transition yet.
    pub const fn evaluate_tipping(&self, telemetry: LoadTelemetry) -> LoadRegister {
        let state = self.obs.state();
        let mut tipping = 0u8;
        let mut i = 0usize;
        while i < 6 {
            let mask = 1u8 << (i as u8);
            let is_yang = (state & mask) != 0;
            if self.bands[i].is_tipping(is_yang, telemetry.usage_bps[i]) {
                tipping |= mask;
            }
            i += 1;
        }
        LoadRegister::new(state, tipping)
    }

    /// Runs one deterministic control tick:
    /// 1. Sensor lines crossing hysteresis bands update `obs` via XOR and sync `policy`.
    /// 2. Persistent stall triggers King Wen failover on `policy` ONLY (`obs` is never altered).
    pub fn step(&mut self, telemetry: LoadTelemetry, made_progress: bool) -> ControlDecision {
        let sampled = self.evaluate_tipping(telemetry);
        let prev = sampled.state();
        let tipping_mask = sampled.tipping();

        if tipping_mask != 0 {
            let next_reg = sampled.advance();
            self.obs = SensorState::new(next_reg.state(), 0);
            self.policy = ActuatorPosture::from_bits(next_reg.state());
            self.stall_ticks = 0;
            return ControlDecision::XorTransition {
                prev,
                tipping_mask,
                next: next_reg.state(),
            };
        }

        if made_progress {
            self.stall_ticks = 0;
            self.obs = SensorState::new(prev, 0);
            return ControlDecision::Hold {
                obs_state: prev,
                policy_bits: self.policy.bits(),
            };
        }

        self.stall_ticks = self.stall_ticks.saturating_add(1);
        if self.stall_ticks >= self.stall_limit {
            let prev_policy = self.policy.bits();
            let action = king_wen_recover(prev_policy);
            // STRICT SPLIT: Failover mutates ONLY `policy` (actuator posture).
            // `self.obs` (hardware sensor state) remains strictly read-only telemetry.
            self.policy = ActuatorPosture::from_bits(action.target_state());
            self.stall_ticks = 0;
            return ControlDecision::KingWenFailover {
                obs_state: self.obs.state(),
                prev_policy,
                action,
            };
        }

        self.obs = SensorState::new(prev, 0);
        ControlDecision::Hold {
            obs_state: prev,
            policy_bits: self.policy.bits(),
        }
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v4_group_laws_hold_for_all_64_states() {
        for s in 0u8..64 {
            assert_eq!(cuo(cuo(s)), s);
            assert_eq!(zong(zong(s)), s);
            assert_eq!(cuo_zong(cuo_zong(s)), s);
            assert_eq!(cuo(zong(s)), zong(cuo(s)));
            assert_ne!(cuo(s), s);
            assert_eq!((s ^ cuo(s)).count_ones(), 6);
            assert_eq!(s.count_ones() + cuo(s).count_ones(), 6);
            assert_eq!(zong(s).count_ones(), s.count_ones());

            let reg = LoadRegister::new(s, cuo(s));
            assert_eq!(LoadRegister::unpack_u12(reg.pack_u12()), reg);
            assert_eq!(reg.next_state(), MASK_6);
        }
    }

    #[test]
    fn v4_partitions_64_states_into_exact_20_orbits() {
        let mut orbit_counts = [0u8; ORBIT_COUNT];
        let mut generic_orbits = 0usize;
        let mut palindrome_orbits = 0usize;
        let mut anti_palindrome_orbits = 0usize;

        for s in 0u8..64 {
            let oid = OrbitId::from_state(s);
            orbit_counts[oid.index()] += 1;
            assert_eq!(OrbitId::from_state(cuo(s)), oid);
            assert_eq!(OrbitId::from_state(zong(s)), oid);
            assert_eq!(OrbitId::from_state(cuo_zong(s)), oid);
        }

        for (i, &count) in orbit_counts.iter().enumerate().take(ORBIT_COUNT) {
            let oid = OrbitId(i as u8);
            assert_eq!(count, oid.size());
            match oid.kind() {
                OrbitKind::Generic4 => generic_orbits += 1,
                OrbitKind::Palindrome2 => palindrome_orbits += 1,
                OrbitKind::AntiPalindrome2 => anti_palindrome_orbits += 1,
            }
        }

        assert_eq!(generic_orbits, 12);
        assert_eq!(palindrome_orbits, 4);
        assert_eq!(anti_palindrome_orbits, 4);
        assert_eq!(orbit_counts.iter().map(|&c| c as usize).sum::<usize>(), 64);
    }

    #[test]
    fn king_wen_failover_properties_and_120_flip_cost() {
        let mut zong_states = 0usize;
        let mut cuo_states = 0usize;
        let mut total_directed_flips = 0u32;

        for s in 0u8..64 {
            let action = king_wen_recover(s);
            let partner = action.target_state();
            assert_ne!(partner, s);
            assert_eq!(king_wen_partner(partner), s);

            match action {
                KingWenAction::ZongSwap(t) => {
                    assert!(!is_palindrome(s));
                    assert_eq!(t.count_ones(), s.count_ones());
                    zong_states += 1;
                }
                KingWenAction::CuoReset(t) => {
                    assert!(is_palindrome(s));
                    assert_eq!(t, cuo(s));
                    cuo_states += 1;
                }
            }
            total_directed_flips += (s ^ partner).count_ones();
        }

        assert_eq!(zong_states, 56);
        assert_eq!(cuo_states, 8);
        assert_eq!(total_directed_flips / 2, 120);
        assert!(is_anti_palindrome(0b10_1010));
        assert!(is_anti_palindrome(0b01_0101));
        assert_eq!(king_wen_partner(0b10_1010), 0b01_0101);
    }

    #[test]
    fn sensor_obs_is_immutable_during_king_wen_policy_failover() {
        let mid_load = LoadTelemetry::new([6_000; 6]);
        let mut ctrl = HomeostaticController::new(0b11_1000, [HysteresisBand::DEFAULT; 6], 2);

        assert_eq!(
            ctrl.step(mid_load, false),
            ControlDecision::Hold {
                obs_state: 0b11_1000,
                policy_bits: 0b11_1000,
            }
        );

        let decision = ctrl.step(mid_load, false);
        assert_eq!(
            decision,
            ControlDecision::KingWenFailover {
                obs_state: 0b11_1000,
                prev_policy: 0b11_1000,
                action: KingWenAction::ZongSwap(0b00_0111),
            }
        );
        // Sensor register MUST remain untouched; only actuator posture flipped.
        assert_eq!(ctrl.obs().state(), 0b11_1000);
        assert_eq!(ctrl.policy().bits(), 0b00_0111);
        assert_eq!(ctrl.policy().flush_priority, FlushPriority::High);

        // Palindrome deadlock state (0b00_0000 -> CuoReset to 0b11_1111).
        let mut pal_ctrl = HomeostaticController::new(0b01_0010, [HysteresisBand::DEFAULT; 6], 2);
        let _ = pal_ctrl.step(mid_load, false);
        assert_eq!(
            pal_ctrl.step(mid_load, false),
            ControlDecision::KingWenFailover {
                obs_state: 0b01_0010,
                prev_policy: 0b01_0010,
                action: KingWenAction::CuoReset(0b10_1101),
            }
        );
        assert_eq!(pal_ctrl.obs().state(), 0b01_0010);
        assert_eq!(pal_ctrl.policy().bits(), 0b10_1101);
    }

    #[test]
    fn physical_veto_cannot_be_overridden_by_cuo_or_zong_failover() {
        // Start in ALL_DRAIN (0b00_0000, palindrome) with a physically FULL arena and pool.
        let mut arena = PingPongArena::new_at_boot(32);
        arena.active_mut().alloc_bytes(32).unwrap(); // 0 bytes remaining!

        let mut pool = FixedPool::<u32>::new_at_boot(2);
        let h1 = pool.alloc(1).unwrap();
        let _h2 = pool.alloc(2).unwrap(); // 0 free slots!
        let fuel = Fuel::new(100);

        let mid_load = LoadTelemetry::new([6_000; 6]);
        let mut ctrl = HomeostaticController::new(0b00_0000, [HysteresisBand::DEFAULT; 6], 1);

        // Trigger King Wen CuoReset: policy flips from 0b00_0000 -> 0b11_1111 (admission_open = true!).
        let decision = ctrl.step(mid_load, false);
        assert_eq!(
            decision,
            ControlDecision::KingWenFailover {
                obs_state: 0b00_0000,
                prev_policy: 0b00_0000,
                action: KingWenAction::CuoReset(0b11_1111),
            }
        );
        assert!(ctrl.policy().admission_open, "posture flipped open");

        // Physical veto MUST still block admission into the full arena.
        assert_eq!(
            ctrl.admit_from_kernel(&arena, &pool, &fuel, 1, 1),
            Err(AdmissionVeto::ArenaFull {
                remaining: 0,
                needed: 1
            })
        );

        // Even after freeing arena space, full pool MUST still veto admission.
        arena.swap_for_flush().unwrap();
        assert_eq!(
            ctrl.admit_from_kernel(&arena, &pool, &fuel, 16, 1),
            Err(AdmissionVeto::PoolFull {
                active: 2,
                retired: 0,
                capacity: 2
            })
        );

        // Freeing one pool slot AND draining fuel verifies the fuel veto.
        pool.free(h1).unwrap();
        let empty_fuel = Fuel::new(0);
        assert_eq!(
            ctrl.admit_from_kernel(&arena, &pool, &empty_fuel, 16, 1),
            Err(AdmissionVeto::FuelEmpty {
                remaining: 0,
                needed: 1
            })
        );

        // Only when ALL physical invariants hold AND policy is open does admission pass.
        assert_eq!(ctrl.admit_from_kernel(&arena, &pool, &fuel, 16, 1), Ok(()));
    }

    #[test]
    fn wired_arena_pool_fuel_hysteresis_without_thrashing() {
        let mut arena = PingPongArena::new_at_boot(100);
        let mut pool = FixedPool::<u32>::new_at_boot(10);
        let mut fuel = Fuel::new(1_000);
        let mut ctrl = HomeostaticController::with_defaults();

        arena.active_mut().alloc_bytes(80).unwrap();
        let mut handles = Vec::new();
        for i in 0..8 {
            handles.push(pool.alloc(i).unwrap());
        }
        let t1 = LoadTelemetry::from_kernel_state(&arena, &pool, &fuel, 1_000, 0, 0, 0);
        assert_eq!(
            ctrl.evaluate_tipping(t1).line_state(Line::ScratchArena),
            LineState::YoungYang
        );
        assert_eq!(
            ctrl.step(t1, true),
            ControlDecision::Hold {
                obs_state: MASK_6,
                policy_bits: MASK_6,
            }
        );

        arena.active_mut().alloc_bytes(10).unwrap();
        handles.push(pool.alloc(8).unwrap());
        fuel.burn(900).unwrap();

        let t2 = LoadTelemetry::from_kernel_state(&arena, &pool, &fuel, 1_000, 0, 0, 0);
        let sampled = ctrl.evaluate_tipping(t2);
        assert_eq!(sampled.line_state(Line::ScratchArena), LineState::OldYang);
        assert_eq!(sampled.line_state(Line::PoolDepth), LineState::OldYang);
        assert_eq!(sampled.line_state(Line::FuelPressure), LineState::OldYang);

        assert_eq!(
            ctrl.step(t2, true),
            ControlDecision::XorTransition {
                prev: 0b11_1111,
                tipping_mask: 0b00_0111,
                next: 0b11_1000,
            }
        );

        for _ in 0..3 {
            pool.free(handles.pop().unwrap()).unwrap();
        }
        let t3 = LoadTelemetry::from_kernel_state(&arena, &pool, &fuel, 1_000, 0, 0, 0);
        assert_eq!(
            ctrl.evaluate_tipping(t3).line_state(Line::PoolDepth),
            LineState::YoungYin
        );
        assert_eq!(
            ctrl.step(t3, true),
            ControlDecision::Hold {
                obs_state: 0b11_1000,
                policy_bits: 0b11_1000,
            }
        );

        arena.swap_for_flush().unwrap();
        arena.complete_standby_flush(false);
        for _ in 0..3 {
            pool.free(handles.pop().unwrap()).unwrap();
        }
        let fresh_fuel = Fuel::new(1_000);
        let t4 = LoadTelemetry::from_kernel_state(&arena, &pool, &fresh_fuel, 1_000, 0, 0, 0);
        assert_eq!(
            ctrl.step(t4, true),
            ControlDecision::XorTransition {
                prev: 0b11_1000,
                tipping_mask: 0b00_0111,
                next: 0b11_1111,
            }
        );
    }

    #[test]
    fn orbit_policy_table_dispatches_in_o1() {
        let mut entries = [0u8; ORBIT_COUNT];
        entries[..ORBIT_COUNT].copy_from_slice(&ORBIT_REPS[..ORBIT_COUNT]);
        let table = OrbitPolicyTable::new(entries);
        for s in 0u8..64 {
            assert_eq!(*table.get(s), canonical_rep(s));
        }
    }
}
