#![forbid(unsafe_code)]

use core::fmt;
use core::marker::PhantomData;

// ============================================================================
// 1. Step Fuel & Cooperative Execution (Invariant I-8: No Unbounded Loops)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FuelExhausted;

/// Depleting execution budget. Intentionally NOT Copy or Clone so fuel
/// cannot be duplicated out of thin air (strict conservation).
#[must_use = "fuel represents a conserved execution budget"]
#[derive(Debug, PartialEq, Eq)]
pub struct Fuel {
    remaining: u64,
}

impl Fuel {
    pub const fn new(budget: u64) -> Self {
        Self { remaining: budget }
    }

    #[inline]
    pub const fn remaining(&self) -> u64 {
        self.remaining
    }

    /// Consume 1 step on a loop back-edge.
    #[inline]
    pub fn tick(&mut self) -> Result<(), FuelExhausted> {
        self.burn(1)
    }

    /// Consume an explicit weighted cost (e.g., per-byte crypto or disk op).
    #[inline]
    pub fn burn(&mut self, cost: u64) -> Result<(), FuelExhausted> {
        self.remaining = self.remaining.checked_sub(cost).ok_or(FuelExhausted)?;
        Ok(())
    }

    /// Carve out a bounded sub-budget for a child force without minting new fuel.
    #[inline]
    pub fn split(&mut self, amount: u64) -> Result<Fuel, FuelExhausted> {
        self.burn(amount)?;
        Ok(Fuel { remaining: amount })
    }

    /// Return unspent child fuel back to the parent tank.
    #[inline]
    pub fn reclaim(&mut self, child: Fuel) {
        self.remaining = self
            .remaining
            .checked_add(child.remaining)
            .expect("invariant I-5: fuel conservation overflow");
    }
}

/// Outcome of a cooperative fuel-metered step.
///
/// When fuel runs low, a computation parks its explicit cursor state inside
/// `StepOutcome::Yielded(cursor)` so the scheduler can resume it on the next
/// tick with a fresh [`Fuel`] tank without losing progress.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepOutcome<T, C> {
    Done(T),
    Yielded(C),
}

impl<T, C> StepOutcome<T, C> {
    #[inline]
    pub const fn is_done(&self) -> bool {
        matches!(self, StepOutcome::Done(_))
    }

    #[inline]
    pub const fn is_yielded(&self) -> bool {
        matches!(self, StepOutcome::Yielded(_))
    }

    #[inline]
    pub fn map_done<U, F: FnOnce(T) -> U>(self, f: F) -> StepOutcome<U, C> {
        match self {
            StepOutcome::Done(v) => StepOutcome::Done(f(v)),
            StepOutcome::Yielded(c) => StepOutcome::Yielded(c),
        }
    }
}

/// Runs a cooperative fuel-metered loop until `step_fn` returns `Done(value)`
/// or `fuel` is exhausted, parking the exact current `cursor` inside `Yielded`.
pub fn run_cooperative<T, C, F>(
    mut cursor: C,
    fuel: &mut Fuel,
    mut step_fn: F,
) -> StepOutcome<T, C>
where
    F: FnMut(C, &mut Fuel) -> StepOutcome<T, C>,
{
    loop {
        if fuel.tick().is_err() {
            return StepOutcome::Yielded(cursor);
        }
        match step_fn(cursor, fuel) {
            StepOutcome::Done(val) => return StepOutcome::Done(val),
            StepOutcome::Yielded(next) => cursor = next,
        }
    }
}

// ============================================================================
// 2. FixedPool<T> (Invariants I-2, I-3, I-6: Static Slab + Generation Handles)
// ============================================================================

/// Opaque generation-tagged handle. Manually implements Copy/Clone so it stays
/// Copy even when the stored resource `T` is a non-Copy linear (`live`) type.
pub struct Handle<T> {
    index: u32,
    generation: u32,
    _marker: PhantomData<fn() -> T>,
}

impl<T> Handle<T> {
    #[inline]
    pub const fn index(self) -> u32 {
        self.index
    }

    #[inline]
    pub const fn generation(self) -> u32 {
        self.generation
    }
}

impl<T> Copy for Handle<T> {}
impl<T> Clone for Handle<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> PartialEq for Handle<T> {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && self.generation == other.generation
    }
}
impl<T> Eq for Handle<T> {}
impl<T> fmt::Debug for Handle<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Handle")
            .field("index", &self.index)
            .field("generation", &self.generation)
            .finish()
    }
}

/// Returned on pool exhaustion, handing back the unstored value so linear
/// resources are never silently dropped on backpressure.
#[derive(Debug, PartialEq, Eq)]
pub struct PoolFull<T>(pub T);

struct Slot<T> {
    generation: u32,
    value: Option<T>,
}

pub struct FixedPool<T> {
    slots: Box<[Slot<T>]>,
    free_indices: Box<[u32]>,
    free_top: usize,
    active_count: usize,
    retired_count: usize,
}

impl<T> FixedPool<T> {
    /// Reserves all pool memory once at boot. Zero dynamic allocation thereafter.
    pub fn new_at_boot(capacity: usize) -> Self {
        assert!(
            capacity > 0 && capacity <= u32::MAX as usize,
            "pool capacity must be between 1 and u32::MAX"
        );

        let mut slots = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            // Generation 0 is reserved as an invalid sentinel.
            slots.push(Slot {
                generation: 1,
                value: None,
            });
        }

        let mut free_indices = Vec::with_capacity(capacity);
        for i in (0..capacity as u32).rev() {
            free_indices.push(i);
        }

        Self {
            slots: slots.into_boxed_slice(),
            free_indices: free_indices.into_boxed_slice(),
            free_top: capacity,
            active_count: 0,
            retired_count: 0,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn active_count(&self) -> usize {
        self.active_count
    }

    #[inline]
    pub fn retired_count(&self) -> usize {
        self.retired_count
    }

    #[inline]
    pub fn free_count(&self) -> usize {
        self.free_top
    }

    #[inline]
    pub fn is_full(&self) -> bool {
        self.free_top == 0
    }

    /// Pool saturation in integer basis points (0..=10_000) for I Ching thresholds.
    #[inline]
    pub fn usage_bps(&self) -> u16 {
        let occupied = self
            .active_count
            .checked_add(self.retired_count)
            .expect("invariant I-5: pool count overflow");
        let num = (occupied as u64)
            .checked_mul(10_000)
            .expect("invariant I-5: bps overflow");
        (num / self.slots.len() as u64) as u16
    }

    pub fn alloc(&mut self, value: T) -> Result<Handle<T>, PoolFull<T>> {
        if self.free_top == 0 {
            return Err(PoolFull(value));
        }

        self.free_top -= 1;
        let idx = self.free_indices[self.free_top];
        let slot = &mut self.slots[idx as usize];
        assert!(
            slot.value.is_none(),
            "invariant I-1: pool slot double-allocated"
        );

        slot.value = Some(value);
        self.active_count = self
            .active_count
            .checked_add(1)
            .expect("invariant I-5: active_count overflow");

        Ok(Handle {
            index: idx,
            generation: slot.generation,
            _marker: PhantomData,
        })
    }

    #[inline]
    pub fn get(&self, handle: Handle<T>) -> Option<&T> {
        let slot = self.slots.get(handle.index as usize)?;
        if slot.generation != handle.generation {
            return None;
        }
        slot.value.as_ref()
    }

    #[inline]
    pub fn get_mut(&mut self, handle: Handle<T>) -> Option<&mut T> {
        let slot = self.slots.get_mut(handle.index as usize)?;
        if slot.generation != handle.generation {
            return None;
        }
        slot.value.as_mut()
    }

    pub fn free(&mut self, handle: Handle<T>) -> Option<T> {
        let slot = self.slots.get_mut(handle.index as usize)?;
        if slot.generation != handle.generation {
            return None;
        }

        let val = slot.value.take()?;
        self.active_count = self
            .active_count
            .checked_sub(1)
            .expect("invariant I-5: active_count underflow");

        if let Some(next_gen) = slot.generation.checked_add(1) {
            slot.generation = next_gen;
            self.free_indices[self.free_top] = handle.index;
            self.free_top += 1;
        } else {
            // Permanently retire slot at u32::MAX so generation wrap-around ABA is impossible.
            self.retired_count = self
                .retired_count
                .checked_add(1)
                .expect("invariant I-5: retired_count overflow");
        }

        Some(val)
    }
}

// ============================================================================
// 3. BumpSlab & PingPongArena (Invariant I-6 + Rhythm Without Stop-the-World)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArenaError {
    /// Active slab lacks space for the requested size + alignment padding.
    ArenaFull,
    /// Cannot swap slabs because the standby slab has not finished flushing yet.
    StandbyStillFlushing,
}

pub struct BumpSlab {
    buf: Box<[u8]>,
    offset: usize,
}

impl BumpSlab {
    pub fn new_at_boot(capacity_bytes: usize) -> Self {
        assert!(capacity_bytes > 0, "slab capacity must be non-zero");
        Self {
            buf: vec![0u8; capacity_bytes].into_boxed_slice(),
            offset: 0,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub fn used_len(&self) -> usize {
        self.offset
    }

    #[inline]
    pub fn remaining(&self) -> usize {
        self.buf.len() - self.offset
    }

    #[inline]
    pub fn used_bytes(&self) -> &[u8] {
        &self.buf[..self.offset]
    }

    /// Saturation in integer basis points (0..=10_000).
    #[inline]
    pub fn usage_bps(&self) -> u16 {
        let num = (self.offset as u64)
            .checked_mul(10_000)
            .expect("invariant I-5: bps overflow");
        (num / self.buf.len() as u64) as u16
    }

    /// Allocates an aligned mutable byte slice using pure integer arithmetic.
    pub fn alloc_aligned(&mut self, size: usize, align: usize) -> Result<&mut [u8], ArenaError> {
        assert!(align.is_power_of_two(), "alignment must be a power of two");

        let pad = self.buf[self.offset..].as_ptr().align_offset(align);
        if pad == usize::MAX {
            return Err(ArenaError::ArenaFull);
        }

        let start = self.offset.checked_add(pad).ok_or(ArenaError::ArenaFull)?;
        let end = start.checked_add(size).ok_or(ArenaError::ArenaFull)?;
        if end > self.buf.len() {
            return Err(ArenaError::ArenaFull);
        }

        self.offset = end;
        Ok(&mut self.buf[start..end])
    }

    #[inline]
    pub fn alloc_bytes(&mut self, size: usize) -> Result<&mut [u8], ArenaError> {
        self.alloc_aligned(size, 1)
    }

    /// Single-cycle wipe of the bump pointer.
    #[inline]
    pub fn reset(&mut self) {
        self.offset = 0;
    }

    /// Explicit wipe for arenas holding cryptographic keys or sensitive plaintext.
    pub fn wipe_and_reset(&mut self) {
        self.buf[..self.offset].fill(0);
        self.offset = 0;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlabId {
    A,
    B,
}

/// Double-buffered scratch arena. Active slab absorbs live work while the
/// standby slab flushes asynchronously, eliminating stop-the-world pauses.
pub struct PingPongArena {
    slab_a: BumpSlab,
    slab_b: BumpSlab,
    active: SlabId,
    standby_flushing: bool,
}

impl PingPongArena {
    /// Allocates 2 * `slab_bytes` once at boot (the 2x RAM trade-off for smooth latency).
    pub fn new_at_boot(slab_bytes: usize) -> Self {
        Self {
            slab_a: BumpSlab::new_at_boot(slab_bytes),
            slab_b: BumpSlab::new_at_boot(slab_bytes),
            active: SlabId::A,
            standby_flushing: false,
        }
    }

    #[inline]
    pub fn is_standby_flushing(&self) -> bool {
        self.standby_flushing
    }

    #[inline]
    pub fn active(&self) -> &BumpSlab {
        match self.active {
            SlabId::A => &self.slab_a,
            SlabId::B => &self.slab_b,
        }
    }

    #[inline]
    pub fn active_mut(&mut self) -> &mut BumpSlab {
        match self.active {
            SlabId::A => &mut self.slab_a,
            SlabId::B => &mut self.slab_b,
        }
    }

    #[inline]
    pub fn active_remaining(&self) -> usize {
        self.active().remaining()
    }

    #[inline]
    pub fn active_usage_bps(&self) -> u16 {
        self.active().usage_bps()
    }

    /// Flip active and standby slabs in one step. Fails closed with backpressure
    /// if the previous standby slab has not finished draining.
    pub fn swap_for_flush(&mut self) -> Result<(), ArenaError> {
        if self.standby_flushing {
            return Err(ArenaError::StandbyStillFlushing);
        }

        self.active = match self.active {
            SlabId::A => SlabId::B,
            SlabId::B => SlabId::A,
        };

        let new_active_used = self.active().used_len();
        assert_eq!(
            new_active_used, 0,
            "invariant I-6: newly active ping-pong slab was not reset"
        );

        self.standby_flushing = true;
        Ok(())
    }

    /// Disjoint borrow: write into the active slab while reading standby bytes to flush.
    #[inline]
    pub fn split_mut(&mut self) -> (&mut BumpSlab, Option<&[u8]>) {
        match self.active {
            SlabId::A => (
                &mut self.slab_a,
                self.standby_flushing.then(|| self.slab_b.used_bytes()),
            ),
            SlabId::B => (
                &mut self.slab_b,
                self.standby_flushing.then(|| self.slab_a.used_bytes()),
            ),
        }
    }

    /// Call once the standby slab has been durably flushed. Resets pointer in 1 cycle.
    pub fn complete_standby_flush(&mut self, wipe_secrets: bool) {
        assert!(
            self.standby_flushing,
            "invariant I-5: completed flush when standby was not flushing"
        );
        let standby = match self.active {
            SlabId::A => &mut self.slab_b,
            SlabId::B => &mut self.slab_a,
        };
        if wipe_secrets {
            standby.wipe_and_reset();
        } else {
            standby.reset();
        }
        self.standby_flushing = false;
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fuel_conservation_and_exhaustion() {
        let mut parent = Fuel::new(10);
        let mut child = parent.split(4).unwrap();
        assert_eq!(parent.remaining(), 6);

        child.tick().unwrap();
        child.burn(2).unwrap();
        assert_eq!(child.burn(2), Err(FuelExhausted));

        parent.reclaim(child);
        assert_eq!(parent.remaining(), 7);
    }

    #[test]
    fn cooperative_fuel_yields_and_resumes_with_cursor() {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        struct SumCursor {
            idx: usize,
            acc: u64,
        }

        let items = [1u64, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let mut cursor = SumCursor { idx: 0, acc: 0 };
        let mut ticks = 0usize;

        let final_sum = loop {
            ticks += 1;
            let mut tank = Fuel::new(3);
            match run_cooperative(cursor, &mut tank, |mut cur, _f| {
                if cur.idx == items.len() {
                    return StepOutcome::Done(cur.acc);
                }
                cur.acc += items[cur.idx];
                cur.idx += 1;
                StepOutcome::Yielded(cur)
            }) {
                StepOutcome::Done(total) => break total,
                StepOutcome::Yielded(parked) => cursor = parked,
            }
            assert!(ticks < 10, "cooperative loop failed to make progress");
        };

        assert_eq!(final_sum, 55);
        assert_eq!(ticks, 4); // 3 + 3 + 3 + 2 steps across 4 fuel tanks
    }

    #[test]
    fn fixed_pool_blocks_ghost_reads_and_preserves_linear_values() {
        #[derive(Debug, PartialEq, Eq)]
        struct LiveSocket(u32); // Non-Copy linear resource

        let mut pool = FixedPool::<LiveSocket>::new_at_boot(2);
        let h1 = pool.alloc(LiveSocket(10)).unwrap();
        let h2 = pool.alloc(LiveSocket(20)).unwrap();
        assert_eq!(pool.usage_bps(), 10_000);
        assert!(pool.is_full());

        // Pool full returns ownership of the live value intact.
        let rejected = pool.alloc(LiveSocket(30)).unwrap_err();
        assert_eq!(rejected, PoolFull(LiveSocket(30)));

        // Free h1 and reallocate the same physical slot.
        assert_eq!(pool.free(h1), Some(LiveSocket(10)));
        let h3 = pool.alloc(LiveSocket(30)).unwrap();
        assert_eq!(h3.index(), h1.index());
        assert_ne!(h3.generation(), h1.generation());

        // Ghost read using old handle fails cleanly.
        assert_eq!(pool.get(h1), None);
        assert_eq!(pool.get(h3), Some(&LiveSocket(30)));
        assert_eq!(pool.get(h2), Some(&LiveSocket(20)));
    }

    #[test]
    fn fixed_pool_retires_slot_at_u32_max_preventing_aba() {
        let mut pool = FixedPool::<u32>::new_at_boot(1);
        pool.slots[0].generation = u32::MAX;

        let h = pool.alloc(99).unwrap();
        assert_eq!(h.generation(), u32::MAX);
        assert_eq!(pool.free(h), Some(99));

        // Slot must be permanently retired, never recycled with wrapped generation.
        assert_eq!(pool.retired_count(), 1);
        assert_eq!(pool.free_count(), 0);
        assert_eq!(pool.usage_bps(), 10_000);
        assert_eq!(pool.alloc(100), Err(PoolFull(100)));
        assert_eq!(pool.get(h), None);
    }

    #[test]
    fn ping_pong_arena_concurrent_write_and_flush_with_backpressure() {
        let mut arena = PingPongArena::new_at_boot(64);

        let s1 = arena.active_mut().alloc_aligned(16, 8).unwrap();
        assert_eq!(s1.as_ptr() as usize % 8, 0);
        s1.fill(0xAA);

        arena.swap_for_flush().unwrap();
        assert_eq!(arena.swap_for_flush(), Err(ArenaError::StandbyStillFlushing));

        {
            let (active, pending_flush) = arena.split_mut();
            let pending = pending_flush.unwrap();
            assert!(pending.len() >= 16);
            assert!(pending.ends_with(&[0xAA; 16]));

            let s2 = active.alloc_bytes(8).unwrap();
            s2.fill(0xBB);
        }

        arena.complete_standby_flush(true);
        assert!(!arena.is_standby_flushing());
        arena.swap_for_flush().unwrap();
    }
}
