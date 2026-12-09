//! Storage tiers for cached record batches.
//!
//! - **Memory** ([`CacheTier::Memory`]): batches are kept as `Arc<RecordBatch>`
//!   in a `VecDeque`.  Reads are zero-copy Arc clones; no IPC serialisation
//!   happens at all.
//! - **Disk** ([`CacheTier::Disk`]): batches are serialised to Arrow IPC stream
//!   format and appended to a single temp file.  A hot in-memory layer avoids
//!   disk reads for recently ingested batches; entries that exceed the hot
//!   budget are read back from disk via positional I/O (no seek lock needed).

use std::collections::VecDeque;
use std::fmt;
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, RwLock};

use arrow_array::RecordBatch;
use arrow_schema::ArrowError;
use xxhash_rust::xxh3::xxh3_64;

// ── system memory detection ───────────────────────────────────────────────────
const MIN_DEFAULT_CAPACITY: usize = 64 * 1024 * 1024;

static TOTAL_SYSTEM_MEMORY: LazyLock<usize> = LazyLock::new(|| {
    let sys = sysinfo::System::new_with_specifics(
        sysinfo::RefreshKind::nothing()
            .with_memory(sysinfo::MemoryRefreshKind::nothing().with_ram()),
    );
    usize::try_from(sys.total_memory()).unwrap_or(MIN_DEFAULT_CAPACITY)
});

// ── lock discipline ──────────────────────────────────────────────────────────

/// Batches removed from the cache, to be dropped only after every lock is
/// released.
///
/// Dropping the last reference to an imported batch runs the producer's
/// release callback.  For pyarrow batches that wrap Python memory (NumPy
/// arrays, for example) that callback acquires the GIL.  A thread that drops
/// a batch while holding a cache lock could then wait for the GIL while a
/// GIL-holding thread waits for the same lock.  Handing evicted batches back
/// to the caller keeps every lock free of GIL waits.
pub(crate) type ReleasedBatches = Vec<Arc<RecordBatch>>;

// ── dataset counter ───────────────────────────────────────────────────────────

/// Makes each disk cache's subdirectory name unique within the process.
pub(crate) static DATASET_COUNTER: AtomicU64 = AtomicU64::new(0);

// ── write policy ───────────────────────────────────────────────────────────────

/// Controls when batches are written to the disk tier.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum WritePolicy {
    /// Write every batch to disk immediately on insertion.  The hot layer is a
    /// read-only cache; disk is always the source of truth.  Lower memory use,
    /// more I/O.
    #[default]
    OnInsertion,
    /// Write a batch to disk only when it is evicted from the hot layer.  If the
    /// hot layer is large enough, nothing ever hits disk.  Higher memory use for
    /// hot entries; far less I/O for small-to-medium streams.
    OnEviction,
}

/// Error returned when a string does not name a [`WritePolicy`]; holds the
/// rejected input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseWritePolicyError(String);

impl fmt::Display for ParseWritePolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "write_policy must be 'on_insertion' or 'on_eviction', got {:?}",
            self.0
        )
    }
}

impl std::error::Error for ParseWritePolicyError {}

impl FromStr for WritePolicy {
    type Err = ParseWritePolicyError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "on_insertion" => Ok(Self::OnInsertion),
            "on_eviction" => Ok(Self::OnEviction),
            _ => Err(ParseWritePolicyError(s.to_owned())),
        }
    }
}

impl fmt::Display for WritePolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OnInsertion => f.write_str("on_insertion"),
            Self::OnEviction => f.write_str("on_eviction"),
        }
    }
}

// ── cache tiers ──────────────────────────────────────────────────────────────

/// In-memory index: VecDeque with a head offset so front eviction is O(1).
struct MemoryIndex {
    entries: VecDeque<Arc<RecordBatch>>,
    /// Global batch index of `entries[0]`.
    head_batch_idx: u64,
}

/// In-memory cache: batches stored as `Arc<RecordBatch>`, zero-copy reads.
pub(crate) struct MemoryCacheTier {
    batches: RwLock<MemoryIndex>,
    /// Byte budget for all cached batches combined.
    capacity: usize,
    /// Bytes currently held across all cached batches.
    used: AtomicUsize,
}

/// Disk-backed write state (mutated only during ingestion).
struct DiskWriteState {
    file: std::fs::File,
    offset: u64,
}

/// A hot-layer batch chosen by [`HotLayer::stage_evictions`] to be written to
/// disk.  The batch stays in the hot layer, readable, until the matching
/// [`HotLayer::commit_evictions`] pops it.
///
/// There is no size field: the hot layer only knows an in-memory estimate, and
/// Phase 2 of `insert_on_eviction` serialises the batch and measures the exact
/// IPC length anyway, so an estimate here would never be read.
struct StagedEviction {
    /// Global batch index (the slot in `DiskIndex::entries`).
    batch_idx: u64,
    /// Shared handle to the batch still held by the hot layer; no data is copied.
    batch: Arc<RecordBatch>,
}

/// FIFO in-memory read cache for the disk tier.
///
/// Entries are keyed by a monotonic batch index.  When the byte budget is
/// exceeded the oldest entry is evicted first — optimal for sequential replay
/// because batch N is always read before batch N+1.
struct HotLayer {
    /// `entries[0]` corresponds to batch `head_batch_idx`.
    entries: VecDeque<Option<(Arc<RecordBatch>, usize)>>,
    /// Global batch index of `entries[0]`.
    head_batch_idx: u64,
    /// Bytes currently held (sum of ipc_byte_len across all `Some` entries).
    used: usize,
    /// Byte budget.
    capacity: usize,
    /// Batches evicted from the hot layer, kept until the caller has released
    /// the index lock and can drop them (see [`ReleasedBatches`]).
    released: ReleasedBatches,
}

impl HotLayer {
    fn new(capacity: usize) -> Self {
        Self {
            entries: VecDeque::new(),
            head_batch_idx: 0,
            used: 0,
            capacity,
            released: Vec::new(),
        }
    }

    /// Hand over the batches evicted since the last call, to be dropped once
    /// the index lock is released.
    fn take_released(&mut self) -> ReleasedBatches {
        std::mem::take(&mut self.released)
    }

    /// Insert `batch` at `batch_idx`, evicting from the front until there is room.
    /// Returns `false` when the batch is larger than the entire budget (not cached,
    /// but callers must still write it to disk — returning false is not an error).
    fn try_insert(&mut self, batch_idx: u64, batch: Arc<RecordBatch>, ipc_len: usize) -> bool {
        while self.used + ipc_len > self.capacity {
            match self.entries.pop_front() {
                None => {
                    // The batch exceeds the whole budget, so it is not cached.
                    // It still consumes a global batch index, so advance head
                    // past it to keep `entries[0] == head_batch_idx` (the
                    // mapping `get` relies on).  Without this, a later batch
                    // that *does* fit would be stored at — and read back under —
                    // the wrong index when batch sizes vary.
                    self.head_batch_idx += 1;
                    return false;
                }
                Some(evicted) => {
                    if let Some((arc, len)) = evicted {
                        self.used -= len;
                        self.released.push(arc);
                    }
                    self.head_batch_idx += 1;
                }
            }
        }
        debug_assert_eq!(batch_idx, self.head_batch_idx + self.entries.len() as u64);
        self.entries.push_back(Some((batch, ipc_len)));
        self.used += ipc_len;
        true
    }

    /// Add `batch` to the back and return the front entries that must be evicted
    /// to make room, **without removing them yet**.  The returned entries stay in
    /// the hot layer (accessible to concurrent readers) until [`Self::commit_evictions`]
    /// is called — this is the two-phase commit that closes the window where a
    /// batch would be neither in hot nor on disk.
    ///
    /// Used by the `OnEviction` policy: the caller writes each returned batch to
    /// disk, then calls `commit_evictions` with the index just past the last batch
    /// it wrote.  If a write fails, the caller commits the batches written so far
    /// and calls [`Self::unstage_newcomer`].
    fn stage_evictions(
        &mut self,
        batch_idx: u64,
        batch: Arc<RecordBatch>,
        ipc_len: usize,
    ) -> Vec<StagedEviction> {
        let mut evicted = Vec::new();
        let mut cursor = 0usize;
        let mut freed = 0usize;
        // Collect just enough front entries to fit the newcomer; do not pop them.
        while self.used - freed + ipc_len > self.capacity {
            match self.entries.get(cursor) {
                None => break, // nothing left to evict
                Some(slot) => {
                    if let Some((arc, len)) = slot {
                        evicted.push(StagedEviction {
                            batch_idx: self.head_batch_idx + cursor as u64,
                            batch: Arc::clone(arc),
                        });
                        freed += len;
                    }
                    cursor += 1;
                }
            }
        }
        // `batch_idx` exists only for this debug-build check.  It needs no
        // `let _`, `_` prefix or `#[expect(unused_variables)]`: `debug_assert_eq!`
        // expands to `if cfg!(debug_assertions) { .. }`, so the argument is still
        // type-checked, and counts as used, in release builds.  `try_insert`
        // relies on the same.
        debug_assert_eq!(batch_idx, self.head_batch_idx + self.entries.len() as u64);
        self.entries.push_back(Some((batch, ipc_len)));
        self.used += ipc_len;
        evicted
    }

    /// Remove the newcomer appended by the last [`Self::stage_evictions`], after
    /// its disk writes failed and the insert is being abandoned.
    fn unstage_newcomer(&mut self) {
        if let Some(Some((arc, len))) = self.entries.pop_back() {
            self.used -= len;
            self.released.push(arc);
        }
    }

    /// Pop every front slot below global batch index `end` after their disk
    /// writes have been confirmed.  `end` is one past the last batch written.
    ///
    /// The bound is a global index, not a slot count taken at staging time:
    /// between staging and commit the index lock is released, and low-water-mark
    /// eviction ([`CacheTier::evict_below`]) may advance `head_batch_idx`.  A
    /// stale count would then pop slots past the written batches, dropping a
    /// batch that has no disk copy.  Skipped `None` slots below `end` are popped
    /// too, since they lie between written batches.
    fn commit_evictions(&mut self, end: u64) {
        while self.head_batch_idx < end {
            match self.entries.pop_front() {
                None => break,
                Some(evicted) => {
                    if let Some((arc, len)) = evicted {
                        self.used -= len;
                        self.released.push(arc);
                    }
                    self.head_batch_idx += 1;
                }
            }
        }
    }

    fn get(&self, batch_idx: u64) -> Option<Arc<RecordBatch>> {
        if batch_idx < self.head_batch_idx {
            return None;
        }
        let slot = usize::try_from(batch_idx - self.head_batch_idx).ok()?;
        self.entries.get(slot)?.as_ref().map(|(arc, _)| arc.clone())
    }

    fn clear(&mut self) {
        let drained = self.entries.drain(..).flatten().map(|(arc, _)| arc);
        self.released.extend(drained);
        self.used = 0;
    }
}

/// Per-batch index record for the disk tier.
#[derive(Copy, Clone)]
struct DiskEntry {
    /// Byte offset of `[checksum_header | ipc_payload]` in the cache file.
    file_offset: u64,
    /// IPC payload length in bytes (excludes the 8-byte checksum header).
    ipc_len: usize,
    /// xxh3_64 of the IPC payload, cached in RAM to avoid re-reading the header.
    checksum: u64,
}

/// Combined index + hot layer for the disk tier.
struct DiskIndex {
    /// `entries[i]` is `Some` once batch `i` is on disk, `None` while it lives only
    /// in the hot layer (the `OnEviction` policy before eviction).  Under
    /// `OnInsertion` every slot is `Some` immediately.
    entries: Vec<Option<DiskEntry>>,
    hot: HotLayer,
}

/// Disk-backed cache: append-only IPC file + optional hot in-memory layer.
pub(crate) struct DiskCacheTier {
    /// Subdirectory created under the caller's `disk_path`; removed on cleanup.
    dir_path: PathBuf,
    /// Serialised write position (locked separately; never contended — ingestion
    /// is always serialised by the outer `DatasetInner` mutex).
    write_state: Mutex<DiskWriteState>,
    /// Batch locations and hot-cache entries (RwLock: many concurrent readers,
    /// one writer at a time during ingestion).
    index: RwLock<DiskIndex>,
    /// File descriptor used for positional reads (pread-style, no seek lock).
    read_file: std::fs::File,
    /// Hard byte limit on the on-disk cache file.
    disk_capacity: u64,
    /// Bytes written to disk so far.  Relaxed ordering is safe: single writer
    /// (serialised by `DatasetInner` mutex), readers never inspect this field.
    disk_used: AtomicU64,
    /// When batches are flushed to disk (immediately, or on hot eviction).
    policy: WritePolicy,
}

impl Drop for DiskCacheTier {
    fn drop(&mut self) {
        // The last owner (cache handle or reader) is gone: nothing can read
        // the on-disk subdirectory any more, so remove it.  Idempotent with
        // an earlier explicit `close()` — the error is ignored either way.
        let _ = std::fs::remove_dir_all(&self.dir_path);
    }
}

impl DiskCacheTier {
    /// Fail unless `frame_len` more bytes fit within `disk_capacity`.
    fn check_disk_capacity(&self, frame_len: usize) -> Result<(), ArrowError> {
        let prev = self.disk_used.load(Ordering::Relaxed);
        if prev
            .checked_add(frame_len as u64)
            .is_none_or(|end| end > self.disk_capacity)
        {
            return Err(ArrowError::MemoryError(format!(
                "Disk cache capacity ({} bytes) exceeded: {} bytes already written, \
                 cannot fit {} more bytes",
                self.disk_capacity, prev, frame_len
            )));
        }
        Ok(())
    }

    /// Append `frame` to the cache file and return its start offset.  Advances
    /// `disk_used` and the write offset.  Caller must have already passed
    /// [`Self::check_disk_capacity`].
    fn write_frame(&self, frame: &Frame) -> Result<u64, ArrowError> {
        let frame_len = frame.buf.len() as u64;
        let offset = {
            let mut ws = self.write_state.lock().map_err(poisoned_lock_err)?;
            let off = ws.offset;
            ws.file
                .write_all(&frame.buf)
                .map_err(|e| ArrowError::IoError(format!("Disk write failed: {e}"), e))?;
            // Flush so subsequent pread calls on read_file see the bytes
            // (the kernel buffer cache is shared between the two FDs).
            ws.file
                .flush()
                .map_err(|e| ArrowError::IoError(format!("Disk flush failed: {e}"), e))?;
            ws.offset = ws
                .offset
                .checked_add(frame_len)
                .ok_or_else(|| other_arrow_err("Cache file offset overflowed"))?;
            off
        };
        self.disk_used.fetch_add(frame_len, Ordering::Relaxed);
        Ok(offset)
    }

    /// `OnInsertion`: serialise and write the batch immediately, then record it
    /// in the hot layer as a read-through cache.  Identical to the pre-Gap-5 path.
    fn insert_on_insertion(&self, batch: RecordBatch) -> Result<(), ArrowError> {
        let frame = serialize_frame(&batch)?;
        self.check_disk_capacity(frame.buf.len())?;
        let offset = self.write_frame(&frame)?;
        let ipc_len = frame.ipc_len();
        let checksum = frame.checksum;
        // The serialised bytes are on disk: free them before taking the lock.
        drop(frame);

        let batch_arc = Arc::new(batch);
        let mut idx = self.index.write().map_err(poisoned_lock_err)?;
        let batch_idx = idx.entries.len() as u64;
        idx.hot.try_insert(batch_idx, batch_arc, ipc_len);
        idx.entries.push(Some(DiskEntry {
            file_offset: offset,
            ipc_len,
            checksum,
        }));
        let released = idx.hot.take_released();
        drop(idx);
        drop(released);
        Ok(())
    }

    /// `OnEviction`: keep the batch in the hot layer; only the batches evicted to
    /// make room are written to disk.  Two-phase commit keeps evicted batches
    /// readable from hot throughout the disk write.
    fn insert_on_eviction(&self, batch: RecordBatch) -> Result<(), ArrowError> {
        // Hot-budget accounting note: under OnEviction a batch enters the hot layer
        // *before* it is ever serialised, so its true IPC byte length is unknown
        // here.  We use the in-memory size (`get_array_memory_size`) as a proxy for
        // the budget.  This is deliberately an estimate: `hot.used` may drift from
        // the actual on-disk size, since Arrow's in-memory layout (padding, child
        // arrays, dictionaries) rarely equals the IPC-serialised size.  The drift
        // only affects *when* eviction triggers, never correctness — every batch is
        // still serialised with its exact length at eviction time.  Storing the
        // serialised bytes in hot to get an exact figure would double memory use for
        // pending batches; not worth it unless drift proves a problem in practice.
        let mem_size: usize = batch
            .columns()
            .iter()
            .map(|c| c.get_array_memory_size())
            .sum();
        let batch_arc = Arc::new(batch);

        let evicted = self.stage_on_eviction(batch_arc, mem_size)?;
        let (disk_entries, written) = self.write_staged(&evicted);
        self.commit_staged(disk_entries, written)
    }

    /// Phase 1 of `insert_on_eviction`: stage evictions and append the
    /// newcomer's placeholder slot, under the lock.  The lock is released on
    /// return; the staged batches stay in hot for readers.
    fn stage_on_eviction(
        &self,
        batch: Arc<RecordBatch>,
        mem_size: usize,
    ) -> Result<Vec<StagedEviction>, ArrowError> {
        let mut idx = self.index.write().map_err(poisoned_lock_err)?;
        let batch_idx = idx.entries.len() as u64;
        let evicted = idx.hot.stage_evictions(batch_idx, batch, mem_size);
        idx.entries.push(None); // "in hot, not yet on disk"
        Ok(evicted)
    }

    /// Phase 2 of `insert_on_eviction`: write each staged batch to disk, with
    /// no lock held.  Stops at the first failure, keeping the batches already
    /// written: their bytes are on disk and counted in `disk_used`, so Phase 3
    /// must record them.  Returns the written entries and the write outcome.
    fn write_staged(
        &self,
        evicted: &[StagedEviction],
    ) -> (Vec<(u64, DiskEntry)>, Result<(), ArrowError>) {
        let mut disk_entries: Vec<(u64, DiskEntry)> = Vec::with_capacity(evicted.len());
        let written = evicted.iter().try_for_each(|staged| {
            let StagedEviction { batch_idx, batch } = staged;
            let frame = serialize_frame(batch)?;
            self.check_disk_capacity(frame.buf.len())?;
            let offset = self.write_frame(&frame)?;
            disk_entries.push((
                *batch_idx,
                DiskEntry {
                    file_offset: offset,
                    ipc_len: frame.ipc_len(),
                    checksum: frame.checksum,
                },
            ));
            Ok::<(), ArrowError>(())
        });
        (disk_entries, written)
    }

    /// Phase 3 of `insert_on_eviction`: pop the written batches from hot and
    /// record their disk slots, atomically under one write lock so readers
    /// never see a gap.  On a failed write, also roll back the newcomer.
    fn commit_staged(
        &self,
        disk_entries: Vec<(u64, DiskEntry)>,
        written: Result<(), ArrowError>,
    ) -> Result<(), ArrowError> {
        let mut idx = self.index.write().map_err(poisoned_lock_err)?;
        // Batches below the hot head were removed by low-water-mark eviction
        // while the lock was released: no reader can reach them, and
        // `evict_below` already nulled their disk slots, so leave those null.
        let head = idx.hot.head_batch_idx;
        if let Some(&(last_idx, _)) = disk_entries.last() {
            idx.hot.commit_evictions(last_idx + 1);
        }
        for (evicted_idx, disk_entry) in disk_entries {
            // `entries` is a Vec, so any slot it holds fits in usize; an index
            // that does not convert has no slot to fill.
            if evicted_idx >= head
                && let Ok(slot) = usize::try_from(evicted_idx)
                && let Some(e) = idx.entries.get_mut(slot)
            {
                *e = Some(disk_entry);
            }
        }
        if written.is_err() {
            // The caller does not count a failed insert, so drop the newcomer's
            // slot from both layers.  Otherwise `entries` would run one ahead of
            // the dataset's `ingested_count`, and the next insert would land
            // under the wrong index.
            idx.hot.unstage_newcomer();
            idx.entries.pop();
        }
        let released = idx.hot.take_released();
        drop(idx);
        drop(released);
        written
    }
}

pub(crate) enum CacheTier {
    Memory(MemoryCacheTier),
    Disk(DiskCacheTier),
}

impl CacheTier {
    /// Build a memory-only tier.  `capacity` defaults to 10% of system RAM,
    /// with a 64 MiB floor.
    pub(crate) fn memory(capacity: Option<usize>) -> Self {
        let capacity =
            capacity.unwrap_or_else(|| (*TOTAL_SYSTEM_MEMORY / 10).max(MIN_DEFAULT_CAPACITY));
        CacheTier::Memory(MemoryCacheTier {
            batches: RwLock::new(MemoryIndex {
                entries: VecDeque::new(),
                head_batch_idx: 0,
            }),
            capacity,
            used: AtomicUsize::new(0),
        })
    }

    /// Build a disk tier in a fresh subdirectory of `path`.  `hot_capacity`
    /// defaults to half of system RAM, with a 64 MiB floor.  Performs blocking
    /// file-system I/O.
    pub(crate) fn disk(
        path: &Path,
        disk_capacity: u64,
        hot_capacity: Option<usize>,
        policy: WritePolicy,
    ) -> Result<Self, ArrowError> {
        let id = DATASET_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir_path = path.join(format!("_{id}"));

        std::fs::create_dir_all(&dir_path).map_err(|e| {
            ArrowError::IoError(format!("Failed to create cache directory: {e}"), e)
        })?;
        let file_path = dir_path.join("cache.arrow");
        let mut open_opts = std::fs::OpenOptions::new();
        open_opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            open_opts.mode(0o600);
        }
        let write_file = open_opts
            .open(&file_path)
            .map_err(|e| ArrowError::IoError(format!("Failed to create cache file: {e}"), e))?;
        let read_file = std::fs::File::open(&file_path).map_err(|e| {
            ArrowError::IoError(format!("Failed to open cache file for reading: {e}"), e)
        })?;

        let hot_capacity = hot_capacity.unwrap_or_else(|| {
            // Cap at half of system RAM so multiple caches don't
            // collectively exhaust memory; floor at 64 MiB.
            (*TOTAL_SYSTEM_MEMORY / 2).max(MIN_DEFAULT_CAPACITY)
        });
        Ok(CacheTier::Disk(DiskCacheTier {
            dir_path,
            write_state: Mutex::new(DiskWriteState {
                file: write_file,
                offset: 0,
            }),
            index: RwLock::new(DiskIndex {
                entries: Vec::new(),
                hot: HotLayer::new(hot_capacity),
            }),
            read_file,
            disk_capacity,
            disk_used: AtomicU64::new(0),
            policy,
        }))
    }

    /// Store a batch.  Called while `DatasetInner`'s mutex is held.
    pub(crate) fn insert(&self, batch: RecordBatch) -> Result<(), ArrowError> {
        let batch_size: usize = batch
            .columns()
            .iter()
            .map(|c| c.get_array_memory_size())
            .sum();
        // The 2 GiB cap is an IPC serialisation limit (int32 offsets), so it
        // only applies to the disk tier; the memory tier stores batches as-is.
        if matches!(self, CacheTier::Disk(_)) && batch_size > MAX_BATCH_BYTES {
            return Err(other_arrow_err(format!(
                "Single batch ({batch_size} bytes) exceeds the {} byte Arrow IPC limit",
                MAX_BATCH_BYTES
            )));
        }
        match self {
            CacheTier::Memory(m) => {
                let used = m.used.load(Ordering::Relaxed);
                if used + batch_size > m.capacity {
                    return Err(ArrowError::MemoryError(format!(
                        "Memory cache capacity ({} bytes) exceeded",
                        m.capacity
                    )));
                }
                m.used.fetch_add(batch_size, Ordering::Relaxed);
                m.batches
                    .write()
                    .map_err(poisoned_lock_err)?
                    .entries
                    .push_back(Arc::new(batch));
                Ok(())
            }
            CacheTier::Disk(d) => match d.policy {
                WritePolicy::OnInsertion => d.insert_on_insertion(batch),
                WritePolicy::OnEviction => d.insert_on_eviction(batch),
            },
        }
    }

    /// Retrieve batch `idx`, or `None` if not yet ingested.
    pub(crate) fn get(&self, idx: u64) -> Result<Option<Arc<RecordBatch>>, ArrowError> {
        match self {
            CacheTier::Memory(m) => {
                let index = m.batches.read().map_err(poisoned_lock_err)?;
                if idx < index.head_batch_idx {
                    return Ok(None);
                }
                // An offset past usize::MAX was never ingested: same as past the end.
                let Ok(slot) = usize::try_from(idx - index.head_batch_idx) else {
                    return Ok(None);
                };
                Ok(index.entries.get(slot).cloned())
            }
            CacheTier::Disk(d) => {
                // Copy the index slot and check hot while holding the read lock.
                // Both are read from the SAME snapshot so an `OnEviction` batch is
                // never observed as neither hot nor on-disk (the commit that pops it
                // from hot and the write that sets its slot happen under one lock).
                let (slot, maybe_hot) = {
                    let index = d.index.read().map_err(poisoned_lock_err)?;
                    let Ok(pos) = usize::try_from(idx) else {
                        return Ok(None);
                    };
                    match index.entries.get(pos) {
                        None => return Ok(None),
                        Some(&slot) => (slot, index.hot.get(idx)),
                    }
                }; // read lock released before any I/O

                if let Some(arc) = maybe_hot {
                    return Ok(Some(arc)); // hot hit: no disk I/O, no checksum needed
                }

                // Not hot and no disk slot: the batch was evicted by LWM
                // eviction, or (under OnEviction policy before the two-phase
                // commit) it is still in-flight.  Return None so the caller
                // can surface the appropriate error.
                let Some(entry) = slot else {
                    return Ok(None);
                };

                // Disk read: pull the 8-byte header and the IPC payload in one
                // pread.  The header is the on-disk source of truth; the RAM
                // checksum guards against header corruption itself.
                let mut buf = vec![0u8; 8 + entry.ipc_len];
                pread_exact(&d.read_file, &mut buf, entry.file_offset).map_err(|e| {
                    // A short read here means the cache file was truncated/corrupted;
                    // surface it as an I/O error (→ PyIOError) like a checksum mismatch.
                    ArrowError::IoError(format!("Disk read failed: {e}"), e)
                })?;

                let header =
                    u64::from_le_bytes(buf[..8].try_into().expect("slice is exactly 8 bytes"));
                let payload = &buf[8..];
                let actual = xxh3_64(payload);
                if actual != entry.checksum || header != entry.checksum {
                    return Err(ArrowError::IoError(
                        format!(
                            "Checksum mismatch for batch {idx}: \
                             expected {:#018x}, header {:#018x}, payload {:#018x} \
                             — cache file may be corrupted",
                            entry.checksum, header, actual
                        ),
                        std::io::Error::other("checksum mismatch"),
                    ));
                }

                deserialize_batch(payload).map(|b| Some(Arc::new(b)))
            }
        }
    }

    /// Release in-memory data (hot layer and, for memory tiers, all batches).
    /// Silently ignores poisoned locks since this runs during teardown.
    pub(crate) fn clear(&self) {
        // Collected under the lock, dropped after it (see `ReleasedBatches`).
        let _released: ReleasedBatches = match self {
            CacheTier::Memory(m) => {
                let released = match m.batches.write() {
                    Ok(mut index) => {
                        index.head_batch_idx = 0;
                        index.entries.drain(..).collect()
                    }
                    Err(_) => Vec::new(),
                };
                m.used.store(0, Ordering::Relaxed);
                released
            }
            CacheTier::Disk(d) => match d.index.write() {
                Ok(mut index) => {
                    index.hot.clear();
                    index.hot.take_released()
                }
                Err(_) => Vec::new(),
            },
        };
    }

    /// Delete the on-disk subdirectory (no-op for memory tiers).
    pub(crate) fn cleanup_disk(&self) {
        if let CacheTier::Disk(d) = self {
            let _ = std::fs::remove_dir_all(&d.dir_path);
        }
    }

    /// Evict all cache entries with index strictly below `lwm`.
    ///
    /// Returns the evicted batches instead of dropping them: the caller drops
    /// them once it holds no lock (see [`ReleasedBatches`]).
    #[must_use = "drop the evicted batches after releasing any lock"]
    pub(crate) fn evict_below(&self, lwm: u64) -> Result<ReleasedBatches, ArrowError> {
        let mut released = Vec::new();
        if lwm == 0 {
            return Ok(released);
        }
        match self {
            CacheTier::Memory(m) => {
                let mut index = m.batches.write().map_err(poisoned_lock_err)?;
                while index.head_batch_idx < lwm {
                    match index.entries.pop_front() {
                        None => break,
                        Some(batch) => {
                            let size: usize = batch
                                .columns()
                                .iter()
                                .map(|c| c.get_array_memory_size())
                                .sum();
                            m.used.fetch_sub(size, Ordering::Relaxed);
                            index.head_batch_idx += 1;
                            released.push(batch);
                        }
                    }
                }
            }
            CacheTier::Disk(d) => {
                let mut idx = d.index.write().map_err(poisoned_lock_err)?;
                while idx.hot.head_batch_idx < lwm {
                    match idx.hot.entries.pop_front() {
                        None => break,
                        Some(evicted) => {
                            if let Some((arc, len)) = evicted {
                                idx.hot.used -= len;
                                released.push(arc);
                            }
                            idx.hot.head_batch_idx += 1;
                        }
                    }
                }
                // Null out disk index slots; actual disk bytes in the
                // append-only file are not reclaimable until cleanup.
                // An `lwm` past usize::MAX is past every slot: clear them all.
                let bound = usize::try_from(lwm).unwrap_or(usize::MAX);
                for entry in idx.entries.iter_mut().take(bound) {
                    *entry = None;
                }
            }
        }
        Ok(released)
    }
}

// ── platform-portable positional read ────────────────────────────────────────

/// Read exactly `buf.len()` bytes from `file` starting at `offset` without
/// modifying the file's seek position.  Concurrent callers are safe because
/// neither Unix `pread(2)` nor Windows `ReadFile` with OVERLAPPED updates the
/// file descriptor's offset.
fn pread_exact(file: &std::fs::File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut remaining = buf;
        let mut off = offset;
        while !remaining.is_empty() {
            let n = file.seek_read(remaining, off)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected EOF reading cache file",
                ));
            }
            off += n as u64;
            remaining = &mut remaining[n..];
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, buf, offset);
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "positional reads not supported on this platform",
        ))
    }
}

// ── error helpers ────────────────────────────────────────────────────────────

#[cold]
pub(crate) fn other_arrow_err(msg: impl std::fmt::Display) -> ArrowError {
    ArrowError::ExternalError(Box::new(std::io::Error::other(msg.to_string())))
}

pub(crate) fn poisoned_lock_err<T>(_: std::sync::PoisonError<T>) -> ArrowError {
    other_arrow_err("Internal lock poisoned by a prior panic")
}

// ── IPC serialization ────────────────────────────────────────────────────────

/// Length of the checksum header in front of every batch in the cache file.
const HEADER_LEN: usize = 8;

/// A batch in its on-disk form, `[checksum_le | IPC payload]`, in one buffer.
struct Frame {
    buf: Vec<u8>,
    /// xxh3_64 of the IPC payload; also stored little-endian in the header.
    checksum: u64,
}

impl Frame {
    /// Length of the IPC payload, without the header.
    fn ipc_len(&self) -> usize {
        self.buf.len().saturating_sub(HEADER_LEN)
    }
}

/// Serialise `batch` into a [`Frame`].  The IPC stream is written straight
/// after a reserved header, and the checksum is patched into the header
/// afterwards, so writing the frame to disk needs no copy of the payload.
fn serialize_frame(batch: &RecordBatch) -> Result<Frame, ArrowError> {
    let mut buf = vec![0; HEADER_LEN];
    {
        let mut writer = arrow_ipc::writer::StreamWriter::try_new(&mut buf, batch.schema_ref())?;
        writer.write(batch)?;
        writer.finish()?;
    }
    // `buf` starts with HEADER_LEN bytes, so the split always succeeds.
    let Some((header, payload)) = buf.split_first_chunk_mut::<HEADER_LEN>() else {
        return Err(other_arrow_err("Frame shorter than its header"));
    };
    let checksum = xxh3_64(payload);
    *header = checksum.to_le_bytes();
    Ok(Frame { buf, checksum })
}

// Arrow's practical per-batch limit (int32 offset arrays cap at ~2^31 elements).
const MAX_BATCH_BYTES: usize = 2 * 1024 * 1024 * 1024;

fn deserialize_batch(bytes: &[u8]) -> Result<RecordBatch, ArrowError> {
    if bytes.len() > MAX_BATCH_BYTES {
        return Err(other_arrow_err(format!(
            "Batch size {} exceeds maximum of {} bytes",
            bytes.len(),
            MAX_BATCH_BYTES
        )));
    }
    let mut reader = arrow_ipc::reader::StreamReader::try_new(Cursor::new(bytes), None)?;
    reader
        .next()
        .ok_or_else(|| other_arrow_err("Empty IPC stream in cache entry"))?
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::Int32Array;
    use arrow_schema::{DataType, Field, Schema};

    fn make_batch(vals: &[i32]) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, false)]));
        let arr = Arc::new(Int32Array::from(vals.to_vec()));
        RecordBatch::try_new(schema, vec![arr]).expect("valid batch")
    }

    fn batch_mem_size(batch: &RecordBatch) -> usize {
        batch
            .columns()
            .iter()
            .map(|c| c.get_array_memory_size())
            .sum()
    }

    /// Build a disk tier backed by a fresh temp file.  Uses the global dataset
    /// counter to avoid name collisions across parallel tests.
    fn temp_disk_tier(
        disk_capacity: u64,
        hot_capacity: usize,
        policy: WritePolicy,
    ) -> DiskCacheTier {
        let id = DATASET_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir_path = std::env::temp_dir().join(format!("batchcorder_unit_{id}"));
        std::fs::create_dir_all(&dir_path).expect("create temp dir");
        let file_path = dir_path.join("cache.arrow");
        let write_file = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&file_path)
            .expect("open write file");
        let read_file = std::fs::File::open(&file_path).expect("open read file");
        DiskCacheTier {
            dir_path,
            write_state: Mutex::new(DiskWriteState {
                file: write_file,
                offset: 0,
            }),
            index: RwLock::new(DiskIndex {
                entries: Vec::new(),
                hot: HotLayer::new(hot_capacity),
            }),
            read_file,
            disk_capacity,
            disk_used: AtomicU64::new(0),
            policy,
        }
    }

    // ── HotLayer ──────────────────────────────────────────────────────────────

    #[test]
    fn hot_layer_insert_and_get() {
        let mut hot = HotLayer::new(1024);
        let b = Arc::new(make_batch(&[1, 2, 3]));
        assert!(hot.try_insert(0, b.clone(), 16));
        assert!(hot.get(0).is_some());
        // Index below head and beyond the tail both miss.
        assert!(hot.get(1).is_none());
    }

    #[test]
    fn hot_layer_get_below_head_returns_none() {
        let mut hot = HotLayer::new(32);
        // Two small entries, then force the first out so head advances past 0.
        hot.try_insert(0, Arc::new(make_batch(&[0])), 16);
        hot.try_insert(1, Arc::new(make_batch(&[1])), 16);
        hot.try_insert(2, Arc::new(make_batch(&[2])), 16); // evicts batch 0
        assert!(hot.get(0).is_none()); // below head
        assert!(hot.get(2).is_some());
    }

    #[test]
    fn hot_layer_oversized_not_stored() {
        let mut hot = HotLayer::new(8);
        // Larger than the whole budget: try_insert returns false and stores nothing.
        assert!(!hot.try_insert(0, Arc::new(make_batch(&[0])), 64));
        assert!(hot.get(0).is_none());
    }

    #[test]
    fn hot_layer_oversized_then_fitting_keeps_index_mapping() {
        // Regression: with variable batch sizes an oversized batch is rejected
        // (not cached), but a later fitting batch must still be readable under
        // its own index.  The rejected batch has to advance head so the mapping
        // `entries[0] == head_batch_idx` holds.
        let mut hot = HotLayer::new(32);
        assert!(!hot.try_insert(0, Arc::new(make_batch(&[0])), 64)); // oversized
        assert!(!hot.try_insert(1, Arc::new(make_batch(&[1])), 64)); // oversized
        assert!(hot.try_insert(2, Arc::new(make_batch(&[2])), 16)); // fits
        assert_eq!(hot.head_batch_idx, 2);
        assert!(hot.get(0).is_none());
        assert!(hot.get(1).is_none());
        // Must return batch 2's data, not a misindexed slot.
        let got = hot.get(2).expect("batch 2 readable");
        assert_eq!(got.as_ref(), &make_batch(&[2]));
    }

    #[test]
    fn hot_layer_fifo_eviction_order() {
        let mut hot = HotLayer::new(40); // ~2 entries of 16 bytes
        for i in 0..4u8 {
            hot.try_insert(u64::from(i), Arc::new(make_batch(&[i32::from(i)])), 16);
        }
        // Oldest evicted first; only the two most recent remain.
        assert!(hot.get(0).is_none());
        assert!(hot.get(1).is_none());
        assert!(hot.get(2).is_some());
        assert!(hot.get(3).is_some());
    }

    #[test]
    fn hot_layer_stage_and_commit_evictions() {
        let mut hot = HotLayer::new(40);
        hot.try_insert(0, Arc::new(make_batch(&[0])), 16);
        hot.try_insert(1, Arc::new(make_batch(&[1])), 16);
        // Staging a third entry returns batch 0 as the eviction candidate but does
        // NOT remove it yet — it stays readable.
        let evicted = hot.stage_evictions(2, Arc::new(make_batch(&[2])), 16);
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].batch_idx, 0);
        let held = hot.get(0).expect("staged-but-not-committed stays readable");
        assert!(
            Arc::ptr_eq(&evicted[0].batch, &held),
            "staging shares the hot layer's Arc instead of copying the batch"
        );
        // Commit removes it.
        hot.commit_evictions(evicted[0].batch_idx + 1);
        assert!(hot.get(0).is_none());
        assert!(hot.get(2).is_some());
    }

    #[test]
    fn hot_layer_commit_counts_skipped_none_slots() {
        // A `None` front slot is skipped by staging but still occupies a slot,
        // so commit must pop through the last batch's index, not by the number
        // of staged batches.
        let mut hot = HotLayer::new(40);
        hot.entries.push_back(None);
        hot.try_insert(1, Arc::new(make_batch(&[1])), 16);
        hot.try_insert(2, Arc::new(make_batch(&[2])), 16);
        let evicted = hot.stage_evictions(3, Arc::new(make_batch(&[3])), 16);
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].batch_idx, 1);
        hot.commit_evictions(evicted[0].batch_idx + 1);
        assert!(hot.get(1).is_none(), "batch 1 left hot");
        assert_eq!(hot.used, 32, "only batches 2 and 3 remain");
        assert_eq!(hot.head_batch_idx, 2);
    }

    #[test]
    fn hot_layer_commit_after_head_advanced_keeps_newcomer() {
        // Regression: low-water-mark eviction can pop the staged batch while the
        // lock is released.  Commit must stop at the written batch's index, not
        // pop a stale slot count, which would drop the newcomer (no disk copy).
        let mut hot = HotLayer::new(16);
        hot.try_insert(0, Arc::new(make_batch(&[0])), 16);
        let evicted = hot.stage_evictions(1, Arc::new(make_batch(&[1])), 16);
        assert_eq!(evicted.len(), 1);
        // What `evict_below(1)` does to the hot layer.
        hot.entries.pop_front();
        hot.used -= 16;
        hot.head_batch_idx = 1;
        hot.commit_evictions(evicted[0].batch_idx + 1);
        assert_eq!(hot.head_batch_idx, 1);
        assert!(hot.get(1).is_some(), "newcomer stays hot");
        assert_eq!(hot.used, 16);
    }

    #[test]
    fn hot_layer_unstage_newcomer_restores_state() {
        let mut hot = HotLayer::new(40);
        hot.try_insert(0, Arc::new(make_batch(&[0])), 16);
        hot.stage_evictions(1, Arc::new(make_batch(&[1])), 16);
        hot.unstage_newcomer();
        assert_eq!(hot.used, 16);
        assert!(hot.get(0).is_some());
        assert!(hot.get(1).is_none());
    }

    #[test]
    fn hot_layer_commit_more_than_present_is_safe() {
        // Exercises the `None => break` arm of commit_evictions: committing past
        // the last entry must stop at empty instead of underflowing.
        let mut hot = HotLayer::new(1024);
        hot.try_insert(0, Arc::new(make_batch(&[0])), 16);
        hot.commit_evictions(5); // only 1 present
        assert_eq!(hot.used, 0);
        assert!(hot.get(0).is_none());
    }

    #[test]
    fn hot_layer_stage_with_no_room_to_free() {
        // Capacity smaller than the newcomer and nothing evictable: stage_evictions
        // breaks out of its loop and still appends the newcomer.
        let mut hot = HotLayer::new(8);
        let evicted = hot.stage_evictions(0, Arc::new(make_batch(&[0])), 64);
        assert!(evicted.is_empty());
        assert!(hot.get(0).is_some());
    }

    // ── CacheTier::get (disk) defensive branches ────────────────────────────────

    #[test]
    fn disk_get_out_of_range_returns_none() {
        // Line: `None => return Ok(None)` — index past the end of `entries`.
        let tier = CacheTier::Disk(temp_disk_tier(1 << 20, 1 << 20, WritePolicy::OnInsertion));
        assert!(tier.get(99).expect("ok").is_none());
        tier.cleanup_disk();
    }

    #[test]
    fn get_far_past_end_returns_none_for_both_tiers() {
        // u64::MAX does not fit in usize on 32-bit targets; both tiers must still
        // answer "not ingested" rather than erroring or disagreeing.
        let mem = CacheTier::memory(Some(1 << 20));
        mem.insert(make_batch(&[1])).expect("insert");
        assert!(mem.get(99).expect("ok").is_none());
        assert!(mem.get(u64::MAX).expect("ok").is_none());

        let disk = CacheTier::Disk(temp_disk_tier(1 << 20, 1 << 20, WritePolicy::OnInsertion));
        disk.insert(make_batch(&[1])).expect("insert");
        assert!(disk.get(u64::MAX).expect("ok").is_none());
        disk.cleanup_disk();

        let hot = HotLayer::new(1 << 20);
        assert!(hot.get(u64::MAX).is_none());
    }

    #[test]
    fn disk_get_none_slot_returns_none() {
        // A None slot (evicted or not-yet-committed) returns Ok(None).
        let d = temp_disk_tier(1 << 20, 1 << 20, WritePolicy::OnInsertion);
        d.index.write().unwrap().entries.push(None);
        let tier = CacheTier::Disk(d);
        assert!(tier.get(0).expect("ok").is_none());
        tier.cleanup_disk();
    }

    // ── insert + read round-trips ───────────────────────────────────────────────

    #[test]
    fn disk_on_insertion_reads_back_from_disk() {
        // hot_capacity of 1 forces the batch out of hot, so get() must read it back
        // from disk and pass the checksum verification.
        let tier = CacheTier::Disk(temp_disk_tier(1 << 20, 1, WritePolicy::OnInsertion));
        let batch = make_batch(&[10, 20, 30]);
        tier.insert(batch.clone()).expect("insert");
        let got = tier.get(0).expect("ok").expect("present");
        assert_eq!(got.as_ref(), &batch);
        tier.cleanup_disk();
    }

    #[test]
    fn disk_on_eviction_writes_only_evicted_batches() {
        // Tiny hot: each new batch evicts the previous one to disk.  The most recent
        // batch is served from hot; older ones from disk.
        let first = make_batch(&[1]);
        let mem = batch_mem_size(&first);
        let tier = CacheTier::Disk(temp_disk_tier(1 << 20, mem, WritePolicy::OnEviction));
        tier.insert(first.clone()).expect("insert 0");
        tier.insert(make_batch(&[2])).expect("insert 1");
        tier.insert(make_batch(&[3])).expect("insert 2");

        // Batch 0 was evicted to disk and reads back correctly.
        assert_eq!(tier.get(0).expect("ok").expect("present").as_ref(), &first);
        // Batch 2 (most recent) is still hot.
        assert_eq!(
            tier.get(2).expect("ok").expect("present").as_ref(),
            &make_batch(&[3])
        );
        tier.cleanup_disk();
    }

    #[test]
    fn disk_on_eviction_lwm_eviction_between_stage_and_commit() {
        // Regression: with a one-batch hot budget, inserting batch 1 stages
        // batch 0.  A slow reader then finishes batch 0 and `evict_below(1)`
        // runs while the disk write is in flight.  The commit must not pop
        // batch 1, which is only in hot, and must not resurrect batch 0's
        // nulled disk slot.
        let first = make_batch(&[0]);
        let second = make_batch(&[1]);
        let mem = batch_mem_size(&first);
        let tier = CacheTier::Disk(temp_disk_tier(1 << 20, mem, WritePolicy::OnEviction));
        tier.insert(first).expect("insert 0");
        let CacheTier::Disk(d) = &tier else {
            panic!("disk tier");
        };
        let evicted = d
            .stage_on_eviction(Arc::new(second.clone()), batch_mem_size(&second))
            .expect("stage");
        assert_eq!(evicted.len(), 1);
        let (disk_entries, written) = d.write_staged(&evicted);
        drop(tier.evict_below(1).expect("evict_below"));
        d.commit_staged(disk_entries, written).expect("commit");

        assert_eq!(
            tier.get(1).expect("ok").expect("batch 1 present").as_ref(),
            &second
        );
        assert!(tier.get(0).expect("ok").is_none(), "batch 0 stays evicted");
        tier.cleanup_disk();
    }

    #[test]
    fn disk_on_eviction_failed_write_keeps_written_and_drops_newcomer() {
        // Hot holds batches 0 and 1; a large newcomer stages both.  The disk fits
        // only one, so batch 0 is written and batch 1's capacity check fails.
        let small = make_batch(&[0]);
        let mem = batch_mem_size(&small);
        let frame_len = serialize_frame(&small).expect("serialize").buf.len() as u64;
        let d = temp_disk_tier(frame_len, 2 * mem, WritePolicy::OnEviction);
        d.insert_on_eviction(small.clone()).expect("insert 0");
        d.insert_on_eviction(make_batch(&[1])).expect("insert 1");
        let big = make_batch(&(0..256).collect::<Vec<_>>());
        let err = d.insert_on_eviction(big).expect_err("disk full");
        assert!(matches!(err, ArrowError::MemoryError(_)));

        {
            let idx = d.index.read().expect("lock");
            // No slot for the failed newcomer: entries matches the two inserts
            // the dataset counted.
            assert_eq!(idx.entries.len(), 2);
            assert!(idx.entries[0].is_some(), "written batch is recorded");
            assert!(idx.entries[1].is_none(), "unwritten batch still hot");
            assert!(idx.hot.get(0).is_none(), "written batch left hot");
            assert!(idx.hot.get(1).is_some());
            assert!(idx.hot.get(2).is_none(), "newcomer rolled back");
            assert_eq!(idx.hot.used, mem);
        }
        assert_eq!(d.disk_used.load(Ordering::Relaxed), frame_len);

        let tier = CacheTier::Disk(d);
        assert_eq!(tier.get(0).expect("ok").expect("present").as_ref(), &small);
        tier.cleanup_disk();
    }

    #[test]
    fn disk_capacity_exceeded_errors() {
        // disk_capacity smaller than 8 + ipc_len: the capacity check fires.
        let tier = CacheTier::Disk(temp_disk_tier(4, 1, WritePolicy::OnInsertion));
        let err = tier.insert(make_batch(&[1, 2, 3])).expect_err("capacity");
        assert!(matches!(err, ArrowError::MemoryError(_)));
        tier.cleanup_disk();
    }

    #[test]
    fn serialize_deserialize_roundtrip() {
        let batch = make_batch(&[7, 8, 9]);
        let frame = serialize_frame(&batch).expect("serialize");
        let (header, payload) = frame.buf.split_at(HEADER_LEN);
        // The header holds the payload's checksum, as the read path expects.
        assert_eq!(header, xxh3_64(payload).to_le_bytes());
        assert_eq!(frame.checksum, xxh3_64(payload));
        assert_eq!(frame.ipc_len(), payload.len());
        let back = deserialize_batch(payload).expect("deserialize");
        assert_eq!(back, batch);
    }

    // ── Memory tier ─────────────────────────────────────────────────────────────

    fn memory_tier(capacity: usize) -> CacheTier {
        CacheTier::Memory(MemoryCacheTier {
            batches: RwLock::new(MemoryIndex {
                entries: VecDeque::new(),
                head_batch_idx: 0,
            }),
            capacity,
            used: AtomicUsize::new(0),
        })
    }

    #[test]
    fn memory_tier_insert_get_and_clear() {
        let tier = memory_tier(1 << 20);
        tier.insert(make_batch(&[1])).expect("insert 0");
        tier.insert(make_batch(&[2])).expect("insert 1");
        assert!(tier.get(0).expect("ok").is_some());
        assert!(tier.get(1).expect("ok").is_some());
        assert!(tier.get(2).expect("ok").is_none()); // beyond end
        tier.clear();
        assert!(tier.get(0).expect("ok").is_none());
    }

    #[test]
    fn memory_tier_capacity_exceeded_errors() {
        let tier = memory_tier(4); // smaller than one batch
        let err = tier.insert(make_batch(&[1, 2, 3])).expect_err("capacity");
        assert!(matches!(err, ArrowError::MemoryError(_)));
    }

    // ── disk corruption detection (mirrors the Python error tests) ───────────────

    #[test]
    fn disk_checksum_mismatch_is_detected() {
        let d = temp_disk_tier(1 << 20, 1, WritePolicy::OnInsertion); // hot=1 → disk read
        let path = d.dir_path.join("cache.arrow");
        let tier = CacheTier::Disk(d);
        tier.insert(make_batch(&[1, 2, 3])).expect("insert");

        // Flip a byte in the middle of the payload (offset 8 is the IPC
        // continuation marker 0xFFFFFFFF, so writing 0xFF there is a no-op — pick a
        // mid-payload byte and XOR it to guarantee a real change).
        use std::io::{Read, Seek, SeekFrom};
        let mut f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .expect("reopen");
        let len = f.metadata().expect("metadata").len();
        let mid = 8 + (len - 8) / 2;
        f.seek(SeekFrom::Start(mid)).expect("seek");
        let mut byte = [0u8; 1];
        f.read_exact(&mut byte).expect("read byte");
        f.seek(SeekFrom::Start(mid)).expect("seek back");
        f.write_all(&[byte[0] ^ 0xFF]).expect("corrupt");
        f.flush().expect("flush");

        let err = tier.get(0).expect_err("must detect corruption");
        assert!(err.to_string().contains("Checksum mismatch"));
        tier.cleanup_disk();
    }

    #[test]
    fn disk_clear_empties_hot_but_keeps_disk_readable() {
        // CacheTier::clear on a disk tier drops the hot layer (HotLayer::clear) but
        // leaves the on-disk data intact, so reads still succeed afterwards.
        let tier = CacheTier::Disk(temp_disk_tier(1 << 20, 1 << 20, WritePolicy::OnInsertion));
        let batch = make_batch(&[5, 6]);
        tier.insert(batch.clone()).expect("insert");
        tier.clear(); // empties the hot layer
        // Still readable — served from disk now that hot is empty.
        assert_eq!(tier.get(0).expect("ok").expect("present").as_ref(), &batch);
        tier.cleanup_disk();
    }

    #[test]
    fn disk_truncated_read_errors() {
        let d = temp_disk_tier(1 << 20, 1, WritePolicy::OnInsertion);
        let path = d.dir_path.join("cache.arrow");
        let tier = CacheTier::Disk(d);
        tier.insert(make_batch(&[1, 2, 3])).expect("insert");

        // Chop the file so the payload can no longer be fully read.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .expect("reopen")
            .set_len(4)
            .expect("truncate");

        let err = tier.get(0).expect_err("must fail on short read");
        assert!(matches!(err, ArrowError::IoError(_, _)));
        tier.cleanup_disk();
    }

    // ── evict_below ─────────────────────────────────────────────────────────────

    #[test]
    fn memory_evict_below_frees_batches() {
        let tier = memory_tier(1 << 20);
        for i in 0..5 {
            tier.insert(make_batch(&[i])).expect("insert");
        }
        tier.evict_below(3).expect("evict");
        assert!(tier.get(0).expect("ok").is_none());
        assert!(tier.get(1).expect("ok").is_none());
        assert!(tier.get(2).expect("ok").is_none());
        assert!(tier.get(3).expect("ok").is_some());
        assert!(tier.get(4).expect("ok").is_some());
    }

    #[test]
    fn memory_evict_below_updates_used() {
        let tier = memory_tier(1 << 20);
        let batch = make_batch(&[1, 2, 3]);
        let size = batch_mem_size(&batch);
        tier.insert(batch).expect("insert");
        tier.insert(make_batch(&[4, 5])).expect("insert");
        let CacheTier::Memory(ref m) = tier else {
            panic!("expected memory tier");
        };
        let before = m.used.load(Ordering::Relaxed);
        tier.evict_below(1).expect("evict");
        let after = m.used.load(Ordering::Relaxed);
        assert_eq!(before - after, size);
    }

    #[test]
    fn memory_evict_below_zero_is_noop() {
        let tier = memory_tier(1 << 20);
        tier.insert(make_batch(&[1])).expect("insert");
        tier.evict_below(0).expect("evict");
        assert!(tier.get(0).expect("ok").is_some());
    }

    #[test]
    fn disk_evict_below_clears_hot_and_index() {
        let tier = CacheTier::Disk(temp_disk_tier(1 << 20, 1 << 20, WritePolicy::OnInsertion));
        for i in 0..4 {
            tier.insert(make_batch(&[i])).expect("insert");
        }
        tier.evict_below(2).expect("evict");
        assert!(tier.get(0).expect("ok").is_none());
        assert!(tier.get(1).expect("ok").is_none());
        assert!(tier.get(2).expect("ok").is_some());
        assert!(tier.get(3).expect("ok").is_some());
        tier.cleanup_disk();
    }

    #[test]
    fn parse_and_display_write_policy_works() {
        for (s, p) in [
            ("on_insertion", WritePolicy::OnInsertion),
            ("on_eviction", WritePolicy::OnEviction),
        ] {
            assert_eq!(s.parse::<WritePolicy>(), Ok(p));
            assert_eq!(p.to_string(), s);
        }
    }

    #[test]
    fn write_policy_round_trips() {
        for p in [WritePolicy::OnInsertion, WritePolicy::OnEviction] {
            // Exhaustiveness guard: a new variant fails to compile here until listed above.
            match p {
                WritePolicy::OnInsertion | WritePolicy::OnEviction => {}
            }
            assert_eq!(p.to_string().parse::<WritePolicy>(), Ok(p));
        }
    }

    #[test]
    fn parse_write_policy_errors_properly() {
        let err = "on_foo".parse::<WritePolicy>().expect_err("should fail");
        assert_eq!(
            err.to_string(),
            r#"write_policy must be 'on_insertion' or 'on_eviction', got "on_foo""#
        );
    }
}
