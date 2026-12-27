//! Batch only independent flag calculations. VERA remains responsible for
//! all state writes, including repeated cell indices, in the original order.
use super::OwnerVisibility;
use std::sync::{OnceLock, atomic::{AtomicU64, Ordering::Relaxed}};
use std::time::Instant;

#[link(name = "vera_sight", kind = "raw-dylib")]
unsafe extern "C" {
    fn vera_sight_project(
        input: *const u32, count: u32, alternate: *const usize, n_alt: u32,
        restore: u32, output: *mut u16,
    ) -> i32;
}

const ACTIVE: u16 = 256;
#[derive(Clone, Copy)]
pub(super) enum Pass { Transient, Plane, Restore }

struct Settings { check: bool, minimum: usize }
fn settings() -> Option<&'static Settings> {
    static MODE: OnceLock<Option<Settings>> = OnceLock::new();
    MODE.get_or_init(|| {
        let check = match std::env::var("SUPERAI_GPU_SIGHT").as_deref() {
            Ok("check") => true,
            Ok("1") => false,
            Ok("0") | Err(_) => return None,
            _ => panic!("SUPERAI_GPU_SIGHT must be 0, 1 or check"),
        };
        let minimum = std::env::var("SUPERAI_GPU_SIGHT_MIN").map_or(1, |s| s.parse().expect("invalid minimum sight batch"));
        Some(Settings { check, minimum })
    }).as_ref()
}

static CALLS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static SMALL: AtomicU64 = AtomicU64::new(0);
static COPIED: AtomicU64 = AtomicU64::new(0);
static DEVICE_NS: AtomicU64 = AtomicU64::new(0);
static PACK_NS: AtomicU64 = AtomicU64::new(0);

/// Called on return from the private host. No information goes to either actor.
pub fn report_gpu_sight() {
    if let Some(cfg) = settings() {
        eprintln!(
            "gpu_sight check={} min={} transient_batches={} transient_cells={} plane_batches={} plane_cells={} restore_batches={} restore_cells={} skipped_batches={} bytes={} pack_ns={} cuda_roundtrip_ns={}",
            cfg.check, cfg.minimum, CALLS[0].load(Relaxed), COUNTS[0].load(Relaxed),
            CALLS[1].load(Relaxed), COUNTS[1].load(Relaxed), CALLS[2].load(Relaxed),
            COUNTS[2].load(Relaxed), SMALL.load(Relaxed), COPIED.load(Relaxed),
            PACK_NS.load(Relaxed), DEVICE_NS.load(Relaxed),
        );
    }
}

impl OwnerVisibility {
    pub(super) fn gpu_sight_batch(
        &mut self, pass: Pass, indices: impl ExactSizeIterator<Item = usize> + Clone,
        alternate: &[usize],
    ) -> bool {
        let Some(cfg) = settings() else { return false; };
        let n = indices.len();
        if n == 0 { return true; }
        if n < cfg.minimum || n > u32::MAX as usize || alternate.len() > u32::MAX as usize {
            SMALL.fetch_add(1, Relaxed);
            return false;
        }
        let start = Instant::now();
        let restore = matches!(pass, Pass::Restore);
        let input: Vec<[u32; 6]> = indices.clone()
            .map(|i| self.shroud_knowledge[i].gpu_sight_input(i as u32))
            .collect();
        let mut out = vec![0u16; n];
        let packed = Instant::now();
        // SAFETY: The x64 ABI passes n consecutive six-word records, a sorted
        // read-only list of usize cell indices and n writable u16 results.
        // The synchronous bridge retains no host pointers on return.
        let rc = unsafe {
            vera_sight_project(input.as_ptr().cast(), n as u32, alternate.as_ptr(),
                alternate.len() as u32, u32::from(restore), out.as_mut_ptr())
        };
        let elapsed = packed.elapsed().as_nanos() as u64;
        assert_eq!(rc, 0, "CUDA sight projection failed");
        if cfg.check {
            for (i, &value) in indices.clone().zip(&out) {
                let k = &self.shroud_knowledge[i];
                let count = u64::from(k.local_sources()) + u64::from(k.allied_sources());
                let overlap = alternate.partition_point(|&x| x <= i) - alternate.partition_point(|&x| x < i);
                let expected = if !restore || count > overlap as u64 {
                    ACTIVE | u16::from(k.published_flags())
                } else { 0 };
                assert_eq!(value, expected, "CUDA sight mismatch at cell {i}");
            }
        }
        let phase = pass as usize;
        PACK_NS.fetch_add(packed.duration_since(start).as_nanos() as u64, Relaxed);
        DEVICE_NS.fetch_add(elapsed, Relaxed);
        COPIED.fetch_add((26 * n + 8 * alternate.len()) as u64, Relaxed);
        COUNTS[phase].fetch_add(n as u64, Relaxed);
        if CALLS[phase].fetch_add(1, Relaxed) == 0 {
            eprintln!("gpu_sight first_phase={} batch={} check={} cuda_roundtrip_ns={}", phase, n, cfg.check, elapsed);
        }
        for (i, value) in indices.zip(out) {
            if value & ACTIVE == 0 { continue; }
            if restore {
                let width = usize::from(self.width);
                self.mark_sight((i % width) as u16, (i / width) as u16);
            }
            self.apply_sight_flags(i, value as u8);
        }
        true
    }
}
