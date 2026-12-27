// Used only by the isolated full-replay verifier built by build_verifier.py.
// Keep the original per-frame digest and the original field and write order.
// Remember the input records, never a digest or a verification decision.
use super::ShroudKnowledge;
use crate::util::synced::ChunkedVec;
use serde::{Deserialize, Serialize};
use std::hash::{Hash, Hasher};
use std::ops::{Deref, DerefMut, Index, IndexMut};
use std::sync::Mutex;

type Cells = ChunkedVec<ShroudKnowledge>;
const WIDTH: usize = 17;
const WRITE_BYTES: usize = (4096 / WIDTH) * WIDTH;

#[derive(Debug, Default)]
struct Records {
    ready: bool,
    packed: Vec<u8>,
    dirty: Vec<u64>,
    gaps: Vec<i32>,
    nonzero: usize,
}

impl Records {
    fn update(&mut self, i: usize, cell: &ShroudKnowledge) {
        self.packed[i * WIDTH..(i + 1) * WIDTH].copy_from_slice(&cell.hash_record());
        let gap = cell.friendly_gap_counter();
        self.nonzero -= usize::from(self.gaps[i] != 0);
        self.gaps[i] = gap;
        self.nonzero += usize::from(gap != 0);
    }

    fn refresh(&mut self, cells: &Cells) {
        if !self.ready || self.gaps.len() != cells.len() {
            self.packed.resize(cells.len() * WIDTH, 0);
            self.gaps.clear();
            self.gaps.resize(cells.len(), 0);
            self.nonzero = 0;
            self.dirty.clear();
            self.dirty.resize(cells.len().div_ceil(64), 0);
            for (i, cell) in cells.iter().enumerate() {
                self.update(i, cell);
            }
            self.ready = true;
            return;
        }
        for word in 0..self.dirty.len() {
            let mut bits = self.dirty[word];
            if bits == 0 {
                continue;
            }
            self.dirty[word] = 0;
            while bits != 0 {
                let i = 64 * word + bits.trailing_zeros() as usize;
                self.update(i, &cells[i]);
                bits &= bits - 1;
            }
        }
    }
}

// Serialization and equality are solely the underlying native grid. Every
// owner, simulation copy and restored replay gets an independent cold cache.
#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub(super) struct Knowledge {
    cells: Cells,
    #[serde(skip)]
    cache: Mutex<Records>,
}

impl Knowledge {
    pub(super) fn filled(value: ShroudKnowledge, len: usize) -> Self {
        Self {
            cells: Cells::filled(value, len),
            ..Self::default()
        }
    }

    pub(super) fn write_records(&self, hasher: &mut impl Hasher) {
        let mut records = self.cache.lock().unwrap();
        records.refresh(&self.cells);
        self.cells.len().hash(hasher);
        for batch in records.packed.chunks(WRITE_BYTES) {
            hasher.write(batch);
        }
        if records.nonzero != 0 {
            b"friendly-gap-counts-v1".hash(hasher);
            for gap in &records.gaps {
                gap.hash(hasher);
            }
        }
    }
}

impl Clone for Knowledge {
    fn clone(&self) -> Self {
        Self {
            cells: self.cells.clone(),
            ..Self::default()
        }
    }
}
impl PartialEq for Knowledge {
    fn eq(&self, other: &Self) -> bool {
        self.cells == other.cells
    }
}
impl Deref for Knowledge {
    type Target = Cells;
    fn deref(&self) -> &Cells {
        &self.cells
    }
}
impl DerefMut for Knowledge {
    fn deref_mut(&mut self) -> &mut Cells {
        // Bulk mutation, resizing, sync, or any future mutable API.
        self.cache.get_mut().unwrap().ready = false;
        &mut self.cells
    }
}
impl Index<usize> for Knowledge {
    type Output = ShroudKnowledge;
    fn index(&self, i: usize) -> &ShroudKnowledge {
        &self.cells[i]
    }
}
impl IndexMut<usize> for Knowledge {
    #[inline]
    fn index_mut(&mut self, i: usize) -> &mut ShroudKnowledge {
        let cache = self.cache.get_mut().unwrap();
        if cache.ready {
            cache.dirty[i / 64] |= 1u64 << (i % 64);
        }
        &mut self.cells[i]
    }
}
impl<'a> IntoIterator for &'a Knowledge {
    type Item = &'a ShroudKnowledge;
    type IntoIter = <&'a Cells as IntoIterator>::IntoIter;
    fn into_iter(self) -> Self::IntoIter {
        self.cells.iter()
    }
}
