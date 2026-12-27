//! Optional safe binding to arena_terrain.dll. Rust 2024, no extra crates.
//! Source graphs must be undirected. Each local node 0 is a reserved slot.
use std::ffi::c_void;
use std::ptr::NonNull;

pub const ROWS: usize = 13;

#[repr(C)]
struct Job {
    node_first: u32,
    edge_first: u32,
    nodes: u32,
    edges: u32,
    invalid: u32,
}

#[link(name = "arena_terrain", kind = "dylib")]
unsafe extern "C" {
    fn az_v1_create(jobs: u32, nodes: u32, edges: u32, out: *mut *mut c_void) -> i32;
    fn az_v1_destroy(ctx: *mut c_void) -> i32;
    fn az_v1_run(
        ctx: *mut c_void,
        jobs: *const Job,
        nj: u32,
        classes: *const u8,
        nn: u32,
        edges: *const [u32; 2],
        ne: u32,
        out: *mut u32,
        out_len: u64,
    ) -> i32;
    fn az_v1_repeat(ctx: *mut c_void, n: u32) -> i32;
    fn az_v1_read(ctx: *mut c_void, out: *mut u32, n: u64) -> i32;
    fn az_v1_mask(row: u32) -> i32;
}

pub fn mask(row: u32) -> Result<u8, i32> {
    let x = unsafe { az_v1_mask(row) };
    x.try_into().map_err(|_| x)
}

#[derive(Default)]
pub struct Batch {
    jobs: Vec<Job>,
    classes: Vec<u8>,
    edges: Vec<[u32; 2]>,
}
impl Batch {
    pub fn clear(&mut self) {
        self.jobs.clear();
        self.classes.clear();
        self.edges.clear();
    }
    pub fn required(&self) -> usize {
        self.classes.len() * ROWS
    }
    pub fn dimensions(&self) -> (u32, u32, u32) {
        (
            self.jobs.len() as u32,
            self.classes.len() as u32,
            self.edges.len() as u32,
        )
    }
    pub fn push(&mut self, classes: &[u8], edges: &[[u32; 2]], invalid: u32) -> Result<(), i32> {
        if self.jobs.len() >= 65535
            || classes.is_empty()
            || classes.len() > 8192
            || edges.len() > i32::MAX as usize - self.edges.len()
        {
            return Err(-2);
        }
        self.jobs.push(Job {
            node_first: self.classes.len() as u32,
            edge_first: self.edges.len() as u32,
            nodes: classes.len() as u32,
            edges: edges.len() as u32,
            invalid,
        });
        self.classes.extend_from_slice(classes);
        self.edges.extend_from_slice(edges);
        Ok(())
    }
    /// Pack an already-symmetric VERA adjacency in native node order.
    /// Directed graphs are unsupported. Only use after BaseEdgeBuckets::into_adjacency.
    pub fn push_native(
        &mut self,
        classes: &[u8],
        adj: &[Vec<u32>],
        invalid: u32,
    ) -> Result<(), i32> {
        if classes.len() != adj.len() {
            return Err(-1);
        }
        self.push(classes, &[], invalid)?;
        let job = self.jobs.last_mut().unwrap();
        let start = self.edges.len();
        for (id, neighbors) in adj.iter().enumerate() {
            for &to in neighbors {
                if id as u32 <= to {
                    if self.edges.len() == i32::MAX as usize {
                        self.edges.truncate(start);
                        self.classes.truncate(job.node_first as usize);
                        self.jobs.pop();
                        return Err(-2);
                    }
                    self.edges.push([id as u32, to]);
                }
            }
        }
        job.edges = (self.edges.len() - start) as u32;
        Ok(())
    }
    pub fn row<'a>(&self, output: &'a [u32], game: usize, row: usize) -> Option<&'a [u32]> {
        if row >= ROWS {
            return None;
        }
        let j = self.jobs.get(game)?;
        let start = j.node_first as usize * ROWS + row * j.nodes as usize;
        output.get(start..start + j.nodes as usize)
    }
}

fn result(status: i32) -> Result<(), i32> {
    if status == 0 { Ok(()) } else { Err(status) }
}

/// Context owns a private CUDA stream on the thread's current device.
/// Keep this context on that same thread and device. On Err, use stock CPU.
pub struct Context(NonNull<c_void>);
impl Context {
    pub fn new(jobs: u32, nodes: u32, edges: u32) -> Result<Self, i32> {
        let mut raw = std::ptr::null_mut();
        result(unsafe { az_v1_create(jobs, nodes, edges, &mut raw) })?;
        NonNull::new(raw).map(Self).ok_or(-4)
    }
    pub fn run(&mut self, b: &Batch, out: &mut [u32]) -> Result<(), i32> {
        let (j, n, e) = b.dimensions();
        result(unsafe {
            az_v1_run(
                self.0.as_ptr(),
                b.jobs.as_ptr(),
                j,
                b.classes.as_ptr(),
                n,
                b.edges.as_ptr(),
                e,
                out.as_mut_ptr(),
                out.len() as u64,
            )
        })
    }
    pub fn repeat(&mut self, n: u32) -> Result<(), i32> {
        result(unsafe { az_v1_repeat(self.0.as_ptr(), n) })
    }
    pub fn read(&mut self, out: &mut [u32]) -> Result<(), i32> {
        result(unsafe { az_v1_read(self.0.as_ptr(), out.as_mut_ptr(), out.len() as u64) })
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        unsafe {
            az_v1_destroy(self.0.as_ptr());
        }
    }
}
