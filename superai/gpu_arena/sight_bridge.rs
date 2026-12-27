//! Safe synchronous FFI boundary for the isolated Windows host.
#[link(name = "arena_sight", kind = "raw-dylib")]
unsafe extern "C" {
    fn sight_project(pairs: *const u32, cells: u32, flags: *const u8, bytes: u32,
                     current: i32, refresh: i32, output: *mut u8) -> i32;
    fn sight_release();
}
pub fn classify(pairs: &[[u32; 2]], flags: &[u8], current: bool, refresh: bool, output: &mut [u8]) {
    assert_eq!(pairs.len(), output.len());
    assert!(!pairs.is_empty() && pairs.len() <= 512*512);
    assert!(!flags.is_empty() && flags.len() <= 1024*1024);
    // SAFETY: the DLL bounds-checks every input index, writes exactly one
    // byte per pair, and finishes all copies before releasing these borrows.
    let code = unsafe {
        sight_project(pairs.as_ptr().cast(), pairs.len() as u32, flags.as_ptr(), flags.len() as u32,
                      i32::from(current), i32::from(refresh), output.as_mut_ptr())
    };
    assert_eq!(code, 0, "CUDA projection failed, discarding this trial");
}
pub fn release() {
    // SAFETY: scratch belongs to this thread and has no outstanding calls.
    unsafe { sight_release() }
}
