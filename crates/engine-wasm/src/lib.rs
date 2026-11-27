//! WebAssembly bindings of the Semantic Atlas engine, as a plain C ABI.
//!
//! No generated JavaScript glue: the TypeScript loader of `@semanticatlas/engine` copies typed
//! arrays into memory obtained from [`sa_alloc`], calls a function, and copies the results out.
//! Results live behind integer handles (0 means failure; see [`sa_last_error_ptr`]) until they
//! are dropped. The module is single-threaded.
#![allow(clippy::missing_safety_doc)] // the safety contract is the same for every export, see below

use semantic_atlas_engine::graph::Csr;
use semantic_atlas_engine::rng::Rng;
use std::alloc::{Layout, alloc, dealloc};
use std::cell::RefCell;

/// Version of this ABI; the loader refuses a module with another version.
pub const ABI_VERSION: u32 = 1;
const ALIGN: usize = 8;

thread_local! {
    static CSRS: RefCell<Vec<Option<Csr>>> = const { RefCell::new(Vec::new()) };
    static LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
}

fn fail(message: &dyn std::fmt::Display) -> u32 {
    LAST_ERROR.with(|e| *e.borrow_mut() = message.to_string());
    0
}

fn store(csr: Csr) -> u32 {
    CSRS.with(|c| {
        let mut c = c.borrow_mut();
        if let Some(i) = c.iter().position(Option::is_none) {
            c[i] = Some(csr);
            i as u32 + 1
        } else {
            c.push(Some(csr));
            c.len() as u32
        }
    })
}

fn with_csr<R>(handle: u32, f: impl FnOnce(&Csr) -> R) -> Option<R> {
    CSRS.with(|c| {
        c.borrow()
            .get((handle as usize).wrapping_sub(1))
            .and_then(Option::as_ref)
            .map(f)
    })
}

/// Builds a slice from a pointer given by the loader; an empty slice for `len == 0`.
///
/// Safety: `ptr` must point to `len` initialised values allocated with [`sa_alloc`].
unsafe fn slice<'a, T>(ptr: *const T, len: usize) -> &'a [T] {
    if len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}

/// ABI version.
#[unsafe(no_mangle)]
pub extern "C" fn sa_abi_version() -> u32 {
    ABI_VERSION
}

/// Allocates `bytes` bytes aligned on 8; returns 0 on failure.
#[unsafe(no_mangle)]
pub extern "C" fn sa_alloc(bytes: usize) -> *mut u8 {
    match Layout::from_size_align(bytes.max(1), ALIGN) {
        Ok(layout) => unsafe { alloc(layout) },
        Err(_) => std::ptr::null_mut(),
    }
}

/// Frees memory obtained from [`sa_alloc`] with the same size.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_free(ptr: *mut u8, bytes: usize) {
    if let Ok(layout) = Layout::from_size_align(bytes.max(1), ALIGN) {
        unsafe { dealloc(ptr, layout) }
    }
}

/// Pointer to the UTF-8 message of the last failure.
#[unsafe(no_mangle)]
pub extern "C" fn sa_last_error_ptr() -> *const u8 {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

/// Length in bytes of the message of the last failure.
#[unsafe(no_mangle)]
pub extern "C" fn sa_last_error_len() -> usize {
    LAST_ERROR.with(|e| e.borrow().len())
}

/// Builds a CSR matrix from `m` triplets; returns its handle, or 0 on failure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_csr_from_triplets(
    n: u32,
    rows: *const u32,
    cols: *const u32,
    vals: *const f32,
    m: u32,
) -> u32 {
    let (rows, cols, vals) = unsafe {
        (
            slice(rows, m as usize),
            slice(cols, m as usize),
            slice(vals, m as usize),
        )
    };
    match Csr::from_triplets(n as usize, rows, cols, vals) {
        Ok(csr) => store(csr),
        Err(e) => fail(&e),
    }
}

/// Transposes the matrix `handle` into a new handle.
#[unsafe(no_mangle)]
pub extern "C" fn sa_csr_transpose(handle: u32) -> u32 {
    with_csr(handle, Csr::transpose).map_or_else(|| fail(&"unknown matrix handle"), store)
}

/// Symmetrizes the matrix `handle` into a new handle.
#[unsafe(no_mangle)]
pub extern "C" fn sa_csr_symmetrize(handle: u32) -> u32 {
    with_csr(handle, Csr::symmetrize).map_or_else(|| fail(&"unknown matrix handle"), store)
}

/// Number of rows of the matrix `handle` (0 for an unknown handle).
#[unsafe(no_mangle)]
pub extern "C" fn sa_csr_n(handle: u32) -> u32 {
    with_csr(handle, |c| c.n() as u32).unwrap_or(0)
}

/// Number of entries of the matrix `handle`.
#[unsafe(no_mangle)]
pub extern "C" fn sa_csr_nnz(handle: u32) -> u32 {
    with_csr(handle, |c| c.nnz() as u32).unwrap_or(0)
}

/// Pointer to the `n + 1` row offsets (valid until the handle is dropped).
#[unsafe(no_mangle)]
pub extern "C" fn sa_csr_offsets(handle: u32) -> *const u32 {
    with_csr(handle, |c| c.offsets().as_ptr()).unwrap_or(std::ptr::null())
}

/// Pointer to the `nnz` column indices.
#[unsafe(no_mangle)]
pub extern "C" fn sa_csr_targets(handle: u32) -> *const u32 {
    with_csr(handle, |c| c.targets().as_ptr()).unwrap_or(std::ptr::null())
}

/// Pointer to the `nnz` weights.
#[unsafe(no_mangle)]
pub extern "C" fn sa_csr_weights(handle: u32) -> *const f32 {
    with_csr(handle, |c| c.weights().as_ptr()).unwrap_or(std::ptr::null())
}

/// Releases the matrix `handle`.
#[unsafe(no_mangle)]
pub extern "C" fn sa_csr_drop(handle: u32) {
    CSRS.with(|c| {
        if let Some(slot) = c.borrow_mut().get_mut((handle as usize).wrapping_sub(1)) {
            *slot = None;
        }
    });
}

/// Writes the first `len` outputs of the generator seeded with `seed` (cross-language checks).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_rng_fill(seed: u32, out: *mut u32, len: u32) {
    if len == 0 {
        return;
    }
    let out = unsafe { std::slice::from_raw_parts_mut(out, len as usize) };
    let mut rng = Rng::new(seed);
    for x in out {
        *x = rng.next_u32();
    }
}
