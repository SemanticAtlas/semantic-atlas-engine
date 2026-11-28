//! WebAssembly bindings of the embedding inference, as a plain C ABI (see docs/ABI.md).
//!
//! A separate module from the engine (`engine.wasm`), loaded only by an embedding worker. Same
//! conventions: the host copies inputs into memory from [`sa_alloc`], results live behind
//! integer handles (0 means failure, see [`sa_last_error_ptr`]), called from one thread (the
//! kernels may use more, see [`sa_threads_start`]). The weights
//! buffer given to [`sa_embed_load`] is owned by the module from then on.
#![allow(clippy::missing_safety_doc)] // the safety contract is the same for every export
#![allow(clippy::doc_markdown, clippy::many_single_char_names)] // Q8_0, and matrix names m, n, k, x, w

use semantic_atlas_embed::kernel::{self, Path, Scratch};
use semantic_atlas_embed::q8::{self, Q8View};
use semantic_atlas_embed::{Embedder, Options};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Version of this ABI; the loader refuses a module with another version.
pub const ABI_VERSION: u32 = 1;
const ALIGN: usize = 8;

/// The system allocator, counting the bytes in use (reported by [`sa_heap_bytes`]).
struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);

// SAFETY: forwards to the system allocator; only adds bookkeeping.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            LIVE.fetch_add(layout.size(), Ordering::Relaxed);
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            LIVE.fetch_add(layout.size(), Ordering::Relaxed);
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
            LIVE.fetch_add(new_size, Ordering::Relaxed);
        }
        p
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

thread_local! {
    static MODELS: RefCell<Vec<Option<Embedder>>> = const { RefCell::new(Vec::new()) };
    static LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
    static TEXT: RefCell<String> = const { RefCell::new(String::new()) };
}

fn fail(message: &dyn std::fmt::Display) -> u32 {
    LAST_ERROR.with(|e| *e.borrow_mut() = message.to_string());
    0
}

/// Memory from [`sa_alloc`] handed over to the module.
struct HostBuffer {
    ptr: *mut u8,
    len: usize,
}

impl AsRef<[u8]> for HostBuffer {
    fn as_ref(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `ptr` holds `len` initialised bytes from `sa_alloc(len)`, owned by `self`.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

impl Drop for HostBuffer {
    fn drop(&mut self) {
        // SAFETY: allocated by `sa_alloc(len)` and not freed elsewhere.
        unsafe { sa_free(self.ptr, self.len) }
    }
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

unsafe fn text<'a>(ptr: *const u8, len: usize) -> Result<&'a str, String> {
    std::str::from_utf8(unsafe { slice(ptr, len) }).map_err(|e| format!("invalid UTF-8: {e}"))
}

fn with_model<R>(handle: u32, f: impl FnOnce(&mut Embedder) -> R) -> Option<R> {
    MODELS.with(|m| {
        m.borrow_mut()
            .get_mut((handle as usize).wrapping_sub(1))
            .and_then(Option::as_mut)
            .map(f)
    })
}

/// Starts kernel threads until `helpers` of them run beside the caller (see
/// `semantic_atlas_embed::par`); returns how many there are. Always 0 in the single-threaded
/// module (`embed.wasm`); in `embed-mt.wasm` each thread is spawned through the `wasi`
/// `thread-spawn` import and runs once the host has started it.
#[unsafe(no_mangle)]
pub extern "C" fn sa_threads_start(helpers: u32) -> u32 {
    #[cfg(target_os = "wasi")]
    init_main_thread();
    u32::try_from(semantic_atlas_embed::par::start(helpers as usize)).unwrap_or(u32::MAX)
}

/// Sets up the C library's record of the calling thread, once. A WASI program's `_start` (or a
/// reactor's `_initialize`) does it; this module has neither, and `pthread_create` (behind
/// `std::thread::spawn`) needs it.
#[cfg(target_os = "wasi")]
fn init_main_thread() {
    unsafe extern "C" {
        fn __wasi_init_tp();
    }
    static DONE: std::sync::Once = std::sync::Once::new();
    // SAFETY: wasi-libc's initialisation of the main thread, run once, before any thread exists.
    DONE.call_once(|| unsafe { __wasi_init_tp() });
}

/// Number of kernel threads started beside the caller.
#[unsafe(no_mangle)]
pub extern "C" fn sa_threads() -> u32 {
    u32::try_from(semantic_atlas_embed::par::helpers()).unwrap_or(u32::MAX)
}

/// ABI version of the embedding module.
#[unsafe(no_mangle)]
pub extern "C" fn sa_embed_abi_version() -> u32 {
    ABI_VERSION
}

/// Allocates `bytes` bytes aligned on 8; returns 0 on failure.
#[unsafe(no_mangle)]
pub extern "C" fn sa_alloc(bytes: usize) -> *mut u8 {
    match Layout::from_size_align(bytes.max(1), ALIGN) {
        Ok(layout) => unsafe { std::alloc::alloc(layout) },
        Err(_) => std::ptr::null_mut(),
    }
}

/// Frees memory obtained from [`sa_alloc`] with the same size.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_free(ptr: *mut u8, bytes: usize) {
    if ptr.is_null() {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(bytes.max(1), ALIGN) {
        unsafe { std::alloc::dealloc(ptr, layout) }
    }
}

/// Bytes currently allocated on the module's heap (the linear memory itself never shrinks).
#[unsafe(no_mangle)]
pub extern "C" fn sa_heap_bytes() -> usize {
    LIVE.load(Ordering::Relaxed)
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

/// Pointer to the UTF-8 text written by the last call that returns a text length.
#[unsafe(no_mangle)]
pub extern "C" fn sa_text_ptr() -> *const u8 {
    TEXT.with(|t| t.borrow().as_ptr())
}

/// Loads a model. `weights` (GGUF or safetensors, `weights_len` bytes from `sa_alloc`) is owned
/// by the module from this call on, even on failure. `config` is the model's `config.json`
/// (may be empty for a GGUF file that stores it), `options` a JSON object (see docs/ABI.md).
/// Returns a handle, or 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_embed_load(
    weights: *mut u8,
    weights_len: usize,
    config: *const u8,
    config_len: usize,
    options: *const u8,
    options_len: usize,
) -> u32 {
    let buffer = HostBuffer {
        ptr: weights,
        len: weights_len,
    };
    let parsed = (|| {
        let config = unsafe { text(config, config_len) }?;
        let options = unsafe { text(options, options_len) }?;
        let opts: Options = if options.trim().is_empty() {
            Options::default()
        } else {
            serde_json::from_str(options).map_err(|e| format!("options: {e}"))?
        };
        Ok::<_, String>((config.to_owned(), opts))
    })();
    let (config, opts) = match parsed {
        Ok(v) => v,
        Err(e) => return fail(&e),
    };
    match Embedder::load(buffer, &config, &opts) {
        Ok(model) => MODELS.with(|m| {
            let mut m = m.borrow_mut();
            if let Some(i) = m.iter().position(Option::is_none) {
                m[i] = Some(model);
                i as u32 + 1
            } else {
                m.push(Some(model));
                m.len() as u32
            }
        }),
        Err(e) => fail(&e),
    }
}

/// Size of the vectors (0 for an unknown handle).
#[unsafe(no_mangle)]
pub extern "C" fn sa_embed_dims(handle: u32) -> u32 {
    with_model(handle, |m| m.dims() as u32).unwrap_or(0)
}

/// Longest accepted sequence (0 for an unknown handle).
#[unsafe(no_mangle)]
pub extern "C" fn sa_embed_max_tokens(handle: u32) -> u32 {
    with_model(handle, |m| m.max_tokens() as u32).unwrap_or(0)
}

/// Bytes held by the weights and work buffers of a model (0 for an unknown handle).
#[unsafe(no_mangle)]
pub extern "C" fn sa_embed_model_bytes(handle: u32) -> usize {
    with_model(handle, |m| m.weight_bytes() + m.scratch_bytes()).unwrap_or(0)
}

/// Writes the description of a model as JSON (see [`sa_text_ptr`]); returns its length, or 0.
#[unsafe(no_mangle)]
pub extern "C" fn sa_embed_info(handle: u32) -> u32 {
    match with_model(handle, |m| serde_json::to_string(m.info())) {
        Some(Ok(json)) => TEXT.with(|t| {
            let len = json.len() as u32;
            *t.borrow_mut() = json;
            len
        }),
        Some(Err(e)) => fail(&e),
        None => fail(&"unknown model handle"),
    }
}

/// Embeds `n` token ids into `out` (`dims` floats). Without `truncate`, more than `max_tokens`
/// ids is an error; with it, the ids are cut (first `max_tokens - 1` and the last). Returns the
/// number of ids used, or 0 on failure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_embed_run(
    handle: u32,
    ids: *const u32,
    n: u32,
    out: *mut f32,
    truncate: u32,
) -> u32 {
    let ids = unsafe { slice(ids, n as usize) };
    match with_model(handle, |m| {
        let result = if truncate == 0 {
            m.embed(ids).map(|v| (v, ids.len()))
        } else {
            m.embed_truncating(ids).map(|e| (e.vector, e.used_tokens))
        };
        result.map(|(v, used)| {
            unsafe { std::slice::from_raw_parts_mut(out, v.len()) }.copy_from_slice(&v);
            used as u32
        })
    }) {
        Some(Ok(used)) => used,
        Some(Err(e)) => fail(&e),
        None => fail(&"unknown model handle"),
    }
}

/// Releases a model and its weights.
#[unsafe(no_mangle)]
pub extern "C" fn sa_embed_drop(handle: u32) {
    let model = MODELS.with(|m| {
        m.borrow_mut()
            .get_mut((handle as usize).wrapping_sub(1))
            .and_then(Option::take)
    });
    drop(model);
}

/// Quantizes `rows x cols` floats (`cols` a multiple of 32) to Q8_0 into `out`
/// (`rows * cols / 32 * 34` bytes). Returns the number of bytes, or 0. For tests and tools.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_q8_quantize(x: *const f32, rows: u32, cols: u32, out: *mut u8) -> u32 {
    if cols == 0 || !(cols as usize).is_multiple_of(q8::BLOCK) {
        return fail(&"columns must be a positive multiple of 32");
    }
    let x = unsafe { slice(x, rows as usize * cols as usize) };
    let mut bytes = Vec::with_capacity(q8::bytes_for(rows as usize, cols as usize));
    for row in x.chunks_exact(cols as usize) {
        q8::quantize_row(row, &mut bytes);
    }
    unsafe { std::slice::from_raw_parts_mut(out, bytes.len()) }.copy_from_slice(&bytes);
    bytes.len() as u32
}

/// `out (m x n) = x (m x k) * w^T` with `w` in Q8_0 (`n x k`). `path`: 0 the fastest compiled
/// path, 1 the portable one, 2 the naive reference. Returns 1, or 0. For tests and benchmarks.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_q8_matmul(
    x: *const f32,
    m: u32,
    w: *const u8,
    n: u32,
    k: u32,
    out: *mut f32,
    path: u32,
) -> u32 {
    let (m, n, k) = (m as usize, n as usize, k as usize);
    let wbytes = unsafe { slice(w, q8::bytes_for(n, k)) };
    let view = match Q8View::new(wbytes, n, k) {
        Ok(v) => v,
        Err(e) => return fail(&e),
    };
    let x = unsafe { slice(x, m * k) };
    let out = if m * n == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(out, m * n) }
    };
    match path {
        0 => kernel::matmul(x, m, view, out, &mut Scratch::default()),
        1 => kernel::matmul_with(Path::Portable, x, m, view, out, &mut Scratch::default()),
        2 => kernel::matmul_reference(x, m, view, out),
        _ => return fail(&"unknown kernel path"),
    }
    1
}
