//! A small pool of threads for the kernels (matrix products, attention).
//!
//! [`start`] spawns helper threads once; they wait for work. [`for_each`] runs tasks `0..n` on
//! the calling thread and the helpers, and returns when all are done. Without helpers (the
//! default, and always in single-threaded WebAssembly, where threads cannot be spawned), the
//! tasks run in order on the caller. Callers split their work into tasks with disjoint outputs
//! that each compute exactly what the single-threaded code computes, so the results do not
//! depend on the number of threads.
//!
//! One job runs at a time: a call made while another job runs (another caller, or a task calling
//! [`for_each`] itself) runs its tasks in order on its own thread, so nothing waits on itself.
//! A panic in a task is raised again in the caller once every claimed task has finished.
//!
//! In WebAssembly with threads (`wasm32-wasip1-threads`), a helper is a WebAssembly instance
//! on the same shared memory, started by the host through the `wasi` `thread-spawn` import; its
//! thread only runs once the host has started it, so [`for_each`] never waits for a helper that
//! has not claimed a task.

use std::cell::Cell;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

/// A task function, borrowed for the duration of a job.
#[derive(Clone, Copy)]
struct Task(*const (dyn Fn(usize) + Sync + 'static));

// SAFETY: the function is `Sync`, and it is only called while the job that lent it runs:
// `for_each` waits until every claimed task has returned before giving the borrow back.
unsafe impl Send for Task {}

struct State {
    task: Option<Task>,
    next: usize,
    total: usize,
    done: usize,
    panicked: bool,
}

static STATE: Mutex<State> = Mutex::new(State {
    task: None,
    next: 0,
    total: 0,
    done: 0,
    panicked: false,
});
/// A job was published (helpers wake up).
static WORK: Condvar = Condvar::new();
/// The last task of a job finished (the caller wakes up).
static FINISHED: Condvar = Condvar::new();
/// A job is running.
static BUSY: AtomicBool = AtomicBool::new(false);
static HELPERS: AtomicUsize = AtomicUsize::new(0);
/// Serialises `start`.
static STARTING: Mutex<()> = Mutex::new(());

/// Stack of each helper thread.
const STACK_BYTES: usize = 1 << 20;

thread_local! {
    /// Set on helpers, and on a thread inside [`sequential`]: its calls run in order.
    static INLINE: Cell<bool> = const { Cell::new(false) };
}

fn lock() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Starts helper threads until there are `helpers` of them (never stops any). Returns the number
/// of helpers, which is smaller when threads cannot be spawned (0 in single-threaded
/// WebAssembly).
pub fn start(helpers: usize) -> usize {
    let _g = STARTING.lock().unwrap_or_else(PoisonError::into_inner);
    while HELPERS.load(Ordering::Acquire) < helpers {
        let spawned = std::thread::Builder::new()
            .name("semantic-atlas-kernel".into())
            .stack_size(STACK_BYTES)
            .spawn(helper);
        if spawned.is_err() {
            break;
        }
        HELPERS.fetch_add(1, Ordering::AcqRel);
    }
    HELPERS.load(Ordering::Acquire)
}

/// Number of helper threads started.
#[must_use]
pub fn helpers() -> usize {
    HELPERS.load(Ordering::Acquire)
}

/// Runs `f` with this thread's calls to [`for_each`] running in order (for measures and tests).
pub fn sequential<R>(f: impl FnOnce() -> R) -> R {
    let before = INLINE.with(|c| c.replace(true));
    let r = panic::catch_unwind(AssertUnwindSafe(f));
    INLINE.with(|c| c.set(before));
    r.unwrap_or_else(|p| panic::resume_unwind(p))
}

/// Claims and runs the tasks of the current job until none is left.
fn work(mut st: MutexGuard<'static, State>) -> MutexGuard<'static, State> {
    while let Some(task) = st.task {
        if st.next >= st.total {
            break;
        }
        let i = st.next;
        st.next += 1;
        drop(st);
        // SAFETY: the job is still running (its caller waits for `done == total`), so the
        // function it lent is alive.
        let f = unsafe { &*task.0 };
        let r = panic::catch_unwind(AssertUnwindSafe(|| f(i)));
        st = lock();
        st.done += 1;
        st.panicked |= r.is_err();
        if st.done == st.total {
            FINISHED.notify_all();
        }
    }
    st
}

fn helper() {
    INLINE.with(|c| c.set(true));
    let mut st = lock();
    loop {
        st = work(st);
        st = WORK.wait(st).unwrap_or_else(PoisonError::into_inner);
    }
}

/// Runs `f(0)`, ..., `f(tasks - 1)`, on this thread and the helpers, and returns when all have
/// returned. If a task panicked, panics once all are done.
///
/// # Panics
/// If a task panicked.
pub fn for_each(tasks: usize, f: &(dyn Fn(usize) + Sync)) {
    let inline = INLINE.with(Cell::get) || tasks < 2 || helpers() == 0;
    if inline || BUSY.swap(true, Ordering::AcqRel) {
        (0..tasks).for_each(f);
        return;
    }
    // SAFETY: the borrow only outlives this call in `STATE`, and it is cleared below after every
    // task that could call it has returned.
    let task: &'static (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(f) };
    let mut st = lock();
    *st = State {
        task: Some(Task(task)),
        next: 0,
        total: tasks,
        done: 0,
        panicked: false,
    };
    WORK.notify_all();
    INLINE.with(|c| c.set(true));
    st = work(st);
    INLINE.with(|c| c.set(false));
    while st.done < st.total {
        st = FINISHED.wait(st).unwrap_or_else(PoisonError::into_inner);
    }
    let panicked = st.panicked;
    st.task = None;
    drop(st);
    BUSY.store(false, Ordering::Release);
    assert!(!panicked, "a task of the thread pool panicked");
}

/// Splits `n` items into at most `parts` contiguous ranges of nearly equal size, each a multiple
/// of `unit` items except the last. Returns the range of part `i` of [`parts_of`]`(n, unit, parts)`.
#[must_use]
pub fn range(n: usize, unit: usize, parts: usize, i: usize) -> std::ops::Range<usize> {
    let units = n.div_ceil(unit);
    let parts = parts.clamp(1, units.max(1));
    let (base, extra) = (units / parts, units % parts);
    let start = i * base + i.min(extra);
    let len = base + usize::from(i < extra);
    (start * unit).min(n)..((start + len) * unit).min(n)
}

/// Number of parts [`range`] makes of `n` items for `threads` threads (a few per thread, for
/// balance).
#[must_use]
pub fn parts_of(n: usize, unit: usize, threads: usize) -> usize {
    (threads * 4).clamp(1, n.div_ceil(unit).max(1))
}

/// A pointer to an output written by several tasks at disjoint places.
#[derive(Clone, Copy)]
pub(crate) struct Shared<T>(pub *mut T);

// SAFETY: tasks write disjoint elements (each user documents why).
unsafe impl<T: Send> Send for Shared<T> {}
// SAFETY: as above.
unsafe impl<T: Send> Sync for Shared<T> {}

/// Threads a call to [`for_each`] would use now (1 when its tasks would run in order).
#[must_use]
pub fn threads() -> usize {
    if INLINE.with(Cell::get) || BUSY.load(Ordering::Acquire) {
        1
    } else {
        helpers() + 1
    }
}
