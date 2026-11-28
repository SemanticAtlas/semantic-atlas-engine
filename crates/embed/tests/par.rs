//! Thread pool of the kernels: every task runs once, results do not depend on the number of
//! threads, and callers never deadlock (several callers, nested calls, panics).
#![allow(clippy::float_cmp, missing_docs)] // bitwise equality is the property under test

use semantic_atlas_embed::kernel::{self, Path, Scratch};
use semantic_atlas_embed::{ops, par, q8};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

/// The pool is global: tests that change it run one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

fn lcg(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

fn counts(n: usize) -> Vec<AtomicUsize> {
    (0..n).map(|_| AtomicUsize::new(0)).collect()
}

#[test]
fn every_task_runs_once_with_and_without_helpers() {
    let _g = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for tasks in [0, 1, 2, 7, 1000] {
        let c = counts(tasks);
        par::for_each(tasks, &|i| {
            c[i].fetch_add(1, Ordering::Relaxed);
        });
        assert!(c.iter().all(|x| x.load(Ordering::Relaxed) == 1));
    }
    assert!(par::start(3) >= 3);
    assert!(par::helpers() >= 3);
    for tasks in [0, 1, 2, 7, 1000] {
        let c = counts(tasks);
        par::for_each(tasks, &|i| {
            c[i].fetch_add(1, Ordering::Relaxed);
        });
        assert!(c.iter().all(|x| x.load(Ordering::Relaxed) == 1));
    }
}

#[test]
fn helpers_share_the_work() {
    let _g = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    par::start(3);
    let caller = thread::current().id();
    let others = AtomicUsize::new(0);
    par::for_each(16, &|_| {
        thread::sleep(Duration::from_millis(5));
        if thread::current().id() != caller {
            others.fetch_add(1, Ordering::Relaxed);
        }
    });
    assert!(others.load(Ordering::Relaxed) > 0);
}

#[test]
fn several_callers_and_nested_calls_complete() {
    let _g = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    par::start(3);
    let total = AtomicUsize::new(0);
    thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                for _ in 0..50 {
                    par::for_each(8, &|_| {
                        par::for_each(3, &|_| {
                            total.fetch_add(1, Ordering::Relaxed);
                        });
                    });
                }
            });
        }
    });
    assert_eq!(total.load(Ordering::Relaxed), 4 * 50 * 8 * 3);
}

#[test]
fn a_panic_reaches_the_caller_and_the_pool_still_works() {
    let _g = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    par::start(3);
    let r = std::panic::catch_unwind(|| {
        par::for_each(32, &|i| {
            assert!(i != 17, "task 17");
        });
    });
    assert!(r.is_err());
    let c = counts(64);
    par::for_each(64, &|i| {
        c[i].fetch_add(1, Ordering::Relaxed);
    });
    assert!(c.iter().all(|x| x.load(Ordering::Relaxed) == 1));
}

#[test]
fn matmul_gives_the_same_bits_with_helpers() {
    let _g = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    par::start(3);
    for (m, n, k, seed) in [
        (1, 4, 32, 1),
        (3, 9, 64, 2),
        (70, 37, 96, 3),
        (130, 260, 128, 4),
    ] {
        let wf = lcg(seed, n * k, 0.5);
        let mut bytes = Vec::new();
        for row in wf.chunks(k) {
            q8::quantize_row(row, &mut bytes);
        }
        let w = q8::Q8View::new(&bytes, n, k).unwrap();
        let x = lcg(seed + 100, m * k, 2.0);
        let mut expected = vec![0f32; m * n];
        kernel::matmul_reference(&x, m, w, &mut expected);
        for path in Path::all() {
            let mut out = vec![0f32; m * n];
            kernel::matmul_with(*path, &x, m, w, &mut out, &mut Scratch::default());
            assert_eq!(out, expected, "{path:?} {m}x{n}x{k}");
        }
    }
}

#[test]
fn causal_attention_gives_the_same_bits_with_helpers() {
    let _g = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for (seq, heads, kv, d) in [
        (1, 2, 1, 64),
        (5, 4, 2, 128),
        (40, 16, 8, 128),
        (9, 3, 3, 48),
    ] {
        let q = lcg(1, seq * heads * d, 1.0);
        let k = lcg(2, seq * kv * d, 1.0);
        let v = lcg(3, seq * kv * d, 1.0);
        let run = || {
            let mut out = vec![0f32; seq * heads * d];
            let mut sc = ops::AttentionScratch::default();
            ops::causal_attention(&q, &k, &v, seq, heads, kv, d, &mut out, &mut sc);
            out
        };
        let alone = par::sequential(run);
        par::start(3);
        assert_eq!(run(), alone, "{seq} {heads} {kv} {d}");
    }
}
