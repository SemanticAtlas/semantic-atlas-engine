//! Seeded pseudo-random numbers: xoshiro128** 1.1 (Blackman and Vigna, 2018), seeded with
//! splitmix32.
//!
//! Every random step of the engine takes an explicit seed, so results are reproducible across
//! runs and platforms. The sequence is identical to the TypeScript `createRng` of
//! `@semanticatlas/core` (a JavaScript seed `s` corresponds to `s as u32`, its low 32 bits).

use core::fmt;

/// Error returned for an invalid generator state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZeroStateError;

impl fmt::Display for ZeroStateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("xoshiro128** state must not be all zero")
    }
}

impl std::error::Error for ZeroStateError {}

/// xoshiro128** generator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rng {
    s: [u32; 4],
}

const TWO_32: u64 = 1 << 32;

/// splitmix32: spreads a 32-bit seed into well-mixed words.
fn splitmix32(state: &mut u32) -> u32 {
    *state = state.wrapping_add(0x9e37_79b9);
    let mut z = *state;
    z = (z ^ (z >> 16)).wrapping_mul(0x21f0_aaad);
    z = (z ^ (z >> 15)).wrapping_mul(0x735a_2d97);
    z ^ (z >> 15)
}

impl Rng {
    /// Creates a generator from a 32-bit seed.
    #[must_use]
    pub fn new(seed: u32) -> Self {
        let mut mix = seed;
        let mut s = [0; 4];
        for word in &mut s {
            *word = splitmix32(&mut mix);
        }
        if s == [0; 4] {
            s[0] = 1;
        }
        Self { s }
    }

    /// Creates a generator from a saved state.
    ///
    /// # Errors
    /// Returns [`ZeroStateError`] for the all-zero state, which would only produce zeros.
    pub fn from_state(s: [u32; 4]) -> Result<Self, ZeroStateError> {
        if s == [0; 4] {
            Err(ZeroStateError)
        } else {
            Ok(Self { s })
        }
    }

    /// Copy of the internal state, to resume the sequence later.
    #[must_use]
    pub fn state(&self) -> [u32; 4] {
        self.s
    }

    /// Next 32-bit unsigned integer.
    pub fn next_u32(&mut self) -> u32 {
        let s = &mut self.s;
        let result = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 9;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(11);
        result
    }

    /// Float in [0, 1) with 32 bits of randomness (same values as the TypeScript `float()`).
    pub fn next_f64(&mut self) -> f64 {
        f64::from(self.next_u32()) / TWO_32 as f64
    }

    /// Unbiased integer in [0, n), for 1 <= n <= 2^32, by rejection sampling.
    ///
    /// # Panics
    /// Panics if `n` is 0 or greater than 2^32.
    pub fn below(&mut self, n: u64) -> u64 {
        assert!(
            (1..=TWO_32).contains(&n),
            "below(n) needs 1 <= n <= 2^32, got {n}"
        );
        let limit = TWO_32 - (TWO_32 % n);
        loop {
            let x = u64::from(self.next_u32());
            if x < limit {
                return x % n;
            }
        }
    }

    /// Fisher-Yates shuffle, in place (same permutation as the TypeScript `shuffle`).
    pub fn shuffle<T>(&mut self, values: &mut [T]) {
        for i in (1..values.len()).rev() {
            let j = self.below(i as u64 + 1) as usize;
            values.swap(i, j);
        }
    }
}
