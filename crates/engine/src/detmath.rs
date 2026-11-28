//! Exponential and natural logarithm computed with basic IEEE 754 operations only.
//!
//! `f64::exp` and `f64::ln` call the platform's math library: glibc natively, a port of musl in
//! WebAssembly. Both are accurate to about one unit in the last place, but they do not always
//! round the same way, and one different bit in a random draw can change a whole partition. These
//! ports of fdlibm (`e_exp.c`, `e_log.c`, Sun Microsystems, 1993) use additions, multiplications
//! and divisions only, never fused, so they give the same bits on every platform. Their error is
//! below one unit in the last place.

// The published fdlibm constants and notation (x, k, t, r, f, s, z, w), kept as in the source.
#![allow(
    clippy::excessive_precision,
    clippy::many_single_char_names,
    clippy::unreadable_literal
)]

const LN2_HI: f64 = 6.931_471_803_691_238_164_90e-1; // 0x3fe62e42 fee00000
const LN2_LO: f64 = 1.908_214_929_270_587_700_02e-10; // 0x3dea39ef 35793c76
const TWO_M1000: f64 = 9.332_636_185_032_188_789_90e-302;
const O_THRESHOLD: f64 = 7.097_827_128_933_839_730_96e2;
const U_THRESHOLD: f64 = -7.451_332_191_019_411_084_20e2;
const P1: f64 = 1.666_666_666_666_660_190_37e-1;
const P2: f64 = -2.777_777_777_701_559_338_42e-3;
const P3: f64 = 6.613_756_321_437_934_361_17e-5;
const P4: f64 = -1.653_390_220_546_525_153_90e-6;
const P5: f64 = 4.138_136_797_057_238_460_39e-8;

fn high(x: f64) -> u32 {
    (x.to_bits() >> 32) as u32
}

fn low(x: f64) -> u32 {
    x.to_bits() as u32
}

fn with_high(x: f64, hi: u32) -> f64 {
    f64::from_bits((u64::from(hi) << 32) | u64::from(low(x)))
}

/// e^x, identical on every platform.
#[must_use]
#[allow(clippy::cast_possible_wrap)]
pub fn exp(x: f64) -> f64 {
    let mut hx = high(x);
    let negative = (hx >> 31) != 0;
    hx &= 0x7fff_ffff;
    if hx >= 0x4086_2e42 {
        // |x| >= 709.78
        if hx >= 0x7ff0_0000 {
            if ((hx & 0xf_ffff) | low(x)) != 0 {
                return x + x; // NaN
            }
            return if negative { 0.0 } else { x };
        }
        if x > O_THRESHOLD {
            return f64::INFINITY;
        }
        if x < U_THRESHOLD {
            return 0.0;
        }
    }
    let (hi, lo, k): (f64, f64, i32);
    let r;
    if hx > 0x3fd6_2e42 {
        // |x| > 0.5 ln 2
        if hx < 0x3ff0_a2b2 {
            // and |x| < 1.5 ln 2
            if negative {
                hi = x + LN2_HI;
                lo = -LN2_LO;
                k = -1;
            } else {
                hi = x - LN2_HI;
                lo = LN2_LO;
                k = 1;
            }
        } else {
            k = (core::f64::consts::LOG2_E * x + if negative { -0.5 } else { 0.5 }) as i32;
            let t = f64::from(k);
            hi = x - t * LN2_HI; // exact
            lo = t * LN2_LO;
        }
        r = hi - lo;
    } else if hx < 0x3e30_0000 {
        // |x| < 2^-28
        return 1.0 + x;
    } else {
        hi = 0.0;
        lo = 0.0;
        k = 0;
        r = x;
    }
    let t = r * r;
    let c = r - t * (P1 + t * (P2 + t * (P3 + t * (P4 + t * P5))));
    if k == 0 {
        return 1.0 - ((r * c) / (c - 2.0) - r);
    }
    let y = 1.0 - ((lo - (r * c) / (2.0 - c)) - hi);
    if k >= -1021 {
        with_high(y, high(y).wrapping_add((k << 20) as u32))
    } else {
        with_high(y, high(y).wrapping_add(((k + 1000) << 20) as u32)) * TWO_M1000
    }
}

const TWO54: f64 = 1.801_439_850_948_198_400_00e16;
const LG1: f64 = 6.666_666_666_666_735_130e-1;
const LG2: f64 = 3.999_999_999_940_941_908e-1;
const LG3: f64 = 2.857_142_874_366_239_149e-1;
const LG4: f64 = 2.222_219_843_214_978_396e-1;
const LG5: f64 = 1.818_357_216_161_805_012e-1;
const LG6: f64 = 1.531_383_769_920_937_332e-1;
const LG7: f64 = 1.479_819_860_511_658_591e-1;

/// Natural logarithm, identical on every platform.
#[must_use]
#[allow(clippy::cast_possible_wrap)]
pub fn ln(x: f64) -> f64 {
    let mut x = x;
    let mut hx = high(x) as i32;
    let lx = low(x);
    let mut k: i32 = 0;
    if hx < 0x0010_0000 {
        // x < 2^-1022
        if ((hx & 0x7fff_ffff) as u32 | lx) == 0 {
            return f64::NEG_INFINITY;
        }
        if hx < 0 {
            return f64::NAN;
        }
        k -= 54;
        x *= TWO54; // subnormal: scale up
        hx = high(x) as i32;
    }
    if hx >= 0x7ff0_0000 {
        return x + x;
    }
    k += (hx >> 20) - 1023;
    hx &= 0x000f_ffff;
    let i = (hx + 0x9_5f64) & 0x10_0000;
    x = with_high(x, (hx | (i ^ 0x3ff0_0000)) as u32); // normalise x or x / 2
    k += i >> 20;
    let f = x - 1.0;
    let dk = f64::from(k);
    if (0x000f_ffff & (2 + hx)) < 3 {
        // |f| < 2^-20
        if f == 0.0 {
            return if k == 0 {
                0.0
            } else {
                dk * LN2_HI + dk * LN2_LO
            };
        }
        let r = f * f * (0.5 - 0.333_333_333_333_333_33 * f);
        return if k == 0 {
            f - r
        } else {
            dk * LN2_HI - ((r - dk * LN2_LO) - f)
        };
    }
    let s = f / (2.0 + f);
    let z = s * s;
    let mut i = hx - 0x6_147a;
    let w = z * z;
    let j = 0x6_b851 - hx;
    let t1 = w * (LG2 + w * (LG4 + w * LG6));
    let t2 = z * (LG1 + w * (LG3 + w * (LG5 + w * LG7)));
    i |= j;
    let r = t2 + t1;
    if i > 0 {
        let hfsq = 0.5 * f * f;
        if k == 0 {
            f - (hfsq - s * (hfsq + r))
        } else {
            dk * LN2_HI - ((hfsq - (s * (hfsq + r) + dk * LN2_LO)) - f)
        }
    } else if k == 0 {
        f - s * (f - r)
    } else {
        dk * LN2_HI - ((s * (f - r) - dk * LN2_LO) - f)
    }
}
