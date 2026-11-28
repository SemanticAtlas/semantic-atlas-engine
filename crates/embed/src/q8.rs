//! The Q8_0 weight format of GGML: blocks of 32 values, each stored as an `f16` scale followed
//! by 32 `i8` (34 bytes), value = scale * q. Rows are a whole number of blocks.
//!
//! [`quantize_row`] gives the same bytes as GGML and candle (scale `max|x| / 127`, values
//! rounded half away from zero), so files written by either tool load here unchanged.

use half::f16;

/// Values per block.
pub const BLOCK: usize = 32;
/// Bytes per block: an `f16` scale and 32 `i8`.
pub const BLOCK_BYTES: usize = 34;

/// Bytes taken by `rows` rows of `cols` values.
#[must_use]
pub fn bytes_for(rows: usize, cols: usize) -> usize {
    rows * (cols / BLOCK) * BLOCK_BYTES
}

/// Quantizes `x` (a multiple of 32 values) and appends the blocks to `out`.
///
/// # Panics
/// If `x.len()` is not a multiple of 32.
pub fn quantize_row(x: &[f32], out: &mut Vec<u8>) {
    assert!(
        x.len().is_multiple_of(BLOCK),
        "Q8_0 rows are multiples of 32"
    );
    out.reserve(x.len() / BLOCK * BLOCK_BYTES);
    for block in x.chunks_exact(BLOCK) {
        let amax = block.iter().fold(0f32, |a, v| a.max(v.abs()));
        let d = amax / 127.0;
        let id = if d == 0.0 { 0.0 } else { 1.0 / d };
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        // `as` saturates, and |x * id| <= 127 up to rounding.
        out.extend(block.iter().map(|&v| (v * id).round() as i8 as u8));
    }
}

/// Dequantizes whole blocks into `out` (`out.len()` values).
///
/// # Panics
/// If `blocks` is shorter than `out.len() / 32` blocks.
pub fn dequantize_row(blocks: &[u8], out: &mut [f32]) {
    for (dst, b) in out
        .chunks_exact_mut(BLOCK)
        .zip(blocks.chunks_exact(BLOCK_BYTES))
    {
        let d = scale(b);
        for (y, &q) in dst.iter_mut().zip(&b[2..]) {
            *y = f32::from(q.cast_signed()) * d;
        }
    }
}

/// `f16` bits to `f32`, exact for every finite value (normal or subnormal), without branches:
/// the exponent and mantissa are moved into place and rescaled by `2^112`.
#[inline(always)]
#[must_use]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let magnitude = f32::from_bits(u32::from(h & 0x7fff) << 13) * f32::from_bits(0x7780_0000); // 2^112
    f32::from_bits(magnitude.to_bits() | sign)
}

/// Scale of a block, as `f32`.
#[inline]
#[must_use]
pub fn scale(block: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([block[0], block[1]]))
}

/// A borrowed Q8_0 matrix of `rows` rows (outputs) by `cols` columns (inputs).
#[derive(Clone, Copy, Debug)]
pub struct Q8View<'a> {
    data: &'a [u8],
    rows: usize,
    cols: usize,
}

impl<'a> Q8View<'a> {
    /// Checks that `data` holds exactly `rows x cols` values in Q8_0.
    ///
    /// # Errors
    /// If `cols` is not a positive multiple of 32 or the length does not match.
    pub fn new(data: &'a [u8], rows: usize, cols: usize) -> Result<Self, String> {
        if cols == 0 || !cols.is_multiple_of(BLOCK) {
            return Err(format!(
                "Q8_0 matrix with {cols} columns (not a multiple of 32)"
            ));
        }
        if data.len() != bytes_for(rows, cols) {
            return Err(format!(
                "Q8_0 matrix {rows} x {cols} needs {} bytes, got {}",
                bytes_for(rows, cols),
                data.len()
            ));
        }
        Ok(Self { data, rows, cols })
    }

    /// Number of rows (outputs).
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns (inputs).
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Bytes of row `r`.
    #[must_use]
    pub fn row(&self, r: usize) -> &'a [u8] {
        let len = bytes_for(1, self.cols);
        &self.data[r * len..(r + 1) * len]
    }

    /// All the bytes.
    #[must_use]
    pub fn bytes(&self) -> &'a [u8] {
        self.data
    }
}
