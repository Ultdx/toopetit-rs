//! Run-length encoding for `16³` bricks, bit-exact with `volume.ts:encodeBrick` / `decodeBrick`.
//!
//! Format: sequence of pairs `[material, run_len - 1]` covering all 4096 cells (`run_len` in `1..=256`).

use thiserror::Error;

use crate::brick::BRICK_CELLS;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum RleError {
    #[error("invalid compressed brick: decoded {decoded} cells, expected {BRICK_CELLS}")]
    InvalidLength { decoded: usize },
}

/// RLE-encode a `16³` brick into `[matter, run_len - 1]` pairs, extending 4 bytes at a time
/// when aligned, bit-exact with `volume.ts:encodeBrick`.
pub fn encode_brick_rle(cells: &[u8; BRICK_CELLS], out: &mut Vec<u8>) {
    let mut i = 0usize;
    while i < BRICK_CELLS {
        let m = cells[i];
        let mm = u32::from_ne_bytes([m, m, m, m]);
        let cap = (i + 256).min(BRICK_CELLS);
        let mut j = i + 1;
        while j < cap && (j & 3) != 0 && cells[j] == m {
            j += 1;
        }
        if (j & 3) == 0 {
            while j + 4 <= cap {
                let w = u32::from_ne_bytes([cells[j], cells[j + 1], cells[j + 2], cells[j + 3]]);
                if w != mm {
                    break;
                }
                j += 4;
            }
        }
        while j < cap && cells[j] == m {
            j += 1;
        }
        out.push(m);
        out.push((j - i - 1) as u8);
        i = j;
    }
}

/// Encode a `16³` brick into a freshly allocated RLE vector.
pub fn encode_brick_vec(cells: &[u8; BRICK_CELLS]) -> Vec<u8> {
    let mut out = Vec::with_capacity(64);
    encode_brick_rle(cells, &mut out);
    out
}

/// RLE representation of a uniform brick filled with `matter` (16 runs of 256 cells).
pub fn uniform_runs(matter: u8) -> [u8; 32] {
    let mut out = [0u8; 32];
    for k in 0..16 {
        out[2 * k] = matter;
        out[2 * k + 1] = 255;
    }
    out
}

/// Count solid (non-zero) cells in an RLE-encoded brick without decoding it.
#[inline]
pub fn runs_solid(rle: &[u8]) -> u32 {
    let mut n = 0u32;
    let mut k = 0usize;
    while k + 1 < rle.len() {
        if rle[k] != 0 {
            n += rle[k + 1] as u32 + 1;
        }
        k += 2;
    }
    n
}

/// Returns `Some(m)` if all runs in `rle` carry the single material `m` (including `0` for empty),
/// or `None` if multiple materials are present.
#[inline]
pub fn runs_matter(rle: &[u8]) -> Option<u8> {
    let first = *rle.first()?;
    let mut k = 2usize;
    while k < rle.len() {
        if rle[k] != first {
            return None;
        }
        k += 2;
    }
    Some(first)
}

/// Returns whether `rle` encodes the exact cells of `cells`, matching `volume.ts:sameRuns`.
pub fn same_runs(rle: &[u8], cells: &[u8; BRICK_CELLS]) -> bool {
    let mut i = 0usize;
    let mut k = 0usize;
    while k + 1 < rle.len() {
        let m = rle[k];
        let end = i + (rle[k + 1] as usize) + 1;
        if end > BRICK_CELLS {
            return false;
        }
        let mm = u32::from_ne_bytes([m, m, m, m]);
        while i < end && (i & 3) != 0 {
            if cells[i] != m {
                return false;
            }
            i += 1;
        }
        while i + 4 <= end {
            let w = u32::from_ne_bytes([cells[i], cells[i + 1], cells[i + 2], cells[i + 3]]);
            if w != mm {
                return false;
            }
            i += 4;
        }
        while i < end {
            if cells[i] != m {
                return false;
            }
            i += 1;
        }
        k += 2;
    }
    i == BRICK_CELLS
}

/// Decode RLE runs into `out`, returning an error if total decoded cells != 4096.
pub fn decode_brick_rle_checked(runs: &[u8], out: &mut [u8; BRICK_CELLS]) -> Result<(), RleError> {
    out.fill(0);
    let mut at = 0usize;
    let mut k = 0usize;
    while k + 1 < runs.len() && at < BRICK_CELLS {
        let m = runs[k];
        let end = (at + (runs[k + 1] as usize) + 1).min(BRICK_CELLS);
        if m != 0 {
            out[at..end].fill(m);
        }
        at = end;
        k += 2;
    }
    if at != BRICK_CELLS {
        return Err(RleError::InvalidLength { decoded: at });
    }
    Ok(())
}

/// Decode RLE runs into `out` (infallible convenience matching Phase 0 callers; fills remainder with 0).
pub fn decode_brick_rle(runs: &[u8], out: &mut [u8; BRICK_CELLS]) {
    out.fill(0);
    let mut at = 0usize;
    let mut k = 0usize;
    while k + 1 < runs.len() && at < BRICK_CELLS {
        let m = runs[k];
        let end = (at + (runs[k + 1] as usize) + 1).min(BRICK_CELLS);
        if m != 0 {
            out[at..end].fill(m);
        }
        at = end;
        k += 2;
    }
}
