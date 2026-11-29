//! JavaScript's `Math.sin` and `Math.cos` as V8 computes them: fdlibm 5.3 (`s_sin.c`, `s_cos.c`, `k_sin.c`, `k_cos.c`,
//! `e_rem_pio2.c`), the code V8's `base/ieee754.cc` keeps (checked against Node 22's: `tests/v8_trig.rs`). Rust's `f64::sin` (the
//! platform's library) and the `libm` crate (musl's variant of fdlibm: another cosine kernel, another reduction) differ from it in the
//! last bit for 1 to 2 % of angles; with these, the oracle's FBX bones are its own to the bit. Beyond 2¹⁹·π/2 (never an angle of a
//! model) the result is `libm`'s whole (its reduction is fdlibm's `__kernel_rem_pio2`, its kernels musl's): 32 of 4 000 such angles
//! differ from V8's in the last bit.
//!
//! fdlibm: Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved. Developed at SunSoft, a Sun Microsystems, Inc. business.
//! Permission to use, copy, modify, and distribute this software is freely granted, provided that this notice is preserved.

#[inline]
fn hi(x: f64) -> i32 {
    (x.to_bits() >> 32) as i32
}

const fn f(bits: u64) -> f64 {
    f64::from_bits(bits)
}

const S1: f64 = f(0xBFC5555555555549);
const S2: f64 = f(0x3F8111111110F8A6);
const S3: f64 = f(0xBF2A01A019C161D5);
const S4: f64 = f(0x3EC71DE357B1FE7D);
const S5: f64 = f(0xBE5AE5E68A2B9CEB);
const S6: f64 = f(0x3DE5D93A5ACFD57C);

fn kernel_sin(x: f64, y: f64, iy: bool) -> f64 {
    let ix = hi(x) & 0x7fffffff;
    if ix < 0x3e400000 && x as i32 == 0 {
        return x;
    }
    let z = x * x;
    let v = z * x;
    let r = S2 + z * (S3 + z * (S4 + z * (S5 + z * S6)));
    if !iy { x + v * (S1 + z * r) } else { x - ((z * (0.5 * y - v * r) - y) - v * S1) }
}

const C1: f64 = f(0x3FA555555555554C);
const C2: f64 = f(0xBF56C16C16C15177);
const C3: f64 = f(0x3EFA01A019CB1590);
const C4: f64 = f(0xBE927E4F809C52AD);
const C5: f64 = f(0x3E21EE9EBDB4B1C4);
const C6: f64 = f(0xBDA8FAE9BE8838D4);

fn kernel_cos(x: f64, y: f64) -> f64 {
    let ix = hi(x) & 0x7fffffff;
    if ix < 0x3e400000 && x as i32 == 0 {
        return 1.0;
    }
    let z = x * x;
    let r = z * (C1 + z * (C2 + z * (C3 + z * (C4 + z * (C5 + z * C6)))));
    if ix < 0x3FD33333 {
        1.0 - (0.5 * z - (z * r - x * y))
    } else {
        let qx = if ix > 0x3fe90000 { 0.28125 } else { f(((ix - 0x00200000) as u32 as u64) << 32) };
        let hz = 0.5 * z - qx;
        let a = 1.0 - qx;
        a - (hz - (z * r - x * y))
    }
}

const INVPIO2: f64 = f(0x3FE45F306DC9C883);
const PIO2_1: f64 = f(0x3FF921FB54400000);
const PIO2_1T: f64 = f(0x3DD0B4611A626331);
const PIO2_2: f64 = f(0x3DD0B4611A600000);
const PIO2_2T: f64 = f(0x3BA3198A2E037073);
const PIO2_3: f64 = f(0x3BA3198A2E000000);
const PIO2_3T: f64 = f(0x397B839A252049C1);
/// The high words of n·π/2, n = 1 … 32.
const NPIO2_HW: [i32; 32] = [
    0x3FF921FB, 0x400921FB, 0x4012D97C, 0x401921FB, 0x401F6A7A, 0x4022D97C, 0x4025FDBB, 0x402921FB, 0x402C463A, 0x402F6A7A, 0x4031475C,
    0x4032D97C, 0x40346B9C, 0x4035FDBB, 0x40378FDB, 0x403921FB, 0x403AB41B, 0x403C463A, 0x403DD85A, 0x403F6A7A, 0x40407E4C, 0x4041475C,
    0x4042106C, 0x4042D97C, 0x4043A28C, 0x40446B9C, 0x404534AC, 0x4045FDBB, 0x4046C6CB, 0x40478FDB, 0x404858EB, 0x404921FB,
];

/// x − n·π/2 as y₀ + y₁, and n, for |x| up to 2¹⁹·π/2 (`None` beyond).
fn rem_pio2(x: f64) -> Option<(i32, f64, f64)> {
    let hx = hi(x);
    let ix = hx & 0x7fffffff;
    if ix <= 0x3fe921fb {
        return Some((0, x, 0.0));
    }
    if ix < 0x4002d97c {
        // (|x| < 3π/4: n = ±1)
        return Some(if hx > 0 {
            let mut z = x - PIO2_1;
            if ix != 0x3ff921fb {
                let y0 = z - PIO2_1T;
                (1, y0, (z - y0) - PIO2_1T)
            } else {
                z -= PIO2_2;
                let y0 = z - PIO2_2T;
                (1, y0, (z - y0) - PIO2_2T)
            }
        } else {
            let mut z = x + PIO2_1;
            if ix != 0x3ff921fb {
                let y0 = z + PIO2_1T;
                (-1, y0, (z - y0) + PIO2_1T)
            } else {
                z += PIO2_2;
                let y0 = z + PIO2_2T;
                (-1, y0, (z - y0) + PIO2_2T)
            }
        });
    }
    if ix > 0x413921fb {
        return None;
    }
    let t = x.abs();
    let n = (t * INVPIO2 + 0.5) as i32;
    let fnn = n as f64;
    let mut r = t - fnn * PIO2_1;
    let mut w = fnn * PIO2_1T;
    let mut y0 = r - w;
    if !(n < 32 && ix != NPIO2_HW[(n - 1) as usize]) {
        let j = ix >> 20;
        let i = j - ((hi(y0) >> 20) & 0x7ff);
        if i > 16 {
            let t = r;
            w = fnn * PIO2_2;
            r = t - w;
            w = fnn * PIO2_2T - ((t - r) - w);
            y0 = r - w;
            let i = j - ((hi(y0) >> 20) & 0x7ff);
            if i > 49 {
                let t = r;
                w = fnn * PIO2_3;
                r = t - w;
                w = fnn * PIO2_3T - ((t - r) - w);
                y0 = r - w;
            }
        }
    }
    let y1 = (r - y0) - w;
    Some(if hx < 0 { (-n, -y0, -y1) } else { (n, y0, y1) })
}

/// `Math.sin(x)` as V8 computes it.
pub fn js_sin(x: f64) -> f64 {
    let ix = hi(x) & 0x7fffffff;
    if ix <= 0x3fe921fb {
        return kernel_sin(x, 0.0, false);
    }
    if ix >= 0x7ff00000 {
        return x - x;
    }
    let Some((n, y0, y1)) = rem_pio2(x) else { return libm::sin(x) };
    match n & 3 {
        0 => kernel_sin(y0, y1, true),
        1 => kernel_cos(y0, y1),
        2 => -kernel_sin(y0, y1, true),
        _ => -kernel_cos(y0, y1),
    }
}

/// `Math.cos(x)` as V8 computes it.
pub fn js_cos(x: f64) -> f64 {
    let ix = hi(x) & 0x7fffffff;
    if ix <= 0x3fe921fb {
        return kernel_cos(x, 0.0);
    }
    if ix >= 0x7ff00000 {
        return x - x;
    }
    let Some((n, y0, y1)) = rem_pio2(x) else { return libm::cos(x) };
    match n & 3 {
        0 => kernel_cos(y0, y1),
        1 => -kernel_sin(y0, y1, true),
        2 => -kernel_cos(y0, y1),
        _ => kernel_sin(y0, y1, true),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_high_words_are_those_of_n_half_pi() {
        for (k, &h) in NPIO2_HW.iter().enumerate() {
            assert_eq!(hi((k + 1) as f64 * std::f64::consts::FRAC_PI_2), h, "{}·π/2", k + 1);
        }
    }

    #[test]
    fn small_and_special_arguments() {
        assert_eq!(js_sin(0.0), 0.0);
        assert!(js_sin(-0.0).is_sign_negative());
        assert_eq!(js_cos(0.0), 1.0);
        assert!(js_sin(f64::NAN).is_nan() && js_cos(f64::INFINITY).is_nan());
        assert_eq!(js_sin(1e-300), 1e-300);
    }
}
