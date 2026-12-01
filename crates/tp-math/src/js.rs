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

/// JavaScript's `ToInt32` (`v | 0`): `v` truncated toward zero, modulo 2³², as a signed 32-bit integer (0 for NaN and the
/// infinities).
#[inline]
pub fn js_to_int32(v: f64) -> i32 {
    // (under 2⁶³ a truncation to 64 bits keeps the low 32 exactly: one instruction; `rem_euclid` is a library `fmod`, 2.5 times
    // the terrain's CPU generation when the noise came here at every lattice point)
    if v.abs() < 9.2e18 {
        return (v as i64) as i32;
    }
    if !v.is_finite() {
        return 0;
    }
    (v.trunc().rem_euclid(4_294_967_296.0) as u32) as i32
}

/// The oracle's lattice hashes' first line, `(x * 374761393 + y * 1442695041 + z * 668265263 + seed * 2147483647) | 0`
/// (`procedural.ts`: `valueNoise3`, `valueNoise`, `structureHash`), summed in doubles as JavaScript does: past 2⁵³ the sum is
/// rounded before `| 0` (a variant's seed, ~10⁹, times 2³¹ − 1), which 32-bit wrapping arithmetic is not (a tree's crown lumps
/// came out elsewhere). For |seed| under ~4·10⁶ and small coordinates both are the same.
#[inline(always)]
pub fn js_lattice_mix(x: i32, y: i32, z: i32, seed: i32) -> i32 {
    // (coordinates under 2²⁰ and a seed under 2²¹: every product and partial sum under 2⁵³, the double sum exact, so 32-bit
    // wrapping gives its `| 0`; the terrain's noise reads this at every lattice point)
    if small(x, 20) && small(y, 20) && small(z, 20) && small(seed, 21) {
        return x
            .wrapping_mul(374_761_393)
            .wrapping_add(y.wrapping_mul(1_442_695_041))
            .wrapping_add(z.wrapping_mul(668_265_263))
            .wrapping_add(seed.wrapping_mul(2_147_483_647));
    }
    mix_in_doubles(x, y, z, seed)
}

/// [`js_lattice_mix`] of the oracle's 2D hashes, `(x * 374761393 + z * 668265263 + seed * 2147483647) | 0`.
#[inline(always)]
pub fn js_lattice_mix2(x: i32, z: i32, seed: i32) -> i32 {
    if small(x, 20) && small(z, 20) && small(seed, 21) {
        return x.wrapping_mul(374_761_393).wrapping_add(z.wrapping_mul(668_265_263)).wrapping_add(seed.wrapping_mul(2_147_483_647));
    }
    mix2_in_doubles(x, z, seed)
}

/// [`js_lattice_mix`]'s sum in doubles, out of the hot path (a variant's seed: its crown's lumps while it is built; the terrain's
/// noise never comes here, and inlined the whole function cost its CPU generation up to 19 %).
#[cold]
#[inline(never)]
fn mix_in_doubles(x: i32, y: i32, z: i32, seed: i32) -> i32 {
    js_to_int32(x as f64 * 374_761_393.0 + y as f64 * 1_442_695_041.0 + z as f64 * 668_265_263.0 + seed as f64 * 2_147_483_647.0)
}

#[cold]
#[inline(never)]
fn mix2_in_doubles(x: i32, z: i32, seed: i32) -> i32 {
    js_to_int32(x as f64 * 374_761_393.0 + z as f64 * 668_265_263.0 + seed as f64 * 2_147_483_647.0)
}

/// −2^bits ≤ v < 2^bits (the bounds above hold for both ends).
#[inline]
fn small(v: i32, bits: u32) -> bool {
    (v as u32).wrapping_add(1 << bits) < (2 << bits)
}

#[cfg(test)]
mod lattice_tests {
    use super::*;

    fn js_to_int32_slow(v: f64) -> i32 {
        (v.trunc().rem_euclid(4_294_967_296.0) as u32) as i32
    }

    #[test]
    fn the_lattice_mix_is_javascripts_sum_in_doubles() {
        // (Node 22: `(3*374761393 + 4*1442695041 + 5*668265263 + 542624009*2147483647) | 0`, and so on)
        assert_eq!(js_lattice_mix(3, 4, 5, 542_624_009), -1_043_651_584);
        assert_eq!(js_lattice_mix2(-7, 2, -1_987_654_321), -1_446_628_864);
        // (a small seed: the same as 32-bit wrapping arithmetic)
        assert_eq!(js_lattice_mix(1, 2, 3, 1337), -1_177_505_017);
        let wrapped = 1i32
            .wrapping_mul(374_761_393)
            .wrapping_add(2i32.wrapping_mul(1_442_695_041))
            .wrapping_add(3i32.wrapping_mul(668_265_263))
            .wrapping_add(1337i32.wrapping_mul(2_147_483_647));
        assert_eq!(wrapped, -1_177_505_017);
        assert_eq!(js_to_int32(f64::NAN), 0);
        assert_eq!(js_to_int32(-1.5), -1);
        assert_eq!(js_to_int32(4_294_967_297.9), 1);
        // (Node: past 2⁶³ the slow path, `(2**64 + 2**32) | 0` is 0; just under it both paths give `(9.1e18) | 0`)
        assert_eq!(js_to_int32(18_446_744_078_004_518_912.0), 0);
        assert_eq!(js_to_int32(9.1e18), 1_074_659_328);
        assert_eq!(js_to_int32(-9.1e18), -1_074_659_328);
        assert_eq!(js_to_int32(9.1e18), js_to_int32_slow(9.1e18));
        // (both sides of the wrapping path's bounds: the same as the doubles')
        let dbl = |x: i32, y: i32, z: i32, s: i32| {
            js_to_int32(x as f64 * 374_761_393.0 + y as f64 * 1_442_695_041.0 + z as f64 * 668_265_263.0 + s as f64 * 2_147_483_647.0)
        };
        for &(x, y, z, s) in &[
            ((1 << 20) - 1, -(1 << 20) + 1, (1 << 20) - 1, (1 << 21) - 1),
            (-(1 << 20) + 1, (1 << 20) - 1, -(1 << 20) + 1, -(1 << 21) + 1),
            (1 << 20, 3, 5, 7),
            (3, 5, 7, 1 << 21),
            (123_456, -98_765, 4_321, 1_337),
        ] {
            assert_eq!(js_lattice_mix(x, y, z, s), dbl(x, y, z, s), "{x} {y} {z} {s}");
        }
        assert_eq!(js_lattice_mix(-(1 << 20), -(1 << 20), -(1 << 20), -(1 << 21)), dbl(-(1 << 20), -(1 << 20), -(1 << 20), -(1 << 21)));
        assert!(small(-(1 << 20), 20) && !small(-(1 << 20) - 1, 20) && small((1 << 20) - 1, 20) && !small(1 << 20, 20));
    }
}

/// `Math.atan2(y, x)` as V8 computes it: fdlibm's `e_atan2.c`, which the `libm` crate keeps (measured: 0 of 200 000 random arguments
/// differ from Node 22's in any bit; the platform's `f64::atan2` differs for 17 %).
#[inline]
pub fn js_atan2(y: f64, x: f64) -> f64 {
    libm::atan2(y, x)
}

/// `Math.atan(x)` as V8 computes it (fdlibm's `s_atan.c`, the `libm` crate's: 0 of 200 000 differ).
#[inline]
pub fn js_atan(x: f64) -> f64 {
    libm::atan(x)
}

/// `Math.asin(x)` as V8 computes it (fdlibm's `e_asin.c`, the `libm` crate's: 0 of 200 000 differ).
#[inline]
pub fn js_asin(x: f64) -> f64 {
    libm::asin(x)
}

/// fdlibm's `pow` (`e_pow.c`, the `libm` crate's), the same on every platform: **not** `Math.pow` as V8 computes it (hence its name,
/// apart from the V8-exact helpers above). Node 22's `Math.pow` differs from it in the last bit for ~5 % of arguments (and from the
/// platform's `pow` as often), its code not found yet; what the port computes with it (a print's sinkage, a vehicle's resistance) is
/// compared within ulps, the cells it decides exactly.
#[inline]
pub fn fdlibm_pow(x: f64, y: f64) -> f64 {
    libm::pow(x, y)
}

/// `+x.toFixed(d)` of JavaScript (`Number.prototype.toFixed`, then read back as a number): the integer n nearest x · 10^d, **the
/// larger of two equally near** (a decimal tie rounds up: `0.125` gives 0.13), over 10^d, as the double nearest that decimal. Read on
/// x's exact decimal digits (Rust's `{:.d}` rounds a tie to even: 0.12). A negative x is `-(+(-x).toFixed(d))` (JavaScript's own sign
/// rule; `-0` stays `-0` only where JavaScript keeps it, `(-0.001).toFixed(2)` being "-0.00"); NaN, infinities and |x| ≥ 10²¹ (written
/// in exponent form by JavaScript) come back as they are. `d` at most 100, as JavaScript allows.
pub fn js_to_fixed(x: f64, d: usize) -> f64 {
    if !x.is_finite() || x.abs() >= 1e21 {
        return x;
    }
    let d = d.min(100);
    let neg = x < 0.0;
    // (every digit of the double: its fraction has at most 1074 of them)
    let exact = format!("{:.1074}", x.abs());
    let (int, frac) = exact.split_once('.').unwrap_or((&exact, ""));
    let mut digits: Vec<u8> = int.bytes().chain(frac.bytes().take(d)).collect();
    if frac.as_bytes().get(d).is_some_and(|&c| c >= b'5') {
        // (the decimal's last digit up, carried)
        let mut i = digits.len();
        loop {
            if i == 0 {
                digits.insert(0, b'1');
                break;
            }
            i -= 1;
            if digits[i] == b'9' {
                digits[i] = b'0';
            } else {
                digits[i] += 1;
                break;
            }
        }
    }
    let split = digits.len() - d;
    let text = format!(
        "{}{}.{}",
        if neg { "-" } else { "" },
        std::str::from_utf8(&digits[..split]).unwrap_or("0"),
        std::str::from_utf8(&digits[split..]).unwrap_or("")
    );
    text.parse().unwrap_or(x)
}

#[cfg(test)]
mod fixed_tests {
    use super::js_to_fixed;

    /// Node 22's `+x.toFixed(d)` for these (`node -e`), ties and carries among them.
    #[test]
    fn to_fixed_is_javascripts() {
        let cases: &[(f64, usize, f64)] = &[
            (0.125, 2, 0.13),
            (0.5, 0, 1.0),
            (1.5, 0, 2.0),
            (2.5, 0, 3.0),
            (2.675, 2, 2.67),
            (0.375, 2, 0.38),
            (9.995, 2, 9.99),
            (9.9951, 2, 10.0),
            (99.5, 0, 100.0),
            (-0.125, 2, -0.13),
            (-2.5, 0, -3.0),
            (1.23456789, 5, 1.23457),
            (0.000049999, 4, 0.0),
            (123456.789, 1, 123456.8),
            (1e-7, 5, 0.0),
        ];
        for &(x, d, want) in cases {
            let got = js_to_fixed(x, d);
            assert_eq!(got.to_bits(), want.to_bits(), "({x}).toFixed({d}): {got} against {want}");
        }
        assert!(js_to_fixed(f64::NAN, 2).is_nan());
        assert_eq!(js_to_fixed(1e21, 2), 1e21);
        // ((-0.001).toFixed(2) is "-0.00": -0)
        assert!(js_to_fixed(-0.001, 2) == 0.0 && js_to_fixed(-0.001, 2).is_sign_negative());
    }
}
