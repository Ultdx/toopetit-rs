//! JavaScript's `Math.exp`, `tan`, `hypot`, `round`, `cbrt` and `pow` as V8 12.4 (Node 22) computes them: Invariant #14, for the
//! physics the oracle runs (the soft lattice's weights, the plastic net's `fill ** 1.5`, the repose table, a grain's piece side).
//! Checked against Node's own results over the arguments those modules give (`tests/js_math_oracle.rs`, `dump_js_math.mjs`).
//!
//! `js_cbrt` and `js_pow` are V8's `base/ieee754.cc` (V8 12.4.254) line for line: FreeBSD's `s_cbrt.c` and fdlibm's `e_pow.c` as V8
//! keeps them. fdlibm: Copyright (C) 1993, 2004 by Sun Microsystems, Inc. All rights reserved. Permission to use, copy, modify, and
//! distribute this software is freely granted, provided that this notice is preserved. FreeBSD's `s_cbrt.c`: Copyright (c) 2009-2011
//! Bruce D. Evans, Steven G. Kargl, David Schultz (BSD). V8: Copyright 2016 the V8 project authors (BSD).

/// `Math.exp(x)` as V8 computes it: fdlibm's `e_exp.c`, the `libm` crate's (0 of 6 000 of the physics' arguments differ from Node 22's;
/// the platform's `f64::exp` differs on 541).
#[inline]
pub fn js_exp(x: f64) -> f64 {
    libm::exp(x)
}

/// `Math.tan(x)` as V8 computes it: fdlibm's `s_tan.c`, the `libm` crate's (0 of the 901 repose angles differ; `f64::tan`: 38).
#[inline]
pub fn js_tan(x: f64) -> f64 {
    libm::tan(x)
}

/// `Math.hypot` as V8 computes it (its arguments over their largest, a Kahan sum of their squares): the oracle's numbers to the bit.
pub fn js_hypot(v: &[f64]) -> f64 {
    let mut max = 0.0f64;
    for &x in v {
        let a = x.abs();
        if a == f64::INFINITY {
            return f64::INFINITY;
        }
        if a.is_nan() {
            return f64::NAN;
        }
        if a > max {
            max = a;
        }
    }
    if max == 0.0 {
        return 0.0;
    }
    let (mut sum, mut c) = (0.0f64, 0.0f64);
    for &x in v {
        let n = x.abs() / max;
        let s = n * n - c;
        let p = sum + s;
        c = p - sum - s;
        sum = p;
    }
    sum.sqrt() * max
}

/// `Math.round` as V8 computes it (`CodeStubAssembler::Float64Round`; TurboFan's the same): x rounded up, less one when that is more
/// than a half above x. Halves go up (`-2.5` gives -2), `-0.2` gives -0, and where `x + 0.5` is not exact it stays right
/// (`0.49999999999999994` gives 0, `2⁵² + 1` itself).
#[inline]
pub fn js_round(x: f64) -> f64 {
    let up = x.ceil();
    if up - 0.5 <= x { up } else { up - 1.0 }
}

/// `Math.cbrt(x)` as V8 computes it: `base/ieee754.cc`'s `cbrt` (FreeBSD's `s_cbrt.c`: a rough root from the exponent's bits, a
/// polynomial to 23 bits, rounded away from zero, one Newton step; within 0.667 ulps). The `libm` crate's is CORE-MATH's, correctly
/// rounded: it differs from V8's on 367 of the physics' 4 000 arguments.
pub fn js_cbrt(x: f64) -> f64 {
    const B1: u32 = 715_094_163; // (1023 − 1023/3 − 0.03306235651)·2²⁰
    const B2: u32 = 696_219_795; // (1023 − 1023/3 − 54/3 − 0.03306235651)·2²⁰
    const P0: f64 = f64::from_bits(0x3FFE_03E6_0F61_E692);
    const P1: f64 = f64::from_bits(0xBFFE_28E0_92F0_2420);
    const P2: f64 = f64::from_bits(0x3FF9_F160_4A49_D6C2);
    const P3: f64 = f64::from_bits(0xBFE8_44CB_BEE7_51D9);
    const P4: f64 = f64::from_bits(0x3FC2_B000_D4E4_EDD7);
    let bits = x.to_bits();
    let mut hx = (bits >> 32) as u32;
    let low = bits as u32;
    let sign = hx & 0x8000_0000;
    hx ^= sign;
    if hx >= 0x7FF0_0000 {
        return x + x;
    }
    let mut t;
    if hx < 0x0010_0000 {
        if (hx | low) == 0 {
            return x;
        }
        t = f64::from_bits(0x4350_0000u64 << 32) * x;
        let high = (t.to_bits() >> 32) as u32;
        t = f64::from_bits(u64::from(sign | ((high & 0x7FFF_FFFF) / 3 + B2)) << 32);
    } else {
        t = f64::from_bits(u64::from(sign | (hx / 3 + B1)) << 32);
    }
    let r = (t * t) * (t / x);
    t *= (P0 + r * (P1 + r * P2)) + ((r * r) * r) * (P3 + r * P4);
    t = f64::from_bits(t.to_bits().wrapping_add(0x8000_0000) & 0xFFFF_FFFF_C000_0000);
    let s = t * t;
    let r = x / s;
    let w = t + t;
    let r = (r - t) / (w + r);
    t + t * r
}

/// `Math.pow(x, y)` (and `x ** y`) as V8 computes it: `base/ieee754.cc`'s `pow`, fdlibm's `e_pow.c` as V8 transcribed it, whose last
/// step reads `Divide(z·t1, (t1 − 2) − (w + z·w))` where fdlibm's (and the `libm` crate's) reads `z·t1/(t1 − 2) − (w + z·w)`: hence
/// ~5 % of last bits apart from [`crate::fdlibm_pow`]. Its special cases are ECMAScript's: `(±1) ** ±∞` is NaN.
pub fn js_pow(x: f64, y: f64) -> f64 {
    const BP: [f64; 2] = [1.0, 1.5];
    const DP_H: [f64; 2] = [0.0, 5.84962487220764160156e-01];
    const DP_L: [f64; 2] = [0.0, 1.35003920212974897128e-08];
    const TWO53: f64 = 9007199254740992.0;
    const HUGE: f64 = 1.0e300;
    const TINY: f64 = 1.0e-300;
    const L1: f64 = 5.99999999999994648725e-01;
    const L2: f64 = 4.28571428578550184252e-01;
    const L3: f64 = 3.33333329818377432918e-01;
    const L4: f64 = 2.72728123808534006489e-01;
    const L5: f64 = 2.30660745775561754067e-01;
    const L6: f64 = 2.06975017800338417784e-01;
    const P1: f64 = 1.66666666666666019037e-01;
    const P2: f64 = -2.77777777770155933842e-03;
    const P3: f64 = 6.61375632143793436117e-05;
    const P4: f64 = -1.65339022054652515390e-06;
    const P5: f64 = 4.13813679705723846039e-08;
    const LG2: f64 = 6.93147180559945286227e-01;
    const LG2_H: f64 = 6.93147182464599609375e-01;
    const LG2_L: f64 = -1.90465429995776804525e-09;
    const OVT: f64 = 8.0085662595372944372e-17;
    const CP: f64 = 9.61796693925975554329e-01;
    const CP_H: f64 = 9.61796700954437255859e-01;
    const CP_L: f64 = -7.02846165095275826516e-09;
    const IVLN2: f64 = 1.44269504088896338700e+00;
    const IVLN2_H: f64 = 1.44269502162933349609e+00;
    const IVLN2_L: f64 = 1.92596299112661746887e-08;
    let high = |v: f64| (v.to_bits() >> 32) as i32;
    let set_low = |v: f64, lo: u32| f64::from_bits((v.to_bits() & 0xFFFF_FFFF_0000_0000) | u64::from(lo));
    let set_high = |v: f64, hi: i32| f64::from_bits((v.to_bits() & 0xFFFF_FFFF) | (u64::from(hi as u32) << 32));

    let (hx, lx) = (high(x), x.to_bits() as u32);
    let (hy, ly) = (high(y), y.to_bits() as u32);
    let mut ix = hx & 0x7fff_ffff;
    let iy = hy & 0x7fff_ffff;
    // (x ** 0 is 1)
    if (iy as u32 | ly) == 0 {
        return 1.0;
    }
    if ix > 0x7ff0_0000 || (ix == 0x7ff0_0000 && lx != 0) || iy > 0x7ff0_0000 || (iy == 0x7ff0_0000 && ly != 0) {
        return x + y;
    }
    // (when x < 0: y an odd integer 1, an even one 2, else 0)
    let mut yisint = 0;
    if hx < 0 {
        if iy >= 0x4340_0000 {
            yisint = 2;
        } else if iy >= 0x3ff0_0000 {
            let k = (iy >> 20) - 0x3ff;
            if k > 20 {
                let j = (ly >> (52 - k)) as i32;
                if (j << (52 - k)) == ly as i32 {
                    yisint = 2 - (j & 1);
                }
            } else if ly == 0 {
                let j = iy >> (20 - k);
                if (j << (20 - k)) == iy {
                    yisint = 2 - (j & 1);
                }
            }
        }
    }
    // (y ±∞, ±1, 2, 0.5)
    if ly == 0 {
        if iy == 0x7ff0_0000 {
            return if ((ix - 0x3ff0_0000) as u32 | lx) == 0 {
                y - y
            } else if ix >= 0x3ff0_0000 {
                if hy >= 0 { y } else { 0.0 }
            } else if hy < 0 {
                -y
            } else {
                0.0
            };
        }
        if iy == 0x3ff0_0000 {
            return if hy < 0 { 1.0 / x } else { x };
        }
        if hy == 0x4000_0000 {
            return x * x;
        }
        if hy == 0x3fe0_0000 && hx >= 0 {
            return x.sqrt();
        }
    }
    let mut ax = x.abs();
    // (x ±0, ±∞, ±1)
    if lx == 0 && (ix == 0x7ff0_0000 || ix == 0 || ix == 0x3ff0_0000) {
        let mut z = ax;
        if hy < 0 {
            z = 1.0 / z;
        }
        if hx < 0 {
            if ((ix - 0x3ff0_0000) | yisint) == 0 {
                z = f64::NAN;
            } else if yisint == 1 {
                z = -z;
            }
        }
        return z;
    }
    let n = (hx >> 31) + 1;
    if (n | yisint) == 0 {
        return f64::NAN;
    }
    let s = if (n | (yisint - 1)) == 0 { -1.0 } else { 1.0 };

    let (t1, t2);
    if iy > 0x41e0_0000 {
        // (|y| > 2³¹)
        if iy > 0x43f0_0000 {
            if ix <= 0x3fef_ffff {
                return if hy < 0 { HUGE * HUGE } else { TINY * TINY };
            }
            if ix >= 0x3ff0_0000 {
                return if hy > 0 { HUGE * HUGE } else { TINY * TINY };
            }
        }
        if ix < 0x3fef_ffff {
            return if hy < 0 { s * HUGE * HUGE } else { s * TINY * TINY };
        }
        if ix > 0x3ff0_0000 {
            return if hy > 0 { s * HUGE * HUGE } else { s * TINY * TINY };
        }
        let t = ax - 1.0;
        let w = (t * t) * (0.5 - t * (0.3333333333333333333333 - t * 0.25));
        let u = IVLN2_H * t;
        let v = t * IVLN2_L - w * IVLN2;
        t1 = set_low(u + v, 0);
        t2 = v - (t1 - u);
    } else {
        let mut n = 0;
        if ix < 0x0010_0000 {
            ax *= TWO53;
            n -= 53;
            ix = high(ax);
        }
        n += (ix >> 20) - 0x3ff;
        let j = ix & 0x000f_ffff;
        ix = j | 0x3ff0_0000;
        let k = if j <= 0x3988E {
            0
        } else if j < 0xBB67A {
            1
        } else {
            n += 1;
            ix -= 0x0010_0000;
            0
        };
        ax = set_high(ax, ix);
        // (ss = s_h + s_l = (x − 1)/(x + 1) or (x − 1.5)/(x + 1.5))
        let u = ax - BP[k];
        let v = 1.0 / (ax + BP[k]);
        let ss = u * v;
        let s_h = set_low(ss, 0);
        let t_h = set_high(0.0, ((ix >> 1) | 0x2000_0000) + 0x0008_0000 + ((k as i32) << 18));
        let t_l = ax - (t_h - BP[k]);
        let s_l = v * ((u - s_h * t_h) - s_h * t_l);
        // (log(ax))
        let s2 = ss * ss;
        let mut r = s2 * s2 * (L1 + s2 * (L2 + s2 * (L3 + s2 * (L4 + s2 * (L5 + s2 * L6)))));
        r += s_l * (s_h + ss);
        let s2 = s_h * s_h;
        let t_h = set_low(3.0 + s2 + r, 0);
        let t_l = r - ((t_h - 3.0) - s2);
        let u = s_h * t_h;
        let v = s_l * t_h + t_l * ss;
        let p_h = set_low(u + v, 0);
        let p_l = v - (p_h - u);
        let z_h = CP_H * p_h;
        let z_l = CP_L * p_h + p_l * CP + DP_L[k];
        let t = f64::from(n);
        t1 = set_low(((z_h + z_l) + DP_H[k]) + t, 0);
        t2 = z_l - (((t1 - t) - DP_H[k]) - z_h);
    }
    // (y split into y1 + y2, times t1 + t2)
    let y1 = set_low(y, 0);
    let p_l = (y - y1) * t1 + y * t2;
    let mut p_h = y1 * t1;
    let z = p_l + p_h;
    let j = high(z);
    let i = z.to_bits() as u32 as i32;
    if j >= 0x4090_0000 {
        if ((j - 0x4090_0000) | i) != 0 || p_l + OVT > z - p_h {
            return s * HUGE * HUGE;
        }
    } else if (j & 0x7fff_ffff) >= 0x4090_cc00 && ((j.wrapping_sub(0xc090_cc00u32 as i32) | i) != 0 || p_l <= z - p_h) {
        return s * TINY * TINY;
    }
    // (2 ** (p_h + p_l))
    let i = j & 0x7fff_ffff;
    let mut k = (i >> 20) - 0x3ff;
    let mut n = 0;
    if i > 0x3fe0_0000 {
        n = j + (0x0010_0000 >> (k + 1));
        k = ((n & 0x7fff_ffff) >> 20) - 0x3ff;
        let t = set_high(0.0, n & !(0x000f_ffff >> k));
        n = ((n & 0x000f_ffff) | 0x0010_0000) >> (20 - k);
        if j < 0 {
            n = -n;
        }
        p_h -= t;
    }
    let t = set_low(p_l + p_h, 0);
    let u = t * LG2_H;
    let v = (p_l - (t - p_h)) * LG2 + t * LG2_L;
    let mut z = u + v;
    let w = v - (z - u);
    let t = z * z;
    let t1 = z - t * (P1 + t * (P2 + t * (P3 + t * (P4 + t * P5))));
    let r = (z * t1) / ((t1 - 2.0) - (w + z * w));
    z = 1.0 - (r - z);
    let shifted = high(z).wrapping_add(((n as u32) << 20) as i32);
    if (shifted >> 20) <= 0 {
        z = libm::scalbn(z, n);
    } else {
        z = set_high(z, shifted);
    }
    s * z
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_is_v8s() {
        // (Node 22's `Math.round`)
        for &(x, want) in &[
            (2.5, 3.0),
            (-2.5, -2.0),
            (0.49999999999999994, 0.0),
            (4_503_599_627_370_497.0, 4_503_599_627_370_497.0),
            (-4_503_599_627_370_497.0, -4_503_599_627_370_497.0),
            (1.4999999999999998, 1.0),
            (-0.5, -0.0),
            (f64::INFINITY, f64::INFINITY),
        ] {
            assert_eq!(js_round(x).to_bits(), f64::to_bits(want), "Math.round({x})");
        }
        assert!(js_round(-0.2).is_sign_negative() && js_round(0.2).is_sign_positive() && js_round(f64::NAN).is_nan());
    }

    #[test]
    fn pow_and_cbrt_special_cases_are_ecmascripts() {
        // (Node 22)
        assert!(js_pow(1.0, f64::INFINITY).is_nan() && js_pow(-1.0, f64::NEG_INFINITY).is_nan());
        assert_eq!(js_pow(f64::NAN, 0.0), 1.0);
        assert!(js_pow(-8.0, 1.5).is_nan() && js_pow(1.0, f64::NAN).is_nan());
        assert_eq!(js_pow(-2.0, 3.0), -8.0);
        assert_eq!(js_pow(-2.0, -1.0), -0.5);
        assert_eq!(js_pow(2.0, -1074.0), f64::from_bits(1));
        assert_eq!(js_pow(2.0, 1024.0), f64::INFINITY);
        assert_eq!(js_pow(0.0, -1.0), f64::INFINITY);
        assert_eq!(js_pow(-0.0, -3.0), f64::NEG_INFINITY);
        assert_eq!(js_pow(9.0, 0.5), 3.0);
        assert_eq!(js_cbrt(-27.0), -3.0);
        assert_eq!(js_cbrt(8.0), 2.0);
        assert!(js_cbrt(-0.0).is_sign_negative() && js_cbrt(f64::NEG_INFINITY) == f64::NEG_INFINITY);
        assert!(js_cbrt(f64::from_bits(1)) > 0.0);
    }
}
