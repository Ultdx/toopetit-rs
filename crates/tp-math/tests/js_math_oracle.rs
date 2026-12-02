//! V8's `Math.exp`, `Math.pow`, `Math.atan2`, `Math.cbrt` and `Math.tan` over the arguments the physics modules give them
//! (`tools/oracle/dump_js_math.mjs`, `tests/data/js-math.bin`), against the `libm` crate and Rust's own (the platform's library).
//! Invariant #14 asks each computed as V8 does; `tp_math` has `js_sin` and `js_cos` only. On this sample `libm`'s `exp`, `atan2` and
//! `tan` are V8's to the bit (Rust's own differ: printed), its `cbrt` and `pow` are not (`libm`'s are musl's; V8's are expected to be
//! fdlibm 5.3's `s_cbrt.c` and `e_pow.c`, kept in its `base/ieee754.cc`: this golden is the acceptance test). Those two are ignored
//! until step 0 of `docs/plans/physics-port.md` ports them into `tp_math` as `js_sin` was (`js_cbrt`, `js_pow`); then every test here
//! calls `tp_math::js_<f>`.

fn golden() -> Vec<f64> {
    include_bytes!("data/js-math.bin").chunks(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
}

/// The sections of the golden: (name, count, numbers each), in their order.
const SECTIONS: [(&str, usize, usize); 5] = [("exp", 6000, 2), ("pow15", 2000, 2), ("atan2", 2000, 3), ("cbrt", 4000, 2), ("tanDeg", 901, 3)];

fn section(name: &str) -> Vec<Vec<f64>> {
    let v = golden();
    let mut at = 0;
    for (n, count, each) in SECTIONS {
        if n == name {
            return v[at..at + count * each].chunks(each).map(<[f64]>::to_vec).collect();
        }
        at += count * each;
    }
    unreachable!()
}

/// How many of a section `f` gets wrong (its result's bits against V8's), with the first one.
fn differ(name: &str, f: impl Fn(&[f64]) -> f64) -> (usize, usize, String) {
    let rows = section(name);
    let mut first = String::new();
    let mut n = 0;
    for r in &rows {
        let (want, got) = (r[r.len() - 1], f(&r[..r.len() - 1]));
        if want.to_bits() != got.to_bits() {
            if first.is_empty() {
                first = format!("{name}({:?}) = {got:e} against V8's {want:e}", &r[..r.len() - 1]);
            }
            n += 1;
        }
    }
    (n, rows.len(), first)
}

#[test]
fn the_golden_is_whole() {
    let total: usize = SECTIONS.iter().map(|(_, c, e)| c * e).sum();
    assert_eq!(golden().len(), total);
}

#[test]
// (step 0: tp_math::js_exp = libm::exp: the soft lattice's weights and kicks)
fn exp_is_v8s() {
    let (n, of, first) = differ("exp", |a| libm::exp(a[0]));
    let (std_n, ..) = differ("exp", |a| a[0].exp());
    assert_eq!(n, 0, "libm: {n} of {of} differ (Rust's own: {std_n}); first {first}");
    eprintln!("exp: libm's the same on all {of}, Rust's own differs on {std_n}");
}

#[test]
#[ignore = "until step 0: tp_math::js_pow, fdlibm e_pow.c as V8 (the plastic net's fill^1.5)"]
fn pow_is_v8s() {
    let (n, of, first) = differ("pow15", |a| libm::pow(a[0], 1.5));
    let (std_n, ..) = differ("pow15", |a| a[0].powf(1.5));
    assert_eq!(n, 0, "libm: {n} of {of} differ (Rust's own: {std_n}); first {first}");
}

#[test]
// (step 0: tp_math::js_atan2 = libm::atan2: the tear's sectors)
fn atan2_is_v8s() {
    let (n, of, first) = differ("atan2", |a| libm::atan2(a[0], a[1]));
    let (std_n, ..) = differ("atan2", |a| a[0].atan2(a[1]));
    assert_eq!(n, 0, "libm: {n} of {of} differ (Rust's own: {std_n}); first {first}");
    eprintln!("atan2: libm's the same on all {of}, Rust's own differs on {std_n}");
}

#[test]
#[ignore = "until step 0: tp_math::js_cbrt, fdlibm s_cbrt.c as V8 (a grain's piece side)"]
fn cbrt_is_v8s() {
    let (n, of, first) = differ("cbrt", |a| libm::cbrt(a[0]));
    let (std_n, ..) = differ("cbrt", |a| a[0].cbrt());
    assert_eq!(n, 0, "libm: {n} of {of} differ (Rust's own: {std_n}); first {first}");
}

#[test]
// (step 0: tp_math::js_tan = libm::tan: the repose angles)
fn tan_is_v8s() {
    // (the radians as V8 made them: (d / 10) · π / 180, given in the golden)
    let (n, of, first) = differ("tanDeg", |a| libm::tan(a[1]));
    let (std_n, ..) = differ("tanDeg", |a| a[1].tan());
    let radians = section("tanDeg").iter().filter(|r| (r[0] * std::f64::consts::PI / 180.0).to_bits() != r[1].to_bits()).count();
    assert_eq!(n, 0, "libm: {n} of {of} differ (Rust's own: {std_n}; radians computed otherwise: {radians}); first {first}");
    eprintln!("tan: libm's the same on all {of}, Rust's own differs on {std_n}, radians computed otherwise {radians}");
}
