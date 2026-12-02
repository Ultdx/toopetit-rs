//! V8's `Math.exp`, `Math.pow`, `Math.atan2`, `Math.cbrt` and `Math.tan` over the arguments the physics modules give them
//! (`tools/oracle/dump_js_math.mjs`, `tests/data/js-math.bin`), against `tp_math`'s twins (Invariant #14): every one to the bit. The
//! `libm` crate's and Rust's own are counted beside them (printed): `libm`'s `cbrt` is CORE-MATH's (correctly rounded) and its `pow`
//! fdlibm's with the last step's parentheses V8 does not have.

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
fn exp_is_v8s() {
    let (n, of, first) = differ("exp", |a| tp_math::js_exp(a[0]));
    let (std_n, ..) = differ("exp", |a| a[0].exp());
    assert_eq!(n, 0, "js_exp: {n} of {of} differ (Rust's own: {std_n}); first {first}");
    eprintln!("exp: js_exp the same on all {of}, Rust's own differs on {std_n}");
}

#[test]
fn pow_is_v8s() {
    let (n, of, first) = differ("pow15", |a| tp_math::js_pow(a[0], 1.5));
    let (libm_n, ..) = differ("pow15", |a| libm::pow(a[0], 1.5));
    let (std_n, ..) = differ("pow15", |a| a[0].powf(1.5));
    assert_eq!(n, 0, "js_pow: {n} of {of} differ (libm: {libm_n}, Rust's own: {std_n}); first {first}");
    eprintln!("pow: js_pow the same on all {of}, libm differs on {libm_n}, Rust's own on {std_n}");
}

#[test]
fn atan2_is_v8s() {
    let (n, of, first) = differ("atan2", |a| tp_math::js_atan2(a[0], a[1]));
    let (std_n, ..) = differ("atan2", |a| a[0].atan2(a[1]));
    assert_eq!(n, 0, "js_atan2: {n} of {of} differ (Rust's own: {std_n}); first {first}");
    eprintln!("atan2: js_atan2 the same on all {of}, Rust's own differs on {std_n}");
}

#[test]
fn cbrt_is_v8s() {
    let (n, of, first) = differ("cbrt", |a| tp_math::js_cbrt(a[0]));
    let (libm_n, ..) = differ("cbrt", |a| libm::cbrt(a[0]));
    let (std_n, ..) = differ("cbrt", |a| a[0].cbrt());
    assert_eq!(n, 0, "js_cbrt: {n} of {of} differ (libm: {libm_n}, Rust's own: {std_n}); first {first}");
    eprintln!("cbrt: js_cbrt the same on all {of}, libm differs on {libm_n}, Rust's own on {std_n}");
}

#[test]
fn tan_is_v8s() {
    // (the radians as V8 made them: (d / 10) · π / 180, given in the golden)
    let (n, of, first) = differ("tanDeg", |a| tp_math::js_tan(a[1]));
    let (std_n, ..) = differ("tanDeg", |a| a[1].tan());
    let radians = section("tanDeg").iter().filter(|r| (r[0] * std::f64::consts::PI / 180.0).to_bits() != r[1].to_bits()).count();
    assert_eq!(n, 0, "js_tan: {n} of {of} differ (Rust's own: {std_n}; radians computed otherwise: {radians}); first {first}");
    eprintln!("tan: js_tan the same on all {of}, Rust's own differs on {std_n}, radians computed otherwise {radians}");
}
