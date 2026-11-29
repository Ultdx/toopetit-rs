//! `js_sin` and `js_cos` against Node 22's V8 `Math.sin` and `Math.cos` (`tools/oracle/dump_trig.mjs`, `tests/data/v8-trig.bin`: angle,
//! sine, cosine as little-endian doubles): one angle in 100 of its 200 000 random ones in [−4, 4], the half-angles of every degree
//! from −360 to 360, one in 40 of its 40 000 in [−1e5, 1e5], one in 19 of its 20 000 at and near multiples of π/2 up to 2000. Every
//! one the same bits; the `libm` crate differs on some. (Beyond 2¹⁹·π/2, `libm`'s whole result: 32 of 4 000 differ, not kept here.)

#[test]
fn sine_and_cosine_are_v8s() {
    let b = include_bytes!("data/v8-trig.bin");
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    let (mut libm_differ, mut n) = (0, 0);
    for t in v.chunks(3) {
        let (x, s, c) = (t[0], t[1], t[2]);
        assert_eq!(tp_math::js_sin(x).to_bits(), s.to_bits(), "sin({x:e})");
        assert_eq!(tp_math::js_cos(x).to_bits(), c.to_bits(), "cos({x:e})");
        libm_differ += (libm::sin(x) != s) as usize + (libm::cos(x) != c) as usize;
        n += 1;
    }
    assert_eq!(n, 4774);
    assert!(libm_differ > 0, "the sample shows what `libm` gets otherwise");
}
