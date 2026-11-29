//! `js_sin` and `js_cos` against V8's `Math.sin` and `Math.cos` (Node 22: `tools/oracle/dump_trig.mjs`, one angle in 100 of its 200 000
//! random ones in [−4, 4] and the half-angles of every degree from −360 to 360, `tests/data/v8-trig.bin`: angle, sine, cosine as
//! little-endian doubles). Every one the same bits; the `libm` crate differs on some of them.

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
    assert_eq!(n, 2721);
    assert!(libm_differ > 0, "the sample shows what `libm` gets otherwise");
}
