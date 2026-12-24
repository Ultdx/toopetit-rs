//! The network's binary coding (`codec.ts`): a [`Writer`] and a [`Reader`] over bytes, little-endian, varints (LEB128, zigzag for the
//! signed), texts in UTF-8, sections `[tag u8][length varint][content]` whose length is written once the content is, and quaternions
//! in "smallest three" (`writeQuat`, `readQuat`: the same numbers as the oracle's).

use std::fmt;

/// A malformed frame: the reader stops there, the connection is closed by whoever reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameError(pub &'static str);

impl fmt::Display for FrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "malformed frame: {}", self.0)
    }
}

impl std::error::Error for FrameError {}

pub type Read<T> = Result<T, FrameError>;

/// A frame being written.
#[derive(Debug, Default, Clone)]
pub struct Writer {
    pub buf: Vec<u8>,
}

impl Writer {
    pub fn new() -> Self {
        Self { buf: Vec::with_capacity(256) }
    }
    pub fn with_capacity(n: usize) -> Self {
        Self { buf: Vec::with_capacity(n) }
    }
    pub fn len(&self) -> usize {
        self.buf.len()
    }
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }
    pub fn clear(&mut self) {
        self.buf.clear();
    }
    pub fn take(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.buf)
    }
    pub fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    pub fn bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }
    pub fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    pub fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    pub fn f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    pub fn f64(&mut self, v: f64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    /// An unsigned integer, 7 bits a byte.
    pub fn varint(&mut self, mut v: u64) {
        while v >= 0x80 {
            self.buf.push((v as u8 & 0x7f) | 0x80);
            v >>= 7;
        }
        self.buf.push(v as u8);
    }
    /// A signed integer (zigzag: 0, -1, 1, -2… → 0, 1, 2, 3…).
    pub fn svarint(&mut self, v: i64) {
        self.varint(((v << 1) ^ (v >> 63)) as u64);
    }
    pub fn raw(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }
    pub fn bytes(&mut self, bytes: &[u8]) {
        self.varint(bytes.len() as u64);
        self.raw(bytes);
    }
    pub fn text(&mut self, s: &str) {
        self.bytes(s.as_bytes());
    }
    pub fn dvec3(&mut self, v: glam::DVec3) {
        self.f64(v.x);
        self.f64(v.y);
        self.f64(v.z);
    }
    pub fn dquat(&mut self, q: glam::DQuat) {
        self.f64(q.x);
        self.f64(q.y);
        self.f64(q.z);
        self.f64(q.w);
    }
    pub fn opt_dvec3(&mut self, v: Option<glam::DVec3>) {
        self.bool(v.is_some());
        if let Some(v) = v {
            self.dvec3(v);
        }
    }
    pub fn opt_f64(&mut self, v: Option<f64>) {
        self.bool(v.is_some());
        if let Some(v) = v {
            self.f64(v);
        }
    }
    /// A JSON value as its text (the commands' and the rules' values that have no coding of their own).
    pub fn json(&mut self, v: &serde_json::Value) {
        self.text(&v.to_string());
    }
    /// A section opened: its tag, room for its length (4 bytes: a padded varint, up to 256 MB). Close it with [`Self::close`].
    pub fn open(&mut self, tag: u8) -> usize {
        self.buf.push(tag);
        let at = self.buf.len();
        self.buf.extend_from_slice(&[0x80, 0x80, 0x80, 0]);
        at
    }
    /// The section opened at `at` closed: its length written in its room.
    pub fn close(&mut self, at: usize) {
        let mut n = self.buf.len() - at - SECTION_LENGTH;
        assert!(n < 1 << 28, "a section of 256 MB or more");
        for i in 0..SECTION_LENGTH - 1 {
            self.buf[at + i] = (n as u8 & 0x7f) | 0x80;
            n >>= 7;
        }
        self.buf[at + SECTION_LENGTH - 1] = n as u8;
    }
    /// A whole section: its tag and its content written by `f`.
    pub fn section(&mut self, tag: u8, f: impl FnOnce(&mut Self)) {
        let at = self.open(tag);
        f(self);
        self.close(at);
    }
}

const SECTION_LENGTH: usize = 4;
/// The farthest place of a world from its origin on each axis (m): its cells are counted in 32 bits.
pub const PLACE_MOST_M: f64 = 1e7;

/// A frame read: bounds checked at each read.
#[derive(Debug, Clone, Copy)]
pub struct Reader<'a> {
    pub buf: &'a [u8],
    pub pos: usize,
    /// Whether a number read so far is outside what the world counts in: no number, past an `f32`, a place past [`PLACE_MOST_M`], a turn
    /// of no length. The frame reads on all the same: what to make of it is its reader's choice.
    pub out_of_range: bool,
}

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0, out_of_range: false }
    }
    pub fn left(&self) -> usize {
        self.buf.len() - self.pos
    }
    pub fn at_end(&self) -> bool {
        self.pos >= self.buf.len()
    }
    fn need(&self, n: usize) -> Read<()> {
        if n > self.left() { Err(FrameError("truncated")) } else { Ok(()) }
    }
    pub fn u8(&mut self) -> Read<u8> {
        self.need(1)?;
        self.pos += 1;
        Ok(self.buf[self.pos - 1])
    }
    pub fn bool(&mut self) -> Read<bool> {
        Ok(self.u8()? != 0)
    }
    fn array<const N: usize>(&mut self) -> Read<[u8; N]> {
        self.need(N)?;
        let mut a = [0u8; N];
        a.copy_from_slice(&self.buf[self.pos..self.pos + N]);
        self.pos += N;
        Ok(a)
    }
    pub fn u16(&mut self) -> Read<u16> {
        Ok(u16::from_le_bytes(self.array()?))
    }
    pub fn u32(&mut self) -> Read<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    pub fn f32(&mut self) -> Read<f32> {
        let v = f32::from_le_bytes(self.array()?);
        self.out_of_range |= !v.is_finite();
        Ok(v)
    }
    pub fn f64(&mut self) -> Read<f64> {
        let v = f64::from_le_bytes(self.array()?);
        self.out_of_range |= !(v as f32).is_finite();
        Ok(v)
    }
    pub fn varint(&mut self) -> Read<u64> {
        let mut v = 0u64;
        for i in 0..10 {
            let c = self.u8()?;
            v |= u64::from(c & 0x7f) << (7 * i);
            if c < 0x80 {
                return Ok(v);
            }
        }
        Err(FrameError("varint too long"))
    }
    pub fn svarint(&mut self) -> Read<i64> {
        let v = self.varint()?;
        Ok((v >> 1) as i64 ^ -((v & 1) as i64))
    }
    /// A count of items each of at least `least` bytes: refused when the frame cannot hold them (a forged count allocates nothing).
    pub fn count(&mut self, least: usize) -> Read<usize> {
        let n = self.varint()? as usize;
        if n.saturating_mul(least.max(1)) > self.left() { Err(FrameError("count beyond the frame")) } else { Ok(n) }
    }
    pub fn raw(&mut self, n: usize) -> Read<&'a [u8]> {
        self.need(n)?;
        let v = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(v)
    }
    pub fn bytes(&mut self) -> Read<&'a [u8]> {
        let n = self.varint()? as usize;
        self.raw(n)
    }
    pub fn text(&mut self) -> Read<String> {
        std::str::from_utf8(self.bytes()?).map(str::to_string).map_err(|_| FrameError("text not UTF-8"))
    }
    pub fn dvec3(&mut self) -> Read<glam::DVec3> {
        Ok(glam::DVec3::new(self.f64()?, self.f64()?, self.f64()?))
    }
    pub fn dquat(&mut self) -> Read<glam::DQuat> {
        Ok(glam::DQuat::from_xyzw(self.f64()?, self.f64()?, self.f64()?, self.f64()?))
    }
    /// One axis of a place in the world (m).
    pub fn along(&mut self) -> Read<f64> {
        let v = self.f64()?;
        self.out_of_range |= v.abs() > PLACE_MOST_M;
        Ok(v)
    }
    /// A place in the world (m).
    pub fn place(&mut self) -> Read<glam::DVec3> {
        Ok(glam::DVec3::new(self.along()?, self.along()?, self.along()?))
    }
    /// A turn: brought to a length of 1 when it is not.
    pub fn turn(&mut self) -> Read<glam::DQuat> {
        let q = self.dquat()?;
        let long = q.length_squared();
        self.out_of_range |= !(1e-12..1e12).contains(&long);
        Ok(if (long - 1.0).abs() < 1e-6 { q } else { q.normalize() })
    }
    pub fn opt_dvec3(&mut self) -> Read<Option<glam::DVec3>> {
        Ok(if self.bool()? { Some(self.dvec3()?) } else { None })
    }
    pub fn opt_f64(&mut self) -> Read<Option<f64>> {
        Ok(if self.bool()? { Some(self.f64()?) } else { None })
    }
    pub fn json(&mut self) -> Read<serde_json::Value> {
        serde_json::from_slice(self.bytes()?).map_err(|_| FrameError("JSON value"))
    }
    /// The next section: its tag and a reader of its content (stopped at its end); the reader goes on after it.
    pub fn section(&mut self) -> Read<(u8, Reader<'a>)> {
        let tag = self.u8()?;
        let n = self.varint()? as usize;
        let content = self.raw(n)?;
        Ok((tag, Reader::new(content)))
    }
}

// ── Compression: a large piece's sections deflated in a section of their own (`ZIP`), when that saves a tenth at least.

/// A piece of sections deflated when it is large (1 KB or more) and it gains: else as it is.
pub fn packed(piece: Vec<u8>, tag: u8) -> Vec<u8> {
    use std::io::Write;
    if piece.len() < 1024 {
        return piece;
    }
    let mut z = flate2::write::DeflateEncoder::new(Vec::with_capacity(piece.len() / 3), flate2::Compression::new(3));
    if z.write_all(&piece).is_err() {
        return piece;
    }
    let Ok(body) = z.finish() else { return piece };
    if body.len() * 10 > piece.len() * 9 {
        return piece;
    }
    let mut w = Writer::with_capacity(body.len() + 12);
    w.section(tag, |w| {
        w.varint(piece.len() as u64);
        w.raw(&body);
    });
    w.take()
}

/// A deflated piece's sections back (`most`: the largest piece read).
pub fn unpacked(r: &mut Reader, most: usize) -> Read<Vec<u8>> {
    use std::io::Read as _;
    let n = r.varint()? as usize;
    if n > most {
        return Err(FrameError("deflated piece too large"));
    }
    let mut out = Vec::with_capacity(n);
    let body = r.raw(r.left())?;
    flate2::read::DeflateDecoder::new(body).take(n as u64).read_to_end(&mut out).map_err(|_| FrameError("deflated piece"))?;
    if out.len() != n {
        return Err(FrameError("deflated piece length"));
    }
    Ok(out)
}

// ── Quaternions: "smallest three". The largest component dropped (its sign made positive), the three others in [-1/√2, 1/√2] on
// `bits` bits each: 32 bits (10 each: 0.2° at worst, 7 mm at the end of a body of 4 m) or 48 bits (15 each, for the larger).
const SQRT1_2: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// Quaternion `q` (x, y, z, w) on 32 bits, or 48 with `wide` (`writeQuat`).
pub fn write_quat(w: &mut Writer, q: [f64; 4], wide: bool) {
    let mut big = 0;
    let mut most = q[0].abs();
    for (i, c) in q.iter().enumerate().skip(1) {
        if c.abs() > most {
            most = c.abs();
            big = i;
        }
    }
    let sign = if q[big] < 0.0 { -1.0 } else { 1.0 };
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    let len = if len > 0.0 { len } else { 1.0 };
    let bits = if wide { 15 } else { 10 };
    // (an even top: 0 is a step exactly, the axes of a body at rest are not turned by the coding)
    let top = ((1u64 << bits) - 2) as f64;
    let mut packed = big as u64;
    let mut shift = 2;
    for (i, c) in q.iter().enumerate() {
        if i == big {
            continue;
        }
        let v = sign * c / len;
        let n = (((v + SQRT1_2) / (2.0 * SQRT1_2)) * top).round().clamp(0.0, top) as u64;
        packed |= n << shift;
        shift += bits;
    }
    if wide {
        w.u32(packed as u32);
        w.u16((packed >> 32) as u16);
    } else {
        w.u32(packed as u32);
    }
}

/// A quaternion read back (`readQuat`).
pub fn read_quat(r: &mut Reader, wide: bool) -> Read<[f64; 4]> {
    let packed = if wide { u64::from(r.u32()?) | (u64::from(r.u16()?) << 32) } else { u64::from(r.u32()?) };
    Ok(unpack_quat(packed, wide))
}

fn unpack_quat(packed: u64, wide: bool) -> [f64; 4] {
    let bits = if wide { 15 } else { 10 };
    let top = ((1u64 << bits) - 2) as f64;
    let big = (packed & 3) as usize;
    let mut rest = packed >> 2;
    let mut out = [0.0; 4];
    let mut sum = 0.0;
    for (i, o) in out.iter_mut().enumerate() {
        if i == big {
            continue;
        }
        let n = rest & ((1 << bits) - 1);
        rest >>= bits;
        let v = (n as f64 / top) * 2.0 * SQRT1_2 - SQRT1_2;
        *o = v;
        sum += v * v;
    }
    out[big] = (1.0 - sum).max(0.0).sqrt();
    out
}

/// Quaternion `q` as a client decodes it (`writeQuat` then `readQuat`): what the server compares the next pose with.
pub fn quantized_quat(q: [f64; 4], wide: bool) -> [f64; 4] {
    let mut w = Writer::with_capacity(6);
    write_quat(&mut w, q, wide);
    read_quat(&mut Reader::new(&w.buf), wide).unwrap_or(q)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_length_beyond_the_frame_is_refused() {
        for n in [4, 1 << 20, u64::from(u32::MAX), u64::MAX - 9, u64::MAX] {
            let mut w = Writer::new();
            w.u8(7);
            w.varint(n);
            w.raw(&[1, 2, 3]);
            let mut r = Reader::new(&w.buf);
            r.u8().unwrap();
            assert!(r.clone().bytes().is_err() && r.clone().text().is_err() && r.clone().json().is_err() && r.clone().count(1).is_err(), "{n}");
            assert!(Reader::new(&w.buf).section().is_err(), "{n}");
        }
    }

    #[test]
    fn varints_round_trip() {
        let mut w = Writer::new();
        let values: [i64; 9] = [0, -1, 1, 63, -64, 64, 1 << 40, -(1 << 50), i64::MAX];
        for &v in &values {
            w.svarint(v);
            w.varint(v.unsigned_abs());
        }
        let mut r = Reader::new(&w.buf);
        for &v in &values {
            assert_eq!(r.svarint().unwrap(), v);
            assert_eq!(r.varint().unwrap(), v.unsigned_abs());
        }
        assert!(r.at_end());
        // (zigzag as the oracle's: 0, -1, 1, -2 → 0, 1, 2, 3)
        let mut w = Writer::new();
        for v in [0, -1, 1, -2] {
            w.svarint(v);
        }
        assert_eq!(w.buf, vec![0, 1, 2, 3]);
    }

    #[test]
    fn sections_skip_and_truncation_is_refused() {
        let mut w = Writer::new();
        w.section(7, |w| w.text("hello"));
        w.section(200, |w| w.raw(&[1, 2, 3]));
        let mut r = Reader::new(&w.buf);
        let (t, mut s) = r.section().unwrap();
        assert_eq!((t, s.text().unwrap().as_str()), (7, "hello"));
        let (t, s) = r.section().unwrap();
        assert_eq!((t, s.left()), (200, 3));
        assert!(r.at_end());
        let cut = &w.buf[..w.buf.len() - 1];
        let mut r = Reader::new(cut);
        r.section().unwrap();
        assert!(r.section().is_err());
        // (a forged count never allocates)
        let mut w = Writer::new();
        w.varint(1 << 40);
        assert!(Reader::new(&w.buf).count(1).is_err());
    }

    #[test]
    fn quaternions_within_their_coding() {
        let qs = [
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, -1.0],
            glam::DQuat::from_euler(glam::EulerRot::YXZ, 1.2, -0.4, 2.9).to_array(),
            glam::DQuat::from_axis_angle(glam::DVec3::new(1.0, 2.0, -0.5).normalize(), 3.0).to_array(),
        ];
        for q in qs {
            for (wide, most) in [(false, 0.0036), (true, 1.5e-4)] {
                let back = quantized_quat(q, wide);
                let d = (q[0] * back[0] + q[1] * back[1] + q[2] * back[2] + q[3] * back[3]).abs().min(1.0);
                let angle = 2.0 * d.acos();
                assert!(angle <= most, "{q:?} wide {wide}: {angle} rad");
            }
        }
        // (the identity exactly: a body at rest is not turned by its coding)
        assert_eq!(quantized_quat([0.0, 0.0, 0.0, 1.0], false), [0.0, 0.0, 0.0, 1.0]);
    }
}
