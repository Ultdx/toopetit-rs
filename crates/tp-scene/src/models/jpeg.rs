//! JPEG images of models (`models/jpeg.ts`, the textures of Mixamo characters), ported verbatim: Huffman sequential and progressive
//! (SOF0, SOF1, SOF2), 8 bits, one component (grey) or three (YCbCr, or RGB by the Adobe marker or the components' ids), any sampling
//! factors, restart intervals; the inverse DCT in doubles over the oracle's basis (its 64 numbers as V8 computes them), the chroma
//! interpolated (libjpeg's triangle filter). Refused: arithmetic coding, lossless, 12 bits, CMYK.

use super::gltf::{RgbaImage, js_round};
use crate::error::SceneError;

/// The natural (row-major) index of the k-th coefficient in zigzag order.
const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56,
    57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// The inverse DCT's basis, `IDCT[8 x + u] = C(u) cos((2 x + 1) u π / 16) / 2`, as V8's `Math.cos` computes it (its bits).
const IDCT_BITS: [u64; 64] = [
    0x3fd6a09e667f3bcd, 0x3fdf6297cff75cb0, 0x3fdd906bcf328d46, 0x3fda9b66290ea1a3, 0x3fd6a09e667f3bcd, 0x3fd1c73b39ae68c9, 0x3fc87de2a6aea964,
    0x3fb8f8b83c69a60d, 0x3fd6a09e667f3bcd, 0x3fda9b66290ea1a3, 0x3fc87de2a6aea964, 0xbfb8f8b83c69a608, 0xbfd6a09e667f3bcc, 0xbfdf6297cff75cb0,
    0xbfdd906bcf328d47, 0xbfd1c73b39ae68c8, 0x3fd6a09e667f3bcd, 0x3fd1c73b39ae68c9, 0xbfc87de2a6aea962, 0xbfdf6297cff75cb0, 0xbfd6a09e667f3bce,
    0x3fb8f8b83c69a60c, 0x3fdd906bcf328d44, 0x3fda9b66290ea1a6, 0x3fd6a09e667f3bcd, 0x3fb8f8b83c69a60d, 0xbfdd906bcf328d46, 0xbfd1c73b39ae68c8,
    0x3fd6a09e667f3bcb, 0x3fda9b66290ea1a6, 0xbfc87de2a6aea965, 0xbfdf6297cff75cb2, 0x3fd6a09e667f3bcd, 0xbfb8f8b83c69a608, 0xbfdd906bcf328d47,
    0x3fd1c73b39ae68c5, 0x3fd6a09e667f3bce, 0xbfda9b66290ea1a2, 0xbfc87de2a6aea971, 0x3fdf6297cff75cb0, 0x3fd6a09e667f3bcd, 0xbfd1c73b39ae68c6,
    0xbfc87de2a6aea96d, 0x3fdf6297cff75cb0, 0xbfd6a09e667f3bc5, 0xbfb8f8b83c69a602, 0x3fdd906bcf328d46, 0xbfda9b66290ea1a1, 0x3fd6a09e667f3bcd,
    0xbfda9b66290ea1a4, 0x3fc87de2a6aea967, 0x3fb8f8b83c69a61d, 0xbfd6a09e667f3bc9, 0x3fdf6297cff75cb2, 0xbfdd906bcf328d43, 0x3fd1c73b39ae68c2,
    0x3fd6a09e667f3bcd, 0xbfdf6297cff75cb0, 0x3fdd906bcf328d44, 0xbfda9b66290ea1a2, 0x3fd6a09e667f3bc4, 0xbfd1c73b39ae68c2, 0x3fc87de2a6aea95f,
    0xbfb8f8b83c69a616,
];

#[derive(Clone)]
struct Huffman {
    /// Codes of up to 9 bits: (length << 8 | symbol) by their next 9 bits (0: longer).
    look: Vec<u16>,
    maxcode: [i32; 18],
    mincode: [i32; 17],
    valptr: [i32; 17],
    symbols: Vec<u8>,
}

fn huffman(counts: &[u8], symbols: &[u8]) -> Huffman {
    let mut look = vec![0u16; 512];
    let (mut maxcode, mut mincode, mut valptr) = ([-1i32; 18], [0i32; 17], [0i32; 17]);
    let (mut code, mut k) = (0i32, 0usize);
    for l in 1..=16usize {
        valptr[l] = k as i32;
        mincode[l] = code;
        for _ in 0..counts[l - 1] {
            if l <= 9 {
                let (j0, e) = (code << (9 - l), (code + 1) << (9 - l));
                for j in j0..e {
                    look[j as usize] = ((l as u16) << 8) | symbols.get(k).copied().unwrap_or(0) as u16;
                }
            }
            k += 1;
            code += 1;
        }
        maxcode[l] = if counts[l - 1] != 0 { code - 1 } else { -1 };
        code <<= 1;
    }
    maxcode[17] = 0x7fffffff;
    Huffman { look, maxcode, mincode, valptr, symbols: symbols.to_vec() }
}

struct Component {
    id: u8,
    h: usize,
    v: usize,
    tq: usize,
    bw: usize,
    bh: usize,
    pw: usize,
    ph: usize,
    coefs: Vec<i16>,
    pred: i32,
    dc: Option<usize>,
    ac: Option<usize>,
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u32,
    bits: u32,
    eobrun: i32,
}

impl Reader<'_> {
    fn fill(&mut self) {
        while self.bits <= 24 {
            let mut b = 0u32;
            if self.pos < self.data.len() {
                b = self.data[self.pos] as u32;
                if b == 0xff {
                    if self.data.get(self.pos + 1).copied() == Some(0) {
                        self.pos += 2;
                    } else {
                        b = 0;
                    }
                } else {
                    self.pos += 1;
                }
            }
            self.buf = (self.buf << 8) | b;
            self.bits += 8;
        }
    }

    fn bit(&mut self) -> i32 {
        if self.bits == 0 {
            self.fill();
        }
        self.bits -= 1;
        ((self.buf >> self.bits) & 1) as i32
    }

    fn receive(&mut self, n: u32) -> i32 {
        if n == 0 {
            return 0;
        }
        if self.bits < n {
            self.fill();
        }
        self.bits -= n;
        ((self.buf >> self.bits) & ((1u32 << n) - 1)) as i32
    }

    fn decode(&mut self, t: &Huffman) -> Result<i32, SceneError> {
        if self.bits < 16 {
            self.fill();
        }
        let mut code = ((self.buf >> (self.bits - 9)) & 511) as i32;
        let e = t.look[code as usize];
        if e != 0 {
            self.bits -= (e >> 8) as u32;
            return Ok((e & 255) as i32);
        }
        for l in 10..=16u32 {
            code = (code << 1) | ((self.buf >> (self.bits - l)) & 1) as i32;
            if code <= t.maxcode[l as usize] {
                self.bits -= l;
                return Ok(t.symbols.get((t.valptr[l as usize] + code - t.mincode[l as usize]) as usize).copied().unwrap_or(0) as i32);
            }
        }
        Err(SceneError::validation("JPEG: invalid Huffman code"))
    }
}

#[inline]
fn extend(v: i32, n: i32) -> i32 {
    if n != 0 && v < 1 << (n - 1) { v - (1 << n) + 1 } else { v }
}

/// A JPEG image decoded to RGBA.
pub fn decode_jpeg(data: &[u8]) -> Result<RgbaImage, SceneError> {
    if data.len() < 2 || data[0] != 0xff || data[1] != 0xd8 {
        return Err(SceneError::validation("image: JPEG expected"));
    }
    let mut quant: Vec<Option<[u16; 64]>> = vec![None; 16];
    let (mut dc_tables, mut ac_tables): (Vec<Option<Huffman>>, Vec<Option<Huffman>>) = (vec![None; 16], vec![None; 16]);
    let (mut width, mut height, mut progressive, mut restart, mut adobe) = (0usize, 0usize, false, 0usize, -1i32);
    let (mut hmax, mut vmax, mut mcus_x, mut mcus_y) = (1usize, 1usize, 0usize, 0usize);
    let mut comps: Vec<Component> = Vec::new();
    let mut r = Reader { data, pos: 0, buf: 0, bits: 0, eobrun: 0 };
    let mut p = 2usize;
    loop {
        if p + 4 > data.len() {
            break;
        }
        if data[p] != 0xff {
            p += 1;
            continue;
        }
        let m = data[p + 1];
        if m == 0xff {
            p += 1;
            continue;
        }
        p += 2;
        if m == 0xd8 || m == 0x01 || (0xd0..=0xd7).contains(&m) {
            continue;
        }
        if m == 0xd9 {
            break;
        }
        let length = ((data[p] as usize) << 8) | data[p + 1] as usize;
        let seg = &data[(p + 2).min(data.len())..(p + length).min(data.len())];
        if m == 0xdb {
            let mut q = 0;
            while q < seg.len() {
                let (wide, id) = (seg[q] >> 4, (seg[q] & 15) as usize);
                let mut t = [0u16; 64];
                for k in 0..64 {
                    t[ZIGZAG[k]] = if wide != 0 {
                        ((seg.get(q + 1 + 2 * k).copied().unwrap_or(0) as u16) << 8) | seg.get(q + 2 + 2 * k).copied().unwrap_or(0) as u16
                    } else {
                        seg.get(q + 1 + k).copied().unwrap_or(0) as u16
                    };
                }
                quant[id] = Some(t);
                q += 1 + if wide != 0 { 128 } else { 64 };
            }
        } else if m == 0xc4 {
            let mut q = 0;
            while q + 17 <= seg.len() {
                let (cls, id) = (seg[q] >> 4, (seg[q] & 15) as usize);
                let counts = &seg[q + 1..q + 17];
                let n: usize = counts.iter().map(|&c| c as usize).sum();
                let t = huffman(counts, &seg[q + 17..(q + 17 + n).min(seg.len())]);
                if cls != 0 {
                    ac_tables[id] = Some(t);
                } else {
                    dc_tables[id] = Some(t);
                }
                q += 17 + n;
            }
        } else if m == 0xc0 || m == 0xc1 || m == 0xc2 {
            if seg[0] != 8 {
                return Err(SceneError::validation(format!("JPEG: precision of {} bits not supported (8 bits)", seg[0])));
            }
            progressive = m == 0xc2;
            height = ((seg[1] as usize) << 8) | seg[2] as usize;
            width = ((seg[3] as usize) << 8) | seg[4] as usize;
            if width == 0 || height == 0 {
                return Err(SceneError::validation("JPEG: dimensions missing"));
            }
            comps.clear();
            for k in 0..seg[5] as usize {
                let q = 6 + 3 * k;
                let h = (seg[q + 1] >> 4) as usize;
                let v = (seg[q + 1] & 15) as usize;
                comps.push(Component {
                    id: seg[q],
                    h: if h == 0 { 1 } else { h },
                    v: if v == 0 { 1 } else { v },
                    tq: seg[q + 2] as usize,
                    bw: 0,
                    bh: 0,
                    pw: 0,
                    ph: 0,
                    coefs: Vec::new(),
                    pred: 0,
                    dc: None,
                    ac: None,
                });
            }
            if comps.len() != 1 && comps.len() != 3 {
                return Err(SceneError::validation(format!("JPEG: {} components (CMYK) not supported: save as RGB", comps.len())));
            }
            hmax = comps.iter().map(|c| c.h).max().unwrap_or(1);
            vmax = comps.iter().map(|c| c.v).max().unwrap_or(1);
            mcus_x = width.div_ceil(8 * hmax);
            mcus_y = height.div_ceil(8 * vmax);
            for c in &mut comps {
                c.bw = ((width * c.h) as f64 / hmax as f64).ceil() as usize;
                c.bw = c.bw.div_ceil(8);
                c.bh = ((height * c.v) as f64 / vmax as f64).ceil() as usize;
                c.bh = c.bh.div_ceil(8);
                c.pw = mcus_x * c.h;
                c.ph = mcus_y * c.v;
                c.coefs = vec![0i16; c.pw * c.ph * 64];
            }
        } else if m == 0xc3 || ((0xc5..=0xcf).contains(&m) && m != 0xc8 && m != 0xcc) {
            return Err(SceneError::validation(if matches!(m, 0xc3 | 0xc7 | 0xcb | 0xcf) {
                "JPEG: lossless not supported"
            } else {
                "JPEG: arithmetic coding not supported"
            }));
        } else if m == 0xdd {
            restart = ((seg[0] as usize) << 8) | seg[1] as usize;
        } else if m == 0xee && seg.len() >= 12 && &seg[..5] == b"Adobe" {
            adobe = seg[11] as i32;
        } else if m == 0xda {
            if comps.is_empty() {
                return Err(SceneError::validation("JPEG: a scan before the image's header"));
            }
            let mut list: Vec<usize> = Vec::new();
            for k in 0..seg[0] as usize {
                let c = comps.iter().position(|x| x.id == seg[1 + 2 * k]).ok_or_else(|| SceneError::validation("JPEG: unknown component in a scan"))?;
                let (d, a) = ((seg[2 + 2 * k] >> 4) as usize, (seg[2 + 2 * k] & 15) as usize);
                if dc_tables[d].is_some() {
                    comps[c].dc = Some(d);
                }
                if ac_tables[a].is_some() {
                    comps[c].ac = Some(a);
                }
                list.push(c);
            }
            let q = 1 + 2 * seg[0] as usize;
            let (ss, se, ah, al) = (seg[q] as usize, seg[q + 1] as usize, (seg[q + 2] >> 4) as i32, (seg[q + 2] & 15) as i32);
            for &c in &list {
                let c = &comps[c];
                if (ss == 0 && ah == 0 && c.dc.is_none()) || (se > 0 && (!progressive || ss > 0) && c.ac.is_none()) {
                    return Err(SceneError::validation("JPEG: Huffman table missing"));
                }
            }
            r.pos = p + length;
            scan(&mut r, &mut comps, &list, &dc_tables, &ac_tables, progressive, restart, mcus_x, mcus_y, ss, se, ah, al)?;
            p = r.pos;
            continue;
        }
        p += length;
    }
    if comps.is_empty() {
        return Err(SceneError::validation("JPEG: image missing"));
    }
    let idct: [f64; 64] = IDCT_BITS.map(f64::from_bits);
    // ---- Dequantised, inverse DCT into planes, then to RGBA ----
    let mut planes: Vec<(Vec<u8>, usize)> = Vec::new();
    for c in &comps {
        let q = quant.get(c.tq).copied().flatten().ok_or_else(|| SceneError::validation("JPEG: quantisation table missing"))?;
        let stride = c.pw * 8;
        let mut plane = vec![0u8; stride * c.ph * 8];
        let mut tmp = [0.0f64; 64];
        for b in 0..c.pw * c.ph {
            let o = b * 64;
            let (row, col) = (b / c.pw, b % c.pw);
            for y in 0..8 {
                for x in 0..8 {
                    let mut s = 0.0;
                    for u in 0..8 {
                        let f = c.coefs[o + 8 * y + u];
                        if f != 0 {
                            s += idct[8 * x + u] * f as f64 * q[8 * y + u] as f64;
                        }
                    }
                    tmp[8 * y + x] = s;
                }
            }
            for x in 0..8 {
                for y in 0..8 {
                    let mut s = 0.0;
                    for v in 0..8 {
                        s += idct[8 * y + v] * tmp[8 * v + x];
                    }
                    let value = js_round(s + 128.0);
                    plane[(row * 8 + y) * stride + col * 8 + x] = value.clamp(0.0, 255.0) as u8;
                }
            }
        }
        let (sx, sy) = (c.h as f64 / hmax as f64, c.v as f64 / vmax as f64);
        if sx == 1.0 && sy == 1.0 {
            planes.push((plane, stride));
            continue;
        }
        // A subsampled component to the image's size, its samples interpolated (libjpeg's triangle filter, edges repeated).
        let (cw, ch) = ((width as f64 * sx).ceil() as usize, (height as f64 * sy).ceil() as usize);
        let mut full = vec![0u8; width * height];
        let (mut x0, mut x1, mut wx) = (vec![0usize; width], vec![0usize; width], vec![0.0f32; width]);
        for x in 0..width {
            let f = ((cw - 1) as f64).min(0f64.max((x as f64 + 0.5) * sx - 0.5));
            x0[x] = f as usize;
            x1[x] = (cw - 1).min(x0[x] + 1);
            wx[x] = (f - x0[x] as f64) as f32;
        }
        for y in 0..height {
            let f = ((ch - 1) as f64).min(0f64.max((y as f64 + 0.5) * sy - 0.5));
            let y0 = f as usize;
            let wy = f - y0 as f64;
            let (r0, r1) = (y0 * stride, (ch - 1).min(y0 + 1) * stride);
            for x in 0..width {
                let w = wx[x] as f64;
                let a = plane[r0 + x0[x]] as f64 + (plane[r0 + x1[x]] as f64 - plane[r0 + x0[x]] as f64) * w;
                let b = plane[r1 + x0[x]] as f64 + (plane[r1 + x1[x]] as f64 - plane[r1 + x0[x]] as f64) * w;
                full[y * width + x] = js_round(a + (b - a) * wy) as u8;
            }
        }
        planes.push((full, width));
    }
    let mut out = vec![0u8; width * height * 4];
    let rgb = comps.len() == 3 && (adobe == 0 || (adobe < 0 && comps[0].id == 82 && comps[1].id == 71 && comps[2].id == 66));
    let grey = comps.len() == 1;
    let pa = &planes[0];
    let pb = planes.get(1).unwrap_or(pa);
    let pc = planes.get(2).unwrap_or(pa);
    let clamp = |v: f64| v.clamp(0.0, 255.0) as u8;
    for y in 0..height {
        let (ra, rb, rc) = (y * pa.1, y * pb.1, y * pc.1);
        for x in 0..width {
            let i = 4 * (y * width + x);
            let (a, b1, c1) = (pa.0[ra + x], pb.0[rb + x], pc.0[rc + x]);
            if grey {
                out[i] = a;
                out[i + 1] = a;
                out[i + 2] = a;
            } else if rgb {
                out[i] = a;
                out[i + 1] = b1;
                out[i + 2] = c1;
            } else {
                let (a, cb, cr) = (a as f64, b1 as f64 - 128.0, c1 as f64 - 128.0);
                out[i] = clamp(js_round(a + 1.402 * cr));
                out[i + 1] = clamp(js_round(a - 0.344136 * cb - 0.714136 * cr));
                out[i + 2] = clamp(js_round(a + 1.772 * cb));
            }
            out[i + 3] = 255;
        }
    }
    Ok(RgbaImage { width, height, data: out })
}

/// A scan from `r.pos`: its MCUs (interleaved) or its component's blocks, restart markers between intervals; leaves `r.pos` at the
/// marker that ends it.
#[allow(clippy::too_many_arguments)]
fn scan(
    r: &mut Reader,
    comps: &mut [Component],
    list: &[usize],
    dc_tables: &[Option<Huffman>],
    ac_tables: &[Option<Huffman>],
    progressive: bool,
    restart: usize,
    mcus_x: usize,
    mcus_y: usize,
    ss: usize,
    se: usize,
    ah: i32,
    al: i32,
) -> Result<(), SceneError> {
    r.buf = 0;
    r.bits = 0;
    r.eobrun = 0;
    for &c in list {
        comps[c].pred = 0;
    }
    let single = list.len() == 1;
    let total = if single { comps[list[0]].bw * comps[list[0]].bh } else { mcus_x * mcus_y };
    let data = r.data;
    for n in 0..total {
        if restart != 0 && n != 0 && n % restart == 0 {
            // (byte aligned again: the marker RSTn skipped, predictions and runs reset)
            r.buf = 0;
            r.bits = 0;
            r.eobrun = 0;
            while r.pos + 1 < data.len() && !(data[r.pos] == 0xff && (0xd0..=0xd7).contains(&data[r.pos + 1])) {
                r.pos += 1;
            }
            r.pos += 2;
            for &c in list {
                comps[c].pred = 0;
            }
        }
        if single {
            let ci = list[0];
            let (row, col) = (n / comps[ci].bw, n % comps[ci].bw);
            let o = (row * comps[ci].pw + col) * 64;
            block(r, &mut comps[ci], o, dc_tables, ac_tables, progressive, ss, se, ah, al)?;
        } else {
            let (my, mx) = (n / mcus_x, n % mcus_x);
            for &ci in list {
                let (h, v, pw) = (comps[ci].h, comps[ci].v, comps[ci].pw);
                for by in 0..v {
                    for bx in 0..h {
                        let o = ((my * v + by) * pw + mx * h + bx) * 64;
                        block(r, &mut comps[ci], o, dc_tables, ac_tables, progressive, ss, se, ah, al)?;
                    }
                }
            }
        }
    }
    // (the end of the scan: the next marker)
    while r.pos + 1 < data.len() && !(data[r.pos] == 0xff && data[r.pos + 1] != 0 && !(0xd0..=0xd7).contains(&data[r.pos + 1])) {
        r.pos += 1;
    }
    Ok(())
}

/// One block of a scan (o: its first coefficient).
#[allow(clippy::too_many_arguments)]
fn block(
    r: &mut Reader,
    c: &mut Component,
    o: usize,
    dc_tables: &[Option<Huffman>],
    ac_tables: &[Option<Huffman>],
    progressive: bool,
    ss: usize,
    se: usize,
    ah: i32,
    al: i32,
) -> Result<(), SceneError> {
    let dc = c.dc.and_then(|k| dc_tables[k].as_ref());
    let ac = c.ac.and_then(|k| ac_tables[k].as_ref());
    let missing = || SceneError::validation("JPEG: Huffman table missing");
    let coefs = &mut c.coefs;
    if !progressive {
        let t = r.decode(dc.ok_or_else(missing)?)?;
        if t != 0 {
            let v = r.receive(t as u32);
            c.pred += extend(v, t);
        }
        coefs[o] = c.pred as i16;
        let ac = ac.ok_or_else(missing)?;
        let mut k = 1usize;
        while k < 64 {
            let rs = r.decode(ac)?;
            let (s, rr) = (rs & 15, rs >> 4);
            if s == 0 {
                if rr < 15 {
                    break;
                }
                k += 16;
                continue;
            }
            k += rr as usize;
            if k > 63 {
                break;
            }
            let v = r.receive(s as u32);
            coefs[o + ZIGZAG[k]] = extend(v, s) as i16;
            k += 1;
        }
    } else if ss == 0 {
        // DC: first pass, or a refinement bit
        if ah == 0 {
            let t = r.decode(dc.ok_or_else(missing)?)?;
            if t != 0 {
                let v = r.receive(t as u32);
                c.pred += extend(v, t);
            }
            coefs[o] = (c.pred * (1 << al)) as i16;
        } else if r.bit() != 0 {
            coefs[o] = (coefs[o] as i32 | (1 << al)) as i16;
        }
    } else if ah == 0 {
        // AC, first pass
        if r.eobrun > 0 {
            r.eobrun -= 1;
            return Ok(());
        }
        let ac = ac.ok_or_else(missing)?;
        let mut k = ss;
        while k <= se {
            let rs = r.decode(ac)?;
            let (s, rr) = (rs & 15, rs >> 4);
            if s == 0 {
                if rr < 15 {
                    r.eobrun = (1 << rr) - 1 + r.receive(rr as u32);
                    break;
                }
                k += 16;
                continue;
            }
            k += rr as usize;
            if k > 63 {
                break;
            }
            let v = r.receive(s as u32);
            coefs[o + ZIGZAG[k]] = (extend(v, s) * (1 << al)) as i16;
            k += 1;
        }
    } else {
        // AC, refinement (as libjpeg's decode_mcu_AC_refine)
        let (p1, m1) = (1i32 << al, -1i32 << al);
        let mut k = ss;
        if r.eobrun == 0 {
            let ac = ac.ok_or_else(missing)?;
            while k <= se {
                let rs = r.decode(ac)?;
                let mut rr = rs >> 4;
                let mut s = rs & 15;
                if s != 0 {
                    s = if r.bit() != 0 { p1 } else { m1 };
                } else if rr != 15 {
                    r.eobrun = (1 << rr) + r.receive(rr as u32);
                    break;
                }
                loop {
                    let z = o + ZIGZAG[k];
                    if coefs[z] != 0 {
                        if r.bit() != 0 && (coefs[z] as i32 & p1) == 0 {
                            let v = coefs[z] as i32;
                            coefs[z] = (v + if v >= 0 { p1 } else { m1 }) as i16;
                        }
                    } else {
                        rr -= 1;
                        if rr < 0 {
                            break;
                        }
                    }
                    k += 1;
                    if k > se {
                        break;
                    }
                }
                if s != 0 && k <= 63 {
                    coefs[o + ZIGZAG[k]] = s as i16;
                }
                k += 1;
            }
        }
        if r.eobrun > 0 {
            while k <= se {
                let z = o + ZIGZAG[k];
                if coefs[z] != 0 && r.bit() != 0 && (coefs[z] as i32 & p1) == 0 {
                    let v = coefs[z] as i32;
                    coefs[z] = (v + if v >= 0 { p1 } else { m1 }) as i16;
                }
                k += 1;
            }
            r.eobrun -= 1;
        }
    }
    Ok(())
}
