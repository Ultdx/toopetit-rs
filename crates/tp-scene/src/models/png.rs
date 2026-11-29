//! PNG images of models (`models/png.ts`), ported verbatim: 8 bits per channel, grey, grey and alpha, RGB, RGBA or a palette (with
//! tRNS), not interlaced; decoded to RGBA (an RGB image's tRNS ignored, as the oracle's).

use std::io::Read;

use super::gltf::RgbaImage;
use crate::error::SceneError;

const SIGNATURE: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

pub fn decode_png(bytes: &[u8]) -> Result<RgbaImage, SceneError> {
    if bytes.len() < 8 || bytes[..8] != SIGNATURE {
        return Err(SceneError::validation("image: PNG or JPEG expected"));
    }
    let be = |o: usize| u32::from_be_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
    let (mut width, mut height, mut depth, mut kind, mut interlace) = (0usize, 0usize, 0u8, 0u8, 0u8);
    let (mut palette, mut alpha): (Option<&[u8]>, Option<&[u8]>) = (None, None);
    let mut idat: Vec<u8> = Vec::new();
    let mut at = 8;
    while at + 8 <= bytes.len() {
        let length = be(at) as usize;
        let name = &bytes[at + 4..at + 8];
        let data = &bytes[(at + 8).min(bytes.len())..(at + 8 + length).min(bytes.len())];
        match name {
            b"IHDR" if data.len() >= 13 => {
                width = be(at + 8) as usize;
                height = be(at + 12) as usize;
                depth = data[8];
                kind = data[9];
                interlace = data[12];
            }
            b"PLTE" => palette = Some(data),
            b"tRNS" => alpha = Some(data),
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => break,
            _ => {}
        }
        at += 12 + length;
    }
    if depth != 8 || interlace != 0 {
        return Err(SceneError::validation("PNG image: 8 bits per channel, not interlaced, expected"));
    }
    let channels = match kind {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        _ => 0,
    };
    if channels == 0 || (kind == 3 && palette.is_none()) {
        return Err(SceneError::validation("PNG image: colour type not supported"));
    }
    let mut raw = Vec::new();
    flate2::read::ZlibDecoder::new(&idat[..])
        .read_to_end(&mut raw)
        .map_err(|e| SceneError::validation(format!("PNG image: {e}")))?;
    let stride = width * channels;
    let mut pixels = vec![0u8; stride * height];
    // Unfiltered row by row (none, sub, up, average, Paeth).
    for y in 0..height {
        let f = raw.get(y * (stride + 1)).copied().unwrap_or(0);
        let src = y * (stride + 1) + 1;
        let row = y * stride;
        for x in 0..stride {
            let a = if x >= channels { pixels[row + x - channels] as i32 } else { 0 };
            let b = if y > 0 { pixels[row - stride + x] as i32 } else { 0 };
            let c = if x >= channels && y > 0 { pixels[row - stride + x - channels] as i32 } else { 0 };
            let v = raw.get(src + x).copied().unwrap_or(0) as i32;
            let p = match f {
                1 => a,
                2 => b,
                3 => (a + b) >> 1,
                4 => {
                    let e = a + b - c;
                    let (pa, pb, pc) = ((e - a).abs(), (e - b).abs(), (e - c).abs());
                    if pa <= pb && pa <= pc {
                        a
                    } else if pb <= pc {
                        b
                    } else {
                        c
                    }
                }
                _ => 0,
            };
            pixels[row + x] = ((v + p) & 255) as u8;
        }
    }
    let mut data = vec![0u8; width * height * 4];
    for i in 0..width * height {
        let s = i * channels;
        let o = i * 4;
        match kind {
            6 => data[o..o + 4].copy_from_slice(&pixels[s..s + 4]),
            2 => {
                data[o..o + 3].copy_from_slice(&pixels[s..s + 3]);
                data[o + 3] = 255;
            }
            3 => {
                let k = pixels[s] as usize;
                let pal = palette.unwrap_or_default();
                for c in 0..3 {
                    data[o + c] = pal.get(3 * k + c).copied().unwrap_or(0);
                }
                data[o + 3] = alpha.and_then(|a| a.get(k).copied()).unwrap_or(255);
            }
            _ => {
                data[o] = pixels[s];
                data[o + 1] = pixels[s];
                data[o + 2] = pixels[s];
                data[o + 3] = if kind == 4 { pixels[s + 1] } else { 255 };
            }
        }
    }
    Ok(RgbaImage { width, height, data })
}
