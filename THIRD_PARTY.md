# Third-party code and data

`toopetit-rs` is dual-licensed under MIT or Apache-2.0, at your option (`LICENSE-MIT`, `LICENSE-APACHE`). This file lists what came
from elsewhere, its license, and what that license asks for.

## The TypeScript engine it ports

`toopetit-rs` is a native port of **toopetit**, the TypeScript + WebGPU engine by the same author, under the same dual license. Most
of its algorithms and many of its WGSL shaders are transcribed from it, and the golden data in `crates/*/tests/data/` was dumped from
it by the scripts in `tools/oracle/`.

## Code transcribed into this repository

### fdlibm (Sun Microsystems)

- **Files**: `crates/tp-math/src/js.rs` (`js_sin`, `js_cos`: fdlibm 5.3's `s_sin.c`, `s_cos.c`, `k_sin.c`, `k_cos.c`,
  `e_rem_pio2.c`) and `crates/tp-math/src/js_math.rs` (`js_pow`: `e_pow.c`), as V8 keeps them, so that the port computes JavaScript's
  `Math` functions to the bit.
- **Origin**: fdlibm (http://www.netlib.org/fdlibm), through V8's `src/base/ieee754.cc`.
- **License**: the fdlibm notice, preserved in both files:

```
Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.

Developed at SunSoft, a Sun Microsystems, Inc. business.
Permission to use, copy, modify, and distribute this
software is freely granted, provided that this notice
is preserved.
```

- **Modifications**: translated from C to Rust.

### FreeBSD's `s_cbrt.c`

- **File**: `crates/tp-math/src/js_math.rs` (`js_cbrt`).
- **Origin**: FreeBSD's `lib/msun/src/s_cbrt.c`, as V8 12.4.254's `src/base/ieee754.cc` keeps it.
- **License**: its notice:

```
Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.

Developed at SunPro, a Sun Microsystems, Inc. business.
Permission to use, copy, modify, and distribute this
software is freely granted, provided that this notice
is preserved.

Optimized by Bruce D. Evans.
```

- **Modifications**: translated from C++ to Rust.

### V8

- **Files**: `crates/tp-math/src/js.rs` and `crates/tp-math/src/js_math.rs`: `js_pow` and `js_cbrt` follow V8 12.4.254's
  `src/base/ieee754.cc` line for line (V8 regrouped the last step of fdlibm's `pow`, which changes the last bit of ~5 % of results), and
  `js_sin`, `js_cos` follow the fdlibm code that file keeps.
- **Origin**: https://github.com/v8/v8, `src/base/ieee754.cc` ("The original source code covered by the above license above has been
  modified significantly by Google Inc. Copyright 2016 the V8 project authors. All rights reserved.").
- **License**: BSD-3-Clause:

```
Copyright 2006-2011, the V8 project authors. All rights reserved.
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above
      copyright notice, this list of conditions and the following
      disclaimer in the documentation and/or other materials provided
      with the distribution.
    * Neither the name of Google Inc. nor the names of its
      contributors may be used to endorse or promote products derived
      from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

- **Modifications**: translated from C++ to Rust.

### Khronos PBR Neutral

- **Files**: the `neutral` function of `shaders/post_default.wgsl` and `shaders/post_pixel.wgsl`.
- **Origin**: transcribed to WGSL from the reference implementation `PBR_Neutral/pbrNeutral.glsl` of
  https://github.com/KhronosGroup/ToneMapping.
- **Copyright**: 2024 The Khronos Group, Inc.
- **License**: Apache-2.0 (the same text as `LICENSE-APACHE`).
- **Modifications**:
  - translated from GLSL to WGSL;
  - the curve's toe weighted by a setting (`tonemap_toe`, off by default).

### Minimal AgX

- **Files**: the `agx` function of `shaders/post_default.wgsl` and `shaders/post_pixel.wgsl`.
- **Origin**: "Minimal AgX Implementation" by Benjamin Wrensch (https://iolite-engine.com/blog_posts/minimal_agx_implementation): the
  input and output matrices and the 6th-order polynomial of the sigmoid. Its values are derived from Troy Sobotka's AgX
  (https://github.com/sobotka/AgX).
- **License**: MIT:

```
MIT License

Copyright (c) 2024 Missing Deadlines (Benjamin Wrensch)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

- **Modifications**:
  - translated from GLSL to WGSL;
  - the default look only (no "Golden" or "Punchy");
  - followed by the engine's own sRGB encoding.

## Published algorithms, reimplemented here

The engine has its own implementation of these; they are cited for reference. Four are a formula whose constants (or construction)
are those of their publication:

- the `pcg3d` hash (Jarzynski and Olano, 2020), the shaders' `pcg3`;
- Oklab's matrices (Ottosson, 2020);
- interleaved gradient noise (Jimenez, 2014), the shaders' `ign`;
- the exact distance to a Voronoi cell's edges (Quilez).

The others:

- **Anti-aliasing and image**:
  - SMAA 1x (Jimenez et al., 2012), its area computed without a lookup texture;
  - FXAA (Lottes, 2009);
  - the bloom's dual Kawase downsampling (Bjørge, 2015);
  - TAA with a Catmull-Rom history and a Halton jitter;
  - the anisotropic Kuwahara filter (Kyprianidis et al., 2009), for the "painting" style.
- **Noise**: gradient noise (Perlin, 2002) and its analytic derivatives under quintic interpolation (Quilez).
- **Lighting**:
  - GGX, for highlights;
  - Henyey-Greenstein, for scattering toward the sun.
- **Physics**:
  - position-based fluids (Macklin and Müller, 2013);
  - Bekker's sinkage, for ruts and footprints;
  - Campbell's crush model, for vehicle crashes;
  - Manning's friction, for shallow water;
  - Bingham fluid, for lava.

## Test data

- **JavaScript's `Math` results**: `crates/tp-math/tests/data/*.bin` are the results of Node 22's (V8's) `Math` functions, written by
  `tools/oracle/dump_js_math.mjs` and `dump_trig.mjs`.
- **FBX, PNG and JPEG fixtures**: `crates/tp-scene/tests/data/models/fbx/` and `models/png/` are written by the TypeScript engine's own
  test generators (`tools/oracle/dump_fbx.mjs`); `models/jpeg/` is made by its `tests/jpeg-fixtures.py`, which uses Pillow. None comes
  from a third party.
- **Test models**: `human.vox.json.gz` and `statue.vox.json.gz` are made from the TypeScript engine's `humanoid.glb` and `statue.glb`,
  which its `tests/model-assets.mjs` generates.
- **Mixamo**: characters and animations from Mixamo are neither in the repository nor in its history. Adobe's terms forbid
  redistributing them as they are; each developer downloads their own. Golden data derived from them stays local
  (`crates/*/tests/data/local/`, ignored by git), and the tests that read it skip when it is missing.

## Dependencies

The Rust crates the workspace depends on (`wgpu`, `winit`, `egui`, `rapier3d`, `glam`, `rayon`, `naga` and others, listed with their
versions in `Cargo.lock`) are fetched from crates.io under their own licenses and are not vendored here.
