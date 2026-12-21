//! Offline cost of one 256-frame stereo callback at 48 kHz. No device or files.
use glam::DVec3;
use std::hint::black_box;
use std::time::Instant;
use tp_audio::*;

fn run(clip: &Clip, voices: usize, budget: usize, spatial: bool, pass: u32) -> Result<()> {
    let (mut audio, mut mixer) = offline(Config {
        max_voices: voices,
        mix_voices: budget,
        ..Default::default()
    })?;
    for i in 0..voices {
        let angle = i as f64 * 2.4;
        let mut emitter = Emitter::new(
            DVec3::new(angle.cos() * 8.0, 1.0, angle.sin() * 8.0),
            2.0,
            25.0,
        );
        emitter.velocity = DVec3::new(angle.sin(), 0.0, angle.cos()) * 4.0;
        audio.play(
            clip,
            Play {
                emitter: spatial.then_some(emitter),
                pitch: 0.9 + (i % 11) as f32 * 0.02,
                gain: 0.005,
                priority: (i % 4) as u8,
                looping: true,
                ..Default::default()
            },
        )?;
    }
    const N: usize = 512;
    let mut time = [0u64; N];
    let mut out = [0.0; 512];
    let mut energy = 0.0;
    for _ in 0..80 {
        mixer.render(black_box(&mut out));
    }
    for (i, t) in time.iter_mut().enumerate() {
        let f = i as f64 * 0.005;
        audio.listener(Listener {
            position: DVec3::new(f, 0.0, 0.0),
            velocity: DVec3::X,
            forward: DVec3::new(f.sin(), 0.0, -f.cos()),
            ..Default::default()
        })?;
        let start = Instant::now();
        mixer.render(black_box(&mut out));
        *t = start.elapsed().as_nanos() as u64;
        energy += black_box(out[12]).abs();
    }
    assert!(energy > 0.0 && energy.is_finite());
    assert_eq!(mixer.stats().mixed, budget);
    time.sort_unstable();
    println!(
        "{pass},{voices},{budget},{},{:.3},{:.3},{:.3},{:.5}",
        if spatial { "3D" } else { "2D" },
        time[N / 2] as f64 / 1000.0,
        time[(95 * N).div_ceil(100) - 1] as f64 / 1000.0,
        time[N - 1] as f64 / 1000.0,
        energy
    );
    Ok(())
}

fn main() -> Result<()> {
    let clip = Clip::generate(44100, 4410, |t| {
        (t * std::f64::consts::TAU * 330.0).sin() as f32
    })?;
    println!("pass,voices,mixed,kind,p50_us,p95_us,max_us,checksum");
    for (voices, budget) in [(8, 8), (32, 32), (64, 64), (128, 32), (128, 128)] {
        for pass in 1..=2 {
            for spatial in [false, true] {
                run(&clip, voices, budget, spatial, pass)?;
            }
        }
    }
    Ok(())
}
