use std::io::Cursor;
use tp_audio::*;

fn wav(channels: u16, rate: u32, data: &[i16]) -> Vec<u8> {
    let mut buffer = Cursor::new(Vec::new());
    let mut writer = hound::WavWriter::new(
        &mut buffer,
        hound::WavSpec {
            channels,
            sample_rate: rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )
    .unwrap();
    for &s in data {
        writer.write_sample(s).unwrap();
    }
    writer.finalize().unwrap();
    buffer.into_inner()
}

#[test]
fn wav_mono_stereo_and_errors() {
    let data = wav(2, 24000, &[16384, -8192, -16384, 8192]);
    let clip = Clip::wav(&data).unwrap();
    assert_eq!(clip.sample_rate(), 24000);
    assert_eq!(clip.frames(), 2);
    assert!(!clip.is_mono());
    let (mut a, mut m) = offline(Config::default()).unwrap();
    a.play(&clip, Play::default()).unwrap();
    let mut out = [0.0; 8];
    m.render(&mut out);
    assert_eq!(out, [0.5, -0.25, 0.0, 0.0, -0.5, 0.25, -0.5, 0.25]);
    let clip = Clip::wav(&wav(1, 48000, &[16384, -32768])).unwrap();
    assert!(clip.is_mono());
    a.play(
        &clip,
        Play {
            pan: -1.0,
            ..Play::default()
        },
    )
    .unwrap();
    m.render(&mut out);
    assert_eq!(out, [0.5, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    assert!(Clip::wav(&data[..data.len() - 1]).is_err());
    assert!(Clip::wav(b"bad").is_err());
    assert!(Clip::wav(&wav(3, 48000, &[1, 2, 3])).is_err());
}

#[test]
fn small_streams_match_clip_resampling_through_many_refills() {
    let pcm = (0..257)
        .map(|i| (i * 127 - 13000) as i16)
        .collect::<Vec<_>>();
    for &(rate, pitch) in &[(24000, 1.0), (44100, 1.25), (48000, 1.0), (96000, 1.5)] {
        let data = wav(1, rate, &pcm);
        let mut reader = WavStream::new(Cursor::new(&data)).unwrap();
        let clip = Clip::wav(&data).unwrap();
        let (mut a, mut m) = offline(Config::default()).unwrap();
        let p = Play {
            pitch,
            pan: 1.0,
            ..Default::default()
        };
        a.play(&clip, p).unwrap();
        let mut expected = vec![0.0; 1056];
        m.render(&mut expected);
        let (id, w) = a.stream(rate, 1, 16, p).unwrap();
        let mut result = vec![0.0; 1056];
        let mut writer = Some(w);
        for chunk in result.chunks_mut(8) {
            if let Some(output) = &mut writer {
                let sent = reader.pump(output).unwrap();
                assert!(sent <= 16);
                if reader.finished() {
                    writer.take();
                }
            }
            m.render(chunk);
        }
        assert_eq!(m.stats().starved_frames, 0);
        assert!(writer.is_none());
        assert!(!a.active(id));
        for (i, (a, b)) in expected.iter().zip(&result).enumerate() {
            assert!(
                (a - b).abs() < 2e-6,
                "{rate} Hz, sample {i}: {a} versus {b}"
            );
        }
    }
}

#[test]
fn live_stream_is_bounded_and_recovers_from_an_underrun() {
    let (mut a, mut m) = offline(Config::default()).unwrap();
    let (id, mut w) = a.stream(48000, 2, 2, Play::default()).unwrap();
    let mut out = [1.0; 4];
    m.render(&mut out);
    assert_eq!(out, [0.0; 4]);
    assert_eq!(m.stats().starved_frames, 2);
    w.try_push([0.25, 0.0]).unwrap();
    w.try_push([0.0, 0.5]).unwrap();
    assert!(matches!(w.try_push([1.0; 2]), Err(Error::QueueFull)));
    m.render(&mut out);
    assert_eq!(out, [0.25, 0.0, 0.0, 0.5]);
    a.stop(id, 0.0).unwrap();
    m.render(&mut []);
    assert!(w.stopped());
    assert!(matches!(w.try_push([0.0; 2]), Err(Error::Closed)));
}

#[test]
fn virtual_stream_drains_and_looping_stream_is_rejected() {
    let (mut a, mut m) = offline(Config::default()).unwrap();
    assert!(
        a.stream(
            48000,
            2,
            8,
            Play {
                looping: true,
                ..Default::default()
            }
        )
        .is_err()
    );
    let (_id, mut w) = a.stream(48000, 2, 8, Play::default()).unwrap();
    for _ in 0..8 {
        w.try_push([1.0, 0.0]).unwrap();
    }
    a.mute(Bus::Effects, true).unwrap();
    let mut out = [1.0; 8];
    m.render(&mut out);
    assert_eq!(out, [0.0; 8]);
    assert_eq!(w.free(), 4);
    a.mute(Bus::Effects, false).unwrap();
    m.render(&mut out);
    assert_eq!(out, [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
}

#[test]
fn bad_parameters_cannot_poison_subsequent_audio() {
    let (mut a, mut m) = offline(Config::default()).unwrap();
    assert!(
        offline(Config {
            mix_voices: 0,
            ..Default::default()
        })
        .is_err()
    );
    assert!(Clip::mono(0, vec![1.0]).is_err());
    assert!(Clip::mono(48000, vec![f32::NAN]).is_err());
    assert!(Clip::stereo(48000, Vec::new()).is_err());
    assert!(
        a.listener(Listener {
            up: glam::DVec3::NEG_Z,
            ..Default::default()
        })
        .is_err()
    );
    let clip = Clip::mono(48000, vec![0.5; 2]).unwrap();
    assert!(
        a.play(
            &clip,
            Play {
                pitch: -1.0,
                ..Default::default()
            }
        )
        .is_err()
    );
    let id = a
        .play(
            &clip,
            Play {
                pan: 1.0,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(a.gain(id, f32::INFINITY, 1.0).is_err());
    assert!(a.pan(id, f32::NAN).is_err());
    assert!(
        a.emitter(id, Emitter::new(glam::DVec3::ZERO, 0.0, 0.0))
            .is_err()
    );
    let mut out = [0.0; 4];
    m.render(&mut out);
    assert_eq!(out, [0.0, 0.5, 0.0, 0.5]);
}

#[test]
fn single_producer_and_callback_exchange_real_buffers_without_losing_frames() {
    let (mut a, mut m) = offline(Config::default()).unwrap();
    let (id, mut writer) = a.stream(48000, 2, 13, Play::default()).unwrap();
    let clock = std::time::Instant::now();
    let thread = std::thread::spawn(move || {
        for i in 1..=1024 {
            while writer.free() == 0 {
                assert!(clock.elapsed().as_secs() < 10);
                std::thread::yield_now();
            }
            writer.try_push([i as f32 / 2048.0, 0.0]).unwrap();
        }
    });
    let mut next = 1;
    while a.active(id) {
        let mut block = [0.0; 32];
        m.render(&mut block);
        for sample in block.as_chunks::<2>().0 {
            if sample[0] != 0.0 {
                assert_eq!(sample[0], next as f32 / 2048.0);
                next += 1;
            }
        }
        assert!(clock.elapsed().as_secs() < 10);
        std::thread::yield_now();
    }
    thread.join().unwrap();
    assert_eq!(next, 1025);
}

#[test]
fn closing_the_output_also_releases_a_pending_stream_writer() {
    let (mut audio, mixer) = offline(Config::default()).unwrap();
    let (_, mut writer) = audio.stream(48000, 2, 2, Play::default()).unwrap();
    drop(mixer);
    assert!(writer.stopped());
    assert!(matches!(writer.try_push([0.0; 2]), Err(Error::Closed)));
}
