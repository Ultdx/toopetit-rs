use glam::DVec3;
use tp_audio::*;

fn pair() -> (Audio, Mixer) {
    offline(Config::default()).unwrap()
}
fn looping() -> Play {
    Play {
        looping: true,
        ..Play::default()
    }
}
fn constant(frame: Frame) -> Clip {
    Clip::stereo(48000, vec![frame; 16]).unwrap()
}
fn spatial(p: DVec3) -> Play {
    Play {
        emitter: Some(Emitter::new(p, 1.0, 16.0)),
        ..looping()
    }
}
fn render(m: &mut Mixer, n: usize) -> Vec<f32> {
    let mut out = vec![f32::NAN; 2 * n];
    m.render(&mut out);
    assert!(out.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
    out
}
fn close(a: f32, b: f32) {
    assert!((a - b).abs() < 2e-5, "{a} != {b}");
}

#[test]
fn stereo_balance_overwrites_output_and_finishes_at_the_last_frame() {
    let (mut a, mut m) = pair();
    let clip = Clip::stereo(48000, vec![[0.25, -0.5], [0.125, -0.25]]).unwrap();
    let id = a.play(&clip, Play::default()).unwrap();
    assert_eq!(render(&mut m, 1), [0.25, -0.5]);
    a.pan(id, -1.0).unwrap();
    assert_eq!(render(&mut m, 1), [0.125, 0.0]);
    assert!(!a.active(id));
    let mut odd = [1.0; 5];
    m.render(&mut odd);
    assert_eq!(odd, [0.0; 5]);
}

#[test]
fn listener_rotation_at_large_coordinates_and_silence_outside_range() {
    let (mut a, mut m) = pair();
    let origin = DVec3::splat(1e10);
    let mut listener = Listener {
        position: origin,
        ..Default::default()
    };
    a.listener(listener).unwrap();
    let id = a
        .play(&constant([0.6, 0.4]), spatial(origin + DVec3::X))
        .unwrap();
    assert_eq!(render(&mut m, 1), [0.0, 0.5]);
    listener.forward = DVec3::Z;
    a.listener(listener).unwrap();
    assert_eq!(render(&mut m, 1), [0.5, 0.0]);
    listener.position = origin - DVec3::X;
    a.listener(listener).unwrap();
    close(render(&mut m, 1)[0], 0.5 * 0.5 * 14.0 / 15.0);
    for range in [16.0, 1000.0] {
        a.emitter(
            id,
            Emitter::new(listener.position + DVec3::X * range, 1.0, 16.0),
        )
        .unwrap();
        assert_eq!(render(&mut m, 300), [0.0; 600]);
        assert_eq!(m.stats().virtualized, 1);
    }
    assert!(a.active(id));
}

#[test]
fn a_moving_listener_and_emitter_change_the_sample_clock_with_opposite_signs() {
    let clip = Clip::mono(48000, vec![0.0, 0.25, 0.5, 0.75]).unwrap();
    for (listener, source, expected) in [
        (0.0, 0.0, 0.25),
        (343.0, 0.0, 0.5),
        (0.0, 343.0, 0.125),
        (80.0, 80.0, 0.25),
    ] {
        let (mut a, mut m) = pair();
        a.listener(Listener {
            velocity: DVec3::X * listener,
            ..Default::default()
        })
        .unwrap();
        let mut emitter = Emitter::new(DVec3::X, 1.0, 10.0);
        emitter.velocity = DVec3::X * source;
        a.play(
            &clip,
            Play {
                emitter: Some(emitter),
                ..Play::default()
            },
        )
        .unwrap();
        close(render(&mut m, 2)[3], expected);
    }
}

#[test]
fn procedural_pitch_resampling_loop_and_delayed_start() {
    let (mut a, mut m) = pair();
    let clip = Clip::generate(24000, 3, |t| (t * 6000.0) as f32).unwrap();
    let id = a
        .play(
            &clip,
            Play {
                pan: 1.0,
                delay: 1.0 / 48000.0,
                ..looping()
            },
        )
        .unwrap();
    let out = render(&mut m, 8);
    assert_eq!(
        out.iter().copied().skip(1).step_by(2).collect::<Vec<_>>(),
        [0.0, 0.0, 0.125, 0.25, 0.375, 0.5, 0.25, 0.0]
    );
    a.pitch(id, 2.0).unwrap();
    assert_eq!(render(&mut m, 2), [0.0, 0.125, 0.0, 0.375]);
}

#[test]
fn queue_overload_is_explicit_and_never_steals_on_a_failed_enqueue() {
    let (mut a, mut m) = offline(Config {
        max_voices: 1,
        mix_voices: 1,
        command_capacity: 1,
        ..Default::default()
    })
    .unwrap();
    let clip = constant([0.5; 2]);
    let first = a.play(&clip, looping()).unwrap();
    let high = Play {
        priority: 200,
        ..looping()
    };
    assert!(matches!(a.play(&clip, high), Err(Error::QueueFull)));
    assert!(a.active(first));
    assert_eq!(render(&mut m, 1), [0.5; 2]);
    assert!(matches!(a.play(&clip, looping()), Err(Error::Capacity)));
    let second = a.play(&clip, high).unwrap();
    assert!(matches!(a.stop(first, 0.0), Err(Error::Stale)));
    assert!(matches!(a.stop(second, 0.0), Err(Error::QueueFull)));
    m.render(&mut []);
    assert!(a.active(second));
    a.stop(second, 0.0).unwrap();
    assert_eq!(render(&mut m, 1), [0.0; 2]);
    assert!(!a.active(second));
    let (mut other, _guard) = pair();
    assert!(matches!(other.gain(second, 1.0, 0.0), Err(Error::Stale)));
    drop(m);
    assert!(matches!(a.play(&clip, high), Err(Error::Closed)));
}

#[test]
fn lower_priority_playback_is_virtual_but_keeps_time() {
    let (mut a, mut m) = offline(Config {
        mix_voices: 1,
        ..Default::default()
    })
    .unwrap();
    let low = Clip::stereo(48000, (0..16).map(|i| [i as f32 / 16.0, 0.0]).collect()).unwrap();
    let id = a.play(&low, Play::default()).unwrap();
    let high = a
        .play(
            &constant([0.0, 0.25]),
            Play {
                priority: 220,
                ..looping()
            },
        )
        .unwrap();
    assert_eq!(render(&mut m, 4), [0.0, 0.25].repeat(4));
    assert_eq!(m.stats().virtualized, 1);
    a.pause(high, true).unwrap();
    assert_eq!(render(&mut m, 1), [0.25, 0.0]);
    a.pause(id, true).unwrap();
    assert_eq!(render(&mut m, 40), [0.0; 80]);
    a.pause(id, false).unwrap();
    assert_eq!(render(&mut m, 1), [0.3125, 0.0]);
    a.stop_all(0.0).unwrap();
    m.render(&mut []);
    assert_eq!(a.collect(), 2);
}

#[test]
fn exact_fades_across_buffers_pause_and_stop_while_paused() {
    let (mut a, mut m) = pair();
    let id = a
        .play(
            &constant([1.0; 2]),
            Play {
                fade_in: 4.0 / 48000.0,
                ..looping()
            },
        )
        .unwrap();
    assert_eq!(render(&mut m, 2), [0.25, 0.25, 0.5, 0.5]);
    a.pause_all(true).unwrap();
    assert_eq!(render(&mut m, 256), [0.0; 512]);
    a.pause_all(false).unwrap();
    assert_eq!(render(&mut m, 2), [0.75, 0.75, 1.0, 1.0]);
    a.gain(id, 0.5, 0.0).unwrap();
    a.stop(id, 2.0 / 48000.0).unwrap();
    assert_eq!(render(&mut m, 2), [0.25, 0.25, 0.0, 0.0]);
    assert!(!a.active(id));
    let id = a.play(&constant([1.0; 2]), looping()).unwrap();
    a.pause(id, true).unwrap();
    a.stop(id, 10.0).unwrap();
    m.render(&mut []);
    assert!(!a.active(id));
}

#[test]
fn duck_mute_master_and_a_stereo_linked_peak_limiter() {
    let (mut a, mut m) = pair();
    a.play(
        &constant([0.5, 0.0]),
        Play {
            bus: Bus::Music,
            ..looping()
        },
    )
    .unwrap();
    a.play(
        &constant([0.0, 0.25]),
        Play {
            bus: Bus::Voice,
            ..looping()
        },
    )
    .unwrap();
    a.duck(
        Bus::Music,
        Some(Duck {
            trigger: Bus::Voice,
            gain: 0.25,
            attack: 0.0,
            release: 0.0,
        }),
    )
    .unwrap();
    assert_eq!(render(&mut m, 1), [0.125, 0.25]);
    a.mute(Bus::Voice, true).unwrap();
    a.bus_gain(Bus::Music, 0.5, 0.0).unwrap();
    assert_eq!(render(&mut m, 1), [0.25, 0.0]);
    a.mute(Bus::Voice, false).unwrap();
    a.duck(Bus::Music, None).unwrap();
    a.master(8.0, 0.0).unwrap();
    a.bus_gain(Bus::Music, 1.0, 0.0).unwrap();
    assert_eq!(render(&mut m, 1), [1.0, 0.5]);
}

#[test]
fn ray_budget_rotates_and_ignores_non_spatial_and_distant_sources() {
    let (mut a, mut m) = pair();
    let clip = constant([0.5; 2]);
    let _ui = a.play(&clip, looping()).unwrap();
    a.play(&clip, spatial(DVec3::X * 20.0)).unwrap();
    let ids = (1..=4)
        .map(|i| a.play(&clip, spatial(DVec3::X * i as f64)).unwrap())
        .collect::<Vec<_>>();
    a.pause(ids[1], true).unwrap();
    let mut seen = Vec::new();
    for _ in 0..3 {
        let count = a
            .probe_occlusion(2, |id, p, q| {
                assert_eq!(p, DVec3::ZERO);
                assert!(q.x <= 4.0);
                seen.push(id);
                1.0
            })
            .unwrap();
        assert_eq!(count, 2);
    }
    assert_eq!(seen, [ids[0], ids[2], ids[3]].repeat(2));
    m.render(&mut []);
}

#[test]
fn occlusion_suppresses_high_frequencies_and_recovers() {
    let (mut a, mut m) = pair();
    let clip = Clip::mono(48000, vec![-0.5, 0.5]).unwrap();
    let id = a.play(&clip, spatial(DVec3::X)).unwrap();
    assert_eq!(render(&mut m, 1), [0.0, -0.5]);
    a.occlusion(id, 1.0).unwrap();
    render(&mut m, 1200);
    assert!(render(&mut m, 48).iter().all(|v| v.abs() < 0.015));
    a.occlusion(id, 0.0).unwrap();
    render(&mut m, 1200);
    assert_eq!(render(&mut m, 1), [0.0, 0.5]);
}

#[test]
fn the_room_has_a_decaying_tail_while_dry_audio_stops() {
    for send in [0.0, 1.0] {
        let (mut a, mut m) = pair();
        let id = a
            .play(
                &Clip::mono(48000, vec![1.0]).unwrap(),
                Play {
                    reverb: send,
                    ..Play::default()
                },
            )
            .unwrap();
        render(&mut m, 1);
        assert!(!a.active(id));
        let tail = render(&mut m, 2400);
        assert_eq!(tail.iter().any(|x| x.abs() > 1e-4), send > 0.0);
        render(&mut m, 96000);
        assert!(render(&mut m, 1024).iter().all(|v| v.abs() < 0.00001));
    }
}
