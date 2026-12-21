//! Isolated test binary. Count allocation *and* deallocation on the calling thread only.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use tp_audio::*;

struct Measured;

thread_local! { static OPS: Cell<usize> = const {Cell::new(0)}; }

#[global_allocator]
static MEASURED: Measured = Measured;

// SAFETY: all allocations and frees are delegated to the very same system
// allocator with their original pointer and layout. Counting uses static TLS.
unsafe impl GlobalAlloc for Measured {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        OPS.with(|n| n.set(n.get() + 1));
        // SAFETY: caller provides a valid allocation layout.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        OPS.with(|n| n.set(n.get() + 1));
        // SAFETY: caller returns the same pointer with its original layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn checked(m: &mut Mixer) {
    let mut block = [0.0; 512];
    OPS.with(|n| n.set(0));
    m.render(&mut block);
    let ops = OPS.with(Cell::get);
    assert_eq!(ops, 0);
}

#[test]
fn start_select_replace_end_and_stop_without_callback_heap_traffic() {
    let (mut a, mut m) = offline(Config {
        mix_voices: 8,
        max_voices: 48,
        ..Default::default()
    })
    .unwrap();
    for i in 0..48 {
        let clip = Clip::mono(48000, vec![0.125; 64]).unwrap();
        a.play(
            &clip,
            Play {
                looping: true,
                priority: i,
                ..Default::default()
            },
        )
        .unwrap();
    }
    checked(&mut m);
    let (id, mut w) = a
        .stream(
            48000,
            2,
            16,
            Play {
                priority: 250,
                ..Default::default()
            },
        )
        .unwrap();
    w.try_push([0.5, 0.5]).unwrap();
    drop(w);
    checked(&mut m);
    assert!(!a.active(id));
    a.stop_all(0.0).unwrap();
    checked(&mut m);
    assert_eq!(a.collect(), 47);
}
