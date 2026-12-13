//! A graphics card without memory left is told as such, not by the name of the first buffer it left out.

use tp_render::GpuContext;

#[test]
fn a_buffer_that_could_not_be_made_is_told_for_want_of_memory() {
    let Ok(ctx) = GpuContext::new_headless() else { return eprintln!("no adapter: skipped") };
    let device = ctx.device.clone();
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    // (over the size the card takes: not made, as one it has no memory for)
    let size = (device.limits().max_buffer_size + 4) & !3;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor { label: Some("too-large"), size, usage: wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    assert!(pollster::block_on(scope.pop()).is_some(), "a buffer of {size} bytes made");
    let met = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ctx.queue.write_buffer(&buffer, 0, &[0; 16]);
        ctx.queue.submit([]);
    }));
    let said = met.expect_err("written to all the same");
    let said = said.downcast_ref::<String>().cloned().unwrap_or_default();
    println!("{said}");
    assert!(said.contains("for want of memory") && said.contains("too-large"), "{said}");
}
