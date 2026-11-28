//! Per-pass GPU timestamp profiling via `wgpu::Features::TIMESTAMP_QUERY` (`pass-timer.ts` parity).
//!
//! Gracefully degrades to a zero-overhead no-op when `TIMESTAMP_QUERY` is unavailable.

use rustc_hash::FxHashMap;

use crate::context::GpuContext;

/// Maximum timed passes recorded in a single frame (`2` timestamp slots per pass).
pub const MAX_TIMED_PASSES: u32 = 64;

/// Single pass timing measurement in milliseconds.
#[derive(Debug, Clone)]
pub struct PassTiming {
    pub name: String,
    pub last_ms: f64,
    pub avg_ms: f64,
}

/// Aggregated per-frame GPU timing snapshot.
#[derive(Debug, Clone, Default)]
pub struct FrameTimings {
    pub total_gpu_ms: f64,
    pub passes: Vec<PassTiming>,
}

struct RecordedPass {
    name: String,
    begin_slot: u32,
    end_slot: u32,
}

/// GPU pass timer with rolling exponential moving averages per pass name.
pub struct PassTimer {
    enabled: bool,
    period_ns: f64,
    query_set: Option<wgpu::QuerySet>,
    resolve_buf: Option<wgpu::Buffer>,
    read_buf: Option<wgpu::Buffer>,
    recorded: Vec<RecordedPass>,
    next_slot: u32,
    averages: FxHashMap<String, f64>,
    pub last_frame: FrameTimings,
}

impl PassTimer {
    pub fn new(ctx: &GpuContext) -> Self {
        let enabled = ctx.caps.timestamp_query;
        let query_count = MAX_TIMED_PASSES * 2;
        let buf_bytes = (query_count as u64) * 8;
        let (query_set, resolve_buf, read_buf) = if enabled {
            let qs = ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("pass-timer-queries"),
                ty: wgpu::QueryType::Timestamp,
                count: query_count,
            });
            let rb = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pass-timer-resolve"),
                size: buf_bytes,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let rd = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pass-timer-readback"),
                size: buf_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (Some(qs), Some(rb), Some(rd))
        } else {
            (None, None, None)
        };
        Self {
            enabled,
            period_ns: ctx.caps.timestamp_period_ns as f64,
            query_set,
            resolve_buf,
            read_buf,
            recorded: Vec::with_capacity(MAX_TIMED_PASSES as usize),
            next_slot: 0,
            averages: FxHashMap::default(),
            last_frame: FrameTimings::default(),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Reset per-frame pass slots at the start of command encoding.
    pub fn begin_frame(&mut self) {
        self.recorded.clear();
        self.next_slot = 0;
    }

    /// Allocate timestamp writes for a compute pass.
    pub fn compute_writes(
        &mut self,
        name: impl Into<String>,
    ) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        if !self.enabled || self.next_slot + 2 > MAX_TIMED_PASSES * 2 {
            return None;
        }
        let begin_slot = self.next_slot;
        let end_slot = self.next_slot + 1;
        self.next_slot += 2;
        self.recorded.push(RecordedPass {
            name: name.into(),
            begin_slot,
            end_slot,
        });
        let qs = self.query_set.as_ref()?;
        Some(wgpu::ComputePassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(begin_slot),
            end_of_pass_write_index: Some(end_slot),
        })
    }

    /// Allocate timestamp writes for a render pass.
    pub fn render_writes(
        &mut self,
        name: impl Into<String>,
    ) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        if !self.enabled || self.next_slot + 2 > MAX_TIMED_PASSES * 2 {
            return None;
        }
        let begin_slot = self.next_slot;
        let end_slot = self.next_slot + 1;
        self.next_slot += 2;
        self.recorded.push(RecordedPass {
            name: name.into(),
            begin_slot,
            end_slot,
        });
        let qs = self.query_set.as_ref()?;
        Some(wgpu::RenderPassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(begin_slot),
            end_of_pass_write_index: Some(end_slot),
        })
    }

    /// Resolve timestamp queries into the readback buffer before submitting the encoder.
    pub fn resolve(&self, encoder: &mut wgpu::CommandEncoder) {
        if !self.enabled || self.next_slot == 0 {
            return;
        }
        if let (Some(qs), Some(rb), Some(rd)) = (&self.query_set, &self.resolve_buf, &self.read_buf)
        {
            let bytes = (self.next_slot as u64) * 8;
            encoder.resolve_query_set(qs, 0..self.next_slot, rb, 0);
            encoder.copy_buffer_to_buffer(rb, 0, rd, 0, bytes);
        }
    }

    /// Read back resolved timestamps synchronously (ideal for `tp-bench gpu` and F3 telemetry).
    pub fn collect_sync(&mut self, ctx: &GpuContext) -> &FrameTimings {
        if !self.enabled || self.next_slot == 0 {
            self.last_frame = FrameTimings::default();
            return &self.last_frame;
        }
        let Some(ref rd) = self.read_buf else {
            return &self.last_frame;
        };
        let bytes = (self.next_slot as u64) * 8;
        let Ok(raw) = ctx.map_and_read(rd, bytes) else {
            return &self.last_frame;
        };
        let mut ticks = Vec::with_capacity(self.next_slot as usize);
        for chunk in raw.chunks_exact(8) {
            ticks.push(u64::from_le_bytes(chunk.try_into().unwrap()));
        }

        // Accumulate passes with the same label within one frame.
        let mut order: Vec<String> = Vec::new();
        let mut summed: FxHashMap<String, f64> = FxHashMap::default();
        let mut total_ms = 0.0f64;
        for rec in &self.recorded {
            let t0 = ticks.get(rec.begin_slot as usize).copied().unwrap_or(0);
            let t1 = ticks.get(rec.end_slot as usize).copied().unwrap_or(t0);
            let dt_ms = (t1.saturating_sub(t0) as f64) * self.period_ns * 1e-6;
            total_ms += dt_ms;
            if !summed.contains_key(&rec.name) {
                order.push(rec.name.clone());
            }
            *summed.entry(rec.name.clone()).or_insert(0.0) += dt_ms;
        }

        let mut passes = Vec::with_capacity(order.len());
        for name in order {
            let last_ms = summed[&name];
            let avg = self
                .averages
                .entry(name.clone())
                .and_modify(|v| *v = *v * 0.9 + last_ms * 0.1)
                .or_insert(last_ms);
            passes.push(PassTiming {
                name,
                last_ms,
                avg_ms: *avg,
            });
        }

        self.last_frame = FrameTimings {
            total_gpu_ms: total_ms,
            passes,
        };
        &self.last_frame
    }
}
