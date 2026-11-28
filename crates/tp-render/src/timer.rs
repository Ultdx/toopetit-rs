//! Per-pass GPU timestamp profiling via `wgpu::Features::TIMESTAMP_QUERY` (`pass-timer.ts` parity).
//!
//! Uses a 3-slot non-blocking ring buffer so interactive rendering (`tp-app`) never stalls the
//! CPU/GPU pipeline with `device.poll(Wait)`, while headless benchmarks (`tp-bench gpu`) can
//! drain completed frames cleanly. Gracefully degrades to a zero-overhead no-op when
//! `TIMESTAMP_QUERY` is unavailable.

use std::sync::mpsc;

use rustc_hash::FxHashMap;

use crate::context::GpuContext;

/// Maximum timed passes recorded in a single frame (`2` timestamp slots per pass).
pub const MAX_TIMED_PASSES: u32 = 64;
/// Number of in-flight ring slots to overlap CPU encoding with GPU execution without stalls.
const RING_SLOTS: usize = 3;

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

enum SlotState {
    Idle,
    Recording,
    PendingMap,
    Mapping(mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>),
}

struct TimerSlot {
    query_set: wgpu::QuerySet,
    resolve_buf: wgpu::Buffer,
    read_buf: wgpu::Buffer,
    recorded: Vec<RecordedPass>,
    next_slot: u32,
    state: SlotState,
}

/// GPU pass timer with rolling exponential moving averages per pass name and zero-stall async ring.
pub struct PassTimer {
    enabled: bool,
    period_ns: f64,
    slots: Vec<TimerSlot>,
    active_slot: Option<usize>,
    averages: FxHashMap<String, f64>,
    pub last_frame: FrameTimings,
}

impl PassTimer {
    pub fn new(ctx: &GpuContext) -> Self {
        let enabled = ctx.caps.timestamp_query;
        let query_count = MAX_TIMED_PASSES * 2;
        let buf_bytes = (query_count as u64) * 8;
        let mut slots = Vec::new();
        if enabled {
            for i in 0..RING_SLOTS {
                let query_set = ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some(&format!("pass-timer-queries-{i}")),
                    ty: wgpu::QueryType::Timestamp,
                    count: query_count,
                });
                let resolve_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("pass-timer-resolve-{i}")),
                    size: buf_bytes,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let read_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("pass-timer-readback-{i}")),
                    size: buf_bytes,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                slots.push(TimerSlot {
                    query_set,
                    resolve_buf,
                    read_buf,
                    recorded: Vec::with_capacity(MAX_TIMED_PASSES as usize),
                    next_slot: 0,
                    state: SlotState::Idle,
                });
            }
        }
        Self {
            enabled,
            period_ns: ctx.caps.timestamp_period_ns as f64,
            slots,
            active_slot: None,
            averages: FxHashMap::default(),
            last_frame: FrameTimings::default(),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Poll completed readback slots without blocking, then pick a free slot for the new frame.
    pub fn begin_frame_async(&mut self, device: &wgpu::Device) {
        if !self.enabled {
            self.active_slot = None;
            return;
        }
        let _ = device.poll(wgpu::PollType::Poll);
        self.harvest_ready();

        self.active_slot = None;
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if matches!(slot.state, SlotState::Idle) {
                slot.recorded.clear();
                slot.next_slot = 0;
                slot.state = SlotState::Recording;
                self.active_slot = Some(idx);
                break;
            }
        }
    }

    /// Legacy entry point (selects a free slot without polling a device).
    pub fn begin_frame(&mut self) {
        if !self.enabled {
            self.active_slot = None;
            return;
        }
        self.harvest_ready();
        self.active_slot = None;
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if matches!(slot.state, SlotState::Idle) {
                slot.recorded.clear();
                slot.next_slot = 0;
                slot.state = SlotState::Recording;
                self.active_slot = Some(idx);
                break;
            }
        }
    }

    /// Allocate timestamp writes for a compute pass.
    pub fn compute_writes(
        &mut self,
        name: impl Into<String>,
    ) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let idx = self.active_slot?;
        let slot = &mut self.slots[idx];
        if slot.next_slot + 2 > MAX_TIMED_PASSES * 2 {
            return None;
        }
        let begin_slot = slot.next_slot;
        let end_slot = slot.next_slot + 1;
        slot.next_slot += 2;
        slot.recorded.push(RecordedPass {
            name: name.into(),
            begin_slot,
            end_slot,
        });
        Some(wgpu::ComputePassTimestampWrites {
            query_set: &slot.query_set,
            beginning_of_pass_write_index: Some(begin_slot),
            end_of_pass_write_index: Some(end_slot),
        })
    }

    /// Allocate timestamp writes for a render pass.
    pub fn render_writes(
        &mut self,
        name: impl Into<String>,
    ) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        let idx = self.active_slot?;
        let slot = &mut self.slots[idx];
        if slot.next_slot + 2 > MAX_TIMED_PASSES * 2 {
            return None;
        }
        let begin_slot = slot.next_slot;
        let end_slot = slot.next_slot + 1;
        slot.next_slot += 2;
        slot.recorded.push(RecordedPass {
            name: name.into(),
            begin_slot,
            end_slot,
        });
        Some(wgpu::RenderPassTimestampWrites {
            query_set: &slot.query_set,
            beginning_of_pass_write_index: Some(begin_slot),
            end_of_pass_write_index: Some(end_slot),
        })
    }

    /// Resolve timestamp queries into the active slot's readback buffer before submitting the encoder.
    pub fn resolve(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let Some(idx) = self.active_slot else {
            return;
        };
        let slot = &mut self.slots[idx];
        if slot.next_slot == 0 {
            slot.state = SlotState::Idle;
            self.active_slot = None;
            return;
        }
        let bytes = (slot.next_slot as u64) * 8;
        encoder.resolve_query_set(&slot.query_set, 0..slot.next_slot, &slot.resolve_buf, 0);
        encoder.copy_buffer_to_buffer(&slot.resolve_buf, 0, &slot.read_buf, 0, bytes);
        slot.state = SlotState::PendingMap;
    }

    /// Initiate non-blocking `map_async` on the submitted slot and harvest any completed older slots.
    /// Zero `device.poll(Wait)` stalls — ideal for interactive rendering (`tp-app`).
    pub fn finish_submit_async(&mut self, device: &wgpu::Device) -> &FrameTimings {
        if let Some(idx) = self.active_slot.take() {
            let slot = &mut self.slots[idx];
            if matches!(slot.state, SlotState::PendingMap) && slot.next_slot > 0 {
                let bytes = (slot.next_slot as u64) * 8;
                let (tx, rx) = mpsc::channel();
                slot.read_buf
                    .slice(0..bytes)
                    .map_async(wgpu::MapMode::Read, move |res| {
                        let _ = tx.send(res);
                    });
                slot.state = SlotState::Mapping(rx);
            } else {
                slot.state = SlotState::Idle;
            }
        }
        let _ = device.poll(wgpu::PollType::Poll);
        self.harvest_ready();
        &self.last_frame
    }

    /// Wait for the submitted slot synchronously (used by headless `tp-bench gpu` when exact
    /// per-frame GPU timings are requested).
    pub fn collect_sync(&mut self, ctx: &GpuContext) -> &FrameTimings {
        if !self.enabled {
            return &self.last_frame;
        }
        if let Some(idx) = self.active_slot.take() {
            let slot = &mut self.slots[idx];
            if matches!(slot.state, SlotState::PendingMap) && slot.next_slot > 0 {
                let bytes = (slot.next_slot as u64) * 8;
                let (tx, rx) = mpsc::channel();
                slot.read_buf
                    .slice(0..bytes)
                    .map_async(wgpu::MapMode::Read, move |res| {
                        let _ = tx.send(res);
                    });
                slot.state = SlotState::Mapping(rx);
            } else {
                slot.state = SlotState::Idle;
            }
        }
        let _ = ctx.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        self.harvest_ready();
        &self.last_frame
    }

    fn harvest_ready(&mut self) {
        for idx in 0..self.slots.len() {
            let ready_res = match &self.slots[idx].state {
                SlotState::Mapping(rx) => match rx.try_recv() {
                    Ok(res) => Some(res),
                    Err(mpsc::TryRecvError::Empty) => None,
                    Err(mpsc::TryRecvError::Disconnected) => Some(Err(wgpu::BufferAsyncError)),
                },
                _ => None,
            };
            let Some(res) = ready_res else {
                continue;
            };
            if res.is_ok() {
                let next_slot = self.slots[idx].next_slot;
                let bytes = (next_slot as u64) * 8;
                let raw = self.slots[idx]
                    .read_buf
                    .slice(0..bytes)
                    .get_mapped_range()
                    .to_vec();
                self.slots[idx].read_buf.unmap();
                self.consume_ticks(idx, &raw);
            } else {
                self.slots[idx].read_buf.unmap();
            }
            self.slots[idx].recorded.clear();
            self.slots[idx].next_slot = 0;
            self.slots[idx].state = SlotState::Idle;
        }
    }

    fn consume_ticks(&mut self, slot_idx: usize, raw: &[u8]) {
        let mut ticks = Vec::with_capacity(raw.len() / 8);
        for chunk in raw.chunks_exact(8) {
            ticks.push(u64::from_le_bytes(chunk.try_into().unwrap()));
        }

        let mut order: Vec<String> = Vec::new();
        let mut summed: FxHashMap<String, f64> = FxHashMap::default();
        let mut total_ms = 0.0f64;
        for rec in &self.slots[slot_idx].recorded {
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
    }
}
