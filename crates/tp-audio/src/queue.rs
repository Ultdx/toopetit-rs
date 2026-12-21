//! Each queue has exactly one producer and one consumer. The callback never attempts to
//! read a slot while the other thread is writing it, or reuse one still being read.
//! This also bounds the command batch on a continuously busy producer.
use crossbeam_queue::ArrayQueue;
use std::sync::atomic::{AtomicUsize, Ordering};

pub(crate) struct Queue<T> {
    data: ArrayQueue<T>,
    published: AtomicUsize,
}

impl<T> Queue<T> {
    pub fn new(capacity: usize) -> Self {
        Self {
            data: ArrayQueue::new(capacity),
            published: AtomicUsize::new(0),
        }
    }
    pub fn len(&self) -> usize {
        self.published.load(Ordering::Acquire)
    }
    pub fn free(&self) -> usize {
        self.data.capacity() - self.len()
    }
    pub fn push(&self, value: T) -> Result<(), T> {
        if self.free() == 0 {
            return Err(value);
        }
        self.data.push(value)?;
        self.published.fetch_add(1, Ordering::Release);
        Ok(())
    }
    pub fn pop(&self) -> Option<T> {
        if self.len() == 0 {
            return None;
        }
        let value = self.data.pop()?;
        self.published.fetch_sub(1, Ordering::Release);
        Some(value)
    }
}
