//! Per-speaker clip buffer with a maximum-length cap (oldest audio is dropped first).

use std::collections::VecDeque;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct ClipBuffer {
    samples: VecDeque<i16>,
    max_samples: usize,
    last_packet: Option<Instant>,
}

impl ClipBuffer {
    #[must_use]
    pub fn new(max_samples: usize) -> Self {
        Self {
            samples: VecDeque::new(),
            max_samples: max_samples.max(1),
            last_packet: None,
        }
    }

    /// Append a voice packet received at `now`, keeping at most `max_samples` samples.
    pub fn push(&mut self, pcm: &[i16], now: Instant) {
        self.samples.extend(pcm.iter().copied());
        let excess = self.samples.len().saturating_sub(self.max_samples);
        if excess > 0 {
            self.samples.drain(..excess);
        }
        self.last_packet = Some(now);
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    #[must_use]
    pub const fn last_packet(&self) -> Option<Instant> {
        self.last_packet
    }

    /// Take everything buffered, leaving the buffer empty.
    pub fn take(&mut self) -> Vec<i16> {
        self.samples.drain(..).collect()
    }

    pub fn clear(&mut self) {
        self.samples.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caps_length_dropping_oldest() {
        let now = Instant::now();
        let mut buf = ClipBuffer::new(4);
        buf.push(&[1, 2, 3], now);
        buf.push(&[4, 5, 6], now);
        assert_eq!(buf.len(), 4);
        assert_eq!(buf.take(), vec![3, 4, 5, 6]);
        assert!(buf.is_empty());
        assert_eq!(buf.last_packet(), Some(now));
    }
}
