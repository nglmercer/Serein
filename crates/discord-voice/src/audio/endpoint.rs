//! Trusted native voice integration. The extension sandbox has no PCM access.
use super::{Frame, Gate};
use std::{
	sync::atomic::Ordering,
	time::{Duration, Instant},
};

/// Select once per call. A generated source never opens a physical input.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Input {
	Microphone,
	Generated,
}

/// A host-approved processor bound to one call. These methods run on the
/// audio worker, never in a CPAL callback. Do not block, retain unbounded
/// audio, or wait for external I/O. All frames are mono f32, 48 kHz, 20 ms.
pub trait VoiceEndpoint: Send + 'static {
	/// Discard all pending audio and filter history, including on rapid mute/unmute.
	fn reset(&mut self);
	/// Filter processed microphone audio or fill a silent generated frame.
	/// Return false to discard this block. Gain, sensitivity and mute still apply.
	fn outgoing(&mut self, frame: &mut Frame) -> bool;
	/// Observe call-only playout before the device queue. Excludes watched streams.
	fn incoming(&mut self, _frame: &Frame) {}
}

pub(super) struct Endpoint {
	processor: Box<dyn VoiceEndpoint>,
	generation: Option<(u64, u64, u64)>,
	next: Option<Instant>,
}

impl Endpoint {
	pub(super) fn new(processor: Box<dyn VoiceEndpoint>) -> Self {
		Self {
			processor,
			generation: None,
			next: None,
		}
	}

	fn epoch(gate: &Gate) -> (u64, u64, u64) {
		(
			gate.revision.load(Ordering::Acquire),
			gate.capture_generation.load(Ordering::Acquire),
			gate.playback_generation.load(Ordering::Acquire),
		)
	}

	pub(super) fn refresh(&mut self, gate: &Gate, reset: bool) {
		let epoch = Self::epoch(gate);
		if reset || self.generation != Some(epoch) {
			self.processor.reset();
			self.generation = Some(epoch);
			self.next = None;
		}
	}

	pub(super) fn generated(&mut self, now: Instant, gate: &Gate) -> Option<Frame> {
		if !gate.capture() || self.next.is_some_and(|next| next > now) {
			return None;
		}
		// Maintain cadence across scheduling jitter without catching up a stalled call in bursts.
		let period = Duration::from_millis(20);
		let next = self.next.unwrap_or(now) + period;
		self.next = Some(if next <= now { now + period } else { next });
		Some([0.; 960])
	}

	pub(super) fn outgoing(&mut self, frame: &mut Frame, gate: &Gate) -> bool {
		gate.capture()
			&& self.generation == Some(Self::epoch(gate))
			&& self.processor.outgoing(frame)
			&& gate.capture()
			&& self.generation == Some(Self::epoch(gate))
	}

	pub(super) fn incoming(&mut self, frame: &crate::PlaybackFrame, gate: &Gate) {
		if gate.playback()
			&& self.generation == Some(Self::epoch(gate))
			&& frame.presentation.is_none()
			&& !frame.mixed
			&& matches!(frame.lead, crate::presentation::Lead::Same)
		{
			self.processor.incoming(&frame.samples);
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use std::sync::{Arc, atomic::AtomicUsize};

	struct Probe(Arc<AtomicUsize>, usize);
	impl VoiceEndpoint for Probe {
		fn reset(&mut self) {
			self.1 = 0;
		}
		fn outgoing(&mut self, samples: &mut Frame) -> bool {
			self.1 += 1;
			samples.fill(self.1 as f32);
			true
		}
		fn incoming(&mut self, _: &Frame) {
			self.0.fetch_add(1, Ordering::Relaxed);
		}
	}

	#[test]
	fn source_is_paced_and_gates_discard_history() {
		let count = Arc::new(AtomicUsize::new(0));
		let mut endpoint = Endpoint::new(Box::new(Probe(count.clone(), 0)));
		let gate = Gate::default();
		let now = Instant::now();
		assert!(endpoint.generated(now, &gate).is_none());
		gate.ready.store(true, Ordering::Release);
		assert!(gate.acknowledge(1));
		endpoint.refresh(&gate, false);
		let mut frame = endpoint.generated(now, &gate).unwrap();
		assert!(endpoint.outgoing(&mut frame, &gate));
		assert!(
			endpoint
				.generated(now + Duration::from_millis(19), &gate)
				.is_none()
		);
		let late = now + Duration::from_secs(1);
		assert!(endpoint.generated(late, &gate).is_some());
		assert!(endpoint.generated(late, &gate).is_none());
		gate.capture_generation.fetch_add(2, Ordering::AcqRel);
		assert!(!endpoint.outgoing(&mut frame, &gate));
		endpoint.refresh(&gate, false);
		assert!(endpoint.outgoing(&mut frame, &gate));
		assert_eq!(frame[0], 1.);
		gate.muted.store(true, Ordering::Release);
		assert!(!endpoint.outgoing(&mut frame, &gate));
		let mut heard = crate::PlaybackFrame::from(frame);
		endpoint.incoming(&heard, &gate);
		heard.mixed = true;
		endpoint.incoming(&heard, &gate);
		heard.mixed = false;
		gate.deafened.store(true, Ordering::Release);
		endpoint.incoming(&heard, &gate);
		assert_eq!(count.load(Ordering::Relaxed), 1);
	}
}
