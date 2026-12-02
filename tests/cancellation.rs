//! A decode checks its `Stop` all the way through, so a cancelled decode
//! returns soon after, rather than only between its steps.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use heic::{DecoderConfig, Stop, StopReason};

const FRAME: &[u8] = include_bytes!("../testdata/stop/frame-4096.heic");
const ROTATED: &[u8] = include_bytes!("../testdata/stop/frame-4096-rotated.heic");

/// A `Stop` that never stops, and notes when it was asked.
struct Polls {
    start: Instant,
    at: Mutex<Vec<Duration>>,
}

impl Stop for Polls {
    fn check(&self) -> Result<(), StopReason> {
        self.at.lock().unwrap().push(self.start.elapsed());
        Ok(())
    }
}

/// The longest stretch of decoding `file` to a frame without a poll, from
/// its start to its end, as a share of the whole decode.
fn longest_gap(file: &[u8]) -> f64 {
    let polls = Polls {
        start: Instant::now(),
        at: Mutex::new(Vec::new()),
    };
    let decoded = DecoderConfig::new()
        .decode_request(file)
        .with_stop(&polls)
        .decode_yuv();
    let total = polls.start.elapsed();
    assert!(decoded.is_ok(), "the decode failed");
    let mut at = polls.at.into_inner().unwrap();
    at.insert(0, Duration::ZERO);
    at.push(total);
    let gap = at.windows(2).map(|w| w[1] - w[0]).max().unwrap();
    gap.as_secs_f64() / total.as_secs_f64()
}

/// No step of decoding a 4096×4096 frame, loop filters and rotation
/// included, runs for more than a quarter of it without checking the
/// `Stop`. Converting the frame to RGB afterwards is one step, checked
/// before it starts, whose length depends only on the output's size.
#[test]
fn every_step_checks_the_stop() {
    for (name, file) in [("upright", FRAME), ("rotated", ROTATED)] {
        let gap = longest_gap(file);
        assert!(
            gap <= 0.25,
            "{name}: {:.0}% of the decode without a check",
            gap * 100.0
        );
    }
}
