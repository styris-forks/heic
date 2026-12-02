//! A decode checks its `Stop` all the way through, so a cancelled decode
//! returns soon after, rather than only between its steps.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use heic::{DecoderConfig, PixelLayout, RowSink, Stop, StopReason};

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

struct Sink(Vec<u8>);

impl RowSink for Sink {
    fn demand(&mut self, _y: u32, _height: u32, min_bytes: usize) -> &mut [u8] {
        self.0.resize(min_bytes, 0);
        &mut self.0
    }
}

/// The longest stretch of `path`'s decode of `file` without a poll, from its
/// start to its end, as a share of the whole decode.
fn longest_gap(file: &[u8], path: &str) -> f64 {
    let config = DecoderConfig::new();
    let polls = Polls {
        start: Instant::now(),
        at: Mutex::new(Vec::new()),
    };
    let request = || {
        config
            .decode_request(file)
            .with_output_layout(PixelLayout::Rgba8)
            .with_stop(&polls)
    };
    let mut buf = vec![0u8; 4096 * 4096 * 4];
    let ok = match path {
        "decode" => request().decode().is_ok(),
        "decode_into" => request().decode_into(&mut buf).is_ok(),
        "decode_rows" => request().decode_rows(&mut Sink(Vec::new())).is_ok(),
        _ => request().decode_yuv().is_ok(),
    };
    let total = polls.start.elapsed();
    assert!(ok, "{path} failed");
    let mut at = polls.at.into_inner().unwrap();
    at.insert(0, Duration::ZERO);
    at.push(total);
    let gap = at.windows(2).map(|w| w[1] - w[0]).max().unwrap();
    gap.as_secs_f64() / total.as_secs_f64()
}

/// No step of a 4096×4096 decode runs for more than a quarter of it without
/// checking the `Stop`, on any path, loop filters, rotation and conversion
/// included.
#[test]
fn every_step_checks_the_stop() {
    let mut failures = Vec::new();
    for (name, file) in [("upright", FRAME), ("rotated", ROTATED)] {
        for path in ["decode", "decode_into", "decode_rows", "decode_yuv"] {
            let gap = longest_gap(file, path);
            if gap > 0.25 {
                failures.push(format!(
                    "{name} through {path}: {:.0}% without a check",
                    gap * 100.0
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
