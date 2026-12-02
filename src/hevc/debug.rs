//! The CABAC tracker, a debugging aid that records where each CTU starts
//! and where suspiciously large coefficients appear. It only runs when
//! `DEBUG_TRACE` is set in `ctu.rs`.

extern crate alloc;

/// CABAC state tracker for debugging
/// Tracks byte position progression to detect desync
#[cfg(feature = "std")]
#[derive(Default)]
pub struct CabacTracker {
    /// Byte positions at each CTU start
    ctu_positions: alloc::vec::Vec<(u32, usize)>,
    /// Number of large coefficients detected (indicates desync)
    large_coeff_count: u32,
    /// First byte position where large coefficients appeared
    first_large_coeff_byte: Option<usize>,
}

#[cfg(feature = "std")]
impl CabacTracker {
    /// Create a new tracker
    pub fn new() -> Self {
        Self::default()
    }

    /// Record CTU start position
    pub fn record_ctu_start(&mut self, ctu_idx: u32, byte_pos: usize) {
        self.ctu_positions.push((ctu_idx, byte_pos));
    }

    /// Record a large coefficient (indicates potential desync)
    pub fn record_large_coeff(&mut self, byte_pos: usize) {
        self.large_coeff_count += 1;
        if self.first_large_coeff_byte.is_none() {
            self.first_large_coeff_byte = Some(byte_pos);
        }
    }

    /// Print summary of tracking data
    #[cfg(feature = "std")]
    pub fn print_summary(&self) {
        if !self.ctu_positions.is_empty() {
            eprintln!("CABAC Tracker Summary:");
            eprintln!("  CTUs tracked: {}", self.ctu_positions.len());
            if let Some((last_ctu, last_pos)) = self.ctu_positions.last() {
                eprintln!("  Last CTU: {} at byte {}", last_ctu, last_pos);
            }
            eprintln!("  Large coeffs: {}", self.large_coeff_count);
            if let Some(pos) = self.first_large_coeff_byte {
                eprintln!("  First large coeff at byte: {}", pos);
                // Find which CTU this corresponds to
                for (ctu_idx, ctu_pos) in self.ctu_positions.iter().rev() {
                    if *ctu_pos <= pos {
                        eprintln!("  (in or after CTU {})", ctu_idx);
                        break;
                    }
                }
            }
        }
    }
}

/// Global tracker instance
#[cfg(feature = "std")]
static TRACKER: std::sync::Mutex<Option<CabacTracker>> = std::sync::Mutex::new(None);

/// Initialize global tracker, only when `DEBUG_TRACE` will print it, so
/// decodes never wait on its lock
#[cfg(feature = "std")]
pub fn init_tracker() {
    if super::ctu::DEBUG_TRACE {
        *TRACKER.lock().unwrap() = Some(CabacTracker::new());
    }
}

/// Record CTU start in global tracker
#[cfg(feature = "std")]
pub fn track_ctu_start(ctu_idx: u32, byte_pos: usize) {
    if super::ctu::DEBUG_TRACE
        && let Some(tracker) = TRACKER.lock().unwrap().as_mut()
    {
        tracker.record_ctu_start(ctu_idx, byte_pos);
    }
}

/// Record large coefficient in global tracker
#[cfg(feature = "std")]
pub fn track_large_coeff(byte_pos: usize) {
    if super::ctu::DEBUG_TRACE
        && let Some(tracker) = TRACKER.lock().unwrap().as_mut()
    {
        tracker.record_large_coeff(byte_pos);
    }
}

/// Print tracker summary
#[cfg(feature = "std")]
pub fn print_tracker_summary() {
    if let Some(tracker) = TRACKER.lock().unwrap().as_ref() {
        tracker.print_summary();
    }
}

/// No-op stubs for no_std
#[cfg(not(feature = "std"))]
pub fn init_tracker() {}
/// No-op stub for no_std
#[cfg(not(feature = "std"))]
pub fn track_ctu_start(_ctu_idx: u32, _byte_pos: usize) {}
/// No-op stub for no_std
#[cfg(not(feature = "std"))]
pub fn track_large_coeff(_byte_pos: usize) {}
/// No-op stub for no_std
#[cfg(not(feature = "std"))]
pub fn print_tracker_summary() {}

#[cfg(test)]
mod tests {
    use super::*;

    /// Decoding leaves the tracker and the syntax element counter alone, so
    /// tiles decoded at once don't contend for them.
    #[cfg(feature = "std")]
    #[test]
    fn decoding_leaves_the_debug_state_alone() {
        use core::sync::atomic::Ordering::Relaxed;
        let example: &[u8] = include_bytes!("../../testdata/libheif-examples/example.heic");
        let counted = super::super::ctu::SE_COUNTER.load(Relaxed);
        drop(
            crate::DecoderConfig::new()
                .decode(example, crate::PixelLayout::Rgb8)
                .unwrap(),
        );
        assert_eq!(super::super::ctu::SE_COUNTER.load(Relaxed), counted);
        assert!(TRACKER.lock().unwrap().is_none(), "the tracker was started");
    }
}
