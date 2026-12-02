//! Decodes running at once, from many threads or inside a caller's own rayon
//! pool, give the same bytes as one at a time, can't deadlock, and leave
//! nothing wrong behind when one of them panics.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::mpsc;
use std::time::Duration;

use heic::{DecoderConfig, Limits, PixelLayout, Stop, StopReason};

const FILES: [&[u8]; 3] = [
    include_bytes!("../testdata/libheif-examples/example.heic"),
    include_bytes!("../testdata/features/grid.heic"),
    include_bytes!("../testdata/apple-hdr/hdr-sample.heic"),
];

/// Every way of decoding `file`, under `limits`.
fn decode_all(file: &[u8], limits: &Limits) -> Vec<u8> {
    let config = DecoderConfig::new();
    let request = || {
        config
            .decode_request(file)
            .with_output_layout(PixelLayout::Rgba8)
            .with_limits(limits)
    };
    let mut out = request().decode().unwrap().data;
    let mut into = vec![0u8; out.len()];
    request().decode_into(&mut into).unwrap();
    out.extend(into);
    out.extend(
        request()
            .decode_yuv()
            .unwrap()
            .y_plane
            .iter()
            .map(|&s| s as u8),
    );
    out
}

/// What each file decodes to on its own.
fn expected() -> Vec<Vec<u8>> {
    FILES
        .iter()
        .map(|f| decode_all(f, &Limits::default()))
        .collect()
}

/// Runs `f` on a thread of its own and fails if it takes over two minutes,
/// so a deadlock fails the test instead of hanging it.
fn within_two_minutes(f: impl FnOnce() + Send + 'static) {
    let (done, finished) = mpsc::channel();
    std::thread::spawn(move || {
        f();
        done.send(()).unwrap();
    });
    finished
        .recv_timeout(Duration::from_secs(120))
        .expect("the decodes didn't finish in two minutes");
}

/// Sixteen threads decoding the same files at once, each under a memory
/// limit that fits one decode, get the bytes each file decodes to alone.
/// Each decode has a budget of its own, so they don't use up each other's.
#[test]
fn decodes_on_many_threads_match_one_at_a_time() {
    let expected = expected();
    within_two_minutes(move || {
        let mut limits = Limits::default();
        limits.max_memory_bytes = Some(64 << 20);
        std::thread::scope(|s| {
            for _ in 0..16 {
                s.spawn(|| {
                    for _ in 0..3 {
                        for (file, expected) in FILES.iter().zip(&expected) {
                            assert!(decode_all(file, &limits) == *expected);
                        }
                    }
                });
            }
        });
    });
}

/// Decodes started from inside a caller's rayon pool, even a pool of one
/// thread, run their tiles on that pool without deadlocking, and get the
/// same bytes.
#[cfg(feature = "parallel")]
#[test]
fn decodes_inside_a_callers_pool_finish() {
    use rayon::prelude::*;
    let expected = expected();
    within_two_minutes(move || {
        for threads in [1, 2, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let decoded: Vec<Vec<u8>> = pool.install(|| {
                (0..12)
                    .into_par_iter()
                    .map(|i| decode_all(FILES[i % 3], &Limits::default()))
                    .collect()
            });
            for (i, d) in decoded.iter().enumerate() {
                assert!(*d == expected[i % 3], "{threads} threads, decode {i}");
            }
        }
    });
}

/// A `Stop` that panics on its `n`th check.
struct PanicAfter(AtomicU32);

impl Stop for PanicAfter {
    fn check(&self) -> Result<(), StopReason> {
        if self.0.fetch_sub(1, Relaxed) == 0 {
            panic!("the caller's Stop panicked");
        }
        Ok(())
    }
}

/// A decode whose `Stop` panics partway through, possibly on one of the
/// pool's threads while other tiles decode, passes the panic to its caller,
/// and leaves nothing behind that breaks the decodes after it.
#[test]
fn a_panic_mid_decode_leaves_later_decodes_alone() {
    let expected = expected();
    within_two_minutes(move || {
        let grid = FILES[1];
        for n in [0, 10, 30, 45, 60] {
            let stop = PanicAfter(AtomicU32::new(n));
            let caught = std::panic::catch_unwind(|| {
                DecoderConfig::new()
                    .decode_request(grid)
                    .with_stop(&stop)
                    .decode()
            });
            assert!(caught.is_err(), "a Stop panicking on check {n} didn't");
            for (file, expected) in FILES.iter().zip(&expected) {
                assert!(decode_all(file, &Limits::default()) == *expected);
            }
        }
    });
}

/// The types a caller shares between threads, or sends to another, can be.
#[test]
fn shared_types_are_send_and_sync() {
    fn both<T: Send + Sync>() {}
    both::<DecoderConfig>();
    both::<Limits>();
    both::<heic::ImageInfo>();
    both::<heic::DecodeOutput>();
    both::<heic::DecodedFrame>();
    both::<heic::HeicError>();
    both::<heic::DecodeRequest<'static>>();
    both::<heic::hevc::VideoDecoder>();
}
