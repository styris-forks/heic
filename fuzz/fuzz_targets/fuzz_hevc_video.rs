#![no_main]

// A raw HEVC stream through the stateful video decoder, which runs inter
// prediction and the decoded picture buffer that HEIC stills never reach.

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut decoder = heic::hevc::VideoDecoder::new(6);
    let _ = decoder.decode_annex_b(data);
    decoder.flush();
});
