#![no_main]

// Every public way of decoding a file, under tight limits: the first byte
// picks the path, the layout and whether orientation is applied, and the
// rest is the file. None of them may panic, whatever the file says.

use heic::{DecoderConfig, Limits, PixelLayout, RowSink};
use libfuzzer_sys::fuzz_target;

struct Sink(Vec<u8>);

impl RowSink for Sink {
    fn demand(&mut self, _y: u32, _height: u32, min_bytes: usize) -> &mut [u8] {
        self.0.resize(min_bytes, 0);
        &mut self.0
    }
}

fuzz_target!(|input: &[u8]| {
    let Some((&flags, data)) = input.split_first() else {
        return;
    };
    let mut limits = Limits::default();
    limits.max_width = Some(4096);
    limits.max_height = Some(4096);
    limits.max_pixels = Some(4_000_000);
    limits.max_memory_bytes = Some(64 * 1024 * 1024);
    let layout = [
        PixelLayout::Rgb8,
        PixelLayout::Rgba8,
        PixelLayout::Bgr8,
        PixelLayout::Bgra8,
    ][usize::from(flags >> 6)];
    let config = DecoderConfig::new();
    let request = || {
        config
            .decode_request(data)
            .with_output_layout(layout)
            .with_limits(&limits)
            .with_apply_orientation(flags & 0x10 == 0)
    };
    match flags & 0x7 {
        0 => drop(request().decode()),
        1 => {
            let size = heic::ImageInfo::from_bytes(data)
                .ok()
                .and_then(|info| info.output_buffer_size(layout))
                .filter(|&size| size <= 64 * 1024 * 1024)
                .unwrap_or(0);
            let mut buf = vec![0u8; size];
            drop(request().decode_into(&mut buf));
        }
        2 => drop(request().decode_rows(&mut Sink(Vec::new()))),
        3 => drop(request().decode_yuv()),
        4 => {
            drop(config.decode_gain_map(data));
            drop(config.decode_depth(data));
        }
        5 => {
            drop(config.decode_thumbnail(data, layout));
            drop(config.decode_mattes(data));
        }
        6 => {
            if let Ok(aux) = config.auxiliary_images(data) {
                for a in aux.iter().take(4) {
                    drop(config.decode_auxiliary(data, a.item_id, layout));
                }
            }
        }
        _ => {
            drop(config.extract_exif(data));
            drop(config.extract_xmp(data));
            drop(config.extract_icc(data));
        }
    }
});
