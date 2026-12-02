//! The video decoder's inter prediction, through x265 streams of a flat
//! colour in each chroma format, whose P frames only repeat their I frame.

use heic::hevc::VideoDecoder;

const STREAMS: [(&str, &[u8]); 3] = [
    ("4:2:0", include_bytes!("../testdata/video/flat_420.hevc")),
    ("4:2:2", include_bytes!("../testdata/video/flat_422.hevc")),
    ("4:4:4", include_bytes!("../testdata/video/flat_444.hevc")),
];

/// Every frame of each stream decodes, 64×64 blocks included, and the P
/// frames come out as their I frame.
#[test]
fn inter_frames_decode_in_every_chroma_format() {
    for (format, data) in STREAMS {
        let frames = VideoDecoder::new(6)
            .decode_annex_b(data)
            .unwrap_or_else(|e| panic!("{format}: {e}"));
        assert_eq!(frames.len(), 4, "{format}");
        for frame in &frames[1..] {
            assert!(
                frame.y_plane == frames[0].y_plane
                    && frame.cb_plane == frames[0].cb_plane
                    && frame.cr_plane == frames[0].cr_plane,
                "{format}: a P frame differs from the I frame"
            );
        }
    }
}
