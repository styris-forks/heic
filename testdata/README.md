# Test Data

HEIC/HEIF test files for parser and decoder testing.

## Sources and Licenses

### `libheif-examples/`

Test files from the [libheif](https://github.com/strukturag/libheif) project.
Licensed under the MIT License (see `libheif-examples/COPYING`).

Includes HEVC-compressed images, uncompressed HEIF variants (RGB, YUV 4:2:0/4:2:2/4:4:4,
ABGR, 8/16-bit, tiled/untiled, various interleaving modes), and generic compressed
formats (zlib, brotli, deflate).

### `apple-hdr/`

HDR gain map sample from [apple-hdr-heic](https://github.com/johncf/apple-hdr-heic)
by John Charankattu. Licensed under the MIT License (see `apple-hdr/LICENSE`).

Contains an iPhone HDR photo with Apple `urn:com:apple:photo:2020:aux:hdrgainmap`
auxiliary image and XMP gain map metadata.

### `synthetic/`

Generated test images at various quality levels. No third-party license applies.

### `slices/`

`four.hevc` is a 256x256 intra still from ffmpeg's `testsrc2`, coded by x265 as four slices
(`-x265-params slices=4:keyint=1`, with WPP, which x265 needs for more than one). No
third-party license applies.

### `video/`

`flat_420.hevc`, `flat_422.hevc` and `flat_444.hevc` are four 128x128 frames of ffmpeg's
`color=c=0x406080` in each chroma format, coded by x265 as an I frame then three P frames
(`-x265-params keyint=4:bframes=0:ctu=64`), so their P frames are 64x64 blocks copied from the I
frame. No third-party license applies.

### `stop/`

`frame-4096.heic` is a 4096x4096 intra still of ffmpeg's `testsrc2`, coded by x265 with SAO
(`-x265-params keyint=1:sao=1:crf=48`), put in a HEIF of its own with the frame as one `hvc1`
item. `frame-4096-rotated.heic` is the same with an `irot` of 90 degrees. No third-party license
applies.
