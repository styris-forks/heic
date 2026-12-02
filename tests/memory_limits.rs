//! `Limits` hold every frame, tile and buffer a decode allocates, at the size
//! it really has rather than the size the file declares.
//!
//! Crafted files are built here from the real frame in `example.heic`, and a
//! counting allocator checks what each decode really allocated at its peak.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard};

use heic::heif::{self, HevcDecoderConfig, ItemType};
use heic::{DecoderConfig, HeicError, Limits, PixelLayout, Unstoppable};

// ---------------------------------------------------------------------------
// Allocation tracking
// ---------------------------------------------------------------------------

struct Counting;

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static TOTAL: AtomicUsize = AtomicUsize::new(0);

fn grew(size: usize) {
    let now = CURRENT.fetch_add(size, Relaxed) + size;
    PEAK.fetch_max(now, Relaxed);
    TOTAL.fetch_add(size, Relaxed);
}

// SAFETY: forwards every call to `System` unchanged and only counts sizes.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            grew(layout.size());
        }
        p
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            grew(layout.size());
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) };
        CURRENT.fetch_sub(layout.size(), Relaxed);
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, layout, new_size) };
        if !q.is_null() {
            CURRENT.fetch_sub(layout.size(), Relaxed);
            grew(new_size);
        }
        q
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

/// Tests that measure memory run one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// What `f` returned, and what it allocated at its peak above what was
/// already live.
fn measure<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let base = CURRENT.load(Relaxed);
    PEAK.store(base, Relaxed);
    let out = f();
    (out, PEAK.load(Relaxed).saturating_sub(base))
}

/// What `f` returned, and everything it allocated, freed again or not.
fn total<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let before = TOTAL.load(Relaxed);
    let out = f();
    (out, TOTAL.load(Relaxed) - before)
}

const MIB: usize = 1 << 20;

fn mib(bytes: usize) -> String {
    format!("{:.1} MiB", bytes as f64 / MIB as f64)
}

// ---------------------------------------------------------------------------
// HEIF building
// ---------------------------------------------------------------------------

fn bx(typ: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut v = ((payload.len() + 8) as u32).to_be_bytes().to_vec();
    v.extend_from_slice(typ);
    v.extend_from_slice(payload);
    v
}

fn full(typ: &[u8; 4], version: u8, flags: u32, payload: &[u8]) -> Vec<u8> {
    let mut p = vec![version];
    p.extend_from_slice(&flags.to_be_bytes()[1..]);
    p.extend_from_slice(payload);
    bx(typ, &p)
}

fn ispe(w: u32, h: u32) -> Vec<u8> {
    let mut p = w.to_be_bytes().to_vec();
    p.extend_from_slice(&h.to_be_bytes());
    full(b"ispe", 0, 0, &p)
}

fn hvcc(c: &HevcDecoderConfig, nals: &[Vec<u8>]) -> Vec<u8> {
    let mut p = vec![
        c.config_version,
        (c.general_profile_space << 6)
            | (u8::from(c.general_tier_flag) << 5)
            | c.general_profile_idc,
    ];
    p.extend_from_slice(&c.general_profile_compatibility_flags.to_be_bytes());
    p.extend_from_slice(&c.general_constraint_indicator_flags.to_be_bytes()[2..]);
    p.push(c.general_level_idc);
    p.extend_from_slice(&[0xF0, 0x00, 0xFC]);
    p.push(0xFC | c.chroma_format);
    p.push(0xF8 | c.bit_depth_luma_minus8);
    p.push(0xF8 | c.bit_depth_chroma_minus8);
    p.extend_from_slice(&[0, 0]);
    p.push(0x0C | c.length_size_minus_one);
    p.push(1);
    p.push(0x20);
    p.extend_from_slice(&(nals.len() as u16).to_be_bytes());
    for n in nals {
        p.extend_from_slice(&(n.len() as u16).to_be_bytes());
        p.extend_from_slice(n);
    }
    bx(b"hvcC", &p)
}

fn colr_icc(icc: &[u8]) -> Vec<u8> {
    let mut p = b"prof".to_vec();
    p.extend_from_slice(icc);
    bx(b"colr", &p)
}

fn grid_descriptor(rows: u32, cols: u32, w: u32, h: u32) -> Vec<u8> {
    let mut d = vec![0, 1, (rows - 1) as u8, (cols - 1) as u8];
    d.extend_from_slice(&w.to_be_bytes());
    d.extend_from_slice(&h.to_be_bytes());
    d
}

fn overlay_descriptor(w: u32, h: u32, offsets: &[(i32, i32)]) -> Vec<u8> {
    let mut d = vec![0, 1];
    d.extend_from_slice(&[0; 8]);
    d.extend_from_slice(&w.to_be_bytes());
    d.extend_from_slice(&h.to_be_bytes());
    for (x, y) in offsets {
        d.extend_from_slice(&x.to_be_bytes());
        d.extend_from_slice(&y.to_be_bytes());
    }
    d
}

struct Item {
    id: u16,
    typ: [u8; 4],
    /// Indexes into `Heif::blobs`, one per extent.
    extents: Vec<usize>,
    /// 1-based indexes into `Heif::props`.
    props: Vec<u16>,
}

#[derive(Default)]
struct Heif {
    primary: u16,
    props: Vec<Vec<u8>>,
    items: Vec<Item>,
    /// `(type, from, to)`
    refs: Vec<([u8; 4], u16, Vec<u16>)>,
    blobs: Vec<Vec<u8>>,
}

impl Heif {
    fn prop(&mut self, b: Vec<u8>) -> u16 {
        self.props.push(b);
        self.props.len() as u16
    }

    fn blob(&mut self, b: Vec<u8>) -> usize {
        self.blobs.push(b);
        self.blobs.len() - 1
    }

    fn item(&mut self, id: u16, typ: &[u8; 4], extents: Vec<usize>, props: Vec<u16>) {
        self.items.push(Item {
            id,
            typ: *typ,
            extents,
            props,
        });
    }

    fn meta(&self, mdat_start: u32) -> Vec<u8> {
        let mut hdlr = vec![0; 4];
        hdlr.extend_from_slice(b"pict");
        hdlr.extend_from_slice(&[0; 13]);
        let hdlr = full(b"hdlr", 0, 0, &hdlr);
        let pitm = full(b"pitm", 0, 0, &self.primary.to_be_bytes());

        let mut iinf = (self.items.len() as u16).to_be_bytes().to_vec();
        for it in &self.items {
            let mut p = it.id.to_be_bytes().to_vec();
            p.extend_from_slice(&[0, 0]);
            p.extend_from_slice(&it.typ);
            p.push(0);
            iinf.extend(full(b"infe", 2, 0, &p));
        }
        let iinf = full(b"iinf", 0, 0, &iinf);

        let mut offsets = Vec::with_capacity(self.blobs.len());
        let mut at = mdat_start + 8;
        for b in &self.blobs {
            offsets.push(at);
            at += b.len() as u32;
        }
        let mut iloc = vec![0x44, 0x00];
        iloc.extend_from_slice(&(self.items.len() as u16).to_be_bytes());
        for it in &self.items {
            iloc.extend_from_slice(&it.id.to_be_bytes());
            iloc.extend_from_slice(&[0, 0, 0, 0]);
            iloc.extend_from_slice(&(it.extents.len() as u16).to_be_bytes());
            for &e in &it.extents {
                iloc.extend_from_slice(&offsets[e].to_be_bytes());
                iloc.extend_from_slice(&(self.blobs[e].len() as u32).to_be_bytes());
            }
        }
        let iloc = full(b"iloc", 1, 0, &iloc);

        let ipco = bx(b"ipco", &self.props.concat());
        let with_props: Vec<&Item> = self.items.iter().filter(|i| !i.props.is_empty()).collect();
        let mut ipma = (with_props.len() as u32).to_be_bytes().to_vec();
        for it in with_props {
            ipma.extend_from_slice(&it.id.to_be_bytes());
            ipma.push(it.props.len() as u8);
            for p in &it.props {
                ipma.extend_from_slice(&p.to_be_bytes());
            }
        }
        let ipma = full(b"ipma", 0, 1, &ipma);
        let iprp = bx(b"iprp", &[ipco, ipma].concat());

        let mut iref = Vec::new();
        for (typ, from, to) in &self.refs {
            for chunk in to.chunks(4096) {
                let mut p = from.to_be_bytes().to_vec();
                p.extend_from_slice(&(chunk.len() as u16).to_be_bytes());
                for t in chunk {
                    p.extend_from_slice(&t.to_be_bytes());
                }
                iref.extend(bx(typ, &p));
            }
        }
        let iref = full(b"iref", 0, 0, &iref);

        full(
            b"meta",
            0,
            0,
            &[hdlr, pitm, iinf, iloc, iprp, iref].concat(),
        )
    }

    fn build(&self) -> Vec<u8> {
        let ftyp = bx(b"ftyp", b"heic\0\0\0\0mif1heic");
        let len = self.meta(0).len() as u32;
        let meta = self.meta(ftyp.len() as u32 + len);
        assert_eq!(meta.len() as u32, len);
        let mdat = bx(b"mdat", &self.blobs.concat());
        [ftyp, meta, mdat].concat()
    }
}

// ---------------------------------------------------------------------------
// Rewriting an SPS's coded size
// ---------------------------------------------------------------------------

fn unescape(ebsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ebsp.len());
    let mut zeros = 0;
    for &b in ebsp {
        if zeros >= 2 && b == 3 {
            zeros = 0;
            continue;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        out.push(b);
    }
    out
}

fn escape(rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rbsp.len() + 8);
    let mut zeros = 0;
    for &b in rbsp {
        if zeros >= 2 && b <= 3 {
            out.push(3);
            zeros = 0;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        out.push(b);
    }
    out
}

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
}

impl Bits<'_> {
    fn bit(&mut self) -> u32 {
        let b = (self.data[self.pos / 8] >> (7 - self.pos % 8)) & 1;
        self.pos += 1;
        u32::from(b)
    }
    fn bits(&mut self, n: usize) -> u32 {
        (0..n).fold(0, |v, _| (v << 1) | self.bit())
    }
    fn ue(&mut self) -> u32 {
        let mut zeros = 0;
        while self.bit() == 0 {
            zeros += 1;
        }
        (1 << zeros) - 1 + self.bits(zeros)
    }
}

#[derive(Default)]
struct BitOut {
    data: Vec<u8>,
    len: usize,
}

impl BitOut {
    fn bit(&mut self, b: u32) {
        if self.len.is_multiple_of(8) {
            self.data.push(0);
        }
        if b != 0 {
            *self.data.last_mut().unwrap() |= 0x80 >> (self.len % 8);
        }
        self.len += 1;
    }
    fn bits(&mut self, v: u32, n: usize) {
        for i in (0..n).rev() {
            self.bit((v >> i) & 1);
        }
    }
    fn ue(&mut self, v: u32) {
        let v = v + 1;
        let n = 32 - v.leading_zeros() as usize;
        self.bits(0, n - 1);
        self.bits(v, n);
    }
}

/// `sps` (a whole NAL, header included) with its coded size replaced.
fn resize_sps(sps: &[u8], width: u32, height: u32) -> Vec<u8> {
    assert_eq!(nal_type(sps), 33, "not an SPS");
    let rbsp = unescape(&sps[2..]);
    let mut r = Bits {
        data: &rbsp,
        pos: 0,
    };
    let mut w = BitOut::default();
    let head = r.bits(8);
    assert_eq!((head >> 1) & 7, 0, "sub-layers aren't handled here");
    w.bits(head, 8);
    for _ in 0..3 {
        w.bits(r.bits(32), 32);
    }
    let id = r.ue();
    w.ue(id);
    let chroma = r.ue();
    w.ue(chroma);
    if chroma == 3 {
        w.bit(r.bit());
    }
    r.ue();
    r.ue();
    w.ue(width);
    w.ue(height);
    let last_one = (0..rbsp.len() * 8)
        .rev()
        .find(|&i| (rbsp[i / 8] >> (7 - i % 8)) & 1 == 1)
        .unwrap();
    while r.pos < last_one {
        w.bit(r.bit());
    }
    w.bit(1);
    let mut out = sps[..2].to_vec();
    out.extend(escape(&w.data));
    out
}

fn coded_size(sps: &[u8]) -> (u32, u32) {
    let s = heic::hevc::params::parse_sps(&unescape(&sps[2..])).unwrap();
    (s.pic_width_in_luma_samples, s.pic_height_in_luma_samples)
}

fn nal_type(nal: &[u8]) -> u8 {
    (nal[0] >> 1) & 0x3F
}

/// Length-prefixed NAL units, as item data carries them.
fn split_nals(data: &[u8], length_size: usize) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut rest = data;
    while rest.len() >= length_size {
        let len = rest[..length_size]
            .iter()
            .fold(0usize, |l, &b| (l << 8) | b as usize);
        out.push(&rest[length_size..length_size + len]);
        rest = &rest[length_size + len..];
    }
    out
}

fn join_nals(nals: &[&[u8]], length_size: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for n in nals {
        out.extend_from_slice(&(n.len() as u32).to_be_bytes()[4 - length_size..]);
        out.extend_from_slice(n);
    }
    out
}

// ---------------------------------------------------------------------------
// A real frame, and files made from it
// ---------------------------------------------------------------------------

const EXAMPLE: &[u8] = include_bytes!("../testdata/libheif-examples/example.heic");

/// The primary image of `example.heic`: its configuration, data and size.
struct Tile {
    config: HevcDecoderConfig,
    data: Vec<u8>,
    width: u32,
    height: u32,
}

impl Tile {
    fn new() -> Self {
        let c = heif::parse(EXAMPLE, &Unstoppable).unwrap();
        let item = c.primary_item().unwrap();
        assert_eq!(item.item_type, ItemType::Hvc1);
        let (width, height) = item.dimensions.unwrap();
        Self {
            config: item.hevc_config.unwrap().clone(),
            data: c.get_item_data(item.id).unwrap().into_owned(),
            width,
            height,
        }
    }

    fn length_size(&self) -> usize {
        self.config.length_size_minus_one as usize + 1
    }

    fn nals(&self) -> Vec<Vec<u8>> {
        self.config.nal_units.clone()
    }

    /// The configuration's NAL units with the SPS's coded size replaced.
    fn nals_with_sps(&self, width: u32, height: u32) -> Vec<Vec<u8>> {
        self.config
            .nal_units
            .iter()
            .map(|n| {
                if nal_type(n) == 33 {
                    resize_sps(n, width, height)
                } else {
                    n.clone()
                }
            })
            .collect()
    }
}

/// A file whose primary image is one coded item declaring `w`×`h`.
fn single(tile: &Tile, nals: &[Vec<u8>], data: Vec<u8>, w: u32, h: u32) -> Vec<u8> {
    let mut f = Heif {
        primary: 1,
        ..Default::default()
    };
    let config = f.prop(hvcc(&tile.config, nals));
    let size = f.prop(ispe(w, h));
    let blob = f.blob(data);
    f.item(1, b"hvc1", vec![blob], vec![config, size]);
    f.build()
}

/// The `ispe` a grid declares, against the size its descriptor gives.
enum Ispe {
    Matching,
    Declared(u32, u32),
    Absent,
}

/// A grid of `rows`×`cols` tiles, each declaring `tile_w`×`tile_h` and coded
/// with `nals` and `extents`, with the grid's own size `w`×`h`.
struct GridSpec<'a> {
    rows: u32,
    cols: u32,
    tile_w: u32,
    tile_h: u32,
    w: u32,
    h: u32,
    grid_ispe: Ispe,
    nals: &'a [Vec<u8>],
    /// The tile's data, split into one blob per extent.
    extents: &'a [&'a [u8]],
    /// Every listing names the same tile item, rather than each having its
    /// own copy of the data.
    shared: bool,
}

impl GridSpec<'_> {
    /// A `rows`×`cols` grid of `tile`, honestly sized.
    fn of<'a>(
        tile: &Tile,
        nals: &'a [Vec<u8>],
        extents: &'a [&'a [u8]],
        rows: u32,
        cols: u32,
    ) -> GridSpec<'a> {
        GridSpec {
            rows,
            cols,
            tile_w: tile.width,
            tile_h: tile.height,
            w: tile.width * cols,
            h: tile.height * rows,
            grid_ispe: Ispe::Matching,
            nals,
            extents,
            shared: false,
        }
    }

    fn build(&self, tile: &Tile) -> Vec<u8> {
        let mut f = Heif {
            primary: 1,
            ..Default::default()
        };
        let config = f.prop(hvcc(&tile.config, self.nals));
        let size = f.prop(ispe(self.tile_w, self.tile_h));
        let grid_props = match self.grid_ispe {
            Ispe::Matching => vec![f.prop(ispe(self.w, self.h))],
            Ispe::Declared(w, h) => vec![f.prop(ispe(w, h))],
            Ispe::Absent => vec![],
        };
        let desc = f.blob(grid_descriptor(self.rows, self.cols, self.w, self.h));
        f.item(1, b"grid", vec![desc], grid_props);
        let listings = (self.rows * self.cols) as u16;
        let items = if self.shared { 1 } else { listings };
        for id in 2..2 + items {
            let extents = self.extents.iter().map(|e| f.blob(e.to_vec())).collect();
            f.item(id, b"hvc1", extents, vec![config, size]);
        }
        let ids = (0..listings)
            .map(|i| if self.shared { 2 } else { 2 + i })
            .collect();
        f.refs.push((*b"dimg", 1, ids));
        f.build()
    }
}

static CONFIG: std::sync::LazyLock<DecoderConfig> = std::sync::LazyLock::new(DecoderConfig::new);

fn request<'a>(file: &'a [u8], limits: &'a Limits) -> heic::DecodeRequest<'a> {
    CONFIG
        .decode_request(file)
        .with_output_layout(PixelLayout::Rgb8)
        .with_limits(limits)
}

fn decode_yuv(file: &[u8], limits: &Limits) -> heic::Result<heic::DecodedFrame> {
    request(file, limits).decode_yuv()
}

/// `decode_into` an RGB buffer of `w`×`h`, as the streaming grid path is
/// only taken there.
fn decode_into(file: &[u8], limits: &Limits, w: u32, h: u32) -> heic::Result<(u32, u32)> {
    let mut buf = vec![0u8; w as usize * h as usize * 3];
    request(file, limits).decode_into(&mut buf)
}

struct Rows(Vec<u8>);

impl heic::RowSink for Rows {
    fn demand(&mut self, _y: u32, _height: u32, min_bytes: usize) -> &mut [u8] {
        self.0.resize(min_bytes, 0);
        &mut self.0
    }
}

fn decode_rows(file: &[u8], limits: &Limits) -> heic::Result<(u32, u32)> {
    request(file, limits).decode_rows(&mut Rows(Vec::new()))
}

fn is_limit<T>(r: &heic::Result<T>) -> bool {
    matches!(r, Err(e) if matches!(e.error(), HeicError::LimitExceeded(_)))
}

fn describe<T>(r: &heic::Result<T>) -> String {
    match r {
        Ok(_) => "Ok".into(),
        Err(e) => format!("Err({})", e.error()),
    }
}

fn limited(bytes: usize) -> Limits {
    let mut l = Limits::default();
    l.max_memory_bytes = Some(bytes as u64);
    l
}

/// Every way of decoding `file` is refused for being over `limits`, having
/// allocated no more than its memory limit.
fn assert_refused(what: &str, file: &[u8], limits: &Limits, w: u32, h: u32) {
    let limit = limits.max_memory_bytes.unwrap() as usize;
    for path in ["decode_yuv", "decode_into", "decode_rows"] {
        let (out, peak) = measure(|| match path {
            "decode_yuv" => describe(&decode_yuv(file, limits)),
            "decode_into" => describe(&decode_into(file, limits, w, h)),
            _ => describe(&decode_rows(file, limits)),
        });
        assert!(
            out.contains("limit") && peak <= limit,
            "{what}, through {path} under a {} limit: {out}, peak {}",
            mib(limit),
            mib(peak)
        );
    }
}

// ---------------------------------------------------------------------------
// One frame
// ---------------------------------------------------------------------------

#[test]
fn the_sps_rewrite_keeps_everything_but_the_size() {
    let _s = serial();
    let t = Tile::new();
    let sps = t
        .config
        .nal_units
        .iter()
        .find(|n| nal_type(n) == 33)
        .unwrap();
    let (w, h) = coded_size(sps);
    assert_eq!(&resize_sps(sps, w, h), sps);
    assert_eq!(coded_size(&resize_sps(sps, 8192, 4096)), (8192, 4096));
    let file = single(&t, &t.nals(), t.data.clone(), t.width, t.height);
    let frame = decode_yuv(&file, &Limits::default()).unwrap();
    assert_eq!(
        (frame.cropped_width(), frame.cropped_height()),
        (t.width, t.height)
    );
}

/// A file declaring 1280×854 whose SPS codes 8192×8192, in its hvcC or in
/// the item's own data, is refused before the frame is allocated.
#[test]
fn a_frame_is_held_to_limits_at_its_coded_size() {
    let _s = serial();
    let t = Tile::new();
    let big = t.nals_with_sps(8192, 8192);
    let big_sps = big.iter().find(|n| nal_type(n) == 33).unwrap();
    let mut data_nals = split_nals(&t.data, t.length_size());
    data_nals.insert(0, big_sps);
    let in_config = single(&t, &big, t.data.clone(), t.width, t.height);
    let in_data = single(
        &t,
        &t.nals(),
        join_nals(&data_nals, t.length_size()),
        t.width,
        t.height,
    );
    let limits = limited(64 * MIB);
    assert_refused(
        "an 8192x8192 SPS in the hvcC",
        &in_config,
        &limits,
        t.width,
        t.height,
    );
    assert_refused(
        "an 8192x8192 SPS in the data",
        &in_data,
        &limits,
        t.width,
        t.height,
    );
}

/// The estimate a frame is checked with covers what decoding it allocates:
/// the smallest `max_memory_bytes` that admits `example.heic` is within a
/// few percent of what its decode really peaks at.
#[test]
fn the_frame_estimate_covers_the_decode() {
    let _s = serial();
    let t = Tile::new();
    let file = single(&t, &t.nals(), t.data.clone(), t.width, t.height);
    let (frame, peak) = measure(|| heic::hevc::decode_with_config(&t.config, &t.data).unwrap());
    drop(frame);
    let (mut refused, mut admitted) = (0usize, 64 * MIB);
    while admitted - refused > 1024 {
        let mid = (refused + admitted) / 2;
        if decode_yuv(&file, &limited(mid)).is_ok() {
            admitted = mid;
        } else {
            refused = mid;
        }
    }
    assert!(
        peak.abs_diff(admitted) * 50 <= peak,
        "decoding peaks at {} and the smallest limit that admits it is {}",
        mib(peak),
        mib(admitted)
    );
}

// ---------------------------------------------------------------------------
// Grids
// ---------------------------------------------------------------------------

/// A tile declaring a size `Limits` refuses is refused in a grid as it is on
/// its own, on every grid path.
#[test]
fn a_grid_tile_declaring_too_much_is_refused() {
    let _s = serial();
    let t = Tile::new();
    let limits = Limits::default();
    let alone = single(&t, &t.nals(), t.data.clone(), 20_000, 64);
    assert!(
        is_limit(&decode_yuv(&alone, &limits)),
        "the tile on its own"
    );
    let extents = [t.data.as_slice()];
    let file = GridSpec {
        tile_w: 20_000,
        tile_h: 64,
        w: t.width,
        h: t.height,
        ..GridSpec::of(&t, &t.nals(), &extents, 1, 1)
    }
    .build(&t);
    let (w, h) = (t.width, t.height);
    for (path, r) in [
        ("decode_yuv", describe(&decode_yuv(&file, &limits))),
        ("decode_into", describe(&decode_into(&file, &limits, w, h))),
        ("decode_rows", describe(&decode_rows(&file, &limits))),
    ] {
        assert!(r.contains("limit"), "through {path}: {r}");
    }
}

/// Tiles whose SPS codes 4096×4096, declaring 64×64, in a 1×4 grid declaring
/// 256×64, are refused on every grid path before a row of them is decoded.
#[test]
fn grid_tiles_are_held_to_limits_at_their_coded_size() {
    let _s = serial();
    let t = Tile::new();
    let nals = t.nals_with_sps(4096, 4096);
    let extents = [t.data.as_slice()];
    let file = GridSpec {
        tile_w: 64,
        tile_h: 64,
        w: 256,
        h: 64,
        ..GridSpec::of(&t, &nals, &extents, 1, 4)
    }
    .build(&t);
    assert_refused("four 4096x4096 tiles", &file, &limited(128 * MIB), 256, 64);
}

/// `decode_grid` holds the output and a band of tiles, as many as the pool
/// has threads for, not every tile.
#[test]
fn a_grid_is_decoded_a_band_at_a_time() {
    let _s = serial();
    let t = Tile::new();
    let one = single(&t, &t.nals(), t.data.clone(), t.width, t.height);
    let (_, tile_peak) = measure(|| decode_yuv(&one, &Limits::default()).unwrap());

    let rows = 8;
    let extents = [t.data.as_slice()];
    let file = GridSpec::of(&t, &t.nals(), &extents, rows, 1).build(&t);
    let limits = Limits::default();
    let (frame, peak) = measure(|| {
        request(&file, &limits)
            .with_max_threads(2)
            .decode_yuv()
            .unwrap()
    });
    let output = frame.y_plane.len() * 2 + frame.cb_plane.len() * 4;
    assert!(
        peak <= output + 3 * tile_peak,
        "{rows} rows of one tile: peak {} for a {} output, one tile peaks at {}",
        mib(peak),
        mib(output),
        mib(tile_peak)
    );
}

/// A grid decodes to the same pixels whichever way it's decoded, with its
/// tiles stored in one extent or two.
#[test]
fn a_grid_decodes_the_same_on_every_path() {
    let _s = serial();
    let t = Tile::new();
    let half = t.data.len() / 2;
    let one_extent = [t.data.as_slice()];
    let two_extents = [&t.data[..half], &t.data[half..]];
    let (w, h) = (t.width * 2, t.height * 2);
    let limits = Limits::default();
    let mut expected: Option<Vec<u8>> = None;
    for extents in [&one_extent[..], &two_extents[..]] {
        let file = GridSpec::of(&t, &t.nals(), extents, 2, 2).build(&t);
        let decoded = request(&file, &limits).decode().unwrap().data;
        let mut streamed = vec![0; (w * h * 3) as usize];
        request(&file, &limits).decode_into(&mut streamed).unwrap();
        assert!(decoded == streamed, "decode and decode_into differ");
        match &expected {
            Some(e) => assert!(e == &decoded, "two extents decode differently from one"),
            None => expected = Some(decoded),
        }
    }
}

/// A grid whose descriptor is larger than its `ispe`, or which has none, is
/// held to `max_memory_bytes` at the size its descriptor gives.
#[test]
fn a_grid_output_is_held_to_max_memory() {
    let _s = serial();
    let t = Tile::new();
    let extents = [t.data.as_slice()];
    for grid_ispe in [
        Ispe::Declared(t.width, t.height),
        Ispe::Absent,
        Ispe::Matching,
    ] {
        let file = GridSpec {
            w: 8192,
            h: 8192,
            grid_ispe,
            ..GridSpec::of(&t, &t.nals(), &extents, 1, 1)
        }
        .build(&t);
        let limit = 64 * MIB;
        let (out, peak) = measure(|| decode_yuv(&file, &limited(limit)));
        assert!(
            is_limit(&out) && peak <= limit,
            "an 8192x8192 grid output under a {} limit: {}, peak {}",
            mib(limit),
            describe(&out),
            mib(peak)
        );
    }
}

/// An overlay canvas larger than its `ispe` is held to `max_memory_bytes`.
#[test]
fn an_overlay_canvas_is_held_to_max_memory() {
    let _s = serial();
    let t = Tile::new();
    let mut f = Heif {
        primary: 1,
        ..Default::default()
    };
    let config = f.prop(hvcc(&t.config, &t.nals()));
    let size = f.prop(ispe(t.width, t.height));
    let desc = f.blob(overlay_descriptor(8192, 8192, &[(0, 0)]));
    f.item(1, b"iovl", vec![desc], vec![size]);
    let data = f.blob(t.data.clone());
    f.item(2, b"hvc1", vec![data], vec![config, size]);
    f.refs.push((*b"dimg", 1, vec![2]));
    let file = f.build();
    let limit = 64 * MIB;
    let (out, peak) = measure(|| decode_yuv(&file, &limited(limit)));
    assert!(
        is_limit(&out) && peak <= limit,
        "an 8192x8192 overlay canvas under a {} limit: {}, peak {}",
        mib(limit),
        describe(&out),
        mib(peak)
    );
}

/// One tile stored in two extents and listed 256 times would be copied for
/// every listing, so the grid is refused before its tile data is gathered.
#[test]
fn a_tile_listed_past_the_file_size_is_refused() {
    let _s = serial();
    let t = Tile::new();
    let half = t.data.len() / 2;
    let extents = [&t.data[..half], &t.data[half..]];
    let file = GridSpec {
        tile_w: 64,
        tile_h: 64,
        w: 64 * 16,
        h: 64 * 16,
        shared: true,
        ..GridSpec::of(&t, &t.nals(), &extents, 16, 16)
    }
    .build(&t);
    let limits = Limits::default();
    let (out, peak) = measure(|| decode_into(&file, &limits, 64 * 16, 64 * 16));
    assert!(
        is_limit(&out) && peak <= 2 * file.len() + 4 * MIB,
        "a {} byte file listing one two-extent tile 256 times: {}, peak {}",
        file.len(),
        describe(&out),
        mib(peak)
    );
    for r in [
        describe(&decode_yuv(&file, &limits)),
        describe(&decode_rows(&file, &limits)),
    ] {
        assert!(r.contains("limit"), "{r}");
    }
}

// ---------------------------------------------------------------------------
// The budget: what a decode really allocates
// ---------------------------------------------------------------------------

/// Allocations the budget doesn't see: each one under its threshold, the
/// container's own parse, and other crates.
const UNCOUNTED: usize = MIB;

fn irot(quarter_turns: u8) -> Vec<u8> {
    bx(b"irot", &[quarter_turns])
}

fn auxc(urn: &str) -> Vec<u8> {
    let mut p = urn.as_bytes().to_vec();
    p.push(0);
    full(b"auxC", 0, 0, &p)
}

/// `example.heic`'s frame with extra properties on the primary item.
fn single_with(t: &Tile, extra: Vec<Vec<u8>>) -> Vec<u8> {
    let mut f = Heif {
        primary: 1,
        ..Default::default()
    };
    let config = f.prop(hvcc(&t.config, &t.nals()));
    let size = f.prop(ispe(t.width, t.height));
    let mut props = vec![config, size];
    props.extend(extra.into_iter().map(|p| f.prop(p)));
    let blob = f.blob(t.data.clone());
    f.item(1, b"hvc1", vec![blob], props);
    f.build()
}

/// `example.heic`'s frame with itself as its alpha image.
fn with_alpha(t: &Tile) -> Vec<u8> {
    let mut f = Heif {
        primary: 1,
        ..Default::default()
    };
    let config = f.prop(hvcc(&t.config, &t.nals()));
    let size = f.prop(ispe(t.width, t.height));
    let alpha = f.prop(auxc("urn:mpeg:hevc:2015:auxid:1"));
    let blob = f.blob(t.data.clone());
    f.item(1, b"hvc1", vec![blob], vec![config, size]);
    let blob = f.blob(t.data.clone());
    f.item(2, b"hvc1", vec![blob], vec![config, size, alpha]);
    f.refs.push((*b"auxl", 2, vec![1]));
    f.build()
}

/// Two copies of `example.heic`'s frame side by side on an overlay canvas.
fn overlay(t: &Tile) -> Vec<u8> {
    let mut f = Heif {
        primary: 1,
        ..Default::default()
    };
    let config = f.prop(hvcc(&t.config, &t.nals()));
    let size = f.prop(ispe(t.width, t.height));
    let canvas = f.prop(ispe(t.width * 2, t.height));
    let desc = f.blob(overlay_descriptor(
        t.width * 2,
        t.height,
        &[(0, 0), (t.width as i32, 0)],
    ));
    f.item(1, b"iovl", vec![desc], vec![canvas]);
    for id in [2, 3] {
        let data = f.blob(t.data.clone());
        f.item(id, b"hvc1", vec![data], vec![config, size]);
    }
    f.refs.push((*b"dimg", 1, vec![2, 3]));
    f.build()
}

/// `example.heic`'s item data with `n` empty access unit delimiters ahead of
/// it, each 6 bytes in the file.
fn after_delimiters(t: &Tile, n: usize) -> Vec<u8> {
    let mut data = [0, 0, 0, 2, 35 << 1, 1].repeat(n);
    data.extend_from_slice(&t.data);
    data
}

/// `example.heic`'s item data with an SEI ahead of it holding `n` emulation
/// prevention bytes, 3 bytes each in the file.
fn after_escapes(t: &Tile, n: usize) -> Vec<u8> {
    let mut sei = vec![39 << 1, 1];
    sei.extend([0, 0, 3].repeat(n));
    sei.push(0x80);
    let mut data = (sei.len() as u32).to_be_bytes().to_vec();
    data.extend(sei);
    data.extend_from_slice(&t.data);
    data
}

struct Preallocated(Vec<u8>);

impl heic::RowSink for Preallocated {
    fn demand(&mut self, _y: u32, _height: u32, min_bytes: usize) -> &mut [u8] {
        &mut self.0[..min_bytes]
    }
}

/// What decoding `file` through `path` returns and allocates at its peak.
/// Buffers the caller passes in are made beforehand, as the budget doesn't
/// count them.
fn decode_by(path: &str, file: &[u8], limits: &Limits) -> (String, usize) {
    decode_on(None, path, file, limits)
}

/// [`decode_by`] with a grid's tiles decoded one at a time, so its peak is
/// the same on every run and can be compared with another decode's.
fn decode_alone(path: &str, file: &[u8], limits: &Limits) -> (String, usize) {
    decode_on(Some(1), path, file, limits)
}

fn decode_on(threads: Option<usize>, path: &str, file: &[u8], limits: &Limits) -> (String, usize) {
    let info = heic::ImageInfo::from_bytes(file).unwrap();
    let mut buf = vec![0u8; info.width as usize * info.height as usize * 4];
    let mut sink = Preallocated(buf.clone());
    let request = || {
        let request = request(file, limits);
        match threads {
            Some(n) => request.with_max_threads(n),
            None => request,
        }
    };
    measure(|| match path {
        "decode" => describe(&request().decode()),
        "decode_into" => describe(&request().decode_into(&mut buf)),
        "decode_rows" => describe(&request().decode_rows(&mut sink)),
        _ => describe(&request().decode_yuv()),
    })
}

const PATHS: [&str; 4] = ["decode", "decode_into", "decode_rows", "decode_yuv"];

/// Every way of decoding these files, at limits from far too small to
/// plenty, either decodes or is refused, and never allocates more than its
/// limit. Twice what a decode needs is always enough with `parallel`.
/// Without it a grid decodes one tile at a time, but is still budgeted for a
/// row of them, so it can need a larger limit than it uses.
#[test]
fn a_decode_never_allocates_past_max_memory_bytes() {
    let _s = serial();
    let t = Tile::new();
    let one = [t.data.as_slice()];
    let half = t.data.len() / 2;
    let two = [&t.data[..half], &t.data[half..]];
    let hdr = include_bytes!("../testdata/apple-hdr/hdr-sample.heic").to_vec();
    let files = [
        ("example.heic", EXAMPLE.to_vec()),
        ("hdr-sample.heic", hdr),
        ("rotated", single_with(&t, vec![irot(1)])),
        ("with alpha", with_alpha(&t)),
        ("overlay", overlay(&t)),
        (
            "4x4 grid",
            GridSpec::of(&t, &t.nals(), &one, 4, 4).build(&t),
        ),
        (
            "2x2 grid in two extents",
            GridSpec::of(&t, &t.nals(), &two, 2, 2).build(&t),
        ),
    ];
    let mut unlimited = Limits::default();
    unlimited.max_memory_bytes = None;
    let mut failures = Vec::new();
    for (name, file) in &files {
        for path in PATHS {
            let (out, needed) = decode_by(path, file, &unlimited);
            assert_eq!(out, "Ok", "{name} through {path}");
            for percent in [5, 20, 35, 50, 65, 80, 95, 110, 200] {
                let limit = needed * percent / 100;
                let (out, peak) = decode_by(path, file, &limited(limit));
                let refused = out.contains("limit exceeded");
                if (out != "Ok" && !refused)
                    || peak > limit + UNCOUNTED
                    || (percent == 200 && cfg!(feature = "parallel") && out != "Ok")
                {
                    failures.push(format!(
                        "{name} through {path} needs {}, at {percent}% ({}): {out}, peak {}",
                        mib(needed),
                        mib(limit),
                        mib(peak)
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A 4:2:0 frame's planes and per-block maps.
fn frame_bytes(w: u32, h: u32) -> usize {
    let (w, h) = (w as usize, h as usize);
    (w * h + 2 * w.div_ceil(2) * h.div_ceil(2)) * 2 + w.div_ceil(4) * h.div_ceil(4) * 2
}

/// A grid whose limit holds its output and a couple of tiles decodes, as
/// each tile's memory is given back once it's copied out.
#[test]
fn a_grids_tiles_give_their_memory_back() {
    let _s = serial();
    let t = Tile::new();
    let one = [t.data.as_slice()];
    let single_tile = single(&t, &t.nals(), t.data.clone(), t.width, t.height);
    let (_, tile) = decode_by("decode_yuv", &single_tile, &Limits::default());
    let rows = 6;
    let file = GridSpec::of(&t, &t.nals(), &one, rows, 1).build(&t);
    let limit = frame_bytes(t.width, t.height * rows) * 2 + 2 * tile;
    assert!(limit < frame_bytes(t.width, t.height * rows) * 2 + rows as usize * tile);
    for path in PATHS {
        let (out, peak) = decode_by(path, &file, &limited(limit));
        assert!(
            out == "Ok" && peak <= limit + UNCOUNTED,
            "{rows} rows of one tile through {path} under {}: {out}, peak {}",
            mib(limit),
            mib(peak)
        );
    }
}

/// A million empty NAL units in 6 MiB of item data would take about 70 MiB
/// to list, so they're refused before they're parsed.
#[test]
fn nal_units_are_held_to_limits_before_they_are_parsed() {
    let _s = serial();
    let t = Tile::new();
    let data = after_delimiters(&t, 1 << 20);
    let file = single(&t, &t.nals(), data, t.width, t.height);
    assert_refused(
        "a million delimiters",
        &file,
        &limited(32 * MIB),
        t.width,
        t.height,
    );
}

/// Two million emulation prevention bytes in one NAL unit would take
/// 16 MiB to record where they were, so they're refused before they're
/// parsed.
#[test]
fn escapes_are_held_to_limits_before_they_are_parsed() {
    let _s = serial();
    let t = Tile::new();
    let data = after_escapes(&t, 2 << 20);
    let file = single(&t, &t.nals(), data, t.width, t.height);
    assert_refused(
        "two million escapes",
        &file,
        &limited(16 * MIB),
        t.width,
        t.height,
    );
}

/// Size limits apply to the picture a frame is cropped to, so limits of
/// exactly `example.heic`'s 1280x854 admit it, though its frame is coded at
/// 1280x856.
#[test]
fn size_limits_apply_to_the_cropped_picture() {
    let _s = serial();
    let mut limits = Limits::default();
    limits.max_width = Some(1280);
    limits.max_height = Some(854);
    limits.max_pixels = Some(1280 * 854);
    for path in PATHS {
        let (out, _) = decode_by(path, EXAMPLE, &limits);
        assert_eq!(out, "Ok", "through {path}");
    }
}

/// Under any limit, an image with alpha either decodes with its alpha or is
/// refused, rather than coming back opaque when only the alpha can't fit.
#[test]
fn an_alpha_that_cannot_fit_refuses_the_decode() {
    let _s = serial();
    let t = Tile::new();
    let file = with_alpha(&t);
    let mut opaque = Vec::new();
    for mib in 2..40 {
        if let Ok(frame) = decode_yuv(&file, &limited(mib * MIB))
            && frame.alpha_plane.is_none()
        {
            opaque.push(mib);
        }
    }
    assert!(opaque.is_empty(), "came back opaque under {opaque:?} MiB");
}

/// Five tiles that each declare twice the grid's width leave all but the
/// first wholly past its right edge, and five declaring 2^30 wide put their
/// offsets past `u32`. Every path decodes them without panicking.
#[test]
fn tiles_placed_past_the_grid_are_left_out() {
    let _s = serial();
    let t = Tile::new();
    let nals = t.nals();
    let one = [t.data.as_slice()];
    let mut unlimited = Limits::default();
    unlimited.max_width = None;
    unlimited.max_height = None;
    unlimited.max_pixels = None;
    unlimited.max_memory_bytes = None;
    for (tile_w, limits) in [(t.width * 2, Limits::default()), (1 << 30, unlimited)] {
        let file = GridSpec {
            tile_w,
            w: t.width,
            ..GridSpec::of(&t, &nals, &one, 1, 5)
        }
        .build(&t);
        for path in PATHS {
            let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                decode_by(path, &file, &limits).0
            }));
            assert_eq!(
                out.as_deref().ok(),
                Some("Ok"),
                "{path} with tiles {tile_w} wide"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Looking items up
// ---------------------------------------------------------------------------

/// A grid of `n` one-byte tiles with no parameter sets, so its decode does
/// little but look each tile up before it fails.
fn many_tiles(t: &Tile, n: u16) -> Vec<u8> {
    let cols = 256.min(n);
    let rows = n / cols;
    let mut f = Heif {
        primary: 1,
        ..Default::default()
    };
    let config = f.prop(hvcc(&t.config, &[]));
    let size = f.prop(ispe(1, 1));
    let (w, h) = (u32::from(cols), u32::from(rows));
    let grid_size = f.prop(ispe(w, h));
    let desc = f.blob(grid_descriptor(h, w, w, h));
    f.item(1, b"grid", vec![desc], vec![grid_size]);
    let byte = f.blob(vec![0]);
    let ids: Vec<u16> = (2..2 + n).collect();
    for &id in &ids {
        let props = if id == 2 { vec![config, size] } else { vec![] };
        f.item(id, b"hvc1", vec![byte], props);
    }
    f.refs.push((*b"dimg", 1, ids));
    f.build()
}

/// Each tile of a grid of 32,768 is looked up about as fast as each of a
/// grid of 4,096, rather than eight times slower.
#[test]
fn item_lookups_take_as_long_however_many_items_there_are() {
    let _s = serial();
    let t = Tile::new();
    let time = |n: u16| {
        let file = many_tiles(&t, n);
        (0..3)
            .map(|_| {
                let start = std::time::Instant::now();
                let out = decode_into(&file, &Limits::default(), 256, u32::from(n) / 256);
                assert!(out.is_err());
                start.elapsed()
            })
            .min()
            .unwrap()
    };
    let (few, many) = (time(4096), time(32768));
    assert!(
        many < few * 24,
        "4,096 tiles took {few:?} and 32,768 took {many:?}"
    );
}

/// 64 auxiliary items of a kind heic ignores, sharing one 4 MiB colour
/// profile, don't each get a copy of it.
#[test]
fn item_lookups_borrow_their_properties() {
    let _s = serial();
    let t = Tile::new();
    let with_aux = |n: u16| {
        let mut f = Heif {
            primary: 1,
            ..Default::default()
        };
        let config = f.prop(hvcc(&t.config, &t.nals()));
        let size = f.prop(ispe(t.width, t.height));
        let data = f.blob(t.data.clone());
        f.item(1, b"hvc1", vec![data], vec![config, size]);
        let profile = f.prop(colr_icc(&vec![0x55; 4 * MIB]));
        let kind = f.prop(auxc("urn:example:not-alpha"));
        for id in 2..2 + n {
            f.item(id, b"hvc1", vec![data], vec![profile, kind]);
            f.refs.push((*b"auxl", id, vec![1]));
        }
        f.build()
    };
    let decode = |file: &[u8]| {
        let (out, used) = total(|| decode_into(file, &Limits::default(), t.width, t.height));
        assert!(out.is_ok());
        used
    };
    let (one, many) = (decode(&with_aux(1)), decode(&with_aux(64)));
    assert!(
        many <= one + MIB,
        "63 more items sharing a 4 MiB profile allocated {} more",
        mib(many.saturating_sub(one))
    );
}

/// An `iloc` whose extents take no bytes, 65,535 items of 1,024 extents each
/// in half a megabyte, would list a gigabyte of them while it's parsed, so
/// it's refused instead.
#[test]
fn extents_that_take_no_bytes_are_refused() {
    let _s = serial();
    let items = 65_535u16;
    let mut iloc = vec![0, 0];
    iloc.extend_from_slice(&items.to_be_bytes());
    for id in 1..=items {
        iloc.extend_from_slice(&id.to_be_bytes());
        iloc.extend_from_slice(&[0, 0, 0, 0]);
        iloc.extend_from_slice(&1024u16.to_be_bytes());
    }
    let pitm = full(b"pitm", 0, 0, &1u16.to_be_bytes());
    let meta = full(b"meta", 0, 0, &[pitm, full(b"iloc", 1, 0, &iloc)].concat());
    let file = [bx(b"ftyp", b"heic\0\0\0\0mif1heic"), meta].concat();
    let (out, peak) = measure(|| heif::parse(&file, &Unstoppable).map(|_| ()));
    assert!(
        out.is_err() && peak < 16 * MIB,
        "a {} iloc parsed to {:?}, peak {}",
        mib(file.len()),
        out.map_err(|e| e.error().to_string()),
        mib(peak)
    );
}

/// A container's lists are capped in total rather than per box, so
/// repeating a box can't multiply what parsing it allocates. Thirty `iloc`
/// boxes of 65,535 items took 215 MiB from 11 MiB of file.
#[test]
fn repeated_boxes_share_one_cap() {
    let _s = serial();
    let t = Tile::new();
    let wrap = |children: Vec<Vec<u8>>| {
        let mut meta = vec![full(b"pitm", 0, 0, &1u16.to_be_bytes())];
        meta.extend(children);
        let meta = full(b"meta", 0, 0, &meta.concat());
        [bx(b"ftyp", b"heic\0\0\0\0mif1heic"), meta].concat()
    };
    let repeat = |n: usize, each: Vec<u8>| vec![each; n].concat();
    let ids = || 0..65_535u16;
    let iloc = {
        let mut p = vec![0, 0];
        p.extend_from_slice(&65_535u16.to_be_bytes());
        for id in ids() {
            p.extend_from_slice(&id.to_be_bytes());
            p.extend_from_slice(&[0, 0, 0, 1]);
        }
        full(b"iloc", 0, 0, &p)
    };
    let ipma = {
        let mut p = 65_535u32.to_be_bytes().to_vec();
        for id in ids() {
            p.extend_from_slice(&id.to_be_bytes());
            p.push(0);
        }
        full(b"ipma", 0, 0, &p)
    };
    let iinf = {
        let mut p = 65_535u16.to_be_bytes().to_vec();
        for id in ids() {
            let mut e = id.to_be_bytes().to_vec();
            e.extend_from_slice(&[0, 0]);
            e.extend_from_slice(b"hvc1");
            e.push(0);
            p.extend(full(b"infe", 2, 0, &e));
        }
        full(b"iinf", 0, 0, &p)
    };
    let iref = {
        let mut p = Vec::new();
        for id in ids() {
            let mut e = id.to_be_bytes().to_vec();
            e.extend_from_slice(&[0, 0]);
            p.extend(bx(b"dimg", &e));
        }
        full(b"iref", 0, 0, &p)
    };
    let empty_nals = hvcc(&t.config, &vec![Vec::new(); 65_535]);
    let files = [
        ("iloc", wrap(vec![repeat(30, iloc)])),
        ("ipma", wrap(vec![bx(b"iprp", &repeat(30, ipma))])),
        ("iinf", wrap(vec![repeat(10, iinf)])),
        ("iref", wrap(vec![repeat(10, iref)])),
        (
            "ipco",
            wrap(vec![bx(
                b"iprp",
                &repeat(4, bx(b"ipco", &repeat(65_535, bx(b"zzzz", &[])))),
            )]),
        ),
        (
            "hvcC NAL units",
            wrap(vec![bx(b"iprp", &bx(b"ipco", &repeat(10, empty_nals)))]),
        ),
    ];
    let mut failures = Vec::new();
    for (name, file) in &files {
        let (out, peak) = measure(|| heif::parse(file, &Unstoppable).map(|_| ()));
        if out.is_ok() || peak > 16 * MIB {
            failures.push(format!(
                "repeated {name} in {}: {:?}, peak {}",
                mib(file.len()),
                out.map_err(|e| e.error().to_string()),
                mib(peak)
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A `rows`×`cols` grid of `example.heic`'s frame, each tile its own item,
/// with `extra` properties on the grid and that frame as its alpha if `alpha`.
fn grid_of(t: &Tile, rows: u32, cols: u32, extra: Vec<Vec<u8>>, alpha: bool) -> Vec<u8> {
    let mut f = Heif {
        primary: 1,
        ..Default::default()
    };
    let config = f.prop(hvcc(&t.config, &t.nals()));
    let size = f.prop(ispe(t.width, t.height));
    let (w, h) = (t.width * cols, t.height * rows);
    let mut grid_props = vec![f.prop(ispe(w, h))];
    grid_props.extend(extra.into_iter().map(|p| f.prop(p)));
    let desc = f.blob(grid_descriptor(rows, cols, w, h));
    f.item(1, b"grid", vec![desc], grid_props);
    let tiles = (rows * cols) as u16;
    for id in 2..2 + tiles {
        let blob = f.blob(t.data.clone());
        f.item(id, b"hvc1", vec![blob], vec![config, size]);
    }
    f.refs.push((*b"dimg", 1, (2..2 + tiles).collect()));
    if !alpha {
        return f.build();
    }
    let alpha = f.prop(auxc("urn:mpeg:hevc:2015:auxid:1"));
    let blob = f.blob(t.data.clone());
    f.item(2 + tiles, b"hvc1", vec![blob], vec![config, size, alpha]);
    f.refs.push((*b"auxl", 2 + tiles, vec![1]));
    f.build()
}

/// `decode_rows` writes a whole frame straight into the sink, as
/// `decode_into` does, rather than converting it to a buffer of its own
/// first and copying that in.
#[test]
fn rows_are_written_straight_into_the_sink() {
    let _s = serial();
    let t = Tile::new();
    let file = grid_of(&t, 3, 3, vec![], true);
    let mut unlimited = Limits::default();
    unlimited.max_memory_bytes = None;
    let (into, into_peak) = decode_alone("decode_into", &file, &unlimited);
    let (rows, rows_peak) = decode_alone("decode_rows", &file, &unlimited);
    assert!(
        into == "Ok" && rows == "Ok" && rows_peak <= into_peak + UNCOUNTED,
        "decode_into: {into}, peak {}, decode_rows: {rows}, peak {}",
        mib(into_peak),
        mib(rows_peak)
    );
}

/// A rotation or mirror turns the frame a plane at a time, holding the frame
/// and one new plane rather than two whole frames. Tiles decode one at a
/// time, so the peaks don't depend on how a row's tiles overlap.
#[test]
fn orientation_turns_a_plane_at_a_time() {
    let _s = serial();
    let t = Tile::new();
    let mut unlimited = Limits::default();
    unlimited.max_memory_bytes = None;
    let (rows, cols) = (3, 3);
    let (w, h) = (t.width * cols, t.height * rows);
    let yuv = |file: &[u8]| decode_alone("decode_yuv", file, &unlimited);
    let (_, upright) = yuv(&grid_of(&t, rows, cols, vec![], false));
    let turning = frame_bytes(w, h) + w as usize * h as usize * 2;
    let mut failures = Vec::new();
    for (name, prop) in [
        ("90°", irot(3)),
        ("180°", irot(2)),
        ("270°", irot(1)),
        ("mirrored", bx(b"imir", &[1])),
    ] {
        let (out, peak) = yuv(&grid_of(&t, rows, cols, vec![prop], false));
        if out != "Ok" || peak > upright.max(turning) + UNCOUNTED {
            failures.push(format!(
                "{name}: {out}, peak {}, upright {}, frame and a plane {}",
                mib(peak),
                mib(upright),
                mib(turning)
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A `clap` keeping `w`×`h`, `dx` and `dy` off centre.
fn clap(w: u32, h: u32, dx: i32, dy: i32) -> Vec<u8> {
    let mut p = Vec::new();
    for n in [w, 1, h, 1] {
        p.extend_from_slice(&n.to_be_bytes());
    }
    for n in [dx, 1, dy, 1] {
        p.extend_from_slice(&n.to_be_bytes());
    }
    bx(b"clap", &p)
}

/// A rotated, mirrored or cropped grid streams into `decode_into`'s buffer a
/// row of tiles at a time, as an upright one does, rather than being put
/// together whole and turned, and comes out exactly as `decode` makes it.
#[test]
fn transformed_grids_stream_into_the_callers_buffer() {
    let _s = serial();
    let t = Tile::new();
    let mut unlimited = Limits::default();
    unlimited.max_memory_bytes = None;
    let (rows, cols) = (3, 3);
    let (w, h) = (t.width * cols, t.height * rows);
    let (_, upright) = decode_alone(
        "decode_into",
        &grid_of(&t, rows, cols, vec![], false),
        &unlimited,
    );
    let tile_pixels = t.width as usize * t.height as usize * 4;
    let cases = [
        ("90°", vec![irot(3)]),
        ("180°", vec![irot(2)]),
        ("270°", vec![irot(1)]),
        ("mirrored", vec![bx(b"imir", &[0])]),
        ("mirrored across", vec![bx(b"imir", &[1])]),
        ("cropped", vec![clap(w - 100, h - 60, 11, -7)]),
        (
            "cropped, turned and mirrored",
            vec![clap(w - 100, h - 60, 11, -7), irot(1), bx(b"imir", &[1])],
        ),
    ];
    let mut failures = Vec::new();
    for (name, props) in cases {
        let file = grid_of(&t, rows, cols, props, false);
        let (out, peak) = decode_alone("decode_into", &file, &unlimited);
        if out != "Ok" || peak > upright + tile_pixels + UNCOUNTED {
            failures.push(format!(
                "{name}: {out}, peak {}, upright {}",
                mib(peak),
                mib(upright)
            ));
        }
        for layout in [
            PixelLayout::Rgb8,
            PixelLayout::Rgba8,
            PixelLayout::Bgr8,
            PixelLayout::Bgra8,
        ] {
            let request = || {
                CONFIG
                    .decode_request(&file)
                    .with_output_layout(layout)
                    .with_limits(&unlimited)
            };
            let whole = request().decode().unwrap();
            let mut into = vec![0u8; whole.data.len()];
            let size = request().decode_into(&mut into).unwrap();
            if size != (whole.width, whole.height) || into != whole.data {
                failures.push(format!("{name} in {layout:?} differs from decode"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `decode` streams a grid into the output it returns, holding a row of
/// tiles alongside it rather than the whole grid, and gives the same bytes
/// as converting the whole grid.
#[test]
fn decode_streams_a_grid_into_its_output() {
    let _s = serial();
    let t = Tile::new();
    let mut unlimited = Limits::default();
    unlimited.max_memory_bytes = None;
    let (rows, cols) = (4, 4);
    let output = (t.width * cols) as usize * (t.height * rows) as usize * 3;
    let tile_pixels = t.width as usize * t.height as usize * 4;
    let mut failures = Vec::new();
    for (name, props) in [("upright", vec![]), ("rotated", vec![irot(1)])] {
        let file = grid_of(&t, rows, cols, props, false);
        let (_, streamed) = decode_alone("decode_into", &file, &unlimited);
        let (out, peak) = decode_alone("decode", &file, &unlimited);
        if out != "Ok" || peak > output + streamed + tile_pixels + UNCOUNTED {
            failures.push(format!(
                "{name}: {out}, peak {}, output {} and decode_into {}",
                mib(peak),
                mib(output),
                mib(streamed)
            ));
        }
        let whole = decode_yuv(&file, &unlimited).unwrap();
        for (layout, expected) in [
            (PixelLayout::Rgb8, whole.to_rgb()),
            (PixelLayout::Rgba8, whole.to_rgba()),
            (PixelLayout::Bgr8, whole.to_bgr()),
            (PixelLayout::Bgra8, whole.to_bgra()),
        ] {
            let decoded = CONFIG
                .decode_request(&file)
                .with_output_layout(layout)
                .with_limits(&unlimited)
                .decode()
                .unwrap();
            if decoded.data != expected.unwrap() {
                failures.push(format!("{name} in {layout:?} differs from the whole grid"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Every way of decoding a grid converts it with the whole-frame conversion,
/// so a grid whose `nclx` gives the identity matrix comes out the same from
/// `decode_into` and `decode_rows` as from `decode`.
#[test]
fn streamed_grids_use_the_whole_frame_conversion() {
    let _s = serial();
    let t = Tile::new();
    let mut nclx = b"nclx".to_vec();
    nclx.extend_from_slice(&[0, 1, 0, 13, 0, 0, 0x80]);
    let file = grid_of(&t, 2, 2, vec![bx(b"colr", &nclx)], false);
    let limits = Limits::default();
    let whole = request(&file, &limits).decode().unwrap();
    let mut into = vec![0u8; whole.data.len()];
    request(&file, &limits).decode_into(&mut into).unwrap();
    let mut rows = Rows(Vec::new());
    let mut strips = Vec::new();
    struct Strips<'a>(&'a mut Rows, &'a mut Vec<u8>);
    impl heic::RowSink for Strips<'_> {
        fn demand(&mut self, y: u32, height: u32, min_bytes: usize) -> &mut [u8] {
            self.1.extend_from_slice(&self.0.0);
            self.0.demand(y, height, min_bytes)
        }
    }
    request(&file, &limits)
        .decode_rows(&mut Strips(&mut rows, &mut strips))
        .unwrap();
    strips.extend_from_slice(&rows.0);
    assert!(into == whole.data, "decode_into differs from decode");
    assert!(strips == whole.data, "decode_rows differs from decode");
}

/// The probe reports the size a decode gives, so a caller sizing its buffer
/// from it can't be made to allocate more. A `clap` can only crop, so one
/// claiming more than the image has is ignored by both, where the probe
/// reported 60,000×60,000 for a 1280×854 image.
#[test]
fn the_probe_reports_what_a_clean_aperture_crops_to() {
    let _s = serial();
    let t = Tile::new();
    let limits = Limits::default();
    for (name, aperture) in [
        ("larger", clap(60_000, 60_000, 0, 0)),
        ("wider", clap(60_000, t.height - 10, 0, 0)),
        ("smaller", clap(t.width - 100, t.height - 60, 5, -3)),
    ] {
        let file = single_with(&t, vec![aperture]);
        let info = heic::ImageInfo::from_bytes(&file).unwrap();
        let decoded = request(&file, &limits).decode().unwrap();
        assert_eq!(
            (info.width, info.height),
            (decoded.width, decoded.height),
            "a {name} clean aperture"
        );
    }
}

/// A grid's tiles decode several rows at once when the limit leaves room,
/// so every thread gets a tile, but whether it fits never depends on how
/// many threads there are: under each limit, every path gives the same
/// answer on one thread as on the whole pool.
#[test]
fn threads_never_change_whether_a_grid_fits() {
    let _s = serial();
    let t = Tile::new();
    let one = [t.data.as_slice()];
    let file = GridSpec::of(&t, &t.nals(), &one, 4, 2).build(&t);
    let mut unlimited = Limits::default();
    unlimited.max_memory_bytes = None;
    let (_, needed) = decode_alone("decode_into", &file, &unlimited);
    let mut failures = Vec::new();
    for percent in (10..=300).step_by(10) {
        let limits = limited(needed * percent / 100);
        for path in PATHS {
            let (alone, _) = decode_alone(path, &file, &limits);
            let (pooled, peak) = decode_by(path, &file, &limits);
            if alone != pooled || peak > limits.max_memory_bytes.unwrap() as usize + UNCOUNTED {
                failures.push(format!(
                    "{path} at {percent}%: {alone} alone, {pooled} on the pool, peak {}",
                    mib(peak)
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// An overlay that lists the same image many times over one spot decodes
/// it each time, so its tiles together are refused past four times its
/// canvas, rather than decoding `example.heic`'s frame 200 times from a
/// file holding it once.
#[test]
fn an_overlay_decodes_at_most_four_canvases_of_tiles() {
    let _s = serial();
    let t = Tile::new();
    let mut f = Heif {
        primary: 1,
        ..Default::default()
    };
    let config = f.prop(hvcc(&t.config, &t.nals()));
    let size = f.prop(ispe(t.width, t.height));
    let canvas = f.prop(ispe(t.width, t.height));
    let listings = 200;
    let desc = f.blob(overlay_descriptor(
        t.width,
        t.height,
        &vec![(0, 0); listings],
    ));
    f.item(1, b"iovl", vec![desc], vec![canvas]);
    let data = f.blob(t.data.clone());
    f.item(2, b"hvc1", vec![data], vec![config, size]);
    f.refs.push((*b"dimg", 1, vec![2; listings]));
    let file = f.build();
    let start = std::time::Instant::now();
    let out = describe(&decode_yuv(&file, &Limits::default()));
    let took = start.elapsed();
    assert!(
        out.contains("limit exceeded"),
        "{listings} listings of one image: {out} after {took:?}"
    );
}

/// An overlay with an empty canvas is refused before any of its tiles is
/// decoded, rather than decoding them all to draw none.
#[test]
fn an_overlay_with_an_empty_canvas_decodes_nothing() {
    let _s = serial();
    let t = Tile::new();
    let mut f = Heif {
        primary: 1,
        ..Default::default()
    };
    let config = f.prop(hvcc(&t.config, &t.nals()));
    let size = f.prop(ispe(t.width, t.height));
    let desc = f.blob(overlay_descriptor(0, 0, &[(0, 0); 3]));
    f.item(1, b"iovl", vec![desc], vec![]);
    let data = f.blob(t.data.clone());
    f.item(2, b"hvc1", vec![data], vec![config, size]);
    f.refs.push((*b"dimg", 1, vec![2; 3]));
    let file = f.build();
    let (out, peak) = measure(|| describe(&decode_yuv(&file, &Limits::default())));
    assert!(
        out.contains("invalid") && peak < MIB,
        "an empty canvas: {out}, peak {}",
        mib(peak)
    );
}
