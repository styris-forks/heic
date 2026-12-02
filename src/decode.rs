//! Internal decode pipeline: grid assembly, overlay compositing,
//! alpha plane extraction, metadata extraction, and gain map decoding.

use alloc::borrow::Cow;
use alloc::vec::Vec;
use core::cell::Cell;

use enough::{Stop, Unstoppable};

use whereat::{ResultAtExt, at};

use crate::budget::{Charge, Metered};
use crate::error::check_stop;
use crate::heif::{self, CleanAperture, ColorInfo, FourCC, ItemType, Transform};
use crate::hevc::transforms::{Turn, largest_plane_bytes};
use crate::{
    DecodeOutput, GainMapOrigin, HdrGainMap, HeicError, Limits, PixelLayout, Result, floor_f64,
    round_f64,
};

/// Maximum derived-image (iden/grid/iovl) recursion depth.
///
/// HEIF's derived-item graph is shallow in practice — primary→grid→tiles
/// is depth 2 — so a tight cap is appropriate. This kills the
/// `(tiles_per_level)^N` blow-up an attacker can otherwise drive through
/// crafted dimg references.
pub(crate) const MAX_DERIVED_DEPTH: u32 = 3;

/// Maximum total number of `decode_item` calls within a single decode
/// request, summed across all recursion paths. Even with a tight depth
/// cap, a flat fan-out of thousands of grid tiles each with their own
/// derived-image chain can still consume excessive CPU on the linear
/// `get_item`/`get_item_data` scans inside the parser. This counter
/// caps the total work irrespective of graph shape.
const MAX_DERIVED_INVOCATIONS: u32 = 32_768;

/// Shared total-invocation counter. Lives at the top-level entry and
/// is borrowed by every `decode_item` frame on the call stack so the
/// total is an honest sum across siblings, not a per-frame copy.
type DerivedCounter = Cell<u32>;

/// Per-decode-request budget tracking recursion depth and a borrowed
/// total-invocation counter. Single-threaded interior mutability via
/// `Cell` is fine — the budget is consumed sequentially from a single
/// decoder thread, and per-tile rayon parallelism in `decode_grid`
/// only fans out *after* `decode_item` has accepted the grid item
/// (the per-tile decode does not recurse through `decode_item`).
#[derive(Debug, Clone, Copy)]
struct DecodeBudget<'a> {
    /// Current recursion depth (0 at the top-level entry).
    depth: u32,
    /// Shared counter of total `decode_item` calls in this request.
    invocations: &'a DerivedCounter,
    /// Ordered allowlist of HEVC backends to try per tile. Set at the
    /// top-level entry from `DecoderConfig::backends()`; all recursion
    /// (derived items, grid tiles, alpha, gain map) inherits the same
    /// list so a single allowlist governs the whole decode request.
    backends: &'a [crate::Backend],
    /// Whether to apply the primary item's orientation transforms (`irot`,
    /// `imir`) to the decoded pixels. Set at the top-level entry; `clap`
    /// (clean-aperture crop) is always applied regardless. `true` matches the
    /// historical default (bake orientation → display pixels). The zencodec
    /// adapter sets `false` for `OrientationHint::Preserve` so the decoded
    /// pixels stay in stored orientation and the orientation is reported on
    /// `ImageInfo` instead. Only honored at `depth == 0` (the primary item);
    /// derived sub-items always apply their own transforms as part of
    /// composition.
    apply_orientation: bool,
}

impl<'a> DecodeBudget<'a> {
    fn root(invocations: &'a DerivedCounter, backends: &'a [crate::Backend]) -> Self {
        Self {
            depth: 0,
            invocations,
            backends,
            apply_orientation: true,
        }
    }

    /// Set whether the primary item's orientation transforms are baked into
    /// the decoded pixels (default `true`). See [`DecodeBudget::apply_orientation`].
    fn with_apply_orientation(mut self, apply: bool) -> Self {
        self.apply_orientation = apply;
        self
    }

    fn deeper(&self) -> Self {
        Self {
            depth: self.depth + 1,
            invocations: self.invocations,
            backends: self.backends,
            apply_orientation: self.apply_orientation,
        }
    }

    /// Account for one `decode_item` invocation, returning Err when the
    /// per-request budget is exhausted.
    fn charge(&self) -> Result<()> {
        let n = self.invocations.get().saturating_add(1);
        if n > MAX_DERIVED_INVOCATIONS {
            return Err(at!(HeicError::InvalidData(
                "Derived-image graph exceeds maximum invocation budget"
            )));
        }
        self.invocations.set(n);
        Ok(())
    }
}

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Decode a collection of tile data in parallel or sequentially depending on
/// `max_threads` and the `parallel` feature.
///
/// When `parallel` is enabled and `max_threads != Some(1)`, decodes on the
/// caller's rayon pool, at most `max_threads` tiles at once ([`par_map`]).
/// Otherwise falls back to sequential iteration.
///
/// `stop` is forwarded into each tile's HEVC decode, so cancellation is
/// observed at tile entry *and* inside the per-CTU loop
/// ([`crate::hevc::decode_with_config_stop`]) exactly as it is on the
/// non-`parallel` tile loops, which check between tiles and hand `stop` to
/// `backend::decode_one_tile`. `enough::Stop` is `Send + Sync`, so the shared
/// `&dyn Stop` crosses into the rayon closures unchanged. Rayon's
/// `collect::<Result<_>>()` stops feeding new tiles once one returns `Err`, so
/// a cancellation aborts the remaining tiles rather than only the current one.
#[cfg(feature = "parallel")]
fn decode_tiles_parallel(
    tile_data_list: &[Cow<'_, [u8]>],
    tile_config: &crate::heif::HevcDecoderConfig,
    max_threads: Option<usize>,
    stop: &dyn Stop,
    limits: &Limits,
) -> Result<Vec<Frame>> {
    par_map(tile_data_list, max_threads, |tile_data| {
        crate::hevc::decode_with_config_limited(tile_config, tile_data, stop, limits).at()
    })
}

/// Decodes a grid's tiles, `cols` to a row, on the pool a band of rows at a
/// time, handing each to `put` in order with its index before the next band
/// starts. A band refused for a limit is decoded again a row at a time, as
/// one thread would, so the thread count never changes whether it fits.
#[cfg(feature = "parallel")]
fn decode_in_bands(
    tile_data: &[Cow<'_, [u8]>],
    cols: usize,
    bands: &mut Bands,
    config: &heif::HevcDecoderConfig,
    max_threads: Option<usize>,
    stop: &dyn Stop,
    mut put: impl FnMut(usize, Frame) -> Result<()>,
) -> Result<()> {
    let rows = tile_data.len() / cols;
    let mut first = 0;
    while first < rows {
        let (start, end) = (first * cols, (first + bands.rows).min(rows) * cols);
        let band = &tile_data[start..end];
        let tiles = match decode_tiles_parallel(band, config, max_threads, stop, &bands.limits) {
            Err(e) if bands.narrow_after(&e) => continue,
            tiles => tiles?,
        };
        for (k, tile) in tiles.into_iter().enumerate() {
            put(start + k, tile)?;
        }
        first = end / cols;
    }
    Ok(())
}

/// Runs `f` on every item on the caller's rayon pool (the global one, unless
/// it's called from another), with at most `max_threads` items at once.
/// `max_threads` splits the items into that many runs rather than building a
/// pool of that size, which would spawn its threads on every decode.
#[cfg(feature = "parallel")]
fn par_map<T: Sync, R: Send>(
    items: &[T],
    max_threads: Option<usize>,
    f: impl Fn(&T) -> Result<R> + Sync + Send,
) -> Result<Vec<R>> {
    match max_threads {
        Some(1) => items.iter().map(f).collect(),
        Some(n) if n > 1 => {
            let runs: Vec<Vec<R>> = items
                .par_chunks(items.len().div_ceil(n).max(1))
                .map(|run| run.iter().map(&f).collect::<Result<_>>())
                .collect::<Result<_>>()?;
            Ok(runs.into_iter().flatten().collect())
        }
        _ => items.par_iter().map(f).collect(),
    }
}

/// Default safety caps applied when a caller does not supply explicit
/// `Limits`. These numbers are intentionally generous — well above any
/// real-world HEIC image — but they put a hard ceiling on the
/// allocations a crafted file can trigger through SPS-driven
/// dimension and memory estimates.
///
/// `max_width` / `max_height` are above HEVC Level 6.2 (8192×4320) so
/// any conforming HEIC decodes; `max_pixels` is the same 256 Mpx ceiling
/// some other zen codecs use; `max_memory_bytes` is 1 GiB, generous for
/// 8K/16K stills but well below the multi-GiB OOM an all-`None`
/// (uncapped) configuration would permit.
///
/// Named `DEFAULT_LIMITS` because it is exactly that — the limits applied by
/// default. (It is *not* "no limits"; see [`crate::Limits::server_defaults`],
/// whose values it mirrors.)
pub(crate) static DEFAULT_LIMITS: Limits = Limits {
    max_width: Some(16_384),
    max_height: Some(16_384),
    max_pixels: Some(256 * 1024 * 1024),
    max_memory_bytes: Some(1024 * 1024 * 1024),
    alloc_pref: crate::alloc_util::AllocPreference::CodecDefault,
    budget: crate::budget::Budget::NONE,
};

/// A decoded frame and the charge for what it holds.
pub(crate) type Frame = Metered<crate::hevc::DecodedFrame>;

/// An item's data, borrowed from the file, or copied out of it when it's
/// stored in more than one extent, with the charge for the copy.
pub(crate) fn item_data<'a>(
    container: &heif::HeifContainer<'a>,
    id: u32,
    limits: &Limits,
) -> Result<Metered<Cow<'a, [u8]>>> {
    let charge = limits.budget.charge(container.item_data_copy_len(id)?)?;
    Ok(Metered::new(container.get_item_data(id)?, charge))
}

/// What a decoded frame holds: its planes, alpha and per-block maps.
pub(crate) fn held_bytes(frame: &crate::hevc::DecodedFrame) -> u64 {
    let samples = frame.y_plane.len()
        + frame.cb_plane.len()
        + frame.cr_plane.len()
        + frame.alpha_plane.as_ref().map_or(0, Vec::len);
    samples as u64 * 2 + (frame.deblock_flags.len() + frame.qp_map.len()) as u64
}

/// `frame`'s visible pixels in `layout`, charged before they're made.
pub(crate) fn to_layout(
    frame: &mut crate::hevc::DecodedFrame,
    layout: PixelLayout,
    limits: &Limits,
    stop: &dyn Stop,
) -> Result<Metered<Vec<u8>>> {
    let pixels = u64::from(frame.cropped_width()) * u64::from(frame.cropped_height());
    let bytes = pixels.saturating_mul(layout.bytes_per_pixel() as u64);
    let charge = limits.budget.charge(bytes)?;
    let len = usize::try_from(bytes)
        .map_err(|_| at!(HeicError::LimitExceeded("output size overflows usize")))?;
    let mut data = crate::alloc_hevc_zeroed::<u8>(len).map_err(|e| at!(HeicError::from(e)))?;
    write_layout_checked(frame, layout, &mut data, limits, stop)?;
    Ok(Metered::new(data, charge))
}

/// [`write_layout`] 64 rows at a time, checking `stop` before each band, so
/// converting a large frame can be cancelled partway. Each band narrows the
/// frame's crop to its rows, and gets a copy of its rows of the alpha plane,
/// which the conversion indexes from the top of the crop. The frame is left
/// as it was, whatever happens.
pub(crate) fn write_layout_checked(
    frame: &mut crate::hevc::DecodedFrame,
    layout: PixelLayout,
    output: &mut [u8],
    limits: &Limits,
    stop: &dyn Stop,
) -> Result<()> {
    const BAND: u32 = 64;
    let (top, bottom) = (frame.crop_top, frame.crop_bottom);
    let rows = frame.cropped_height();
    let width = frame.cropped_width() as usize;
    let row_bytes = width * layout.bytes_per_pixel();
    let alpha = frame.alpha_plane.take();
    let mut bands = || -> Result<()> {
        let mut row = 0;
        // The charge for the band's copy of the alpha rows, kept with it.
        let mut copied = None;
        while row < rows {
            check_stop(stop)?;
            let band = BAND.min(rows - row);
            frame.crop_top = top + row;
            frame.crop_bottom = bottom + (rows - row - band);
            if let Some(alpha) = &alpha {
                frame.alpha_plane = None;
                copied.take();
                let start = (row as usize * width).min(alpha.len());
                let end = ((row + band) as usize * width).min(alpha.len());
                copied = Some(limits.budget.charge((end - start) as u64 * 2)?);
                frame.alpha_plane = Some(alpha[start..end].to_vec());
            }
            let out = &mut output[row as usize * row_bytes..(row + band) as usize * row_bytes];
            write_layout(frame, layout, out);
            row += band;
        }
        Ok(())
    };
    let result = bands();
    frame.crop_top = top;
    frame.crop_bottom = bottom;
    frame.alpha_plane = alpha;
    result
}

/// Writes `frame`'s visible pixels in `layout` into `output`, exactly as
/// [`to_layout`] makes them.
pub(crate) fn write_layout(
    frame: &crate::hevc::DecodedFrame,
    layout: PixelLayout,
    output: &mut [u8],
) {
    match layout {
        PixelLayout::Rgb8 => frame.write_rgb_into(output),
        PixelLayout::Rgba8 => frame.write_rgba_into(output),
        PixelLayout::Bgr8 => frame.write_bgr_into(output),
        PixelLayout::Bgra8 => frame.write_bgra_into(output),
    };
}

/// Checks that `frame`, which stays allocated, and an output of
/// `bytes_per_pixel` for each of its visible pixels fit `limits` together.
pub(crate) fn check_output(
    limits: &Limits,
    frame: &crate::hevc::DecodedFrame,
    bytes_per_pixel: u64,
) -> Result<()> {
    let pixels = u64::from(frame.cropped_width()) * u64::from(frame.cropped_height());
    limits.check_memory(held_bytes(frame).saturating_add(pixels.saturating_mul(bytes_per_pixel)))
}

/// How many rows of a grid's tiles decode at once, and the limits each tile
/// decodes under then, from [`Grid::bands`].
pub(crate) struct Bands {
    pub(crate) rows: usize,
    pub(crate) limits: Limits,
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    one_row: Limits,
}

impl Bands {
    /// Goes back to a row at a time after a band's tiles were refused for
    /// a limit together, so the band is decoded again as a single thread
    /// would, which gets the same answer. False if it already was.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn narrow_after(&mut self, error: &whereat::At<HeicError>) -> bool {
        if self.rows == 1 || !matches!(error.error(), HeicError::LimitExceeded(_)) {
            return false;
        }
        self.rows = 1;
        self.limits = self.one_row.clone();
        true
    }
}

/// A grid item's layout, read with the checks every way of decoding a grid
/// shares.
pub(crate) struct Grid<'c> {
    pub(crate) rows: u32,
    pub(crate) cols: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) tile_ids: Vec<u32>,
    pub(crate) first_tile: heif::Item<'c>,
    pub(crate) tile_width: u32,
    pub(crate) tile_height: u32,
    /// The data of every tile listing together, which the grid holds while
    /// it decodes.
    tile_bytes: u64,
    /// The part of it copied out of the file, from tiles stored in more
    /// than one extent.
    copied_bytes: u64,
}

impl<'c> Grid<'c> {
    pub(crate) fn parse(
        container: &'c heif::HeifContainer<'_>,
        item: &heif::Item,
        limits: &Limits,
    ) -> Result<Self> {
        let data = item_data(container, item.id, limits)?;
        if data.len() < 8 {
            return Err(at!(HeicError::InvalidData("Grid descriptor too short")));
        }
        let flags = data[1];
        let rows = data[2] as u32 + 1;
        let cols = data[3] as u32 + 1;
        let (width, height) = if (flags & 1) != 0 {
            if data.len() < 12 {
                return Err(at!(HeicError::InvalidData(
                    "Grid descriptor too short for 32-bit dims"
                )));
            }
            (
                u32::from_be_bytes([data[4], data[5], data[6], data[7]]),
                u32::from_be_bytes([data[8], data[9], data[10], data[11]]),
            )
        } else {
            (
                u16::from_be_bytes([data[4], data[5]]) as u32,
                u16::from_be_bytes([data[6], data[7]]) as u32,
            )
        };
        limits.check_dimensions(width, height)?;

        let tile_ids = container.get_item_references(item.id, FourCC::DIMG);
        if tile_ids.len() != (rows * cols) as usize {
            return Err(at!(HeicError::InvalidData("Grid tile count mismatch")));
        }
        let first_tile = container
            .get_item(tile_ids[0])
            .ok_or_else(|| at!(HeicError::InvalidData("Missing tile item")))?;
        let (tile_width, tile_height) = first_tile
            .dimensions
            .ok_or_else(|| at!(HeicError::InvalidData("Missing tile dimensions")))?;
        // The tile size, which the first tile declares for all of them, is
        // checked like a single item's.
        limits.check_dimensions(tile_width, tile_height)?;

        // The same tile can be listed many times, and a tile stored in more
        // than one extent is copied for each listing, so the total is
        // refused before anything is gathered.
        let (mut tile_bytes, mut copied_bytes) = (0u64, 0u64);
        for &id in &tile_ids {
            tile_bytes = tile_bytes.saturating_add(container.item_data_len(id)?);
            copied_bytes = copied_bytes.saturating_add(container.item_data_copy_len(id)?);
        }
        if tile_bytes > container.file_len() as u64 {
            return Err(at!(HeicError::LimitExceeded(
                "grid tile data is larger than the file"
            )));
        }

        Ok(Self {
            rows,
            cols,
            width,
            height,
            tile_ids,
            first_tile,
            tile_width,
            tile_height,
            tile_bytes,
            copied_bytes,
        })
    }

    /// The limits each tile is decoded under while `held` bytes and the
    /// grid's tile data stay allocated. A row's tiles are budgeted as if
    /// they decode together, as they do with `parallel`, so a grid gets the
    /// same answer with or without it. The first tile's SPS is checked here,
    /// so a grid that can't fit is refused before anything is allocated.
    pub(crate) fn tile_limits(&self, limits: &Limits, held: u64) -> Result<Limits> {
        let tile_limits =
            limits.share(held.saturating_add(self.tile_bytes), u64::from(self.cols))?;
        if let Some(bytes) = self
            .first_tile
            .hevc_config
            .and_then(crate::hevc::config_decode_bytes)
        {
            tile_limits.check_memory(bytes)?;
        }
        Ok(tile_limits)
    }

    /// How many rows of tiles to decode at once, and the limits each tile
    /// decodes under then: enough rows to give each of the pool's threads a
    /// tile, as many as fit what's left of the limit beside `held`. A grid
    /// refused for one row is refused the same however many threads there are.
    pub(crate) fn bands(
        &self,
        limits: &Limits,
        held: u64,
        max_threads: Option<usize>,
    ) -> Result<Bands> {
        let one_row = self.tile_limits(limits, held)?;
        #[cfg(feature = "parallel")]
        let threads = max_threads.unwrap_or_else(rayon::current_num_threads);
        #[cfg(not(feature = "parallel"))]
        let threads = {
            let _ = max_threads;
            1usize
        };
        let cols = self.cols as usize;
        let wanted = threads.div_ceil(cols).clamp(1, self.rows as usize);
        let tile_bytes = self
            .first_tile
            .hevc_config
            .and_then(crate::hevc::config_decode_bytes);
        for rows in (2..=wanted).rev() {
            let shared =
                limits.share(held.saturating_add(self.tile_bytes), (cols * rows) as u64)?;
            if tile_bytes.is_none_or(|bytes| shared.check_memory(bytes).is_ok()) {
                return Ok(Bands {
                    rows,
                    limits: shared,
                    one_row,
                });
            }
        }
        Ok(Bands {
            rows: 1,
            limits: one_row.clone(),
            one_row,
        })
    }

    /// Every listing's tile data copied out of the file, to keep after the
    /// file is gone, with the charge for all of it.
    #[cfg(feature = "zencodec")]
    pub(crate) fn owned_tile_data(
        &self,
        container: &heif::HeifContainer<'_>,
        limits: &Limits,
    ) -> Result<Metered<Vec<Vec<u8>>>> {
        let list = (self.tile_ids.len() * core::mem::size_of::<Vec<u8>>()) as u64;
        let charge = limits.budget.charge(list.saturating_add(self.tile_bytes))?;
        let mut tiles = crate::try_with_capacity(self.tile_ids.len())?;
        for &id in &self.tile_ids {
            let tile = match container.get_item_data(id)? {
                Cow::Owned(tile) => tile,
                Cow::Borrowed(data) => {
                    let mut tile = crate::try_with_capacity(data.len())?;
                    tile.extend_from_slice(data);
                    tile
                }
            };
            tiles.push(tile);
        }
        Ok(Metered::new(tiles, charge))
    }

    /// Every listing's tile data, with the charge for the list and for the
    /// tiles copied out of the file.
    pub(crate) fn tile_data<'a>(
        &self,
        container: &heif::HeifContainer<'a>,
        limits: &Limits,
    ) -> Result<Metered<Vec<Cow<'a, [u8]>>>> {
        let list = (self.tile_ids.len() * core::mem::size_of::<Cow<'a, [u8]>>()) as u64;
        let charge = limits
            .budget
            .charge(list.saturating_add(self.copied_bytes))?;
        let mut tiles = crate::try_with_capacity(self.tile_ids.len())?;
        for &id in &self.tile_ids {
            tiles.push(container.get_item_data(id)?);
        }
        Ok(Metered::new(tiles, charge))
    }
}

/// A primary grid whose tiles can be decoded and converted one at a time,
/// which every streaming path checks for the same way.
pub(crate) struct StreamableGrid<'c> {
    pub(crate) item: heif::Item<'c>,
    pub(crate) grid: Grid<'c>,
    /// The tiles' HEVC configuration, the first tile's.
    pub(crate) config: &'c heif::HevcDecoderConfig,
    /// Where the grid's transforms take its samples.
    pub(crate) placement: Placement,
}

impl<'c> StreamableGrid<'c> {
    /// The container's primary image as a grid to stream, or `None` when it
    /// can't be: it isn't a grid, has alpha, has tiles that aren't HEVC, has
    /// subsampled chroma that won't line up tile by tile, or has transforms
    /// when `transforms` is false. Its transforms apply as
    /// `apply_orientation` says.
    pub(crate) fn open(
        container: &'c heif::HeifContainer<'_>,
        limits: &Limits,
        transforms: bool,
        apply_orientation: bool,
    ) -> Result<Option<Self>> {
        let item = container
            .primary_item()
            .ok_or_else(|| at!(HeicError::NoPrimaryImage))?;
        if item.item_type != ItemType::Grid
            || (!transforms && !item.transforms.is_empty())
            || container.auxiliary_of(item.id, &heif::ALPHA_URNS).is_some()
        {
            return Ok(None);
        }
        let grid = Grid::parse(container, &item, limits)?;
        let Some(config) = grid.first_tile.hevc_config else {
            return Ok(None);
        };
        let placement = Placement::of(&item, grid.width, grid.height, apply_orientation)?;
        // Each tile is converted on its own exactly as the whole grid would
        // be, so streaming gives `decode_grid`'s bytes, or isn't done.
        if !placement.converts_exactly(&grid, config.chroma_format) {
            return Ok(None);
        }
        Ok(Some(Self {
            item,
            grid,
            config,
            placement,
        }))
    }
}

/// Core decode-to-frame implementation shared by all entry points. `limits`
/// carry the decode's budget, from [`Limits::metered`].
pub(crate) fn decode_to_frame(
    data: &[u8],
    limits: &Limits,
    stop: &dyn Stop,
    max_threads: Option<usize>,
    backends: &[crate::Backend],
    apply_orientation: bool,
) -> Result<Frame> {
    check_stop(stop)?;

    let container = heif::parse(data, stop)?;
    let primary_item = container
        .primary_item()
        .ok_or_else(|| at!(HeicError::NoPrimaryImage))?;

    // The declared size is checked up front. Memory is checked where each
    // frame is allocated, at the size it really has.
    if let Some((w, h)) = primary_item.dimensions {
        limits.check_dimensions(w, h)?;
    }

    check_stop(stop)?;

    let counter = DerivedCounter::new(0);
    let budget = DecodeBudget::root(&counter, backends).with_apply_orientation(apply_orientation);
    let mut frame = decode_item(&container, &primary_item, budget, limits, stop, max_threads)?;

    check_stop(stop)?;

    // Try to decode alpha plane from auxiliary image.
    let alpha_id = container.auxiliary_of(primary_item.id, &heif::ALPHA_URNS);
    // The alpha image decodes while the frame and the plane it's copied into
    // are held. A broken one is left out, but a stop, a limit or running out
    // of memory ends the decode, rather than returning the image opaque.
    if let Some(alpha_id) = alpha_id {
        let alpha_plane_bytes =
            u64::from(frame.cropped_width()) * u64::from(frame.cropped_height()) * 2;
        let alpha_limits = limits.share(held_bytes(&frame).saturating_add(alpha_plane_bytes), 1)?;
        match decode_alpha_plane(&container, alpha_id, &frame, &alpha_limits, stop, backends) {
            Ok(Some(alpha_plane)) => {
                let (alpha_plane, charge) = alpha_plane.into_parts();
                frame.alpha_plane = Some(alpha_plane);
                frame.absorb(charge);
            }
            Err(e) if e.error().ends_the_decode() => return Err(e),
            Ok(None) | Err(_) => {}
        }
    }

    Ok(frame)
}

/// Decode an item, handling derived image types (iden, grid, iovl).
/// Applies the item's own transforms (clap, irot, imir) after decoding.
fn decode_item(
    container: &heif::HeifContainer<'_>,
    item: &heif::Item,
    budget: DecodeBudget<'_>,
    limits: &Limits,
    stop: &dyn Stop,
    max_threads: Option<usize>,
) -> Result<Frame> {
    if budget.depth > MAX_DERIVED_DEPTH {
        return Err(at!(HeicError::InvalidData(
            "Derived image reference chain too deep"
        )));
    }
    budget.charge()?;

    check_stop(stop)?;

    let mut frame = match item.item_type {
        ItemType::Grid => decode_grid(container, item, budget, limits, stop, max_threads)?,
        ItemType::Iden => decode_iden(container, item, budget, limits, stop, max_threads)?,
        ItemType::Iovl => decode_iovl(container, item, budget, limits, stop, max_threads)?,
        ItemType::Tmap => decode_tmap(container, item, budget, limits, stop, max_threads)?,
        ItemType::Hvc1 | ItemType::Unknown(_) => {
            // HEVC path — Unknown falls through to HEVC for backwards compat.
            // The declared size is checked here, and the decoder checks the
            // frame against `limits` at its coded size before allocating it.
            if let Some((w, h)) = item.dimensions {
                limits.check_dimensions(w, h)?;
            }
            let image_data = item_data(container, item.id, limits)?;
            if let Some(config) = item.hevc_config {
                let (w, h) = item.dimensions.unwrap_or((0, 0));
                crate::backend::decode_one_tile(
                    budget.backends,
                    config,
                    &image_data,
                    w,
                    h,
                    stop,
                    limits,
                )?
            } else if item.item_type == ItemType::Hvc1 {
                // Annex-B raw path: no hvcC config separately, so the
                // dispatcher trait can't be used (every native backend
                // requires VPS/SPS/PPS through HvccParams.nal_units). Stay
                // on the Rust path.
                crate::hevc::decode_limited(&image_data, limits).at()?
            } else {
                return Err(at!(HeicError::UnsupportedCodec(
                    "unknown item type with no decoder config"
                )));
            }
        }
        ItemType::Av01 => {
            #[cfg(feature = "av1")]
            {
                let image_data = item_data(container, item.id, limits)?;
                decode_av1_item(item, &image_data, limits, stop)?
            }
            #[cfg(not(feature = "av1"))]
            {
                return Err(at!(HeicError::UnsupportedCodec(
                    "AV1 codec requires the 'av1' feature"
                )));
            }
        }
        ItemType::Unci => {
            #[cfg(feature = "unci")]
            {
                let image_data = item_data(container, item.id, limits)?;
                decode_unci_item(item, &image_data, limits, stop)?
            }
            #[cfg(not(feature = "unci"))]
            {
                return Err(at!(HeicError::UnsupportedCodec(
                    "uncompressed HEIF requires the 'unci' feature"
                )));
            }
        }
        ItemType::Avc1 => {
            return Err(at!(HeicError::UnsupportedCodec(
                "H.264/AVC codec not supported"
            )));
        }
        ItemType::Jpeg => {
            return Err(at!(HeicError::UnsupportedCodec("JPEG codec not supported")));
        }
        ItemType::Exif | ItemType::Mime => {
            return Err(at!(HeicError::InvalidData(
                "metadata item type cannot be decoded as image"
            )));
        }
    };

    // Set color conversion parameters from colr nclx box if present.
    if let Some(ColorInfo::Nclx {
        full_range,
        matrix_coefficients,
        color_primaries,
        transfer_characteristics,
    }) = container.item_nclx(item.id)
    {
        frame.full_range = *full_range;
        frame.matrix_coeffs = *matrix_coefficients as u8;
        frame.color_primaries = *color_primaries as u8;
        frame.transfer_characteristics = *transfer_characteristics as u8;
    }

    // Apply transformative properties in ipma listing order (HEIF spec requirement).
    // `clap` (clean-aperture crop) always applies; orientation (`irot`/`imir`)
    // is gated by `apply_orientation` at the top level (depth 0). Derived
    // sub-items (depth > 0) always apply their own orientation as part of
    // composition. When orientation is skipped, the pixels stay in stored
    // orientation and the caller reports the orientation on `ImageInfo`.
    let apply_orientation = budget.apply_orientation || budget.depth > 0;
    for transform in &item.transforms {
        if let Transform::CleanAperture(clap) = transform {
            apply_clean_aperture(&mut frame, clap);
            continue;
        }
        // Orientation skipped (apply_orientation == false at the primary item).
        let Some(turn) = turn_for(transform).filter(|_| apply_orientation) else {
            continue;
        };
        // The frame turns a plane at a time, so one new plane is held on top
        // of it at once.
        let plane = largest_plane_bytes(&frame);
        limits.check_memory(held_bytes(&frame).saturating_add(plane))?;
        let _turning = limits.budget.charge(plane)?;
        turn.apply(&mut frame, stop)
            .map_err(crate::error::hevc_at)
            .at()?;
    }

    Ok(frame)
}

/// The rotation or mirror `transform` makes, if it's one heic applies.
fn turn_for(transform: &Transform) -> Option<Turn> {
    match transform {
        Transform::Mirror(mirror) => match mirror.axis {
            0 => Some(Turn::MirrorV),
            1 => Some(Turn::MirrorH),
            _ => None,
        },
        Transform::Rotation(rotation) => match rotation.angle {
            90 => Some(Turn::Cw90),
            180 => Some(Turn::Half),
            270 => Some(Turn::Cw270),
            _ => None,
        },
        Transform::CleanAperture(_) => None,
    }
}

/// Decode an identity-derived image by following dimg references.
fn decode_iden(
    container: &heif::HeifContainer<'_>,
    iden_item: &heif::Item,
    budget: DecodeBudget<'_>,
    limits: &Limits,
    stop: &dyn Stop,
    max_threads: Option<usize>,
) -> Result<Frame> {
    let source_ids = container.get_item_references(iden_item.id, FourCC::DIMG);
    let source_id = source_ids
        .first()
        .ok_or_else(|| at!(HeicError::InvalidData("iden item has no dimg reference")))?;

    let source_item = container
        .get_item(*source_id)
        .ok_or_else(|| at!(HeicError::InvalidData("iden dimg target item not found")))?;

    decode_item(
        container,
        &source_item,
        budget.deeper(),
        limits,
        stop,
        max_threads,
    )
}

/// Decode a `tmap` derived image item (HEIF Amendment 1 / ISO 23008-12:2025).
///
/// The displayed result of a `tmap` item is its **base** image (first `dimg`
/// reference). The other reference is the gain map image, reached via
/// [`DecoderConfig::decode_gain_map`]. The `tmap` payload itself is the
/// ISO 21496-1 binary metadata blob — also surfaced via `decode_gain_map`.
fn decode_tmap(
    container: &heif::HeifContainer<'_>,
    tmap_item: &heif::Item,
    budget: DecodeBudget<'_>,
    limits: &Limits,
    stop: &dyn Stop,
    max_threads: Option<usize>,
) -> Result<Frame> {
    let source_ids = container.get_item_references(tmap_item.id, FourCC::DIMG);
    let &base_id = source_ids
        .first()
        .ok_or_else(|| at!(HeicError::InvalidData("tmap item has no dimg reference")))?;

    let base_item = container
        .get_item(base_id)
        .ok_or_else(|| at!(HeicError::InvalidData("tmap base image not found")))?;

    decode_item(
        container,
        &base_item,
        budget.deeper(),
        limits,
        stop,
        max_threads,
    )
}

/// Decode an image overlay (iovl) by compositing referenced tiles onto a canvas.
fn decode_iovl(
    container: &heif::HeifContainer<'_>,
    iovl_item: &heif::Item,
    budget: DecodeBudget<'_>,
    limits: &Limits,
    stop: &dyn Stop,
    max_threads: Option<usize>,
) -> Result<Frame> {
    let iovl_data = item_data(container, iovl_item.id, limits)?;

    // ISO/IEC 23008-12 ImageOverlay layout (sample-style descriptor, not a
    // FullBox — the version/flags pair is 2 bytes, not 4):
    //   u8 version (=0); u8 flags;
    //   u16 canvas_fill_value[4];           // R/G/B/A or Y/Cb/Cr/A
    //   uN  output_width;  uN  output_height;        // N = (flags&1)? 32 : 16
    //   for tile in dimg: sN horizontal_off; sN vertical_off;
    // libheif always emits four canvas_fill_values; readers must do the same.
    if iovl_data.len() < 2 + 4 * 2 + 4 {
        return Err(at!(HeicError::InvalidData("Overlay descriptor too short")));
    }

    let version = iovl_data[0];
    if version != 0 {
        return Err(at!(HeicError::Unsupported(
            "Overlay descriptor version != 0",
        )));
    }
    let flags = iovl_data[1];
    let large = (flags & 1) != 0;

    let tile_ids = container.get_item_references(iovl_item.id, FourCC::DIMG);
    if tile_ids.is_empty() {
        return Err(at!(HeicError::InvalidData(
            "Overlay has no tile references"
        )));
    }

    let off_size = if large { 4usize } else { 2 };
    let per_tile = 2 * off_size;
    let expected_len = 2 + 8 + 2 * off_size + tile_ids.len() * per_tile;
    if iovl_data.len() < expected_len {
        return Err(at!(HeicError::InvalidData(
            "Overlay descriptor too short for tiles",
        )));
    }

    // Canvas fill values: always 4 u16 entries.
    let mut fill_values = [0u16; 4];
    for (i, v) in fill_values.iter_mut().enumerate() {
        let off = 2 + i * 2;
        *v = u16::from_be_bytes([iovl_data[off], iovl_data[off + 1]]);
    }

    let mut pos = 2 + 8;

    let (canvas_width, canvas_height) = if large {
        let w = u32::from_be_bytes([
            iovl_data[pos],
            iovl_data[pos + 1],
            iovl_data[pos + 2],
            iovl_data[pos + 3],
        ]);
        let h = u32::from_be_bytes([
            iovl_data[pos + 4],
            iovl_data[pos + 5],
            iovl_data[pos + 6],
            iovl_data[pos + 7],
        ]);
        pos += 8;
        (w, h)
    } else {
        let w = u16::from_be_bytes([iovl_data[pos], iovl_data[pos + 1]]) as u32;
        let h = u16::from_be_bytes([iovl_data[pos + 2], iovl_data[pos + 3]]) as u32;
        pos += 4;
        (w, h)
    };

    // Check canvas dimensions against limits
    limits.check_dimensions(canvas_width, canvas_height)?;
    // Nothing could be drawn, so no tile is decoded.
    if canvas_width == 0 || canvas_height == 0 {
        return Err(at!(HeicError::InvalidData("Overlay canvas is empty")));
    }

    // Read per-tile offsets. Small bounded scratch (one entry per dimg tile,
    // and the tile count is bounded by the resource limits), so the per-site
    // default is infallible; an explicit `Fallible` still forces try_reserve.
    let mut offsets: Vec<(i32, i32)> =
        crate::alloc_util::vec_with_capacity(limits.alloc_pref, false, tile_ids.len())?;
    for _ in 0..tile_ids.len() {
        let (x, y) = if large {
            if pos + 8 > iovl_data.len() {
                return Err(at!(HeicError::InvalidData("Overlay offset data truncated")));
            }
            let x = i32::from_be_bytes([
                iovl_data[pos],
                iovl_data[pos + 1],
                iovl_data[pos + 2],
                iovl_data[pos + 3],
            ]);
            let y = i32::from_be_bytes([
                iovl_data[pos + 4],
                iovl_data[pos + 5],
                iovl_data[pos + 6],
                iovl_data[pos + 7],
            ]);
            pos += 8;
            (x, y)
        } else {
            if pos + 4 > iovl_data.len() {
                return Err(at!(HeicError::InvalidData("Overlay offset data truncated")));
            }
            let x = i16::from_be_bytes([iovl_data[pos], iovl_data[pos + 1]]) as i32;
            let y = i16::from_be_bytes([iovl_data[pos + 2], iovl_data[pos + 3]]) as i32;
            pos += 4;
            (x, y)
        };
        offsets.push((x, y));
    }

    // Decode first tile to get format info
    let first_tile_item = container
        .get_item(tile_ids[0])
        .ok_or_else(|| at!(HeicError::InvalidData("Missing overlay tile item")))?;

    let (bit_depth, chroma_format) = if let Some(config) = first_tile_item.hevc_config {
        (config.bit_depth_luma_minus8 + 8, config.chroma_format)
    } else if let Some(config) = first_tile_item.av1_config {
        (config.bit_depth(), config.chroma_format())
    } else {
        // Default to 8-bit 4:2:0 for unknown codecs
        (8u8, 1u8)
    };

    // Each tile decodes on its own while the canvas is held.
    let canvas_bytes = crate::hevc::frame_bytes(canvas_width, canvas_height, chroma_format);
    let tile_limits = limits.share(canvas_bytes, 1)?;
    let canvas_charge = limits.budget.charge(canvas_bytes)?;
    let mut output = crate::hevc::DecodedFrame::with_params(
        canvas_width,
        canvas_height,
        bit_depth,
        chroma_format,
    )
    .map_err(crate::error::at_core)?;

    // Per ISO/IEC 23008-12 the four u16 entries are R/G/B/A in the
    // canvas's *RGB* color space; libheif composites in 4:4:4 RGB and only
    // converts at the end. Since we composite in YCbCr, convert the fill
    // RGB → YCbCr first so background pixels round-trip correctly.
    // libheif uses the high 8 bits of each u16 fill value; we do the same.
    let fill_r = (fill_values[0] >> 8) as u8;
    let fill_g = (fill_values[1] >> 8) as u8;
    let fill_b = (fill_values[2] >> 8) as u8;

    // We need the color-conversion matrix and range to map RGB→YCbCr. They
    // come from the first decoded tile, so decode tile 0 up front, then
    // fill, then blit tile 0 plus the remaining tiles.
    let first_tile = decode_item(
        container,
        &first_tile_item,
        budget.deeper(),
        &tile_limits,
        stop,
        max_threads,
    )?;
    output.full_range = first_tile.full_range;
    output.matrix_coeffs = first_tile.matrix_coeffs;
    let (fill_y, fill_cb, fill_cr) = crate::hevc::color_convert::rgb_to_ycbcr8(
        fill_r,
        fill_g,
        fill_b,
        output.full_range,
        output.matrix_coeffs,
    );
    // Scale 8-bit fill up to the canvas bit depth (no-op for 8-bit canvases).
    let bd_shift = (bit_depth as u32).saturating_sub(8);
    output.y_plane.fill((fill_y as u16) << bd_shift);
    output.cb_plane.fill((fill_cb as u16) << bd_shift);
    output.cr_plane.fill((fill_cr as u16) << bd_shift);

    // Every listing is decoded, even of the same image, so the tiles may hold
    // at most four canvases of pixels between them. Real overlays hold about
    // one, and a file listing one image thousands of times over the same
    // spot would otherwise take hours.
    let most = u64::from(canvas_width) * u64::from(canvas_height) * 4;
    let mut decoded = 0u64;

    // Composite tiles, treating tile 0 specially so we don't decode it twice.
    let mut decoded_first: Option<Frame> = Some(first_tile);
    for (idx, &tile_id) in tile_ids.iter().enumerate() {
        check_stop(stop)?;

        let tile_frame = if idx == 0 {
            decoded_first.take().expect("first tile present")
        } else {
            let tile_item = container
                .get_item(tile_id)
                .ok_or_else(|| at!(HeicError::InvalidData("Missing overlay tile")))?;
            decode_item(
                container,
                &tile_item,
                budget.deeper(),
                &tile_limits,
                stop,
                max_threads,
            )?
        };
        decoded += u64::from(tile_frame.cropped_width()) * u64::from(tile_frame.cropped_height());
        if decoded > most {
            return Err(at!(HeicError::LimitExceeded(
                "overlay tiles hold more than four canvases of pixels"
            )));
        }

        let (off_x, off_y) = offsets[idx];
        // A negative offset places the tile partially off the top/left of the
        // canvas: the on-canvas portion begins `-off_x`/`-off_y` pixels INTO the
        // tile and is drawn at dst (0,0). Clamping dst to 0 WITHOUT advancing
        // the source origin (the old behaviour) drew the tile's own left/top
        // edge at the canvas origin, shifting the whole tile right/down by the
        // offset magnitude — wrong pixels.
        let dst_x = off_x.max(0) as u32;
        let dst_y = off_y.max(0) as u32;
        let src_skip_x = off_x.min(0).unsigned_abs(); // tile cols hidden off the left
        let src_skip_y = off_y.min(0).unsigned_abs(); // tile rows hidden off the top
        let tile_w = tile_frame.cropped_width().saturating_sub(src_skip_x);
        let tile_h = tile_frame.cropped_height().saturating_sub(src_skip_y);

        // Copy luma
        let copy_w = tile_w.min(canvas_width.saturating_sub(dst_x));
        let copy_h = tile_h.min(canvas_height.saturating_sub(dst_y));

        for row in 0..copy_h {
            let src_row = (tile_frame.crop_top + src_skip_y + row) as usize;
            let dst_row = (dst_y + row) as usize;
            for col in 0..copy_w {
                let src_col = (tile_frame.crop_left + src_skip_x + col) as usize;
                let dst_col = (dst_x + col) as usize;
                let src_idx = src_row * tile_frame.y_stride() + src_col;
                let dst_idx = dst_row * output.y_stride() + dst_col;
                if src_idx < tile_frame.y_plane.len() && dst_idx < output.y_plane.len() {
                    output.y_plane[dst_idx] = tile_frame.y_plane[src_idx];
                }
            }
        }

        // Copy chroma
        if chroma_format > 0 {
            let (sub_x, sub_y) = match chroma_format {
                1 => (2u32, 2u32),
                2 => (2, 1),
                3 => (1, 1),
                _ => (2, 2),
            };
            let c_copy_w = copy_w.div_ceil(sub_x);
            let c_copy_h = copy_h.div_ceil(sub_y);
            let c_dst_x = dst_x / sub_x;
            let c_dst_y = dst_y / sub_y;
            let c_src_x = (tile_frame.crop_left + src_skip_x) / sub_x;
            let c_src_y = (tile_frame.crop_top + src_skip_y) / sub_y;

            let src_c_stride = tile_frame.c_stride();
            let dst_c_stride = output.c_stride();

            for row in 0..c_copy_h {
                let src_row = (c_src_y + row) as usize;
                let dst_row = (c_dst_y + row) as usize;
                for col in 0..c_copy_w {
                    let src_col = (c_src_x + col) as usize;
                    let dst_col = (c_dst_x + col) as usize;
                    let src_idx = src_row * src_c_stride + src_col;
                    let dst_idx = dst_row * dst_c_stride + dst_col;
                    if src_idx < tile_frame.cb_plane.len() && dst_idx < output.cb_plane.len() {
                        output.cb_plane[dst_idx] = tile_frame.cb_plane[src_idx];
                        output.cr_plane[dst_idx] = tile_frame.cr_plane[src_idx];
                    }
                }
            }
        }
    }

    Ok(Metered::new(output, canvas_charge))
}

/// AV1 arm of the alpha-plane codec dispatch in [`decode_alpha_plane`].
///
/// `None` when the item carries no av1C config (it isn't an AV1 item).
#[cfg(feature = "av1")]
fn decode_av1_alpha(
    item: &heif::Item,
    image_data: &[u8],
    limits: &Limits,
    stop: &dyn Stop,
) -> Result<Option<Frame>> {
    if item.av1_config.is_some() {
        decode_av1_item(item, image_data, limits, stop).map(Some)
    } else {
        Ok(None)
    }
}

/// AV1 arm of the alpha-plane codec dispatch in [`decode_alpha_plane`].
///
/// Without the `av1` feature a non-HEVC alpha item simply yields no alpha
/// plane, so this is always `None`.
#[cfg(not(feature = "av1"))]
fn decode_av1_alpha(
    _item: &heif::Item,
    _image_data: &[u8],
    _limits: &Limits,
    _stop: &dyn Stop,
) -> Result<Option<Frame>> {
    Ok(None)
}

/// Decode an AV1-coded image item using rav1d-safe.
///
/// Prepends the av1C configOBUs to the image data, feeds the combined OBU
/// stream to the rav1d decoder, and converts the resulting frame to a
/// `DecodedFrame` with Y/Cb/Cr planes.
#[cfg(feature = "av1")]
fn decode_av1_item(
    item: &heif::Item,
    image_data: &[u8],
    limits: &Limits,
    stop: &dyn Stop,
) -> Result<Frame> {
    use rav1d_safe::{Decoder, Planes, Settings};

    let config = item
        .av1_config
        .ok_or_else(|| at!(HeicError::InvalidData("AV1 item has no av1C config")))?;

    // Build combined OBU data: config_obus + image_data
    let total_len = config
        .config_obus
        .len()
        .checked_add(image_data.len())
        .ok_or_else(|| at!(HeicError::LimitExceeded("AV1 OBU data size overflow")))?;
    if total_len > 256 * 1024 * 1024 {
        return Err(at!(HeicError::LimitExceeded(
            "AV1 OBU data exceeds 256 MiB"
        )));
    }

    // Concatenated AV1 payload (config OBUs + image data). Attacker-influenced
    // size (capped at 256 MiB above), so the per-site default is fallible.
    let _obu_charge = limits.budget.charge(total_len as u64)?;
    let mut obu_data: Vec<u8> =
        crate::alloc_util::vec_with_capacity(limits.alloc_pref, true, total_len)?;
    obu_data.extend_from_slice(&config.config_obus);
    obu_data.extend_from_slice(image_data);

    // rav1d's own frame is held while it's copied into ours, so a frame costs
    // twice what ours holds. It's checked against the declared size before
    // decoding, and again against the size rav1d gives back, which is the one
    // allocated. `frame_size_limit` below holds rav1d itself to `max_pixels`.
    let av1_bytes = |w: u32, h: u32, chroma_format: u8| {
        (total_len as u64).saturating_add(crate::hevc::frame_bytes(w, h, chroma_format) * 2)
    };
    if let Some((w, h)) = item.dimensions {
        limits.check_dimensions(w, h)?;
        limits.check_memory(av1_bytes(w, h, config.chroma_format()))?;
    }

    check_stop(stop)?;

    // Set rav1d frame_size_limit from user limits so the decoder rejects
    // oversized frames during OBU parsing, before allocating pixel buffers.
    // Set rav1d frame_size_limit from user limits
    let mut settings = Settings::default();
    if let Some(max_pixels) = limits.max_pixels {
        settings.frame_size_limit = max_pixels.min(u32::MAX as u64) as u32;
    }
    let mut decoder = Decoder::with_settings(settings).map_err(|e| {
        at!(HeicError::InvalidData(match e.error() {
            rav1d_safe::Error::OutOfMemory => "AV1 decoder init: out of memory",
            _ => "AV1 decoder initialization failed",
        }))
    })?;

    // Feed the OBU data
    let frame_opt = decoder
        .decode(&obu_data)
        .map_err(|_| at!(HeicError::InvalidData("AV1 decode failed")))?;

    // Get the frame — it may come from decode() or flush()
    let frame = if let Some(f) = frame_opt {
        f
    } else {
        // Try flushing to get buffered frames
        let flushed = decoder
            .flush()
            .map_err(|_| at!(HeicError::InvalidData("AV1 flush failed")))?;
        flushed
            .into_iter()
            .next()
            .ok_or_else(|| at!(HeicError::InvalidData("AV1 decoder produced no frames")))?
    };

    let width = frame.width();
    let height = frame.height();
    let bit_depth = frame.bit_depth();

    check_stop(stop)?;

    // Map rav1d PixelLayout to our chroma_format
    let chroma_format = match frame.pixel_layout() {
        rav1d_safe::PixelLayout::I400 => 0u8,
        rav1d_safe::PixelLayout::I420 => 1,
        rav1d_safe::PixelLayout::I422 => 2,
        rav1d_safe::PixelLayout::I444 => 3,
    };

    limits.check_dimensions(width, height)?;
    limits.check_memory(av1_bytes(width, height, chroma_format))?;
    let output_charge =
        limits
            .budget
            .charge(crate::hevc::frame_bytes(width, height, chroma_format))?;
    let mut output =
        crate::hevc::DecodedFrame::with_params(width, height, bit_depth, chroma_format)
            .map_err(crate::error::at_core)?;

    // Copy planes from rav1d frame to our DecodedFrame
    match frame.planes() {
        Planes::Depth8(planes) => {
            // Copy Y plane
            let y_view = planes.y();
            for y in 0..height as usize {
                let src_row = y_view.row(y);
                let dst_start = y * output.y_stride();
                for (i, &val) in src_row.iter().take(width as usize).enumerate() {
                    output.y_plane[dst_start + i] = val as u16;
                }
            }

            // Copy Cb/Cr planes if not monochrome
            if chroma_format > 0
                && let (Some(cb_view), Some(cr_view)) = (planes.u(), planes.v())
            {
                let c_height = cb_view.height();
                let c_width = cb_view.width();
                for y in 0..c_height {
                    let cb_row = cb_view.row(y);
                    let cr_row = cr_view.row(y);
                    let dst_start = y * output.c_stride();
                    for (i, (&cb, &cr)) in cb_row
                        .iter()
                        .take(c_width)
                        .zip(cr_row.iter().take(c_width))
                        .enumerate()
                    {
                        output.cb_plane[dst_start + i] = cb as u16;
                        output.cr_plane[dst_start + i] = cr as u16;
                    }
                }
            }
        }
        Planes::Depth16(planes) => {
            // Copy Y plane (16-bit)
            let y_view = planes.y();
            for y in 0..height as usize {
                let src_row = y_view.row(y);
                let dst_start = y * output.y_stride();
                for (i, &val) in src_row.iter().take(width as usize).enumerate() {
                    output.y_plane[dst_start + i] = val;
                }
            }

            // Copy Cb/Cr planes if not monochrome
            if chroma_format > 0
                && let (Some(cb_view), Some(cr_view)) = (planes.u(), planes.v())
            {
                let c_height = cb_view.height();
                let c_width = cb_view.width();
                for y in 0..c_height {
                    let cb_row = cb_view.row(y);
                    let cr_row = cr_view.row(y);
                    let dst_start = y * output.c_stride();
                    for (i, (&cb, &cr)) in cb_row
                        .iter()
                        .take(c_width)
                        .zip(cr_row.iter().take(c_width))
                        .enumerate()
                    {
                        output.cb_plane[dst_start + i] = cb;
                        output.cr_plane[dst_start + i] = cr;
                    }
                }
            }
        }
    }

    // Set color info from the AV1 frame
    let color_info = frame.color_info();
    output.full_range = color_info.color_range == rav1d_safe::ColorRange::Full;
    output.matrix_coeffs = color_info.matrix_coefficients as u8;
    output.color_primaries = color_info.primaries as u8;
    output.transfer_characteristics = color_info.transfer_characteristics as u8;

    Ok(Metered::new(output, output_charge))
}

/// Decode an uncompressed HEIF (unci) image item.
///
/// Handles both compressed (deflate/zlib via zenflate) and raw uncompressed
/// pixel data as defined in ISO 23001-17. Supports pixel-interleaved and
/// component-planar layouts for 8-bit unsigned integer components.
#[cfg(feature = "unci")]
fn decode_unci_item(
    item: &heif::Item,
    image_data: &[u8],
    limits: &Limits,
    stop: &dyn Stop,
) -> Result<Frame> {
    let unc_config = item
        .uncompressed_config
        .ok_or_else(|| at!(HeicError::InvalidData("unci item has no uncC config")))?;

    let (width, height) = item
        .dimensions
        .ok_or_else(|| at!(HeicError::InvalidData("unci item has no dimensions")))?;

    if width == 0 || height == 0 {
        return Err(at!(HeicError::InvalidData("unci item has zero dimensions")));
    }

    limits.check_dimensions(width, height)?;

    let num_components = unc_config.components.len();
    if num_components == 0 {
        return Err(at!(HeicError::InvalidData("unci item has no components")));
    }

    // Calculate expected decompressed size with overflow checks
    let bits_per_pixel: u32 = unc_config
        .components
        .iter()
        .try_fold(0u32, |acc, c| {
            acc.checked_add(c.component_bit_depth_minus_one as u32 + 1)
        })
        .ok_or_else(|| at!(HeicError::InvalidData("unci bit depth overflow")))?;

    // For now, only support 8-bit unsigned integer components
    let all_8bit = unc_config
        .components
        .iter()
        .all(|c| c.component_bit_depth_minus_one == 7 && c.component_format == 0);
    if !all_8bit {
        return Err(at!(HeicError::Unsupported(
            "unci: only 8-bit unsigned integer components supported"
        )));
    }

    let bytes_per_pixel = bits_per_pixel.div_ceil(8);
    let expected_size = (width as u64)
        .checked_mul(height as u64)
        .and_then(|n| n.checked_mul(bytes_per_pixel as u64))
        .ok_or_else(|| at!(HeicError::LimitExceeded("unci decompressed size overflow")))?;

    // Security: limit decompressed size to min(512 MiB, limits.max_memory_bytes)
    let decompress_cap = limits
        .max_memory_bytes
        .map_or(512 * 1024 * 1024, |m| m.min(512 * 1024 * 1024));
    if expected_size > decompress_cap {
        return Err(at!(HeicError::LimitExceeded(
            "unci decompressed size exceeds limit"
        )));
    }
    // The 4:4:4 frame, filled while the decompressed data is still held.
    let decompressed = if item.compression_config.is_some() {
        expected_size
    } else {
        0
    };
    limits.check_memory(crate::hevc::frame_bytes(width, height, 3).saturating_add(decompressed))?;
    let _decompressed_charge = limits.budget.charge(decompressed)?;
    let expected_size = expected_size as usize;

    check_stop(stop)?;

    // Decompress if compression config is present
    let pixel_data: alloc::borrow::Cow<'_, [u8]> = if let Some(cmp_config) = item.compression_config
    {
        // Full decompressed `unci` surface (size bounded above by
        // min(512 MiB, max_memory_bytes)). Untrusted, so default fallible.
        let mut decompressed: Vec<u8> =
            crate::alloc_util::alloc_zeroed(limits.alloc_pref, true, expected_size)?;

        let mut decompressor = zenflate::Decompressor::new();
        let result = match &cmp_config.compression_type.0 {
            b"defl" => decompressor
                .deflate_decompress(image_data, &mut decompressed, stop)
                .map_err(|_| at!(HeicError::InvalidData("unci deflate decompression failed"))),
            b"zlib" => decompressor
                .zlib_decompress(image_data, &mut decompressed, stop)
                .map_err(|_| at!(HeicError::InvalidData("unci zlib decompression failed"))),
            _ => {
                return Err(at!(HeicError::UnsupportedCodec(
                    "unci compression type not supported (only deflate and zlib)"
                )));
            }
        }?;

        decompressed.truncate(result.output_written);
        alloc::borrow::Cow::Owned(decompressed)
    } else {
        // No compression — use raw data
        alloc::borrow::Cow::Borrowed(image_data)
    };

    if pixel_data.len() < expected_size {
        return Err(at!(HeicError::InvalidData(
            "unci decompressed data smaller than expected"
        )));
    }

    // Create output frame — use RGB (chroma_format=3 = 4:4:4) for unci
    let output_charge = limits
        .budget
        .charge(crate::hevc::frame_bytes(width, height, 3))?;
    let mut output = crate::hevc::DecodedFrame::with_params(width, height, 8, 3)
        .map_err(crate::error::at_core)?;

    // Set full-range since unci pixels are typically full-range
    output.full_range = true;

    // Determine component layout → map component indices to R, G, B channels
    // ISO 23001-17 component_index: 0=Y/R, 1=Cb/G, 2=Cr/B, 3=A, 4=R, 5=G, 6=B
    let interleave = unc_config.interleave_type;

    match interleave {
        0 => {
            // Component-planar: each component stored as a complete plane
            let plane_size = (width as usize) * (height as usize);
            for (comp_idx, comp) in unc_config.components.iter().enumerate() {
                check_stop(stop)?;
                let plane_offset = comp_idx * plane_size;
                if plane_offset + plane_size > pixel_data.len() {
                    return Err(at!(HeicError::InvalidData(
                        "unci component plane extends past data"
                    )));
                }
                let plane_data = &pixel_data[plane_offset..plane_offset + plane_size];

                // Map component_index to Y/Cb/Cr plane
                let target = match comp.component_index {
                    0 | 4 => Some(&mut output.y_plane),  // Y or R
                    1 | 5 => Some(&mut output.cb_plane), // Cb or G
                    2 | 6 => Some(&mut output.cr_plane), // Cr or B
                    _ => None,                           // alpha or unknown — skip
                };

                if let Some(target_plane) = target {
                    for (i, &val) in plane_data.iter().enumerate() {
                        if i < target_plane.len() {
                            target_plane[i] = val as u16;
                        }
                    }
                }
            }
        }
        1 => {
            // Pixel-interleaved: R,G,B,R,G,B,...
            let stride = num_components;
            let mut comp_to_plane: [Option<u8>; 8] = [None; 8];
            for (i, comp) in unc_config.components.iter().enumerate() {
                if i < 8 {
                    comp_to_plane[i] = match comp.component_index {
                        0 | 4 => Some(0), // Y/R
                        1 | 5 => Some(1), // Cb/G
                        2 | 6 => Some(2), // Cr/B
                        _ => None,
                    };
                }
            }

            for y in 0..height as usize {
                check_stop(stop)?;
                for x in 0..width as usize {
                    let pixel_offset = (y * width as usize + x) * stride;
                    if pixel_offset + stride > pixel_data.len() {
                        return Err(at!(HeicError::InvalidData("unci pixel data truncated")));
                    }
                    let dst_idx = y * output.y_stride() + x;
                    for (c, &mapping) in comp_to_plane.iter().enumerate().take(num_components) {
                        if let Some(plane_id) = mapping {
                            let val = pixel_data[pixel_offset + c] as u16;
                            match plane_id {
                                0 if dst_idx < output.y_plane.len() => {
                                    output.y_plane[dst_idx] = val;
                                }
                                1 if dst_idx < output.cb_plane.len() => {
                                    output.cb_plane[dst_idx] = val;
                                }
                                2 if dst_idx < output.cr_plane.len() => {
                                    output.cr_plane[dst_idx] = val;
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
        _ => {
            return Err(at!(HeicError::Unsupported(
                "unci interleave type not supported (only component-planar and pixel-interleaved)"
            )));
        }
    }

    // For unci RGB data, set identity matrix (no YCbCr conversion needed)
    // The output planes contain R, G, B directly when component indices are 4, 5, 6
    // or Y, Cb, Cr when indices are 0, 1, 2
    let has_rgb_indices = unc_config
        .components
        .iter()
        .any(|c| c.component_index >= 4 && c.component_index <= 6);

    if has_rgb_indices {
        // Direct RGB in Y/Cb/Cr planes — use identity matrix (0)
        output.matrix_coeffs = 0;
    }

    Ok(Metered::new(output, output_charge))
}

/// Decode a grid-based HEIC image
fn decode_grid(
    container: &heif::HeifContainer<'_>,
    grid_item: &heif::Item,
    budget: DecodeBudget<'_>,
    limits: &Limits,
    stop: &dyn Stop,
    max_threads: Option<usize>,
) -> Result<Frame> {
    let grid = Grid::parse(container, grid_item, limits)?;
    let first_tile = &grid.first_tile;

    // Determine bit depth and chroma format from the tile's codec config
    let (bit_depth, chroma_format) = if let Some(config) = first_tile.hevc_config {
        (config.bit_depth_luma_minus8 + 8, config.chroma_format)
    } else if let Some(config) = first_tile.av1_config {
        (config.bit_depth(), config.chroma_format())
    } else if first_tile.uncompressed_config.is_some() {
        // unci tiles: assume 8-bit RGB (chroma_format 3 = 4:4:4)
        let bd = first_tile
            .uncompressed_config
            .and_then(|c| c.components.first())
            .map(|c| c.component_bit_depth_minus_one + 1)
            .unwrap_or(8);
        (bd, 3)
    } else {
        return Err(at!(HeicError::InvalidData(
            "Missing tile decoder config (no hvcC, av1C, or uncC)"
        )));
    };

    let output_bytes = crate::hevc::frame_bytes(grid.width, grid.height, chroma_format);
    // HEVC tiles decode in parallel, so as many rows as keep the pool busy.
    // Others decode one at a time.
    let threads = if first_tile.hevc_config.is_some() {
        max_threads
    } else {
        Some(1)
    };
    #[cfg_attr(not(feature = "parallel"), allow(unused_mut))]
    let mut bands = grid.bands(limits, output_bytes, threads)?;
    let output_charge = limits.budget.charge(output_bytes)?;
    let mut output =
        crate::hevc::DecodedFrame::with_params(grid.width, grid.height, bit_depth, chroma_format)
            .map_err(crate::error::at_core)?;

    check_stop(stop)?;
    // Only HEVC tiles are decoded from gathered data. Others are decoded as
    // items, which read their own.
    let tile_data = if first_tile.hevc_config.is_some() {
        grid.tile_data(container, limits)?
    } else {
        Metered::new(Vec::new(), Charge::NONE)
    };
    // Each tile is blitted and dropped as soon as it's decoded, so the
    // output and the tiles decoding at once are the most held.
    let mut place = |tile_idx: usize, tile_frame: Frame| -> Result<()> {
        if tile_idx == 0 {
            output.full_range = tile_frame.full_range;
            output.matrix_coeffs = tile_frame.matrix_coeffs;
        }
        blit_tile_to_grid(
            &mut output,
            &tile_frame,
            tile_idx,
            grid.cols,
            grid.tile_width,
            grid.tile_height,
            grid.width,
            grid.height,
            chroma_format,
        );
        Ok(())
    };
    match first_tile.hevc_config {
        #[cfg(feature = "parallel")]
        Some(config) => decode_in_bands(
            &tile_data,
            grid.cols as usize,
            &mut bands,
            config,
            max_threads,
            stop,
            &mut place,
        )?,
        #[cfg(not(feature = "parallel"))]
        Some(config) => {
            for (tile_idx, data) in tile_data.iter().enumerate() {
                check_stop(stop)?;
                let tile_frame = crate::backend::decode_one_tile(
                    budget.backends,
                    config,
                    data,
                    grid.tile_width,
                    grid.tile_height,
                    stop,
                    &bands.limits,
                )?;
                place(tile_idx, tile_frame)?;
            }
        }
        None => {
            for (tile_idx, &tile_id) in grid.tile_ids.iter().enumerate() {
                check_stop(stop)?;
                let tile_item = container
                    .get_item(tile_id)
                    .ok_or_else(|| at!(HeicError::InvalidData("Missing grid tile")))?;
                let tile_frame = decode_item(
                    container,
                    &tile_item,
                    budget.deeper(),
                    &bands.limits,
                    stop,
                    max_threads,
                )?;
                place(tile_idx, tile_frame)?;
            }
        }
    }

    Ok(Metered::new(output, output_charge))
}

/// Where the `index`th grid tile's `visible` samples land along one axis of
/// an output `output` long: the first one and how many fit, or `None` when
/// the tile starts past the output, including offsets past `u32`.
pub(crate) fn tile_span(
    index: u32,
    tile_size: u32,
    visible: u32,
    output: u32,
) -> Option<(u32, u32)> {
    let start = index.checked_mul(tile_size).filter(|&s| s < output)?;
    Some((start, visible.min(output - start)))
}

/// Copy a single decoded tile into the correct position in the output grid frame.
#[allow(clippy::too_many_arguments)]
fn blit_tile_to_grid(
    output: &mut crate::hevc::DecodedFrame,
    tile: &crate::hevc::DecodedFrame,
    tile_idx: usize,
    cols: u32,
    tile_width: u32,
    tile_height: u32,
    output_width: u32,
    output_height: u32,
    chroma_format: u8,
) {
    let tile_row = tile_idx as u32 / cols;
    let tile_col = tile_idx as u32 % cols;
    let (Some((dst_x, copy_w)), Some((dst_y, copy_h))) = (
        tile_span(tile_col, tile_width, tile.cropped_width(), output_width),
        tile_span(tile_row, tile_height, tile.cropped_height(), output_height),
    ) else {
        return;
    };

    let src_y_start = tile.crop_top;
    let src_x_start = tile.crop_left;

    for row in 0..copy_h {
        let src_row = (src_y_start + row) as usize;
        let dst_row = (dst_y + row) as usize;
        for col in 0..copy_w {
            let src_col = (src_x_start + col) as usize;
            let dst_col = (dst_x + col) as usize;

            let src_idx = src_row * tile.y_stride() + src_col;
            let dst_idx = dst_row * output.y_stride() + dst_col;
            output.y_plane[dst_idx] = tile.y_plane[src_idx];
        }
    }

    // Chroma: copy with subsampling
    if chroma_format > 0 {
        let (sub_x, sub_y) = match chroma_format {
            1 => (2u32, 2u32), // 4:2:0
            2 => (2, 1),       // 4:2:2
            3 => (1, 1),       // 4:4:4
            _ => (2, 2),
        };
        let c_copy_w = copy_w.div_ceil(sub_x);
        let c_copy_h = copy_h.div_ceil(sub_y);
        let c_dst_x = dst_x / sub_x;
        let c_dst_y = dst_y / sub_y;
        let c_src_x = src_x_start / sub_x;
        let c_src_y = src_y_start / sub_y;

        let src_c_stride = tile.c_stride();
        let dst_c_stride = output.c_stride();

        for row in 0..c_copy_h {
            let src_row = (c_src_y + row) as usize;
            let dst_row = (c_dst_y + row) as usize;
            for col in 0..c_copy_w {
                let src_col = (c_src_x + col) as usize;
                let dst_col = (c_dst_x + col) as usize;

                let src_idx = src_row * src_c_stride + src_col;
                let dst_idx = dst_row * dst_c_stride + dst_col;
                if src_idx < tile.cb_plane.len() && dst_idx < output.cb_plane.len() {
                    output.cb_plane[dst_idx] = tile.cb_plane[src_idx];
                    output.cr_plane[dst_idx] = tile.cr_plane[src_idx];
                }
            }
        }
    }
}

/// Where a grid's samples land in its output once the grid's own transforms
/// are applied, worked out without turning anything: output
/// `x = x[0] * gx + x[1] * gy + x[2]`, and likewise `y`, for grid sample
/// `(gx, gy)`. Samples landing outside `width`×`height` are cropped away.
#[derive(Clone, Copy)]
pub(crate) struct Placement {
    x: [i64; 3],
    y: [i64; 3],
    width: u32,
    height: u32,
    /// Whether the grid is rotated or mirrored, rather than only cropped.
    turned: bool,
}

impl Placement {
    /// Where `item`'s transforms take the samples of a `width`×`height` grid,
    /// as [`decode_item`] applies them.
    pub(crate) fn of(
        item: &heif::Item,
        width: u32,
        height: u32,
        apply_orientation: bool,
    ) -> Result<Self> {
        // A frame with no planes, to follow its size and crop through.
        let mut shape =
            crate::hevc::DecodedFrame::with_params(1, 1, 8, 0).map_err(crate::error::at_core)?;
        (shape.width, shape.height) = (width, height);
        let (mut x, mut y) = ([1, 0, 0], [0, 1, 0]);
        let mut turned = false;
        for transform in &item.transforms {
            if let Transform::CleanAperture(clap) = transform {
                apply_clean_aperture(&mut shape, clap);
                continue;
            }
            let Some(turn) = turn_for(transform).filter(|_| apply_orientation) else {
                continue;
            };
            let (w, h) = (i64::from(shape.width), i64::from(shape.height));
            let flip = |size: i64, v: [i64; 3]| [-v[0], -v[1], size - 1 - v[2]];
            (x, y) = match turn {
                Turn::Cw90 => (flip(h, y), x),
                Turn::Half => (flip(w, x), flip(h, y)),
                Turn::Cw270 => (y, flip(w, x)),
                Turn::MirrorH => (flip(w, x), y),
                Turn::MirrorV => (x, flip(h, y)),
            };
            turn.reorient(&mut shape);
            turned = true;
        }
        x[2] -= i64::from(shape.crop_left);
        y[2] -= i64::from(shape.crop_top);
        Ok(Self {
            x,
            y,
            width: shape.cropped_width(),
            height: shape.cropped_height(),
            turned,
        })
    }

    /// Whether samples keep their order and only move, as when the grid is
    /// cropped but not turned.
    fn keeps_order(&self) -> bool {
        [self.x[0], self.x[1], self.y[0], self.y[1]] == [1, 0, 0, 1]
    }

    /// Whether converting each of `grid`'s tiles on its own gives exactly
    /// the pixels converting the whole grid would, once placed. Subsampled
    /// chroma lines up only when the tiles start on even samples, and a
    /// turn keeps it lined up only when the grid's sides are even too.
    /// Turning 4:2:2 turns its chroma planes as if they were still 4:2:2,
    /// which tiles converted on their own can't match.
    pub(crate) fn converts_exactly(&self, grid: &Grid<'_>, chroma_format: u8) -> bool {
        let even = |n: u32| n.is_multiple_of(2);
        match chroma_format {
            0 | 3 => true,
            1 => {
                even(grid.tile_width)
                    && even(grid.tile_height)
                    && (!self.turned || (even(grid.width) && even(grid.height)))
            }
            2 => even(grid.tile_width) && !self.turned,
            _ => false,
        }
    }

    /// This placement into a strip of the output `height` rows tall,
    /// starting at row `y`.
    pub(crate) fn strip(&self, y: u32, height: u32) -> Self {
        Self {
            y: [self.y[0], self.y[1], self.y[2] - i64::from(y)],
            height,
            ..*self
        }
    }
}

/// The colour and depth [`decode_grid`] converts a whole grid with, for its
/// tiles to be converted with on their own: the grid's own colour if its
/// `nclx` gives one, else the first tile's.
pub(crate) struct GridColor {
    color: Option<(bool, u8)>,
    bit_depth: u8,
}

impl GridColor {
    pub(crate) fn of(
        container: &heif::HeifContainer<'_>,
        grid: &heif::Item,
        tile_config: &heif::HevcDecoderConfig,
    ) -> Self {
        let color = match container.item_nclx(grid.id) {
            Some(ColorInfo::Nclx {
                full_range,
                matrix_coefficients,
                ..
            }) => Some((*full_range, *matrix_coefficients as u8)),
            _ => None,
        };
        Self {
            color,
            bit_depth: tile_config.bit_depth_luma_minus8 + 8,
        }
    }

    /// Gives `tile` the grid's colour and depth, taking the colour from
    /// `tile` if it's the first and the grid has none of its own.
    pub(crate) fn give(&mut self, tile: &mut crate::hevc::DecodedFrame) {
        let (full_range, matrix_coeffs) = *self
            .color
            .get_or_insert((tile.full_range, tile.matrix_coeffs));
        tile.full_range = full_range;
        tile.matrix_coeffs = matrix_coeffs;
        tile.bit_depth = self.bit_depth;
    }
}

/// Converts the visible `copy_w`×`copy_h` of `tile`, which starts at
/// `(dst_x, dst_y)` in its grid, exactly as the whole grid would be
/// converted, and puts each pixel where `placement` takes it in `output`.
pub(crate) fn place_tile(
    tile: &mut crate::hevc::DecodedFrame,
    (dst_x, dst_y): (u32, u32),
    (copy_w, copy_h): (u32, u32),
    layout: PixelLayout,
    placement: &Placement,
    output: &mut [u8],
    limits: &Limits,
) -> Result<()> {
    let bpp = layout.bytes_per_pixel();
    let width = placement.width as usize;
    let (left, top) = (tile.crop_left, tile.crop_top);
    if placement.keeps_order() {
        // Each row only moves, so whatever of it isn't cropped away is
        // converted straight into the output, one row at a time.
        let start = i64::from(dst_x) + placement.x[2];
        let first = (-start).clamp(0, i64::from(copy_w));
        let end = (i64::from(placement.width) - start).clamp(first, i64::from(copy_w));
        if first == end {
            return Ok(());
        }
        tile.crop_left = left + first as u32;
        tile.crop_right = tile.width.saturating_sub(left + end as u32);
        for ty in 0..copy_h {
            let y = i64::from(dst_y + ty) + placement.y[2];
            if y < 0 || y >= i64::from(placement.height) {
                continue;
            }
            tile.crop_top = top + ty;
            tile.crop_bottom = tile.height.saturating_sub(top + ty + 1);
            let to = (y as usize * width + (start + first) as usize) * bpp;
            let len = (end - first) as usize * bpp;
            write_layout(tile, layout, &mut output[to..to + len]);
        }
        return Ok(());
    }
    // Turned, each pixel goes somewhere else, so the tile is converted into
    // a buffer of its own first.
    tile.crop_right = tile.width.saturating_sub(left).saturating_sub(copy_w);
    tile.crop_bottom = tile.height.saturating_sub(top).saturating_sub(copy_h);
    let len = copy_w as usize * copy_h as usize * bpp;
    let _charge = limits.budget.charge(len as u64)?;
    let mut pixels: Vec<u8> = crate::try_with_capacity(len)?;
    pixels.resize(len, 0);
    write_layout(tile, layout, &mut pixels);
    if copy_w == 0 || copy_h == 0 {
        return Ok(());
    }
    // The tile lands on a rectangle of the output, which is filled a row at
    // a time, so the writes run in order and the reads step through the
    // tile's own small buffer.
    let at = |c: [i64; 3], gx: u32, gy: u32| c[0] * i64::from(gx) + c[1] * i64::from(gy) + c[2];
    let (far_x, far_y) = (dst_x + copy_w - 1, dst_y + copy_h - 1);
    let xs = [at(placement.x, dst_x, dst_y), at(placement.x, far_x, far_y)];
    let ys = [at(placement.y, dst_x, dst_y), at(placement.y, far_x, far_y)];
    let x0 = xs[0].min(xs[1]).max(0);
    let x1 = xs[0].max(xs[1]).min(i64::from(placement.width) - 1);
    let y0 = ys[0].min(ys[1]).max(0);
    let y1 = ys[0].max(ys[1]).min(i64::from(placement.height) - 1);
    if x0 > x1 || y0 > y1 {
        return Ok(());
    }
    // A turn's matrix is its own transpose's inverse, which takes an output
    // pixel back to the grid sample it came from.
    let [a, b, _] = placement.x;
    let [d, e, _] = placement.y;
    let source = |x: i64, y: i64| {
        let (dx, dy) = (x - placement.x[2], y - placement.y[2]);
        let (gx, gy) = (a * dx + d * dy, b * dx + e * dy);
        (gy - i64::from(dst_y)) * i64::from(copy_w) + (gx - i64::from(dst_x))
    };
    // Each step right in the output moves `a` across and `b` down the tile.
    let step = (b * i64::from(copy_w) + a) as isize;
    for y in y0..=y1 {
        let from = source(x0, y) as isize;
        let row =
            &mut output[(y as usize * width + x0 as usize) * bpp..][..(x1 - x0 + 1) as usize * bpp];
        match bpp {
            3 => copy_stepping::<3>(row, &pixels, from, step),
            _ => copy_stepping::<4>(row, &pixels, from, step),
        }
    }
    Ok(())
}

/// Fills `row` with the `N`-byte pixels of `pixels` from pixel `from` on,
/// moving `step` pixels between each. `N` is a constant so each copy is a
/// few moves rather than a call.
fn copy_stepping<const N: usize>(row: &mut [u8], pixels: &[u8], from: isize, step: isize) {
    let mut from = from;
    for pixel in row.as_chunks_mut::<N>().0 {
        let f = from as usize * N;
        pixel.copy_from_slice(&pixels[f..f + N]);
        from += step;
    }
}

/// Where a streamed grid's pixels go.
pub(crate) enum GridOutput<'a> {
    /// A buffer the caller made, at least as large as the image.
    Caller(&'a mut [u8]),
    /// A buffer made for the image and charged to the decode's budget, left
    /// in the slot once the grid is found to stream.
    Own(&'a mut Option<Metered<Vec<u8>>>),
}

/// Try to decode a grid image directly into an RGB output buffer,
/// bypassing intermediate full-frame YCbCr assembly. Each tile is converted
/// on its own and its pixels put where the grid's transforms, if any, take
/// them.
///
/// Returns `Ok(None)` if the image is not eligible for streaming (not a
/// grid, has alpha, or has chroma whose tiles can't be converted on their
/// own exactly). Returns `Ok(Some((w, h)))` on success with the streaming
/// path.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_decode_grid_streaming(
    data: &[u8],
    limits: &Limits,
    stop: &dyn Stop,
    layout: PixelLayout,
    output: GridOutput<'_>,
    max_threads: Option<usize>,
    backends: &[crate::Backend],
    apply_orientation: bool,
) -> Result<Option<(u32, u32)>> {
    // `backends` is only consumed by the sequential fallback path that is
    // cfg-gated to `not(feature = "parallel")`. Silence unused-var warning
    // when parallel is on.
    let _ = backends;

    check_stop(stop)?;

    let container = heif::parse(data, stop)?;
    let Some(StreamableGrid {
        item: primary_item,
        grid,
        config: tile_config,
        placement,
    }) = StreamableGrid::open(&container, limits, true, apply_orientation)?
    else {
        return Ok(None);
    };
    let cols = grid.cols as usize;
    let (tile_width, tile_height) = (grid.tile_width, grid.tile_height);

    // Check output buffer size
    let bpp = layout.bytes_per_pixel();
    let required = (placement.width as usize)
        .checked_mul(placement.height as usize)
        .and_then(|n| n.checked_mul(bpp))
        .ok_or_else(|| {
            at!(HeicError::LimitExceeded(
                "output buffer size overflows usize",
            ))
        })?;
    if let GridOutput::Caller(buf) = &output
        && buf.len() < required
    {
        return Err(at!(HeicError::BufferTooSmall {
            required,
            actual: buf.len(),
        }));
    }

    // Only the tile data, the pixels of a turned tile being placed, and an
    // output of heic's own are held alongside the tiles.
    let placing = if placement.keeps_order() {
        0
    } else {
        u64::from(tile_width) * u64::from(tile_height) * bpp as u64
    };
    let own = matches!(output, GridOutput::Own(_));
    let held = placing + if own { required as u64 } else { 0 };
    #[cfg_attr(not(feature = "parallel"), allow(unused_mut))]
    let mut bands = grid.bands(limits, held, max_threads)?;
    let output: &mut [u8] = match output {
        GridOutput::Caller(buf) => buf,
        GridOutput::Own(slot) => {
            let charge = limits.budget.charge(required as u64)?;
            let buf =
                crate::alloc_hevc_zeroed::<u8>(required).map_err(|e| at!(HeicError::from(e)))?;
            slot.insert(Metered::new(buf, charge)).as_mut_slice()
        }
    };
    let mut color = GridColor::of(&container, &primary_item, tile_config);

    // Collect tile data
    check_stop(stop)?;
    let tile_data_list = grid.tile_data(&container, limits)?;

    // Each tile is color-converted straight into the output, then dropped.
    let mut put = |index: usize, mut tile: Frame| -> Result<()> {
        let (col, row) = ((index % cols) as u32, (index / cols) as u32);
        color.give(&mut tile);
        let (Some((dst_x, copy_w)), Some((dst_y, copy_h))) = (
            tile_span(col, tile_width, tile.cropped_width(), grid.width),
            tile_span(row, tile_height, tile.cropped_height(), grid.height),
        ) else {
            return Ok(());
        };
        place_tile(
            &mut tile,
            (dst_x, dst_y),
            (copy_w, copy_h),
            layout,
            &placement,
            output,
            limits,
        )
    };

    #[cfg(feature = "parallel")]
    decode_in_bands(
        &tile_data_list,
        cols,
        &mut bands,
        tile_config,
        max_threads,
        stop,
        &mut put,
    )?;

    #[cfg(not(feature = "parallel"))]
    {
        let _ = max_threads; // unused without parallel feature
        for (index, tile_data) in tile_data_list.iter().enumerate() {
            check_stop(stop)?;
            let tile = crate::backend::decode_one_tile(
                backends,
                tile_config,
                tile_data,
                tile_width,
                tile_height,
                stop,
                &bands.limits,
            )?;
            put(index, tile)?;
        }
    }

    Ok(Some((placement.width, placement.height)))
}

/// Try to decode a grid image with row-level streaming to a sink.
///
/// Calls [`RowSink::demand()`](crate::RowSink::demand) for each tile-row and
/// writes color-converted pixels directly. Returns `Ok(None)` if the image
/// is not eligible for streaming (not a grid, has transforms, has alpha).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_decode_grid_to_sink(
    data: &[u8],
    limits: &Limits,
    stop: &dyn Stop,
    layout: PixelLayout,
    sink: &mut dyn crate::RowSink,
    max_threads: Option<usize>,
    backends: &[crate::Backend],
) -> Result<Option<(u32, u32)>> {
    // `backends` is only consumed by the sequential fallback path that is
    // cfg-gated to `not(feature = "parallel")`. Silence unused-var warning
    // when parallel is on.
    let _ = backends;

    check_stop(stop)?;

    let container = heif::parse(data, stop)?;
    // Strips come out top to bottom, so a turned or cropped grid isn't
    // streamed here.
    let Some(StreamableGrid {
        item: primary_item,
        grid,
        config: tile_config,
        placement: upright,
    }) = StreamableGrid::open(&container, limits, false, true)?
    else {
        return Ok(None);
    };
    let (rows, cols) = (grid.rows, grid.cols);
    let (output_width, output_height) = (grid.width, grid.height);
    let (tile_width, tile_height) = (grid.tile_width, grid.tile_height);
    let bpp = layout.bytes_per_pixel();
    // The strips are the sink's, so only the tile data is held alongside.
    let tile_limits = grid.tile_limits(limits, 0)?;
    let mut color = GridColor::of(&container, &primary_item, tile_config);

    // Collect tile data
    check_stop(stop)?;
    let tile_data_list = grid.tile_data(&container, limits)?;

    // Stream tile-rows: decode one row at a time, write to sink, drop
    for row in 0..rows {
        check_stop(stop)?;

        let row_start = row as usize * cols as usize;
        let row_end = row_start + cols as usize;

        // Calculate strip height (last row may be clipped)
        let strip_h = tile_height.min(output_height.saturating_sub(row * tile_height));
        if strip_h == 0 {
            break;
        }

        let y_offset = row * tile_height;
        let min_bytes = output_width as usize * strip_h as usize * bpp;
        let strip_buf = sink.try_demand(y_offset, strip_h, min_bytes)?;
        if strip_buf.len() < min_bytes {
            return Err(at!(HeicError::BufferTooSmall {
                required: min_bytes,
                actual: strip_buf.len(),
            }));
        }
        let strip = upright.strip(y_offset, strip_h);

        // Decode tiles for this row
        #[cfg(feature = "parallel")]
        let row_tiles: Vec<Frame> = decode_tiles_parallel(
            &tile_data_list[row_start..row_end],
            tile_config,
            max_threads,
            stop,
            &tile_limits,
        )?;

        #[cfg(not(feature = "parallel"))]
        let row_tiles: Vec<Frame> = {
            let _ = max_threads; // unused without parallel feature
            tile_data_list[row_start..row_end]
                .iter()
                .map(|tile_data| {
                    crate::backend::decode_one_tile(
                        backends,
                        tile_config,
                        tile_data,
                        tile_width,
                        tile_height,
                        stop,
                        &tile_limits,
                    )
                })
                .collect::<Result<_>>()?
        };

        // Color-convert each tile directly into the strip buffer
        for (col, mut tile_frame) in row_tiles.into_iter().enumerate() {
            color.give(&mut tile_frame);
            let Some((dst_x, copy_w)) = tile_span(
                col as u32,
                tile_width,
                tile_frame.cropped_width(),
                output_width,
            ) else {
                continue;
            };
            let copy_h = tile_frame.cropped_height().min(strip_h);
            place_tile(
                &mut tile_frame,
                (dst_x, y_offset),
                (copy_w, copy_h),
                layout,
                &strip,
                strip_buf,
                limits,
            )?;
        }
    }

    Ok(Some((output_width, output_height)))
}

/// Decode an auxiliary alpha plane and return it sized to match the primary frame.
///
/// Returns the alpha plane as a Vec<u16> with one value per cropped pixel,
/// or `None` when the item isn't one heic can decode as alpha.
fn decode_alpha_plane(
    container: &heif::HeifContainer<'_>,
    alpha_id: u32,
    primary_frame: &crate::hevc::DecodedFrame,
    limits: &Limits,
    stop: &dyn Stop,
    backends: &[crate::Backend],
) -> Result<Option<Metered<Vec<u16>>>> {
    let Some(alpha_item) = container.get_item(alpha_id) else {
        return Ok(None);
    };
    let alpha_data = item_data(container, alpha_id, limits)?;

    // `limits` already leaves out the primary frame and the alpha plane, and
    // the decoder checks the alpha frame against it at its coded size.
    if let Some((w, h)) = alpha_item.dimensions {
        limits.check_dimensions(w, h)?;
    }

    check_stop(stop)?;

    // Multi-codec dispatch: try HEVC first, then AV1 (`decode_av1_alpha` is
    // `None` for a non-AV1 item, and always `None` without the `av1` feature).
    let alpha_frame = match alpha_item.hevc_config {
        Some(config) => {
            let (w, h) = alpha_item.dimensions.unwrap_or((0, 0));
            crate::backend::decode_one_tile(backends, config, &alpha_data, w, h, stop, limits)?
        }
        None => match decode_av1_alpha(&alpha_item, &alpha_data, limits, stop)? {
            Some(frame) => frame,
            None => return Ok(None),
        },
    };

    let primary_w = primary_frame.cropped_width();
    let primary_h = primary_frame.cropped_height();
    let alpha_w = alpha_frame.cropped_width();
    let alpha_h = alpha_frame.cropped_height();

    let total_pixels = u64::from(primary_w) * u64::from(primary_h);
    let plane_charge = limits.budget.charge(total_pixels * 2)?;
    let total_pixels = usize::try_from(total_pixels)
        .map_err(|_| at!(HeicError::LimitExceeded("alpha plane is too large")))?;
    // Full-image alpha plane, sized from the (untrusted) primary dimensions →
    // default fallible.
    let mut alpha_plane: Vec<u16> =
        crate::alloc_util::vec_with_capacity(limits.alloc_pref, true, total_pixels)?;

    if alpha_w == primary_w && alpha_h == primary_h {
        // Same dimensions — direct copy of Y plane from cropped region.
        // Promote each coordinate to usize before multiplication so the
        // index cannot wrap when alpha_frame.width is large.
        let y_start = alpha_frame.crop_top;
        let x_start = alpha_frame.crop_left;
        let stride = alpha_frame.width as usize;
        for y in 0..primary_h {
            check_stop(stop)?;
            for x in 0..primary_w {
                let src_idx =
                    (y_start as usize + y as usize) * stride + (x_start as usize + x as usize);
                alpha_plane.push(alpha_frame.y_plane[src_idx]);
            }
        }
    } else {
        // Different dimensions — bilinear resize
        for dy in 0..primary_h {
            check_stop(stop)?;
            for dx in 0..primary_w {
                let sx = (dx as f64) * (alpha_w as f64 - 1.0) / (primary_w as f64 - 1.0).max(1.0);
                let sy = (dy as f64) * (alpha_h as f64 - 1.0) / (primary_h as f64 - 1.0).max(1.0);

                let x0 = floor_f64(sx) as u32;
                let y0 = floor_f64(sy) as u32;
                let x1 = (x0 + 1).min(alpha_w - 1);
                let y1 = (y0 + 1).min(alpha_h - 1);
                let fx = sx - x0 as f64;
                let fy = sy - y0 as f64;

                let stride = alpha_frame.width as usize;
                let off_y = alpha_frame.crop_top as usize;
                let off_x = alpha_frame.crop_left as usize;

                let get = |px: u32, py: u32| -> f64 {
                    let idx = (off_y + py as usize) * stride + (off_x + px as usize);
                    alpha_frame.y_plane.get(idx).copied().unwrap_or(0) as f64
                };

                let v00 = get(x0, y0);
                let v10 = get(x1, y0);
                let v01 = get(x0, y1);
                let v11 = get(x1, y1);

                let val = v00 * (1.0 - fx) * (1.0 - fy)
                    + v10 * fx * (1.0 - fy)
                    + v01 * (1.0 - fx) * fy
                    + v11 * fx * fy;

                alpha_plane.push(round_f64(val) as u16);
            }
        }
    }

    Ok(Some(Metered::new(alpha_plane, plane_charge)))
}

/// Decode the HDR gain map from a HEIC/HEIF file.
///
/// Detects both gain map carriage mechanisms:
/// 1. **Apple aux item** (iOS 14+) — `urn:com:apple:photo:2020:aux:hdrgainmap`
///    auxiliary image with XMP metadata. The grayscale Y plane is the gain
///    map; metadata is parsed from `xmp`.
/// 2. **HEIF Amendment 1 `tmap`** (ISO 23008-12:2025) — `tmap` derived image
///    item whose payload is the ISO 21496-1 binary blob (AVIF tmap variant).
///    `dimg` references point at `[base_image, gain_map_image]`; the second
///    reference is decoded as the grayscale gain map.
///
/// The Apple path is preferred when both are present.
pub(crate) fn decode_gain_map(
    data: &[u8],
    limits: &Limits,
    backends: &[crate::Backend],
) -> Result<Metered<HdrGainMap>> {
    let container = heif::parse(data, &Unstoppable)?;
    let primary_item = container
        .primary_item()
        .ok_or_else(|| at!(HeicError::NoPrimaryImage))?;

    // 1. Prefer the ISO 21496-1 `tmap` derived item (HEIF Amendment 1 — the
    //    cross-vendor standard). Apple "Adaptive HDR" (iOS 18+) and Samsung HDR
    //    files carry it, and it yields parseable ISO 21496-1 metadata
    //    (`iso21496`). Checked BEFORE the legacy Apple aux so dual-format files
    //    — which embed both a `tmap` and the proprietary `aux:hdrgainmap` for
    //    back-compat — surface the standard metadata (a consistent
    //    tmap-image + tmap-metadata pair) instead of the proprietary aux
    //    headroom, which carries no ISO 21496-1 binary.
    if let Some((tmap_item, gainmap_id, iso_bytes)) = find_tmap_gain_map(&container) {
        let gainmap_item = container
            .get_item(gainmap_id)
            .ok_or_else(|| at!(HeicError::InvalidData("Missing tmap gain map item")))?;
        // Optional XMP attached to the tmap item itself (rare but allowed).
        return decode_gainmap_image_item(
            &container,
            &gainmap_item,
            container.find_xmp_for_item(tmap_item),
            Some(iso_bytes),
            GainMapOrigin::HeifTmap,
            limits,
            backends,
        );
    }

    // 2. Legacy Apple `aux:hdrgainmap` fallback (pre-iOS-18). Proprietary
    //    headroom metadata lives in XMP-RDF; there is no ISO 21496-1 binary, so
    //    `iso21496` is `None` and the origin is `AppleAuxItem`.
    if let Some(&gainmap_id) = container
        .find_auxiliary_items(primary_item.id, "urn:com:apple:photo:2020:aux:hdrgainmap")
        .first()
    {
        let gainmap_item = container
            .get_item(gainmap_id)
            .ok_or_else(|| at!(HeicError::InvalidData("Missing gain map item")))?;
        return decode_gainmap_image_item(
            &container,
            &gainmap_item,
            container.find_xmp_for_item(gainmap_id),
            None,
            GainMapOrigin::AppleAuxItem,
            limits,
            backends,
        );
    }

    Err(at!(HeicError::InvalidData("No HDR gain map found")))
}

/// Locate a `tmap` derived item plus its gain map image reference, if any.
///
/// Returns `(tmap_item_id, gainmap_item_id, iso21496_bytes)`. Per
/// av1-avif §4.2.2 and ISO 21496-1, `tmap` references `[base, gainmap]`
/// via `dimg`; the second reference is the gain map image.
pub(crate) fn find_tmap_gain_map<'a>(
    container: &heif::HeifContainer<'a>,
) -> Option<(u32, u32, Cow<'a, [u8]>)> {
    for tmap in container.items().filter(|i| i.item_type == ItemType::Tmap) {
        let refs = container.get_item_references(tmap.id, FourCC::DIMG);
        // Need at least two references (base + gain map); skip otherwise.
        let &gainmap_id = refs.get(1)?;
        let iso_bytes = container.get_item_data(tmap.id).ok()?;
        if iso_bytes.is_empty() {
            continue;
        }
        return Some((tmap.id, gainmap_id, iso_bytes));
    }
    None
}

/// Shared post-processing: decode the gain map HEVC item, take its Y plane,
/// scale to 8-bit, and assemble the public [`HdrGainMap`].
fn decode_gainmap_image_item(
    container: &heif::HeifContainer<'_>,
    gainmap_item: &heif::Item,
    xmp: Option<Cow<'_, [u8]>>,
    iso21496: Option<Cow<'_, [u8]>>,
    origin: GainMapOrigin,
    limits: &Limits,
    backends: &[crate::Backend],
) -> Result<Metered<HdrGainMap>> {
    let counter = DerivedCounter::new(0);
    let frame = decode_item(
        container,
        gainmap_item,
        DecodeBudget::root(&counter, backends),
        limits,
        &Unstoppable,
        None,
    )?;
    check_output(limits, &frame, 1)?;

    let width = frame.cropped_width();
    let height = frame.cropped_height();
    let bit_depth = frame.bit_depth;

    let total_pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| at!(HeicError::LimitExceeded("gain map dimensions overflow")))?;

    let max_val = ((1u32 << bit_depth) - 1) as u32;
    let y_start = frame.crop_top;
    let x_start = frame.crop_left;

    // What the gain map keeps: its plane, and its own copies of its metadata.
    let metadata = xmp.as_ref().map_or(0, |m| m.len()) + iso21496.as_ref().map_or(0, |m| m.len());
    let charge = limits.budget.charge((total_pixels + metadata) as u64)?;
    // Full-image gain-map grayscale plane. Direct-API path (no caller
    // AllocPreference reaches here), so `CodecDefault` resolves to this site's
    // own default: fallible, because `total_pixels` is image-sized.
    let mut grayscale: Vec<u8> = crate::alloc_util::vec_with_capacity(
        crate::alloc_util::AllocPreference::CodecDefault,
        true,
        total_pixels,
    )?;

    for y in 0..height {
        for x in 0..width {
            let src_idx = ((y_start + y) * frame.width + (x_start + x)) as usize;
            let raw = frame.y_plane[src_idx] as u32;
            let val = if bit_depth == 8 {
                raw as u8
            } else {
                ((raw * 255 + max_val / 2) / max_val) as u8
            };
            grayscale.push(val);
        }
    }

    let gain_map = HdrGainMap {
        data: grayscale,
        width,
        height,
        bit_depth,
        xmp: xmp.map(Cow::into_owned),
        iso21496: iso21496.map(Cow::into_owned),
        origin,
    };
    Ok(Metered::new(gain_map, charge))
}

/// Check if the primary image has an HDR gain map, by either mechanism.
pub(crate) fn has_gain_map(data: &[u8]) -> Result<bool> {
    let container = heif::parse(data, &Unstoppable)?;
    let primary_item = container
        .primary_item()
        .ok_or_else(|| at!(HeicError::NoPrimaryImage))?;

    if !container
        .find_auxiliary_items(primary_item.id, "urn:com:apple:photo:2020:aux:hdrgainmap")
        .is_empty()
    {
        return Ok(true);
    }
    Ok(find_tmap_gain_map(&container).is_some())
}

/// Apply clean aperture (clap box) crop to a decoded frame
fn apply_clean_aperture(frame: &mut crate::hevc::DecodedFrame, clap: &CleanAperture) {
    let conf_width = frame.cropped_width();
    let conf_height = frame.cropped_height();

    let clean_width = clap.width_n.checked_div(clap.width_d).unwrap_or(conf_width);
    let clean_height = clap
        .height_n
        .checked_div(clap.height_d)
        .unwrap_or(conf_height);

    if clean_width >= conf_width && clean_height >= conf_height {
        return;
    }

    let horiz_off_pixels = if clap.horiz_off_d > 0 {
        (clap.horiz_off_n as f64) / (clap.horiz_off_d as f64)
    } else {
        0.0
    };
    let vert_off_pixels = if clap.vert_off_d > 0 {
        (clap.vert_off_n as f64) / (clap.vert_off_d as f64)
    } else {
        0.0
    };

    // Clamp the offsets to the available crop budget. `horiz_off`/`vert_off`
    // come straight from the clap box and are unbounded, so without the
    // `.min()` a crafted clap inflated `extra_left`/`extra_top` past the frame
    // dimensions; a later `irot` then swapped a huge offset into
    // crop_right/crop_bottom and the YCbCr→RGB `width - crop_right` underflowed
    // (panic/OOB). Clamping extra_left to [0, conf_width-clean_width] keeps
    // extra_left+extra_right == conf_width-clean_width exactly, so the total
    // crop can never exceed the frame size. (`as u32` already saturates a
    // negative round to 0.)
    let max_extra_horiz = conf_width.saturating_sub(clean_width);
    let max_extra_vert = conf_height.saturating_sub(clean_height);
    let extra_left = (round_f64((conf_width as f64 - clean_width as f64) / 2.0 + horiz_off_pixels)
        as u32)
        .min(max_extra_horiz);
    let extra_top = (round_f64((conf_height as f64 - clean_height as f64) / 2.0 + vert_off_pixels)
        as u32)
        .min(max_extra_vert);
    let extra_right = max_extra_horiz.saturating_sub(extra_left);
    let extra_bottom = max_extra_vert.saturating_sub(extra_top);

    frame.crop_left += extra_left;
    frame.crop_right += extra_right;
    frame.crop_top += extra_top;
    frame.crop_bottom += extra_bottom;
}

/// Extract EXIF TIFF data from HEIC container
pub(crate) fn extract_exif<'a>(data: &'a [u8]) -> Result<Option<Cow<'a, [u8]>>> {
    Ok(heif::parse(data, &Unstoppable)?.exif())
}

/// Decode thumbnail image from HEIC container
pub(crate) fn decode_thumbnail(
    data: &[u8],
    layout: PixelLayout,
    backends: &[crate::Backend],
) -> Result<Option<DecodeOutput>> {
    let container = heif::parse(data, &Unstoppable)?;
    let primary_item = container
        .primary_item()
        .ok_or_else(|| at!(HeicError::NoPrimaryImage))?;

    let thumb_ids = container.find_thumbnails(primary_item.id);
    let Some(&thumb_id) = thumb_ids.first() else {
        return Ok(None);
    };

    let thumb_item = container
        .get_item(thumb_id)
        .ok_or_else(|| at!(HeicError::InvalidData("Thumbnail item not found")))?;

    let limits = DEFAULT_LIMITS.metered();
    let counter = DerivedCounter::new(0);
    let mut frame = decode_item(
        &container,
        &thumb_item,
        DecodeBudget::root(&counter, backends),
        &limits,
        &Unstoppable,
        None,
    )?;
    check_output(&limits, &frame, layout.bytes_per_pixel() as u64)?;

    Ok(Some(DecodeOutput {
        data: to_layout(&mut frame, layout, &limits, &Unstoppable)?.into_inner(),
        width: frame.cropped_width(),
        height: frame.cropped_height(),
        layout,
    }))
}

/// Extract XMP XML data from HEIC container
pub(crate) fn extract_xmp<'a>(data: &'a [u8]) -> Result<Option<Cow<'a, [u8]>>> {
    Ok(heif::parse(data, &Unstoppable)?.xmp())
}

/// List all auxiliary images linked to the primary item.
pub(crate) fn list_auxiliary_images(data: &[u8]) -> Result<Vec<crate::AuxiliaryImageDescriptor>> {
    use crate::auxiliary::AuxiliaryImageType;

    let container = heif::parse(data, &Unstoppable)?;
    let primary_item = container
        .primary_item()
        .ok_or_else(|| at!(HeicError::NoPrimaryImage))?;

    let aux_items = container.find_all_auxiliary_items(primary_item.id);

    let mut result = Vec::new();
    for (item_id, urn) in aux_items {
        let aux_type = AuxiliaryImageType::from_urn(&urn);
        let item = container.get_item(item_id);
        let dimensions = item.and_then(|it| it.dimensions);
        result.push(crate::AuxiliaryImageDescriptor {
            aux_type,
            item_id,
            dimensions,
        });
    }

    Ok(result)
}

/// Check if the primary image has a depth auxiliary image.
pub(crate) fn has_depth(data: &[u8]) -> Result<bool> {
    let container = heif::parse(data, &Unstoppable)?;
    let primary_item = container
        .primary_item()
        .ok_or_else(|| at!(HeicError::NoPrimaryImage))?;

    Ok(container
        .auxiliary_of(primary_item.id, &heif::DEPTH_URNS)
        .is_some())
}

/// Decode the depth map auxiliary image.
pub(crate) fn decode_depth(
    data: &[u8],
    limits: &Limits,
    backends: &[crate::Backend],
) -> Result<crate::DepthMap> {
    use crate::auxiliary::{AuxiliaryImageType, parse_depth_representation_info};

    let container = heif::parse(data, &Unstoppable)?;
    let primary_item = container
        .primary_item()
        .ok_or_else(|| at!(HeicError::NoPrimaryImage))?;

    // Find depth auxiliary item (try MPEG URN first, then CICP URN)
    let depth_id = container
        .auxiliary_of(primary_item.id, &heif::DEPTH_URNS)
        .ok_or_else(|| at!(HeicError::InvalidData("no depth auxiliary image found")))?;

    let depth_item = container
        .get_item(depth_id)
        .ok_or_else(|| at!(HeicError::InvalidData("depth item not found")))?;

    // Parse depth representation info from auxC subtype data
    let depth_info = depth_item
        .auxiliary_type_property
        .map(|atp| {
            let _ = AuxiliaryImageType::from_urn(&atp.aux_type); // validates it's depth
            parse_depth_representation_info(&atp.subtype_data)
        })
        .unwrap_or_default();

    // Decode the depth image using the same item decode pipeline
    let counter = DerivedCounter::new(0);
    let frame = decode_item(
        &container,
        &depth_item,
        DecodeBudget::root(&counter, backends),
        limits,
        &Unstoppable,
        None,
    )?;
    check_output(limits, &frame, 2)?;

    let width = frame.cropped_width();
    let height = frame.cropped_height();
    let bit_depth = frame.bit_depth;

    // Extract the Y (luma) plane as the grayscale depth data
    let total_pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| at!(HeicError::LimitExceeded("depth map dimensions overflow")))?;

    // Full-image depth (Y) plane. Direct-API path; `CodecDefault` resolves to
    // the site default: fallible, because `total_pixels` is image-sized.
    let _depth_charge = limits.budget.charge(total_pixels as u64 * 2)?;
    let mut depth_data: Vec<u16> = crate::alloc_util::vec_with_capacity(
        crate::alloc_util::AllocPreference::CodecDefault,
        true,
        total_pixels,
    )?;

    let y_start = frame.crop_top;
    let x_start = frame.crop_left;
    for y in 0..height {
        for x in 0..width {
            let src_idx = ((y_start + y) * frame.width + (x_start + x)) as usize;
            depth_data.push(frame.y_plane[src_idx]);
        }
    }

    Ok(crate::DepthMap {
        data: depth_data,
        width,
        height,
        bit_depth,
        depth_info,
    })
}

/// Decode a specific auxiliary image by item ID to grayscale u16 pixels.
///
/// This is a general-purpose decoder for any auxiliary image item,
/// returning the luma plane as u16 samples.
pub(crate) fn decode_auxiliary_item(
    data: &[u8],
    item_id: u32,
    layout: PixelLayout,
    backends: &[crate::Backend],
) -> Result<DecodeOutput> {
    let container = heif::parse(data, &Unstoppable)?;
    let item = container
        .get_item(item_id)
        .ok_or_else(|| at!(HeicError::InvalidData("auxiliary item not found")))?;

    let limits = DEFAULT_LIMITS.metered();
    let counter = DerivedCounter::new(0);
    let mut frame = decode_item(
        &container,
        &item,
        DecodeBudget::root(&counter, backends),
        &limits,
        &Unstoppable,
        None,
    )?;
    check_output(&limits, &frame, layout.bytes_per_pixel() as u64)?;

    Ok(DecodeOutput {
        data: to_layout(&mut frame, layout, &limits, &Unstoppable)?.into_inner(),
        width: frame.cropped_width(),
        height: frame.cropped_height(),
        layout,
    })
}

/// Decode a single auxiliary item to grayscale 8-bit pixels.
///
/// The Y plane of the decoded HEVC frame is extracted and scaled
/// to 8-bit if the source bit depth is greater than 8.
fn decode_aux_to_grayscale(
    container: &heif::HeifContainer<'_>,
    item_id: u32,
    limits: &Limits,
    backends: &[crate::Backend],
) -> Result<(Metered<Vec<u8>>, u32, u32)> {
    let item = container
        .get_item(item_id)
        .ok_or_else(|| at!(HeicError::InvalidData("auxiliary item not found")))?;

    let counter = DerivedCounter::new(0);
    let frame = decode_item(
        container,
        &item,
        DecodeBudget::root(&counter, backends),
        limits,
        &Unstoppable,
        None,
    )?;
    check_output(limits, &frame, 1)?;

    let width = frame.cropped_width();
    let height = frame.cropped_height();
    let max_val = ((1u32 << frame.bit_depth) - 1) as u32;
    let y_start = frame.crop_top;
    let x_start = frame.crop_left;

    // Overflow-checked so a large auxiliary image can't wrap the byte count to
    // a small value before the allocation.
    let total_pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| at!(HeicError::LimitExceeded("auxiliary dimensions overflow")))?;
    // Full-image auxiliary grayscale plane. Direct-API path; `CodecDefault`
    // resolves to the site default: fallible, because it is image-sized.
    let charge = limits.budget.charge(total_pixels as u64)?;
    let mut grayscale: Vec<u8> = crate::alloc_util::vec_with_capacity(
        crate::alloc_util::AllocPreference::CodecDefault,
        true,
        total_pixels,
    )?;
    for y in 0..height {
        for x in 0..width {
            let src_idx = ((y_start + y) * frame.width + (x_start + x)) as usize;
            let raw = frame.y_plane[src_idx] as u32;
            // Scale to 8-bit
            let val = if frame.bit_depth == 8 {
                raw as u8
            } else {
                ((raw * 255 + max_val / 2) / max_val) as u8
            };
            grayscale.push(val);
        }
    }

    Ok((Metered::new(grayscale, charge), width, height))
}

/// Decode all segmentation mattes from a HEIC file.
///
/// Looks for all known matte auxiliary types (portrait, skin, hair, teeth,
/// glasses) and decodes each to an 8-bit grayscale matte.
pub(crate) fn decode_mattes(
    data: &[u8],
    backends: &[crate::Backend],
) -> Result<Vec<crate::SegmentationMatte>> {
    use crate::auxiliary::AuxiliaryImageType;

    let container = heif::parse(data, &Unstoppable)?;
    let primary_item = container
        .primary_item()
        .ok_or_else(|| at!(HeicError::NoPrimaryImage))?;

    let matte_urns: &[(AuxiliaryImageType, &str)] = &[
        (
            AuxiliaryImageType::PortraitMatte,
            AuxiliaryImageType::PortraitMatte.urn(),
        ),
        (
            AuxiliaryImageType::SkinMatte,
            AuxiliaryImageType::SkinMatte.urn(),
        ),
        (
            AuxiliaryImageType::HairMatte,
            AuxiliaryImageType::HairMatte.urn(),
        ),
        (
            AuxiliaryImageType::TeethMatte,
            AuxiliaryImageType::TeethMatte.urn(),
        ),
        (
            AuxiliaryImageType::GlassesMatte,
            AuxiliaryImageType::GlassesMatte.urn(),
        ),
    ];

    let mut mattes = Vec::new();
    // Each matte is held while the next decodes, so all share one budget.
    let limits = DEFAULT_LIMITS.metered();
    let mut held = Charge::NONE;

    for (aux_type, urn) in matte_urns {
        let aux_ids = container.find_auxiliary_items(primary_item.id, urn);
        if let Some(&aux_id) = aux_ids.first() {
            let (pixels, width, height) =
                decode_aux_to_grayscale(&container, aux_id, &limits, backends)?;
            let (pixels, charge) = pixels.into_parts();
            held.absorb(charge);
            mattes.push(crate::SegmentationMatte {
                data: pixels,
                width,
                height,
                matte_type: aux_type.clone(),
            });
        }
    }

    Ok(mattes)
}

/// Decode a specific segmentation matte type from a HEIC file.
///
/// Returns `None` if the requested matte type is not present.
pub(crate) fn decode_matte(
    data: &[u8],
    matte_type: &crate::auxiliary::AuxiliaryImageType,
    backends: &[crate::Backend],
) -> Result<Option<crate::SegmentationMatte>> {
    let container = heif::parse(data, &Unstoppable)?;
    let primary_item = container
        .primary_item()
        .ok_or_else(|| at!(HeicError::NoPrimaryImage))?;

    let aux_ids = container.find_auxiliary_items(primary_item.id, matte_type.urn());
    let Some(&aux_id) = aux_ids.first() else {
        return Ok(None);
    };

    let (pixels, width, height) =
        decode_aux_to_grayscale(&container, aux_id, &DEFAULT_LIMITS.metered(), backends)?;
    Ok(Some(crate::SegmentationMatte {
        data: pixels.into_inner(),
        width,
        height,
        matte_type: matte_type.clone(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `max_threads` caps how much runs at once on the caller's rayon pool,
    /// rather than building a pool of that size for every decode.
    #[cfg(feature = "parallel")]
    #[test]
    fn max_threads_caps_work_on_the_callers_pool() {
        use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
        let pool = rayon::current_num_threads();
        let cap = if pool == 2 { 3 } else { 2 };
        let (running, most, elsewhere) = (
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicBool::new(false),
        );
        let items: Vec<u32> = (0..32).collect();
        let out = par_map(&items, Some(cap), |&i| {
            elsewhere.fetch_or(rayon::current_num_threads() != pool, SeqCst);
            most.fetch_max(running.fetch_add(1, SeqCst) + 1, SeqCst);
            std::thread::sleep(core::time::Duration::from_millis(2));
            running.fetch_sub(1, SeqCst);
            Ok(i * 2)
        })
        .unwrap();
        assert_eq!(out, items.iter().map(|i| i * 2).collect::<Vec<_>>());
        assert!(!elsewhere.load(SeqCst), "it ran on a pool of its own");
        assert!(
            most.load(SeqCst) <= cap,
            "{} ran at once",
            most.load(SeqCst)
        );
    }

    /// Once a decode returns, its budget holds exactly what its frame does,
    /// and nothing once the frame is dropped, so every other charge was
    /// given back. At its peak it never charges more than the estimate it's
    /// checked against, so nothing was charged twice.
    #[test]
    fn a_decode_holds_only_its_frame_once_it_returns() {
        let example: &[u8] = include_bytes!("../testdata/libheif-examples/example.heic");
        let hdr: &[u8] = include_bytes!("../testdata/apple-hdr/hdr-sample.heic");
        for file in [example, hdr] {
            let limits = DEFAULT_LIMITS.metered();
            let frame = decode_to_frame(
                file,
                &limits,
                &Unstoppable,
                None,
                &[crate::Backend::Rust],
                true,
            )
            .unwrap();
            assert_eq!(limits.budget.used_and_peak().0 as u64, held_bytes(&frame));
            drop(frame);
            assert_eq!(limits.budget.used_and_peak().0, 0);
        }

        let container = heif::parse(example, &Unstoppable).unwrap();
        let item = container.primary_item().unwrap();
        let config = item.hevc_config.unwrap();
        let data = container.get_item_data(item.id).unwrap();
        let parsed = crate::hevc::config_parsed_bytes(config, &data);
        // Each escape's position is 8 bytes of the parse and 4 of a slice.
        let estimate = crate::hevc::config_decode_bytes(config).unwrap() + parsed * 3 / 2;
        let limits = DEFAULT_LIMITS.metered();
        let frame = decode_to_frame(
            example,
            &limits,
            &Unstoppable,
            None,
            &[crate::Backend::Rust],
            true,
        )
        .unwrap();
        let peak = limits.budget.used_and_peak().1 as u64;
        assert!(
            held_bytes(&frame) + parsed <= peak && peak <= estimate,
            "peak {peak}, frame {}, parse {parsed}, estimate {estimate}",
            held_bytes(&frame)
        );
    }

    /// H-2 regression: the per-decode-request `decode_item` budget caps
    /// the total number of derived-image traversals, so a crafted graph
    /// with shallow depth but enormous fan-out cannot drive the
    /// container parser into multi-second linear scans.
    #[test]
    fn decode_budget_charges_until_exhausted() {
        let counter = DerivedCounter::new(0);
        let budget = DecodeBudget::root(&counter, &[]);
        // The counter should accept exactly MAX_DERIVED_INVOCATIONS calls.
        for _ in 0..MAX_DERIVED_INVOCATIONS {
            budget.charge().expect("under cap should succeed");
        }
        assert!(budget.charge().is_err(), "must reject past the cap");
    }

    /// H-2 regression: deeper budgets share the same counter, so fan-out
    /// at depth 2 with thousands of children is accounted for in the
    /// same total as the parent.
    #[test]
    fn decode_budget_shared_counter_across_depths() {
        let counter = DerivedCounter::new(0);
        let parent = DecodeBudget::root(&counter, &[]);
        let child = parent.deeper();
        let grandchild = child.deeper();
        for _ in 0..10 {
            parent.charge().unwrap();
            child.charge().unwrap();
            grandchild.charge().unwrap();
        }
        assert_eq!(counter.get(), 30, "all charges share the same counter");
        assert_eq!(parent.depth, 0);
        assert_eq!(child.depth, 1);
        assert_eq!(grandchild.depth, 2);
    }

    /// CR-2 regression: the default `Limits` applied when a caller
    /// passes `None` reject obvious OOM-bait dimensions like
    /// 65535x65535.
    #[test]
    fn default_limits_reject_large_dimensions() {
        // The audit's CR-2 example: pic_width=65535, pic_height=65535.
        // Under an all-`None` limits config, check_dimensions returned
        // Ok and the decoder went on to allocate ~8 GiB. The default
        // limits must reject this.
        let res = DEFAULT_LIMITS.check_dimensions(65535, 65535);
        assert!(res.is_err(), "default limits must reject 65535x65535");

        // A reasonable still (8K) is accepted.
        let ok = DEFAULT_LIMITS.check_dimensions(7680, 4320);
        assert!(ok.is_ok(), "default limits must accept 8K");
    }
}
