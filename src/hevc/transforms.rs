//! Spatial transforms: the rotations and mirrors `irot` and `imir` apply to
//! decoded frames.

use alloc::vec::Vec;

use super::DecodedFrame;

use super::Result;
use crate::error::HevcError;
use whereat::at;

/// One of the ways `irot` and `imir` can turn a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Turn {
    /// 90° clockwise. Width and height swap.
    Cw90,
    /// 180°.
    Half,
    /// 270° clockwise. Width and height swap.
    Cw270,
    /// Left and right swap.
    MirrorH,
    /// Top and bottom swap.
    MirrorV,
}

impl Turn {
    /// The size of a `w`×`h` plane once turned.
    fn size(self, w: u32, h: u32) -> (u32, u32) {
        match self {
            Self::Cw90 | Self::Cw270 => (h, w),
            _ => (w, h),
        }
    }

    /// `plane`, `w`×`h`, turned into a new plane. A sample whose source is
    /// past the end of `plane` is zero. `stop` is checked every 64 rows.
    fn plane(self, plane: &[u16], w: u32, h: u32, stop: &dyn enough::Stop) -> Result<Vec<u16>> {
        let (nw, nh) = self.size(w, h);
        let (w, h, nw, nh) = (w as usize, h as usize, nw as usize, nh as usize);
        let mut out = try_vec![0u16; nw * nh].map_err(|_| at!(HevcError::AllocationFailed))?;
        for dy in 0..nh {
            if dy % 64 == 0 {
                super::check_stop(stop)?;
            }
            let row = &mut out[dy * nw..(dy + 1) * nw];
            for (dx, sample) in row.iter_mut().enumerate() {
                let source = match self {
                    Self::Cw90 => (h - 1 - dx) * w + dy,
                    Self::Half => (h - 1 - dy) * w + (w - 1 - dx),
                    Self::Cw270 => dx * w + (w - 1 - dy),
                    Self::MirrorH => dy * w + (w - 1 - dx),
                    Self::MirrorV => (h - 1 - dy) * w + dx,
                };
                if let Some(&s) = plane.get(source) {
                    *sample = s;
                }
            }
        }
        Ok(out)
    }

    /// Turns `frame` a plane at a time, so it's never held twice, and drops
    /// the per-block maps only the decoder uses. `stop` is checked as each plane
    /// turns.
    pub(crate) fn apply(self, frame: &mut DecodedFrame, stop: &dyn enough::Stop) -> Result<()> {
        let (w, h) = (frame.width, frame.height);
        let (cw, ch) = frame.chroma_dims();
        frame.deblock_flags = Vec::new();
        frame.deblock_stride = 0;
        frame.qp_map = Vec::new();
        frame.y_plane = self.plane(&frame.y_plane, w, h, stop)?;
        if let Some(alpha) = &frame.alpha_plane {
            let turned = self.plane(alpha, w, h, stop)?;
            frame.alpha_plane = Some(turned);
        }
        if cw > 0 && ch > 0 {
            frame.cb_plane = self.plane(&frame.cb_plane, cw, ch, stop)?;
            frame.cr_plane = self.plane(&frame.cr_plane, cw, ch, stop)?;
        } else {
            frame.cb_plane = Vec::new();
            frame.cr_plane = Vec::new();
        }
        self.reorient(frame);
        Ok(())
    }

    /// Turns `frame`'s size and crop, leaving its planes alone.
    pub(crate) fn reorient(self, frame: &mut DecodedFrame) {
        (frame.width, frame.height) = self.size(frame.width, frame.height);
        let (l, r, t, b) = (
            frame.crop_left,
            frame.crop_right,
            frame.crop_top,
            frame.crop_bottom,
        );
        (
            frame.crop_left,
            frame.crop_right,
            frame.crop_top,
            frame.crop_bottom,
        ) = match self {
            Self::Cw90 => (b, t, l, r),
            Self::Half => (r, l, b, t),
            Self::Cw270 => (t, b, r, l),
            Self::MirrorH => (r, l, t, b),
            Self::MirrorV => (l, r, b, t),
        };
    }
}

/// The bytes the largest plane of `frame` holds, which turning it allocates
/// on top of the frame.
pub(crate) fn largest_plane_bytes(frame: &DecodedFrame) -> u64 {
    let samples = frame
        .y_plane
        .len()
        .max(frame.cb_plane.len())
        .max(frame.alpha_plane.as_ref().map_or(0, Vec::len));
    samples as u64 * 2
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a small frame with distinct, deterministic per-plane pixel values.
    fn frame(w: u32, h: u32, chroma: u8) -> DecodedFrame {
        let mut f = DecodedFrame::with_params(w, h, 8, chroma).unwrap();
        for (i, p) in f.y_plane.iter_mut().enumerate() {
            *p = (i as u16) & 0x3FF;
        }
        for (i, p) in f.cb_plane.iter_mut().enumerate() {
            *p = ((i as u16).wrapping_mul(3).wrapping_add(1)) & 0x3FF;
        }
        for (i, p) in f.cr_plane.iter_mut().enumerate() {
            *p = ((i as u16).wrapping_mul(5).wrapping_add(2)) & 0x3FF;
        }
        f
    }

    /// `f` turned by each of `turns` in order.
    fn turned(f: &DecodedFrame, turns: &[Turn]) -> DecodedFrame {
        let mut f = f.clone();
        for turn in turns {
            turn.apply(&mut f, &enough::Unstoppable).unwrap();
        }
        f
    }

    fn planes_eq(a: &DecodedFrame, b: &DecodedFrame) -> bool {
        a.width == b.width
            && a.height == b.height
            && a.y_plane == b.y_plane
            && a.cb_plane == b.cb_plane
            && a.cr_plane == b.cr_plane
    }

    #[test]
    fn rotate_90_swaps_dims_and_roundtrips() {
        let f = frame(4, 6, 1); // 4:2:0, even dims
        let r1 = turned(&f, &[Turn::Cw90]);
        assert_eq!((r1.width, r1.height), (6, 4), "90° swaps w/h");
        let back = turned(&f, &[Turn::Cw90; 4]);
        assert!(planes_eq(&f, &back), "rotate_90 ×4 must be identity");
    }

    #[test]
    fn rotate_180_is_double_90_and_involution() {
        let f = frame(4, 6, 1);
        let r180 = turned(&f, &[Turn::Half]);
        assert_eq!((r180.width, r180.height), (4, 6));
        let via_90 = turned(&f, &[Turn::Cw90; 2]);
        assert!(planes_eq(&r180, &via_90), "rotate_180 == two rotate_90");
        assert!(
            planes_eq(&f, &turned(&r180, &[Turn::Half])),
            "rotate_180 is an involution"
        );
    }

    #[test]
    fn rotate_270_inverts_90() {
        let f = frame(4, 6, 1);
        let r270 = turned(&f, &[Turn::Cw270]);
        assert_eq!((r270.width, r270.height), (6, 4));
        let back = turned(&f, &[Turn::Cw90, Turn::Cw270]);
        assert!(planes_eq(&f, &back), "rotate_270 inverts rotate_90");
    }

    #[test]
    fn mirrors_are_involutions_and_compose_to_180() {
        let f = frame(4, 6, 1);
        let h = turned(&f, &[Turn::MirrorH]);
        assert_eq!((h.width, h.height), (4, 6));
        assert!(
            planes_eq(&f, &turned(&h, &[Turn::MirrorH])),
            "mirror_h involution"
        );
        assert!(
            planes_eq(&f, &turned(&f, &[Turn::MirrorV; 2])),
            "mirror_v involution"
        );
        let hv = turned(&f, &[Turn::MirrorH, Turn::MirrorV]);
        assert!(
            planes_eq(&hv, &turned(&f, &[Turn::Half])),
            "mirror_h∘mirror_v == rotate_180"
        );
    }
}
