//! A picture's slices each decode CTBs that no earlier slice did, in order,
//! so a slice can't make the decoder go over the picture again.

const FOUR: &[u8] = include_bytes!("../testdata/slices/four.hevc");

/// The stream's Annex B NAL units, each from its 3-byte start code on.
fn units(data: &[u8]) -> Vec<&[u8]> {
    let starts: Vec<usize> = (0..data.len().saturating_sub(2))
        .filter(|&i| data[i..i + 3] == [0, 0, 1])
        .collect();
    starts
        .iter()
        .zip(starts.iter().skip(1).chain([&data.len()]))
        .map(|(&from, &to)| &data[from..to])
        .collect()
}

fn is_slice(unit: &[u8]) -> bool {
    (unit[3] >> 1) & 0x3f < 32
}

/// The parameter sets, then the slices in the order given.
fn with_slices(order: &[usize]) -> Vec<u8> {
    let units = units(FOUR);
    let slices: Vec<&[u8]> = units.iter().copied().filter(|u| is_slice(u)).collect();
    assert_eq!(slices.len(), 4);
    let mut out: Vec<u8> = units
        .iter()
        .filter(|u| !is_slice(u))
        .flat_map(|u| u.to_vec())
        .collect();
    for &i in order {
        out.extend_from_slice(slices[i]);
    }
    out
}

fn refused(data: &[u8]) -> bool {
    matches!(heic::hevc::decode(data), Err(e) if e.error().to_string().contains("earlier slice"))
}

#[test]
fn a_picture_of_several_slices_decodes() {
    assert!(heic::hevc::decode(FOUR).is_ok());
    assert!(heic::hevc::decode(&with_slices(&[0, 1, 2, 3])).is_ok());
}

#[test]
fn a_slice_that_restarts_the_picture_is_refused() {
    assert!(refused(&with_slices(&[0, 1, 2, 3, 0])));
    assert!(refused(&with_slices(&[0, 0, 1, 2, 3])));
}

#[test]
fn a_slice_that_goes_back_over_decoded_ctbs_is_refused() {
    assert!(refused(&with_slices(&[0, 2, 1, 3])));
    assert!(refused(&with_slices(&[0, 1, 1, 2, 3])));
}

#[test]
fn a_slice_after_the_picture_is_complete_is_refused() {
    assert!(refused(&with_slices(&[0, 1, 2, 3, 3])));
}
