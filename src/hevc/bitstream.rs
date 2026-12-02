//! HEVC bitstream and NAL unit parsing

use crate::error::HevcError;
use alloc::vec::Vec;
use memchr::memchr;

use super::Result;
use whereat::at;

/// NAL unit types
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum NalType {
    /// Trailing picture, non-reference
    TrailN = 0,
    /// Trailing picture, reference
    TrailR = 1,
    /// Temporal sub-layer access, non-reference
    TsaN = 2,
    /// Temporal sub-layer access, reference
    TsaR = 3,
    /// Step-wise temporal sub-layer access, non-reference
    StsaN = 4,
    /// Step-wise temporal sub-layer access, reference
    StsaR = 5,
    /// Random access decodable leading, non-reference
    RadlN = 6,
    /// Random access decodable leading, reference
    RadlR = 7,
    /// Random access skipped leading, non-reference
    RaslN = 8,
    /// Random access skipped leading, reference
    RaslR = 9,
    /// Reserved VCL non-reference (10)
    RsvVclN10 = 10,
    /// Reserved VCL reference (11)
    RsvVclR11 = 11,
    /// Reserved VCL non-reference (12)
    RsvVclN12 = 12,
    /// Reserved VCL reference (13)
    RsvVclR13 = 13,
    /// Reserved VCL non-reference (14)
    RsvVclN14 = 14,
    /// Reserved VCL reference (15)
    RsvVclR15 = 15,
    /// Broken link access, no leading pictures
    BlaNLp = 16,
    /// Broken link access, with leading pictures
    BlaWLp = 17,
    /// Broken link access, with RADL
    BlaWRadl = 18,
    /// Instantaneous decoding refresh, with RADL
    IdrWRadl = 19,
    /// Instantaneous decoding refresh, no leading pictures
    IdrNLp = 20,
    /// Clean random access
    CraNut = 21,
    /// Reserved IRAP (22)
    RsvIrap22 = 22,
    /// Reserved IRAP (23)
    RsvIrap23 = 23,
    // Reserved 24-31
    /// Video parameter set
    VpsNut = 32,
    /// Sequence parameter set
    SpsNut = 33,
    /// Picture parameter set
    PpsNut = 34,
    /// Access unit delimiter
    AudNut = 35,
    /// End of sequence
    EosNut = 36,
    /// End of bitstream
    EobNut = 37,
    /// Filler data
    FdNut = 38,
    /// SEI (prefix)
    PrefixSeiNut = 39,
    /// SEI (suffix)
    SuffixSeiNut = 40,
    // Reserved 41-47
    // Unspecified 48-63
    /// Unknown or unrecognized NAL unit type
    Unknown = 255,
}

impl NalType {
    /// Create from raw NAL unit type value
    pub fn from_u8(val: u8) -> Self {
        match val {
            0 => Self::TrailN,
            1 => Self::TrailR,
            2 => Self::TsaN,
            3 => Self::TsaR,
            4 => Self::StsaN,
            5 => Self::StsaR,
            6 => Self::RadlN,
            7 => Self::RadlR,
            8 => Self::RaslN,
            9 => Self::RaslR,
            10 => Self::RsvVclN10,
            11 => Self::RsvVclR11,
            12 => Self::RsvVclN12,
            13 => Self::RsvVclR13,
            14 => Self::RsvVclN14,
            15 => Self::RsvVclR15,
            16 => Self::BlaNLp,
            17 => Self::BlaWLp,
            18 => Self::BlaWRadl,
            19 => Self::IdrWRadl,
            20 => Self::IdrNLp,
            21 => Self::CraNut,
            22 => Self::RsvIrap22,
            23 => Self::RsvIrap23,
            32 => Self::VpsNut,
            33 => Self::SpsNut,
            34 => Self::PpsNut,
            35 => Self::AudNut,
            36 => Self::EosNut,
            37 => Self::EobNut,
            38 => Self::FdNut,
            39 => Self::PrefixSeiNut,
            40 => Self::SuffixSeiNut,
            _ => Self::Unknown,
        }
    }

    /// Check if this is a VCL (slice) NAL unit
    pub fn is_slice(self) -> bool {
        matches!(
            self,
            Self::TrailN
                | Self::TrailR
                | Self::TsaN
                | Self::TsaR
                | Self::StsaN
                | Self::StsaR
                | Self::RadlN
                | Self::RadlR
                | Self::RaslN
                | Self::RaslR
                | Self::BlaNLp
                | Self::BlaWLp
                | Self::BlaWRadl
                | Self::IdrWRadl
                | Self::IdrNLp
                | Self::CraNut
        )
    }

    /// Check if this is an IDR or BLA picture
    pub fn is_idr(self) -> bool {
        matches!(
            self,
            Self::IdrWRadl | Self::IdrNLp | Self::BlaNLp | Self::BlaWLp | Self::BlaWRadl
        )
    }

    /// Check if this is a RASL picture
    #[allow(dead_code)]
    pub fn is_rasl(self) -> bool {
        matches!(self, Self::RaslN | Self::RaslR)
    }

    /// Check if this is a RADL picture
    #[allow(dead_code)]
    pub fn is_radl(self) -> bool {
        matches!(self, Self::RadlN | Self::RadlR)
    }

    /// Check if this is an IRAP picture
    pub fn is_irap(self) -> bool {
        matches!(
            self,
            Self::BlaNLp
                | Self::BlaWLp
                | Self::BlaWRadl
                | Self::IdrWRadl
                | Self::IdrNLp
                | Self::CraNut
                | Self::RsvIrap22
                | Self::RsvIrap23
        )
    }
}

/// Parsed NAL unit
#[allow(dead_code)]
#[derive(Debug)]
pub struct NalUnit<'a> {
    /// NAL unit type
    pub nal_type: NalType,
    /// Layer ID
    pub nuh_layer_id: u8,
    /// Temporal ID plus 1
    pub nuh_temporal_id_plus1: u8,
    /// NAL unit payload (after header, emulation bytes removed)
    pub payload: Vec<u8>,
    /// EBSP positions (in the payload's pre-removal byte stream, i.e. relative
    /// to the byte after the 2-byte NAL header) of emulation prevention bytes
    /// that were stripped from `payload`. WPP / tile entry point offsets are
    /// specified in EBSP byte space, so converting EBSP→RBSP at seek time
    /// requires this list.
    pub ep_byte_positions: Vec<usize>,
    /// Raw data reference
    pub raw_data: &'a [u8],
}

/// Parse NAL units from HEVC bitstream
///
/// Handles both Annex B (start codes) and length-prefixed formats.
pub fn parse_nal_units(data: &[u8]) -> Result<Vec<NalUnit<'_>>> {
    let (count, _) = parsed_size(units(data)?)?;
    parse_units(units(data)?, count)
}

/// The raw NAL units of `data`, headers included, in Annex B or with 4-byte
/// length prefixes.
pub(crate) fn units(data: &[u8]) -> Result<RawUnits<'_>> {
    if data.is_empty() {
        return Err(at!(HevcError::InvalidBitstream("empty data")));
    }

    // Detect format: Annex B or length-prefixed
    let is_annexb = data.len() >= 4
        && ((data[0] == 0 && data[1] == 0 && data[2] == 1)
            || (data[0] == 0 && data[1] == 0 && data[2] == 0 && data[3] == 1));

    Ok(if is_annexb {
        RawUnits::AnnexB { data, i: 0 }
    } else {
        // Assume 4-byte length prefix (most common for HEIC)
        RawUnits::prefixed(data, 4)
    })
}

/// The raw NAL units of a stream, found without parsing or copying them.
pub(crate) enum RawUnits<'a> {
    /// Separated by start codes.
    AnnexB { data: &'a [u8], i: usize },
    /// Each preceded by its length.
    Prefixed {
        data: &'a [u8],
        i: usize,
        length_size: usize,
    },
    /// Done, or stopped at a length that runs past the data.
    Ended,
}

impl<'a> RawUnits<'a> {
    pub(crate) fn prefixed(data: &'a [u8], length_size: usize) -> Self {
        Self::Prefixed {
            data,
            i: 0,
            length_size,
        }
    }
}

impl<'a> Iterator for RawUnits<'a> {
    type Item = Result<&'a [u8]>;

    fn next(&mut self) -> Option<Self::Item> {
        let item = match self {
            Self::AnnexB { data, i } => next_annexb(data, i).map(Ok),
            Self::Prefixed {
                data,
                i,
                length_size,
            } => next_prefixed(data, i, *length_size),
            Self::Ended => None,
        };
        if matches!(item, None | Some(Err(_))) {
            *self = Self::Ended;
        }
        item
    }
}

/// The next Annex B NAL unit at or after `i`, which is moved past it.
fn next_annexb<'a>(data: &'a [u8], i: &mut usize) -> Option<&'a [u8]> {
    while *i < data.len() {
        let i_now = *i;
        // Find start code
        if i_now + 3 <= data.len() && data[i_now] == 0 && data[i_now + 1] == 0 {
            let start_code_len =
                if i_now + 4 <= data.len() && data[i_now + 2] == 0 && data[i_now + 3] == 1 {
                    4
                } else if data[i_now + 2] == 1 {
                    3
                } else {
                    *i += 1;
                    continue;
                };

            let nal_start = i_now + start_code_len;

            // Find next start code (0x00 0x00 0x01 or 0x00 0x00 0x00 0x01) or end.
            // Use memchr to skip over non-zero bytes quickly — H.265 emulation
            // prevention keeps 0x00 density low, so this typically jumps kB at a time.
            let mut nal_end = data.len();
            let mut search = nal_start;
            while search + 2 < data.len() {
                let Some(rel) = memchr(0, &data[search..data.len() - 2]) else {
                    break;
                };
                let j = search + rel;
                // Need at least 3 bytes available at j; the slice bound above guarantees j+2 < data.len().
                if data[j + 1] == 0
                    && (data[j + 2] == 1
                        || (j + 3 < data.len() && data[j + 2] == 0 && data[j + 3] == 1))
                {
                    nal_end = j;
                    break;
                }
                search = j + 1;
            }

            *i = nal_end;
            if nal_end > nal_start + 2 {
                return Some(&data[nal_start..nal_end]);
            }
        } else {
            *i += 1;
        }
    }
    None
}

/// The next length-prefixed NAL unit at `i`, which is moved past it. A
/// partial length at the end is ignored.
fn next_prefixed<'a>(
    data: &'a [u8],
    i: &mut usize,
    length_size: usize,
) -> Option<Result<&'a [u8]>> {
    let at_len = *i;
    if at_len + length_size > data.len() {
        return None;
    }
    let nal_len = match length_size {
        1 => data[at_len] as usize,
        2 => u16::from_be_bytes([data[at_len], data[at_len + 1]]) as usize,
        3 => {
            ((data[at_len] as usize) << 16)
                | ((data[at_len + 1] as usize) << 8)
                | (data[at_len + 2] as usize)
        }
        4 => u32::from_be_bytes([
            data[at_len],
            data[at_len + 1],
            data[at_len + 2],
            data[at_len + 3],
        ]) as usize,
        _ => {
            return Some(Err(at!(HevcError::InvalidBitstream(
                "unsupported length size"
            ))));
        }
    };
    let start = at_len + length_size;
    let Some(end) = start.checked_add(nal_len).filter(|&end| end <= data.len()) else {
        return Some(Err(at!(HevcError::InvalidBitstream(
            "NAL length exceeds data"
        ))));
    };
    *i = end;
    Some(Ok(&data[start..end]))
}

/// Parse a single NAL unit (for hvcC parameter sets)
pub fn parse_single_nal(data: &[u8]) -> Result<NalUnit<'_>> {
    let header = nal_header(data)?;
    parse_nal(data, header)
}

/// How many of `units` parse, and what parsing them allocates: a list entry
/// for each, its payload, and where its emulation prevention bytes were.
/// Units whose headers are invalid are skipped, as [`parse_units`] skips them.
pub(crate) fn parsed_size<'a>(
    units: impl Iterator<Item = Result<&'a [u8]>>,
) -> Result<(usize, u64)> {
    let mut count = 0usize;
    let mut bytes = 0u64;
    for raw in units {
        let raw = raw?;
        if nal_header(raw).is_err() {
            continue;
        }
        let escapes = escape_count(&raw[2..]);
        count += 1;
        bytes += (core::mem::size_of::<NalUnit<'_>>()
            + (raw.len() - 2 - escapes)
            + escapes * core::mem::size_of::<usize>()) as u64;
    }
    Ok((count, bytes))
}

/// Parses each of `units` whose header is valid, into a list with room for
/// exactly `count`, the count [`parsed_size`] gives for them.
pub(crate) fn parse_units<'a>(
    units: impl Iterator<Item = Result<&'a [u8]>>,
    count: usize,
) -> Result<Vec<NalUnit<'a>>> {
    let mut nals = crate::try_with_capacity(count)?;
    for raw in units {
        let raw = raw?;
        if let Ok(header) = nal_header(raw) {
            nals.push(parse_nal(raw, header)?);
        }
    }
    Ok(nals)
}

/// A NAL unit's type, layer and temporal id, once its header is valid.
fn nal_header(raw_data: &[u8]) -> Result<(NalType, u8, u8)> {
    if raw_data.len() < 2 {
        return Err(at!(HevcError::InvalidNalUnit("too short")));
    }

    // NAL unit header (2 bytes):
    // forbidden_zero_bit (1 bit) - must be 0
    // nal_unit_type (6 bits)
    // nuh_layer_id (6 bits)
    // nuh_temporal_id_plus1 (3 bits)

    if (raw_data[0] & 0x80) != 0 {
        return Err(at!(HevcError::InvalidNalUnit("forbidden_zero_bit is set")));
    }

    let nal_type = NalType::from_u8((raw_data[0] >> 1) & 0x3F);
    let nuh_layer_id = ((raw_data[0] & 0x01) << 5) | ((raw_data[1] >> 3) & 0x1F);
    let nuh_temporal_id_plus1 = raw_data[1] & 0x07;

    if nuh_temporal_id_plus1 == 0 {
        return Err(at!(HevcError::InvalidNalUnit("temporal_id_plus1 is zero")));
    }

    Ok((nal_type, nuh_layer_id, nuh_temporal_id_plus1))
}

/// A NAL unit whose header [`nal_header`] read, with its emulation
/// prevention bytes removed.
fn parse_nal(raw_data: &[u8], header: (NalType, u8, u8)) -> Result<NalUnit<'_>> {
    let (nal_type, nuh_layer_id, nuh_temporal_id_plus1) = header;
    // Remove emulation prevention bytes (0x00 0x00 0x03 -> 0x00 0x00)
    let (payload, ep_byte_positions) = remove_emulation_prevention(&raw_data[2..])?;

    Ok(NalUnit {
        nal_type,
        nuh_layer_id,
        nuh_temporal_id_plus1,
        payload,
        ep_byte_positions,
        raw_data,
    })
}

const ESCAPE: [u8; 3] = [0, 0, 3];

/// How many emulation prevention bytes `data` has. The pattern can't overlap
/// itself, so its matches are the ones a byte-by-byte scan finds.
fn escape_count(data: &[u8]) -> usize {
    memchr::memmem::find_iter(data, &ESCAPE).count()
}

/// Remove emulation prevention bytes (0x03) from RBSP.
///
/// Returns the RBSP and a list of EBSP byte positions (in the input `data`)
/// where 0x03 emulation prevention bytes were stripped. The positions are
/// strictly increasing. Callers that need to convert EBSP-relative offsets
/// (such as WPP/tile entry points per H.265 spec) to RBSP-relative offsets
/// can subtract the count of EP positions strictly less than the EBSP offset.
/// Both are allocated at exactly the size [`parsed_size`] counts.
fn remove_emulation_prevention(data: &[u8]) -> Result<(Vec<u8>, Vec<usize>)> {
    let escapes = escape_count(data);
    let mut result = crate::try_with_capacity(data.len() - escapes)?;
    let mut ep_positions = crate::try_with_capacity(escapes)?;
    let mut start = 0;
    for at in memchr::memmem::find_iter(data, &ESCAPE) {
        result.extend_from_slice(&data[start..at + 2]);
        ep_positions.push(at + 2); // EBSP position of the 0x03 byte
        start = at + 3;
    }
    result.extend_from_slice(&data[start..]);
    Ok((result, ep_positions))
}

/// Bitstream reader for parsing RBSP data
#[allow(dead_code)]
pub struct BitstreamReader<'a> {
    data: &'a [u8],
    byte_offset: usize,
    bit_offset: u8,
}

impl<'a> BitstreamReader<'a> {
    /// Create a new bitstream reader
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_offset: 0,
            bit_offset: 0,
        }
    }

    /// Check if at byte boundary
    #[allow(dead_code)]
    pub fn is_byte_aligned(&self) -> bool {
        self.bit_offset == 0
    }

    /// Skip to next byte boundary
    pub fn byte_align(&mut self) {
        if self.bit_offset != 0 {
            self.bit_offset = 0;
            self.byte_offset += 1;
        }
    }

    /// Read a single bit
    pub fn read_bit(&mut self) -> Result<u8> {
        if self.byte_offset >= self.data.len() {
            return Err(at!(HevcError::InvalidBitstream("unexpected end of data")));
        }

        let bit = (self.data[self.byte_offset] >> (7 - self.bit_offset)) & 1;
        self.bit_offset += 1;
        if self.bit_offset == 8 {
            self.bit_offset = 0;
            self.byte_offset += 1;
        }

        Ok(bit)
    }

    /// Read up to 32 bits
    pub fn read_bits(&mut self, n: u8) -> Result<u32> {
        if n > 32 {
            return Err(at!(HevcError::InvalidBitstream("too many bits requested")));
        }

        let mut value = 0u32;
        for _ in 0..n {
            value = (value << 1) | self.read_bit()? as u32;
        }
        Ok(value)
    }

    /// Read unsigned Exp-Golomb code
    pub fn read_ue(&mut self) -> Result<u32> {
        let mut leading_zeros = 0u32;
        while self.read_bit()? == 0 {
            leading_zeros += 1;
            if leading_zeros > 31 {
                return Err(at!(HevcError::InvalidBitstream("exp-golomb overflow")));
            }
        }

        if leading_zeros == 0 {
            return Ok(0);
        }

        let suffix = self.read_bits(leading_zeros as u8)?;
        Ok((1 << leading_zeros) - 1 + suffix)
    }

    /// Read signed Exp-Golomb code
    pub fn read_se(&mut self) -> Result<i32> {
        let ue = self.read_ue()?;
        let value = ue.div_ceil(2) as i32;
        if ue & 1 == 0 { Ok(-value) } else { Ok(value) }
    }

    /// Check if more RBSP data is available
    #[allow(dead_code)]
    pub fn more_rbsp_data(&self) -> bool {
        if self.byte_offset >= self.data.len() {
            return false;
        }

        // Check for RBSP trailing bits (1 followed by zeros)
        let remaining_bits = (self.data.len() - self.byte_offset) * 8 - self.bit_offset as usize;
        if remaining_bits == 0 {
            return false;
        }

        // Look for rbsp_stop_one_bit followed by alignment zeros
        // This is a simplified check
        remaining_bits > 8
    }

    /// Remaining bytes
    #[allow(dead_code)]
    pub fn remaining(&self) -> usize {
        if self.byte_offset >= self.data.len() {
            0
        } else {
            self.data.len() - self.byte_offset
        }
    }

    /// Get current byte position (only valid if byte-aligned)
    pub fn byte_position(&self) -> usize {
        self.byte_offset
    }
}
