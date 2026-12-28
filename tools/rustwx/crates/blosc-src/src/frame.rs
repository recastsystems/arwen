//! The Blosc 1 frame: 16 bytes of header, where each block starts, and the blocks.
//!
//! A block holds one compressed stream, or one for each byte of an item ("split"), each behind its length.  A stream as
//! long as what it decodes to is stored as it is.  A frame that did not shrink holds the data behind the header.

use crate::filters::{bitshuffle, bitunshuffle, shuffle, unshuffle};
use crate::{BLOSC_MAX_BLOCKSIZE, BLOSC_MAX_BUFFERSIZE, BLOSC_MAX_TYPESIZE, BLOSC_VERSION_FORMAT};

const HEAD: usize = 16;
const SHUFFLED: u8 = 1;
const STORED: u8 = 2;
const BIT_SHUFFLED: u8 = 4;
const FROM_THE_FUTURE: u8 = 8;
const ONE_STREAM: u8 = 16;
/// Fewer bytes than this are stored, and a block with fewer items than this is not split.
const FEW: usize = 128;
const MOST_STREAMS: usize = 16;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Codec {
    BloscLz,
    Lz4,
    Lz4Hc,
    Snappy,
    Zlib,
    Zstd,
}

impl Codec {
    pub fn named(name: &[u8]) -> Option<Codec> {
        Some(match name {
            b"blosclz" => Codec::BloscLz,
            b"lz4" => Codec::Lz4,
            b"lz4hc" => Codec::Lz4Hc,
            b"snappy" => Codec::Snappy,
            b"zlib" => Codec::Zlib,
            b"zstd" => Codec::Zstd,
            _ => return None,
        })
    }

    /// The number of the stream format, in the top three bits of a frame's flags.
    pub fn format(self) -> u8 {
        match self {
            Codec::BloscLz => 0,
            Codec::Lz4 | Codec::Lz4Hc => 1,
            Codec::Snappy => 2,
            Codec::Zlib => 3,
            Codec::Zstd => 4,
        }
    }

    fn of_format(format: u8) -> Option<Codec> {
        [Codec::BloscLz, Codec::Lz4, Codec::Snappy, Codec::Zlib, Codec::Zstd].get(usize::from(format)).copied()
    }

    /// `stream` holds exactly `out.len()` bytes, or nothing is returned.
    fn decode(self, stream: &[u8], out: &mut [u8]) -> Option<()> {
        let count = match self {
            Codec::BloscLz => blosclz(stream, out)?,
            Codec::Lz4 | Codec::Lz4Hc => lz4_flex::block::decompress_into(stream, out).ok()?,
            Codec::Snappy => snap::raw::Decoder::new().decompress(stream, out).ok()?,
            Codec::Zlib => {
                let mut state = flate2::Decompress::new(true);
                let done = state.decompress(stream, out, flate2::FlushDecompress::Finish).ok()?;
                (done == flate2::Status::StreamEnd).then_some(state.total_out() as usize)?
            }
            Codec::Zstd => {
                let window = out.len().next_power_of_two().trailing_zeros().max(27);
                out.copy_from_slice(&rw_zstd::decompress(stream, out.len(), window).ok()?);
                out.len()
            }
        };
        (count == out.len()).then_some(())
    }

    fn encode(self, data: &[u8], level: u32) -> Option<Vec<u8>> {
        Some(match self {
            Codec::BloscLz => return None,
            Codec::Lz4 | Codec::Lz4Hc => lz4_flex::block::compress(data),
            Codec::Snappy => snap::raw::Encoder::new().compress_vec(data).ok()?,
            Codec::Zlib => {
                use std::io::Write;
                let mut out = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::new(level));
                out.write_all(data).ok()?;
                out.finish().ok()?
            }
            Codec::Zstd => rw_zstd::compress(data),
        })
    }
}

/// The four-byte count at `at`, which is never negative.
pub fn word(bytes: &[u8], at: usize) -> Option<usize> {
    let held = bytes.get(at..at.checked_add(4)?)?;
    usize::try_from(i32::from_le_bytes(held.try_into().ok()?)).ok()
}

fn streams(typesize: usize, block: usize, partial: bool) -> usize {
    if splits(typesize, block) && !partial { typesize } else { 1 }
}

fn splits(typesize: usize, block: usize) -> bool {
    typesize <= MOST_STREAMS && block / typesize >= FEW
}

pub struct Frame<'a> {
    bytes: &'a [u8],
    flags: u8,
    codec: Codec,
    pub typesize: usize,
    pub nbytes: usize,
    blocksize: usize,
}

impl<'a> Frame<'a> {
    /// The frame in `bytes`, whose header must agree with their number and with itself.
    pub fn of(bytes: &'a [u8]) -> Option<Frame<'a>> {
        let head = bytes.get(..HEAD)?;
        let (flags, typesize) = (head[2], usize::from(head[3]));
        let (nbytes, blocksize) = (word(head, 4)?, word(head, 8)?);
        let known = u32::from(head[0]) == BLOSC_VERSION_FORMAT && flags & FROM_THE_FUTURE == 0;
        let sized = typesize > 0 && blocksize > 0 && blocksize <= nbytes && blocksize <= BLOSC_MAX_BLOCKSIZE as usize;
        if !known || !sized || word(head, 12)? != bytes.len() {
            return None;
        }
        let codec = Codec::of_format(flags >> 5);
        if flags & STORED != 0 {
            let codec = codec.unwrap_or(Codec::Lz4);
            return (nbytes + HEAD == bytes.len()).then_some(Frame { bytes, flags, codec, typesize, nbytes, blocksize });
        }
        let table = nbytes.div_ceil(blocksize).checked_mul(4)?;
        (head[1] == 1 && table <= bytes.len() - HEAD)
            .then_some(Frame { bytes, flags, codec: codec?, typesize, nbytes, blocksize })
    }

    /// Block `at` into `out`, which has the block's length; `held` is room of the same length.
    fn block(&self, at: usize, out: &mut [u8], held: &mut [u8]) -> Option<()> {
        let length = out.len();
        let bytes = self.flags & SHUFFLED != 0 && self.typesize > 1;
        let bits = !bytes && self.flags & BIT_SHUFFLED != 0 && length >= self.typesize;
        let parts = if self.flags & ONE_STREAM != 0 { 1 } else { streams(self.typesize, length, length < self.blocksize) };
        if length % parts != 0 {
            return None;
        }
        let into = if bytes || bits { &mut held[..length] } else { &mut out[..] };
        let mut from = word(self.bytes, HEAD + 4 * at)?;
        for part in into.chunks_exact_mut(length / parts) {
            let stream = from.checked_add(4)?;
            let end = stream.checked_add(word(self.bytes, from)?)?;
            let stream = self.bytes.get(stream..end)?;
            if stream.len() == part.len() {
                part.copy_from_slice(stream);
            } else {
                self.codec.decode(stream, part)?;
            }
            from = end;
        }
        if bytes {
            unshuffle(&held[..length], self.typesize, out);
        } else if bits {
            bitunshuffle(&held[..length], self.typesize, out);
        }
        Some(())
    }

    /// Every block, on up to `threads` threads.
    pub fn whole(&self, out: &mut [u8], threads: usize) -> Option<()> {
        if self.flags & STORED != 0 {
            return self.part(0, out);
        }
        let blocks = self.nbytes.div_ceil(self.blocksize);
        let share = blocks.div_ceil(threads.clamp(1, blocks));
        let run = |first: usize, out: &mut [u8]| {
            let mut held = vec![0; self.blocksize];
            out.chunks_mut(self.blocksize).enumerate().try_for_each(|(i, block)| self.block(first + i, block, &mut held))
        };
        if share == blocks {
            return run(0, out);
        }
        std::thread::scope(|scope| {
            let run = &run;
            let parts: Vec<_> = out
                .chunks_mut(share * self.blocksize)
                .enumerate()
                .map(|(i, part)| scope.spawn(move || run(i * share, part)))
                .collect();
            parts.into_iter().map(|part| part.join().ok().flatten()).fold(Some(()), |all, one| all.and(one))
        })
    }

    /// The `out.len()` bytes from byte `from` on; the caller has checked that they are inside the frame.
    pub fn part(&self, from: usize, out: &mut [u8]) -> Option<()> {
        let end = from + out.len();
        if self.flags & STORED != 0 {
            out.copy_from_slice(self.bytes.get(HEAD + from..HEAD + end)?);
            return Some(());
        }
        let (mut whole, mut held) = (vec![0; self.blocksize], vec![0; self.blocksize]);
        for at in from / self.blocksize..end.div_ceil(self.blocksize) {
            let start = at * self.blocksize;
            let stop = (start + self.blocksize).min(self.nbytes);
            let (low, high) = (from.max(start), end.min(stop));
            let block = &mut whole[..stop - start];
            self.block(at, block, &mut held)?;
            out[low - from..high - from].copy_from_slice(&block[low - start..high - start]);
        }
        Some(())
    }
}

/// How c-blosc cuts `nbytes` into blocks, so that a frame of ours has its block table.
fn blocks_of(nbytes: usize, typesize: usize, codec: Codec, level: i32, asked: usize) -> usize {
    if nbytes < typesize {
        return 1;
    }
    let dense = matches!(codec, Codec::Lz4Hc | Codec::Zlib | Codec::Zstd);
    let mut block = nbytes;
    if asked > 0 {
        block = asked.clamp(FEW, BLOSC_MAX_BLOCKSIZE as usize);
    } else if nbytes >= 32 << 10 {
        block = (32 << 10) * if dense { 2 } else { 1 };
        block = match level {
            0 => block / 4,
            1 => block / 2,
            2 => block,
            3 => block * 2,
            4 | 5 => block * 4,
            9 if dense => block * 16,
            _ => block * 8,
        };
    }
    if level > 0 && codec != Codec::Zstd && splits(typesize, block) {
        block = (block.min(1 << 18) * typesize).clamp(1 << 16, 1 << 20);
    }
    block = block.min(nbytes);
    if block > typesize { block / typesize * typesize } else { block }
}

/// `data` as a frame, or nothing for an argument out of range or a codec that is only read.
pub fn write(
    data: &[u8],
    level: i32,
    filter: i32,
    typesize: usize,
    codec: Codec,
    blocksize: usize,
    threads: usize,
) -> Option<Vec<u8>> {
    if !(0..=9).contains(&level) || !(0..=2).contains(&filter) || typesize == 0 || codec == Codec::BloscLz
        || data.len() > BLOSC_MAX_BUFFERSIZE as usize
    {
        return None;
    }
    let typesize = if typesize > BLOSC_MAX_TYPESIZE as usize { 1 } else { typesize };
    let block = blocks_of(data.len(), typesize, codec, level, blocksize);
    let one = codec == Codec::Zstd || !splits(typesize, block);
    let flags = codec.format() << 5 | if one { ONE_STREAM } else { 0 } | [0, SHUFFLED, BIT_SHUFFLED][filter as usize];
    let head = |flags: u8, total: usize| {
        let mut head = vec![BLOSC_VERSION_FORMAT as u8, 1, flags, typesize as u8];
        for count in [data.len(), block, total] {
            head.extend_from_slice(&(count as i32).to_le_bytes());
        }
        head
    };
    let stored = || {
        let mut out = head(flags | STORED, data.len() + HEAD);
        out.extend_from_slice(data);
        Some(out)
    };
    if level == 0 || data.len() < FEW {
        return stored();
    }
    let encode = |from: &[u8]| -> Option<Vec<u8>> {
        let mut held = vec![0; from.len()];
        let filtered = if filter == 1 && typesize > 1 {
            shuffle(from, typesize, &mut held);
            &held[..]
        } else if filter == 2 && from.len() >= typesize {
            bitshuffle(from, typesize, &mut held);
            &held[..]
        } else {
            from
        };
        let parts = if one { 1 } else { streams(typesize, from.len(), from.len() < block) };
        let mut out = Vec::with_capacity(from.len() / 2);
        for part in filtered.chunks_exact(from.len() / parts) {
            let stream = codec.encode(part, level as u32)?;
            let kept = if stream.len() < part.len() { &stream[..] } else { part };
            out.extend_from_slice(&(kept.len() as i32).to_le_bytes());
            out.extend_from_slice(kept);
        }
        Some(out)
    };
    let blocks: Vec<&[u8]> = data.chunks(block).collect();
    let share = blocks.len().div_ceil(threads.clamp(1, blocks.len()));
    let done: Vec<Vec<u8>> = std::thread::scope(|scope| {
        let encode = &encode;
        let parts: Vec<_> = blocks
            .chunks(share)
            .map(|part| scope.spawn(move || part.iter().map(|from| encode(from)).collect::<Option<Vec<_>>>()))
            .collect();
        let done: Option<Vec<Vec<Vec<u8>>>> = parts.into_iter().map(|part| part.join().ok().flatten()).collect();
        done.map(|done| done.into_iter().flatten().collect())
    })?;
    let table = HEAD + 4 * done.len();
    let total = table + done.iter().map(Vec::len).sum::<usize>();
    if total >= data.len() + HEAD {
        return stored();
    }
    let mut out = head(flags, total);
    let mut at = table;
    for part in &done {
        out.extend_from_slice(&(at as i32).to_le_bytes());
        at += part.len();
    }
    done.iter().for_each(|part| out.extend_from_slice(part));
    Some(out)
}

/// A BloscLZ stream (the format of FastLZ, with its own far match): the number of bytes written to `out`.
fn blosclz(stream: &[u8], out: &mut [u8]) -> Option<usize> {
    const FAR: usize = 8191;
    let mut left = stream.iter();
    let mut next = || left.next().map(|byte| usize::from(*byte));
    let mut at = 0;
    let mut told = next()? & 31;
    loop {
        if told < 32 {
            for byte in out.get_mut(at..at + told + 1)? {
                *byte = next()? as u8;
            }
            at += told + 1;
        } else {
            let mut length = (told >> 5) + 2;
            let mut back = (told & 31) << 8;
            while told >> 5 == 7 {
                let more = next()?;
                length += more;
                if more != 255 {
                    break;
                }
            }
            let near = next()?;
            back = if near == 255 && back == 31 << 8 { FAR + (next()? << 8 | next()?) } else { back + near };
            let (from, end) = (at.checked_sub(back + 1)?, at + length);
            if end > out.len() {
                return None;
            }
            for i in 0..length {
                out[at + i] = out[from + i];
            }
            at = end;
        }
        match next() {
            Some(control) => told = control,
            None => return Some(at),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(length: usize) -> Vec<u8> {
        (0..length.div_ceil(4)).flat_map(|i| (280.0 + 20.0 * (i as f32 * 0.003).sin()).to_le_bytes()).take(length).collect()
    }

    #[test]
    fn a_frame_is_read_back_whole_and_in_part() {
        for codec in [Codec::Lz4, Codec::Lz4Hc, Codec::Snappy, Codec::Zlib, Codec::Zstd] {
            for (length, typesize, block) in
                [(1, 4, 0), (127, 4, 0), (128, 1, 0), (4096, 4, 0), (70_001, 4, 0), (300_000, 8, 16384), (99_990, 3, 1000),
                 (40_000, 17, 0), (65_536, 2, 4096)]
            {
                for filter in 0..3 {
                    let data = data(length);
                    let written = write(&data, 5, filter, typesize, codec, block, 3).unwrap();
                    let frame = Frame::of(&written).unwrap();
                    for threads in [1, 4] {
                        let mut back = vec![0; length];
                        frame.whole(&mut back, threads).unwrap();
                        assert!(back == data, "{codec:?} {length} {typesize} {filter}");
                    }
                    let (from, to) = (length / 3, length - length / 5);
                    let mut part = vec![0; to - from];
                    frame.part(from, &mut part).unwrap();
                    assert!(part == data[from..to]);
                }
            }
        }
    }

    #[test]
    fn a_damaged_frame_never_panics_and_a_cut_one_is_refused() {
        for codec in [Codec::Lz4, Codec::Snappy, Codec::Zlib, Codec::Zstd] {
            let data = data(20_000);
            let written = write(&data, 5, 1, 4, codec, 4096, 1).unwrap();
            for cut in 0..written.len().min(200) {
                assert!(Frame::of(&written[..cut]).is_none());
            }
            for at in (0..written.len()).step_by(11) {
                for change in [1, 0x80, 0xff] {
                    let mut hurt = written.clone();
                    hurt[at] ^= change;
                    if let Some(frame) = Frame::of(&hurt) {
                        if frame.nbytes < 1 << 20 {
                            let mut out = vec![0; frame.nbytes];
                            let _ = frame.whole(&mut out, 1);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn blosclz_is_read_and_not_written() {
        // Four literals, a run of the last one, and a match of five from four back.
        let stream = [3, 1, 2, 3, 4, 0x40, 0, 0x60, 3, 0, 9];
        let mut out = [0; 14];
        assert_eq!(blosclz(&stream, &mut out), Some(14));
        assert_eq!(out, [1, 2, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 9]);
        assert_eq!(blosclz(&stream, &mut out[..10]), None);
        assert_eq!(blosclz(&[0, 1, 0x20, 200, 0, 9], &mut out), None);
        assert!(write(&[0; 1000], 5, 0, 4, Codec::BloscLz, 0, 1).is_none());
    }
}
