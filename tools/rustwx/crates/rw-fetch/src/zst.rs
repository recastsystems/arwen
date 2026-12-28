//! A zstd file decoded in Rust: every frame of it, one after another, as one stream.  Frames that `pzstd` wrote carry
//! their size ahead of them; those are read several at a time and decoded each on its own core.
use ruzstd::decoding::errors::{FrameDecoderError, ReadFrameHeaderError};
use ruzstd::decoding::{BlockDecodingStrategy, FrameDecoder};
use std::io::{self, BufRead, Read};

/// How much is decoded ahead of a read.
const AHEAD: usize = 1 << 20;
/// Compressed bytes held at most while a group of sized frames is gathered.
const GROUP: usize = 64 << 20;

pub struct Frames<R> {
    input: R,
    decoder: FrameDecoder,
    inside: bool,
    frames: u64,
    ready: std::collections::VecDeque<Vec<u8>>,
    taken: usize,
}

impl<R: BufRead> Frames<R> {
    pub fn new(input: R) -> Self {
        Frames { input, decoder: FrameDecoder::new(), inside: false, frames: 0, ready: Default::default(), taken: 0 }
    }

    /// The frames ahead whose sizes the file states, as many as there are cores, decoded side by side.
    fn sized(&mut self) -> io::Result<()> {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get()).min(16);
        let (mut packed, mut held) = (Vec::new(), 0usize);
        while packed.len() < cores && held < GROUP {
            let head = self.input.fill_buf()?;
            // A file's buffer may end inside these twelve bytes: such a frame is read as the others are.
            if head.len() < 12 || head[..8] != [0x50, 0x2A, 0x4D, 0x18, 4, 0, 0, 0] { break; }
            let size = u32::from_le_bytes([head[8], head[9], head[10], head[11]]) as usize;
            if size > GROUP { break; }
            self.input.consume(12);
            let mut frame = Vec::new();
            if self.input.by_ref().take(size as u64).read_to_end(&mut frame)? != size { return Err(cut()); }
            held += size;
            packed.push(frame);
        }
        self.frames += packed.len() as u64;
        let plain: Vec<io::Result<Vec<u8>>> = std::thread::scope(|scope| {
            let work: Vec<_> = packed.iter().map(|frame| scope.spawn(move || {
                let mut one = Frames::new(&frame[..]);
                let mut out = Vec::new();
                if !one.open()? { return Err(cut()); }
                one.inside = true;
                one.read_to_end(&mut out)?;
                if one.frames == 1 { Ok(out) } else { Err(io::Error::new(io::ErrorKind::InvalidData, "a zstd frame has not the size stated for it")) }
            })).collect();
            work.into_iter().map(|one| one.join().unwrap_or_else(|_| Err(io::Error::other("a zstd decoder stopped")))).collect()
        });
        for frame in plain { self.ready.push_back(frame?); }
        Ok(())
    }

    /// The next frame's header read, past the frames that hold no data; false at the end of the file.
    fn open(&mut self) -> io::Result<bool> {
        while !self.input.fill_buf()?.is_empty() {
            match self.decoder.init(&mut self.input) {
                Ok(()) => {
                    self.frames += 1;
                    return Ok(true);
                }
                Err(FrameDecoderError::ReadFrameHeaderError(ReadFrameHeaderError::SkipFrame { length, .. })) => {
                    let passed = io::copy(&mut self.input.by_ref().take(length.into()), &mut io::sink())?;
                    if passed != u64::from(length) { return Err(cut()); }
                }
                Err(error) => return Err(io::Error::new(io::ErrorKind::InvalidData, error.to_string())),
            }
        }
        if self.frames == 0 { Err(cut()) } else { Ok(false) }
    }
}

fn cut() -> io::Error { io::Error::new(io::ErrorKind::UnexpectedEof, "the zstd stream ends inside a frame") }

impl<R: BufRead> Read for Frames<R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() { return Ok(0); }
        loop {
            if let Some(first) = self.ready.front() {
                let count = out.len().min(first.len() - self.taken);
                out[..count].copy_from_slice(&first[self.taken..self.taken + count]);
                self.taken += count;
                if self.taken == first.len() {
                    self.ready.pop_front();
                    self.taken = 0;
                }
                if count > 0 { return Ok(count); }
                continue;
            }
            if !self.inside {
                self.sized()?;
                if !self.ready.is_empty() { continue; }
                if !self.open()? { return Ok(0); }
                self.inside = true;
            }
            if self.decoder.can_collect() > 0 { return self.decoder.read(out); }
            if self.decoder.is_finished() {
                let stored = self.decoder.get_checksum_from_data();
                if stored.is_some() && self.decoder.get_calculated_checksum() != stored {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "a zstd frame fails its checksum"));
                }
                self.inside = false;
                continue;
            }
            self.decoder.decode_blocks(&mut self.input, BlockDecodingStrategy::UptoBytes(AHEAD))
                .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error.to_string()))?;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `level 3` of the C program over 0..=255 repeated with a step, with its checksum; made once and kept as bytes.
    fn sample() -> (Vec<u8>, Vec<u8>) {
        (include_bytes!("../tests/data/steps.bin.zst").to_vec(), (0..300_000u32).map(|k| (k / 7 * 13 % 251) as u8).collect())
    }

    fn all(raw: &[u8]) -> io::Result<Vec<u8>> {
        let mut out = Vec::new();
        Frames::new(raw).read_to_end(&mut out).map(|_| out)
    }

    #[test]
    fn frames_follow_one_another_and_skippable_ones_are_passed() {
        let (packed, plain) = sample();
        assert!(all(&packed).unwrap() == plain);
        let skip = [&[0x50, 0x2A, 0x4D, 0x18, 3, 0, 0, 0, 1, 2, 3][..], &packed].concat();
        assert!(all(&[&packed[..], &skip].concat()).unwrap() == [&plain[..], &plain].concat());
    }

    #[test]
    fn sized_frames_are_decoded_side_by_side_in_order() {
        let (packed, plain) = sample();
        let sized = |size: usize| [&[0x50, 0x2A, 0x4D, 0x18, 4, 0, 0, 0][..], &(size as u32).to_le_bytes(), &packed].concat();
        let whole = sized(packed.len());
        let file: Vec<u8> = std::iter::repeat_n(whole.clone(), 41).flatten().collect();
        assert!(all(&file).unwrap() == plain.repeat(41));
        // A small buffer ends inside a size every so often: the same bytes come out.
        let mut out = Vec::new();
        Frames::new(io::BufReader::with_capacity(4093, &file[..])).read_to_end(&mut out).unwrap();
        assert!(out == plain.repeat(41));
        for end in [whole.len() + 5, whole.len() * 3 - 1, whole.len() * 40 + 700] { assert!(all(&file[..end]).is_err(), "{end}"); }
        for size in [packed.len() - 1, packed.len() + 1, 0] { assert!(all(&[&sized(size)[..], &whole].concat()).is_err(), "{size}"); }
        let mut damaged = file.clone();
        damaged[whole.len() * 20 + 9000] ^= 4;
        assert!(all(&damaged).is_err());
    }

    #[test]
    fn a_damaged_or_cut_file_is_refused() {
        let (packed, _) = sample();
        for end in [0, 3, 9, packed.len() / 2, packed.len() - 1] { assert!(all(&packed[..end]).is_err(), "{end}"); }
        let step = (packed.len() / 97).max(1);
        for at in (0..packed.len()).step_by(step) {
            let mut damaged = packed.clone();
            damaged[at] ^= 0x21;
            assert!(all(&damaged).is_err(), "byte {at}");
        }
        assert!(all(&[&packed[..], b"tail"].concat()).is_err());
        assert!(all(&[&packed[..], &[0x50, 0x2A, 0x4D, 0x18, 9, 0, 0, 0, 1]].concat()).is_err());
    }
}
