use std::io::{Error, ErrorKind, Read, Result};

use ruzstd::decoding::StreamingDecoder;

fn bad(text: impl std::fmt::Display) -> Error {
    Error::new(ErrorKind::InvalidData, text.to_string())
}

/// The window a frame's header asks the decoder to hold.
fn window(frame: &[u8]) -> Result<u64> {
    let short = || bad("a zstd frame shorter than its header");
    if frame.get(..4) != Some(&[0x28, 0xb5, 0x2f, 0xfd]) {
        return Err(bad("not a zstd frame"));
    }
    let told = *frame.get(4).ok_or_else(short)?;
    if told & 0x20 == 0 {
        let byte = *frame.get(5).ok_or_else(short)?;
        let base = 1u64 << (10 + (byte >> 3));
        return Ok(base + base / 8 * u64::from(byte & 7));
    }
    let at = 5 + [0, 1, 2, 4][usize::from(told & 3)];
    let size = [1, 2, 4, 8][usize::from(told >> 6)];
    let held = frame.get(at..at + size).ok_or_else(short)?;
    let mut word = [0u8; 8];
    word[..size].copy_from_slice(held);
    Ok(u64::from_le_bytes(word) + if size == 2 { 256 } else { 0 })
}

/// The one frame in `frame`, which must hold exactly `size` bytes and ask for a window of at most `1 << window_log`.
/// A damaged, longer or shorter frame, or bytes after it, is an error; no more than `size` bytes are ever kept.
pub fn decompress(frame: &[u8], size: usize, window_log: u32) -> Result<Vec<u8>> {
    let asks = window(frame)?;
    if asks > 1u64 << window_log {
        return Err(bad(format!("the frame asks for a window of {asks} bytes, more than {}", 1u64 << window_log)));
    }
    let mut left = frame;
    let mut out = Vec::new();
    out.try_reserve_exact(size).map_err(|error| bad(format!("no memory for {size} bytes: {error}")))?;
    let mut decoder = StreamingDecoder::new(&mut left).map_err(bad)?;
    decoder.by_ref().take(size as u64 + 1).read_to_end(&mut out)?;
    if out.len() != size {
        let than = if out.len() > size { "more than" } else { "fewer than" };
        return Err(bad(format!("the frame holds {than} the {size} bytes it should")));
    }
    drop(decoder);
    if !left.is_empty() {
        return Err(bad(format!("{} bytes follow the frame", left.len())));
    }
    Ok(out)
}

/// Every frame in `frames`, one after the other, whatever it holds: for bytes this process wrote.
pub fn decompress_all(frames: &[u8]) -> Result<Vec<u8>> {
    Ok(decompress_within(frames, u64::MAX - 1)?.expect("no limit"))
}

/// Every frame in `frames`, or none where together they hold more than `limit` bytes.
pub fn decompress_within(mut frames: &[u8], limit: u64) -> Result<Option<Vec<u8>>> {
    let mut out = Vec::new();
    while !frames.is_empty() {
        window(frames)?;
        let left = limit + 1 - out.len() as u64;
        StreamingDecoder::new(&mut frames).map_err(bad)?.take(left).read_to_end(&mut out)?;
        if out.len() as u64 > limit {
            return Ok(None);
        }
    }
    Ok(Some(out))
}
