//! Where a NetCDF-4 file's bytes go: an append-only stream cut into 8 MiB
//! blocks, several written at once, past the page cache where asked.
//!
//! Through the page cache a 1.4 GB frame is copied once more, then written back
//! while the forecast runs, and evicts what other programs hold there. With
//! `direct` a block goes to the disk from an aligned buffer (O_DIRECT). A file
//! system that refuses O_DIRECT (tmpfs before Linux 6.6, some network mounts)
//! takes the same blocks through the cache: the bytes are the same.
use std::fs::{File, OpenOptions};
use std::io::{Error, Result, Write};
use std::path::Path;
use std::sync::mpsc::{channel, sync_channel, Receiver, Sender, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

const BLOCK: usize = 8 << 20;
const ALIGN: usize = 4096;
const WRITERS: usize = 4;

/// A block-sized buffer aligned for O_DIRECT.
struct Block {
    words: Vec<Page>,
    len: usize,
}

#[repr(C, align(4096))]
#[derive(Clone, Copy)]
struct Page([u8; ALIGN]);

impl Block {
    fn new() -> Self {
        Self { words: vec![Page([0; ALIGN]); BLOCK / ALIGN], len: 0 }
    }
    fn bytes(&self) -> &[u8] {
        // Page is ALIGN plain bytes without padding.
        unsafe { std::slice::from_raw_parts(self.words.as_ptr().cast(), BLOCK) }
    }
    fn bytes_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.words.as_mut_ptr().cast(), BLOCK) }
    }
}

type Work = (u64, Block);

pub(crate) struct Sink {
    file: File,
    block: Block,
    /// File offset of `block`'s first byte.
    offset: u64,
    writers: Option<Writers>,
}

struct Writers {
    work: SyncSender<Work>,
    spare: Receiver<Block>,
    made: usize,
    failed: Arc<Mutex<Option<Error>>>,
    threads: Vec<JoinHandle<()>>,
}

#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
fn open_direct(path: &Path) -> Option<File> {
    use std::os::unix::fs::OpenOptionsExt;
    const O_DIRECT: i32 = if cfg!(target_arch = "x86_64") { 0o40000 } else { 0o200000 };
    OpenOptions::new().write(true).custom_flags(O_DIRECT).open(path).ok()
}
#[cfg(not(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]
fn open_direct(_path: &Path) -> Option<File> {
    None
}

#[cfg(unix)]
fn write_at(file: &File, bytes: &[u8], offset: u64) -> Result<()> {
    std::os::unix::fs::FileExt::write_all_at(file, bytes, offset)
}
#[cfg(windows)]
fn write_at(file: &File, mut bytes: &[u8], mut offset: u64) -> Result<()> {
    while !bytes.is_empty() {
        let n = std::os::windows::fs::FileExt::seek_write(file, bytes, offset)?;
        if n == 0 {
            return Err(std::io::ErrorKind::WriteZero.into());
        }
        bytes = &bytes[n..];
        offset += n as u64;
    }
    Ok(())
}

impl Sink {
    pub(crate) fn create(path: &Path, direct: bool) -> Result<Self> {
        let file = OpenOptions::new().read(true).write(true).create(true).truncate(true).open(path)?;
        let writers = if direct {
            let direct = Arc::new(open_direct(path));
            let cached = Arc::new(file.try_clone()?);
            let (work, take) = sync_channel::<Work>(WRITERS);
            let take = Arc::new(Mutex::new(take));
            let (give, spare) = channel::<Block>();
            let failed = Arc::new(Mutex::new(None));
            let mut threads = Vec::with_capacity(WRITERS);
            for index in 0..WRITERS {
                let (direct, cached, take, give, failed) =
                    (direct.clone(), cached.clone(), take.clone(), give.clone(), failed.clone());
                threads.push(
                    std::thread::Builder::new()
                        .name(format!("nc4-disk-{index}"))
                        .spawn(move || write_blocks(&direct, &cached, &take, &give, &failed))?,
                );
            }
            Some(Writers { work, spare, made: 1, failed, threads })
        } else {
            None
        };
        Ok(Self { file, block: Block::new(), offset: 0, writers })
    }

    pub(crate) fn append(&mut self, mut bytes: &[u8]) -> Result<()> {
        while !bytes.is_empty() {
            let at = self.block.len;
            let n = bytes.len().min(BLOCK - at);
            self.block.bytes_mut()[at..at + n].copy_from_slice(&bytes[..n]);
            self.block.len += n;
            bytes = &bytes[n..];
            if self.block.len == BLOCK {
                self.pass_on()?;
            }
        }
        Ok(())
    }

    fn pass_on(&mut self) -> Result<()> {
        let offset = self.offset;
        self.offset += BLOCK as u64;
        let Some(writers) = &mut self.writers else {
            write_at(&self.file, self.block.bytes(), offset)?;
            self.block.len = 0;
            return Ok(());
        };
        if let Some(error) = writers.failed.lock().unwrap_or_else(|e| e.into_inner()).take() {
            return Err(error);
        }
        let mut next = match writers.spare.try_recv() {
            Ok(block) => block,
            Err(_) if writers.made < 2 * WRITERS + 1 => {
                writers.made += 1;
                Block::new()
            }
            Err(_) => writers.spare.recv().map_err(|_| Error::other("the disk threads ended"))?,
        };
        next.len = 0;
        let full = std::mem::replace(&mut self.block, next);
        writers.work.send((offset, full)).map_err(|_| Error::other("the disk threads ended"))
    }

    /// Write what is left and hand the file back, every byte given to the kernel.
    pub(crate) fn finish(mut self) -> Result<File> {
        let writers = self.writers.take();
        let mut outcome = Ok(());
        if let Some(Writers { work, spare, failed, threads, .. }) = writers {
            drop(work);
            for thread in threads {
                if thread.join().is_err() {
                    outcome = Err(Error::other("a disk thread ended in a panic"));
                }
            }
            drop(spare);
            if let Some(error) = failed.lock().unwrap_or_else(|e| e.into_inner()).take() {
                outcome = Err(error);
            }
        }
        outcome?;
        write_at(&self.file, &self.block.bytes()[..self.block.len], self.offset)?;
        self.file.flush()?;
        Ok(self.file)
    }
}

fn write_blocks(
    direct: &Option<File>,
    cached: &File,
    take: &Mutex<Receiver<Work>>,
    give: &Sender<Block>,
    failed: &Mutex<Option<Error>>,
) {
    loop {
        let next = take.lock().unwrap_or_else(|e| e.into_inner()).recv();
        let Ok((offset, block)) = next else { return };
        let result = match direct {
            // A refused direct write (EINVAL: a file system that opens with the flag and then declines it)
            // goes through the cache; a full disk or a failing one is an error either way.
            Some(file) => write_at(file, block.bytes(), offset).or_else(|error| {
                if error.raw_os_error() == Some(22) { write_at(cached, block.bytes(), offset) } else { Err(error) }
            }),
            None => write_at(cached, block.bytes(), offset),
        };
        if let Err(error) = result {
            failed.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(error);
        }
        if give.send(block).is_err() {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_length_lands_whole_either_way() {
        for (n, length) in [0usize, 1, 96, BLOCK - 1, BLOCK, BLOCK + 1, 11 * BLOCK + 4097].into_iter().enumerate() {
            let bytes: Vec<u8> = (0..length).map(|i| (i * 31 + i / 251) as u8).collect();
            for direct in [false, true] {
                let mut path = std::env::temp_dir();
                path.push(format!("gpuwm-sink-{}-{n}-{direct}", std::process::id()));
                let mut sink = Sink::create(&path, direct).unwrap();
                for part in bytes.chunks(1_234_567) {
                    sink.append(part).unwrap();
                }
                sink.finish().unwrap().sync_all().unwrap();
                assert!(std::fs::read(&path).unwrap() == bytes, "{length} {direct}");
                std::fs::remove_file(&path).unwrap();
            }
        }
    }
}
