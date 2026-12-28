//! Bytes at an offset, from a file, from memory or from a server that gives byte ranges. Positioned reads only: a file that shrinks while it is open
//! gives an error, where a memory map would end the process.

use super::remote::Remote;
use super::{damaged, ReadError, Result};
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::{Arc, Mutex};

const BLOCK: u64 = 1 << 16;
/// Metadata blocks kept: 64 MiB.
const BLOCKS_KEPT: usize = 1024;

enum Source {
    File(File),
    Memory(Vec<u8>),
    Remote(Remote),
}

pub struct Storage {
    source: Source,
    len: u64,
    name: String,
    blocks: Mutex<HashMap<u64, Arc<Vec<u8>>>>,
}

#[cfg(unix)]
fn pread(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(file, buf, offset)
}

#[cfg(windows)]
fn pread(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    std::os::windows::fs::FileExt::seek_read(file, buf, offset)
}

impl Storage {
    pub fn open(path: &Path) -> Result<Storage> {
        let name = path.display().to_string();
        if name.starts_with("http://") || name.starts_with("https://") {
            let (remote, len) = Remote::open(&name)?;
            return Ok(Storage { len, source: Source::Remote(remote), name, blocks: Mutex::new(HashMap::new()) });
        }
        let file = File::open(path).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => ReadError::Missing(format!("no such file: {name}")),
            _ => ReadError::Io(format!("cannot open {name}: {e}")),
        })?;
        let meta = file
            .metadata()
            .map_err(|e| ReadError::Io(format!("cannot open {name}: {e}")))?;
        if meta.is_dir() {
            return Err(ReadError::Io(format!("{name} is a folder, not a NetCDF file")));
        }
        Ok(Storage { len: meta.len(), source: Source::File(file), name, blocks: Mutex::new(HashMap::new()) })
    }

    pub fn memory(name: &str, bytes: Vec<u8>) -> Storage {
        Storage {
            len: bytes.len() as u64,
            source: Source::Memory(bytes),
            name: name.to_string(),
            blocks: Mutex::new(HashMap::new()),
        }
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Fill `buf` from `offset`, or say how far the file goes.
    pub fn read_into(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let end = offset.checked_add(buf.len() as u64);
        if end.is_none_or(|end| end > self.len) {
            return damaged(format!(
                "{}: {} bytes at byte {offset} are past the end of the file ({} bytes long); the file is cut off \
                 or damaged",
                self.name,
                buf.len(),
                self.len
            ));
        }
        match &self.source {
            Source::Memory(bytes) => {
                buf.copy_from_slice(&bytes[offset as usize..offset as usize + buf.len()]);
                Ok(())
            }
            Source::Remote(remote) => remote
                .read_into(offset, buf)
                .map_err(|e| ReadError::Io(format!("{}: read failed: {e}", self.name))),
            Source::File(file) => {
                let mut done = 0usize;
                while done < buf.len() {
                    match pread(file, &mut buf[done..], offset + done as u64) {
                        Ok(0) => {
                            return damaged(format!(
                                "{}: the file ended at byte {} while it was being read; it was {} bytes long when \
                                 it was opened",
                                self.name,
                                offset + done as u64,
                                self.len
                            ));
                        }
                        Ok(n) => done += n,
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                        Err(e) => return Err(ReadError::Io(format!("{}: read failed: {e}", self.name))),
                    }
                }
                Ok(())
            }
        }
    }

    /// Metadata bytes, through a block cache: headers, heaps and trees are many small reads close together.
    pub fn meta(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        if offset.checked_add(len as u64).is_none_or(|end| end > self.len) {
            return damaged(format!(
                "{}: {len} bytes of metadata at byte {offset} are past the end of the file ({} bytes long); the \
                 file is cut off or damaged",
                self.name, self.len
            ));
        }
        let mut out = vec![0u8; len];
        if len as u64 > 4 * BLOCK {
            self.read_into(offset, &mut out)?;
            return Ok(out);
        }
        let mut done = 0usize;
        while done < len {
            let at = offset + done as u64;
            let index = at / BLOCK;
            let block = self.block(index)?;
            let inside = (at - index * BLOCK) as usize;
            let n = (block.len() - inside).min(len - done);
            out[done..done + n].copy_from_slice(&block[inside..inside + n]);
            done += n;
        }
        Ok(out)
    }

    fn block(&self, index: u64) -> Result<Arc<Vec<u8>>> {
        if let Some(block) = self.blocks.lock().unwrap_or_else(|e| e.into_inner()).get(&index) {
            return Ok(block.clone());
        }
        let start = index * BLOCK;
        let mut bytes = vec![0u8; (self.len - start).min(BLOCK) as usize];
        self.read_into(start, &mut bytes)?;
        let block = Arc::new(bytes);
        let mut kept = self.blocks.lock().unwrap_or_else(|e| e.into_inner());
        if kept.len() >= BLOCKS_KEPT {
            kept.clear();
        }
        kept.insert(index, block.clone());
        Ok(block)
    }
}
