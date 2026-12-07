use std::cell::RefCell;
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use gravel_core::{GravelError, Result};

const SECTOR_ALIGN: usize = 4096;

thread_local! {
    /// Per-thread reusable 4096-byte aligned bounce buffer for Windows `FILE_FLAG_NO_BUFFERING`
    /// and Linux `O_DIRECT` reads — eliminates per-read `alloc_zeroed`/`dealloc` page-fault churn!
    static DIRECT_BOUNCE: RefCell<Option<AlignedBuffer>> = const { RefCell::new(None) };
}

/// Unbuffered Direct-NVMe file reader that bypasses the OS page cache (`FILE_FLAG_NO_BUFFERING`
/// on Windows, `O_DIRECT` on Linux) so streaming cold experts and 20+ GiB Engram tables never
/// inflates system RAM on 16 GiB machines.
pub struct DirectFileReader {
    path: PathBuf,
    /// Pool of independent OS file handles so concurrent Rayon threads bypass Windows's
    /// synchronous `FileObject->Lock` mutex and achieve true QD=8 parallel NVMe IOPS!
    files: Vec<File>,
    file_len: u64,
    direct_mode: bool,
    bytes_read: AtomicU64,
    read_ops: AtomicU64,
}

impl DirectFileReader {
    /// Open a weight file in Direct-I/O mode when supported, falling back transparently to
    /// positioned buffered reads if the underlying filesystem rejects unbuffered handles.
    pub fn open(path: impl AsRef<Path>, prefer_direct: bool) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let (first_file, direct_mode) = if prefer_direct {
            match open_direct(&path) {
                Ok(f) => (f, true),
                Err(_) => (File::open(&path)?, false),
            }
        } else {
            (File::open(&path)?, false)
        };
        let file_len = first_file.metadata()?.len();
        // Open 8 independent handles on Windows to eliminate per-handle FileObject serialization
        let handle_count = if cfg!(windows) { 8usize } else { 1usize };
        let mut files = Vec::with_capacity(handle_count);
        files.push(first_file);
        for _ in 1..handle_count {
            let extra = if direct_mode {
                open_direct(&path).or_else(|_| File::open(&path))
            } else {
                File::open(&path)
            };
            if let Ok(f) = extra {
                files.push(f);
            }
        }
        Ok(Self {
            path,
            files,
            file_len,
            direct_mode,
            bytes_read: AtomicU64::new(0),
            read_ops: AtomicU64::new(0),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    pub fn is_direct(&self) -> bool {
        self.direct_mode
    }

    pub fn total_bytes_read(&self) -> u64 {
        self.bytes_read.load(Ordering::Relaxed)
    }

    pub fn total_read_ops(&self) -> u64 {
        self.read_ops.load(Ordering::Relaxed)
    }

    /// Read `dst.len()` bytes starting at exact byte `offset`.
    /// Handles 4096-byte sector alignment transparently when `direct_mode` is active.
    pub fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        if offset.saturating_add(dst.len() as u64) > self.file_len {
            return Err(GravelError::InvalidFormat(format!(
                "read out of bounds: offset={offset}, len={}, file_len={}",
                dst.len(),
                self.file_len
            )));
        }

        let op_idx = self.read_ops.fetch_add(1, Ordering::Relaxed) as usize;
        let file = &self.files[op_idx % self.files.len()];

        if !self.direct_mode {
            pread_exact(file, offset, dst)?;
            self.bytes_read
                .fetch_add(dst.len() as u64, Ordering::Relaxed);
            return Ok(());
        }

        let aligned_start = (offset / SECTOR_ALIGN as u64) * SECTOR_ALIGN as u64;
        let head_skip = (offset - aligned_start) as usize;
        let raw_end = head_skip + dst.len();
        let aligned_len = raw_end.div_ceil(SECTOR_ALIGN) * SECTOR_ALIGN;

        // Reuse a thread-local 4096-byte aligned bounce buffer required by Windows
        // FILE_FLAG_NO_BUFFERING and Linux O_DIRECT (zero per-read heap alloc/dealloc!).
        let max_readable = (self.file_len - aligned_start) as usize;
        let to_read = aligned_len.min(max_readable.div_ceil(SECTOR_ALIGN) * SECTOR_ALIGN);
        DIRECT_BOUNCE.with(|cell| -> Result<()> {
            let mut slot = cell.borrow_mut();
            let needs_grow = slot.as_ref().map(|b| b.len < aligned_len).unwrap_or(true);
            if needs_grow {
                *slot = Some(AlignedBuffer::new(aligned_len));
            }
            let aligned_buf = slot.as_mut().unwrap();
            let n = pread_direct_aligned(
                file,
                aligned_start,
                &mut aligned_buf.as_mut_slice()[..to_read],
                self.file_len,
            )?;
            if n < head_skip + dst.len() {
                return Err(GravelError::InvalidFormat(format!(
                    "short direct read at {offset}: got {n} bytes, needed {}",
                    head_skip + dst.len()
                )));
            }
            dst.copy_from_slice(&aligned_buf.as_slice()[head_skip..head_skip + dst.len()]);
            Ok(())
        })?;
        self.bytes_read
            .fetch_add(aligned_len as u64, Ordering::Relaxed);
        Ok(())
    }

    pub fn read_vec_at(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; len];
        self.read_exact_at(offset, &mut buf)?;
        Ok(buf)
    }
}

/// 4096-byte aligned heap buffer for Direct-I/O DMA & NVMe transfers.
struct AlignedBuffer {
    ptr: *mut u8,
    layout: std::alloc::Layout,
    len: usize,
}

impl AlignedBuffer {
    fn new(len: usize) -> Self {
        let alloc_len = len.max(SECTOR_ALIGN);
        let layout = std::alloc::Layout::from_size_align(alloc_len, SECTOR_ALIGN)
            .expect("valid 4096-byte layout");
        let ptr = unsafe { std::alloc::alloc(layout) };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Self { ptr, layout, len: alloc_len }
    }

    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        unsafe {
            std::alloc::dealloc(self.ptr, self.layout);
        }
    }
}

#[cfg(windows)]
fn open_direct(path: &Path) -> std::io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
    OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS)
        .open(path)
}

#[cfg(target_os = "linux")]
fn open_direct(path: &Path) -> std::io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    const O_DIRECT: i32 = 0x4000;
    OpenOptions::new().read(true).custom_flags(O_DIRECT).open(path)
}

#[cfg(not(any(windows, target_os = "linux")))]
fn open_direct(path: &Path) -> std::io::Result<File> {
    File::open(path)
}

#[cfg(windows)]
fn pread_direct_aligned(file: &File, offset: u64, buf: &mut [u8], file_len: u64) -> std::io::Result<usize> {
    use std::os::windows::fs::FileExt;
    let mut done = 0usize;
    while done < buf.len() && offset + (done as u64) < file_len {
        let n = file.seek_read(&mut buf[done..], offset + done as u64)?;
        if n == 0 {
            break;
        }
        done += n;
        if offset + (done as u64) >= file_len {
            break;
        }
    }
    Ok(done)
}

#[cfg(unix)]
fn pread_direct_aligned(file: &File, offset: u64, buf: &mut [u8], file_len: u64) -> std::io::Result<usize> {
    use std::os::unix::fs::FileExt;
    let mut done = 0usize;
    while done < buf.len() && offset + (done as u64) < file_len {
        let n = file.read_at(&mut buf[done..], offset + done as u64)?;
        if n == 0 {
            break;
        }
        done += n;
        if offset + (done as u64) >= file_len {
            break;
        }
    }
    Ok(done)
}

#[cfg(windows)]
fn pread_some(file: &File, offset: u64, buf: &mut [u8]) -> std::io::Result<usize> {
    use std::os::windows::fs::FileExt;
    let mut done = 0usize;
    while done < buf.len() {
        let n = file.seek_read(&mut buf[done..], offset + done as u64)?;
        if n == 0 {
            break;
        }
        done += n;
    }
    Ok(done)
}

#[cfg(unix)]
fn pread_some(file: &File, offset: u64, buf: &mut [u8]) -> std::io::Result<usize> {
    use std::os::unix::fs::FileExt;
    let mut done = 0usize;
    while done < buf.len() {
        let n = file.read_at(&mut buf[done..], offset + done as u64)?;
        if n == 0 {
            break;
        }
        done += n;
    }
    Ok(done)
}

fn pread_exact(file: &File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    let n = pread_some(file, offset, buf)?;
    if n < buf.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            format!("expected {} bytes at offset {offset}, got {n}", buf.len()),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn test_direct_io_unaligned_reads() {
        let tmp = std::env::temp_dir().join("gravel_direct_io_test.bin");
        let payload: Vec<u8> = (0..16384u32).map(|i| (i.wrapping_mul(31) & 0xFF) as u8).collect();
        {
            let mut f = File::create(&tmp).unwrap();
            f.write_all(&payload).unwrap();
            f.sync_all().unwrap();
        }
        let reader = DirectFileReader::open(&tmp, true).unwrap();
        let slice = reader.read_vec_at(137, 5193).unwrap();
        assert_eq!(&slice[..], &payload[137..137 + 5193]);
        let _ = std::fs::remove_file(&tmp);
    }
}
