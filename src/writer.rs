use std::{
    cmp::Reverse,
    collections::BTreeMap,
    fmt,
    fs::{self, File},
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
    process,
    sync::atomic::{AtomicU64, Ordering},
};

use crate::{
    Dtype, Error, LayoutError, MAX_HEADER_LEN, Result, TensorView,
    header::{METADATA_KEY, PREFIX_LEN, byte_len, check_integer},
};

/// A tensor that can be written.
///
/// [`TensorView`] implements this. Implement it yourself to write tensors that
/// are not in memory as one slice, such as those on a GPU.
pub trait TensorSource {
    /// The type of the elements.
    fn dtype(&self) -> Dtype;

    /// The size of each dimension. Empty for a scalar.
    fn shape(&self) -> &[usize];

    /// Writes the elements, little-endian and row-major.
    ///
    /// Must write exactly as many bytes as the dtype and shape require.
    /// Anything else makes the whole write fail.
    ///
    /// # Errors
    ///
    /// Returns errors from `out`, and any error from producing the data.
    fn write_to(&self, out: &mut dyn Write) -> io::Result<()>;
}

impl TensorSource for TensorView<'_> {
    fn dtype(&self) -> Dtype {
        self.dtype()
    }

    fn shape(&self) -> &[usize] {
        self.shape()
    }

    fn write_to(&self, out: &mut dyn Write) -> io::Result<()> {
        out.write_all(self.data())
    }
}

/// Collects tensors, then writes them as a file.
///
/// The output is the same for the same input, whatever order it is added in,
/// and matches the official implementation byte for byte.
///
/// ```no_run
/// use safetensors::{TensorView, Writer};
///
/// let weight = [1.0_f32, 2.0, 3.0, 4.0];
///
/// let mut writer = Writer::new();
/// writer.metadata("format", "pt");
/// writer.tensor("weight", TensorView::from_slice([2, 2], &weight)?)?;
/// writer.save("model.safetensors")?;
/// # Ok::<(), safetensors::Error>(())
/// ```
#[derive(Default)]
pub struct Writer<'a> {
    tensors: BTreeMap<String, Entry<'a>>,
    metadata: BTreeMap<String, String>,
}

struct Entry<'a> {
    source: Box<dyn TensorSource + 'a>,
    // Kept from when they were checked, in case `source` changes its answers.
    dtype: Dtype,
    shape: Vec<usize>,
    byte_len: u64,
}

impl<'a> Writer<'a> {
    /// Starts an empty file.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a free-form metadata entry, replacing any with the same key.
    pub fn metadata(&mut self, key: impl Into<String>, value: impl Into<String>) -> &mut Self {
        self.metadata.insert(key.into(), value.into());
        self
    }

    /// Adds a tensor. Its data is not read until the file is written.
    ///
    /// # Errors
    ///
    /// Fails if the name is taken or is `__metadata__`, or if the dtype and
    /// shape have no valid size.
    pub fn tensor(
        &mut self,
        name: impl Into<String>,
        source: impl TensorSource + 'a,
    ) -> Result<&mut Self> {
        let name = name.into();
        if name == METADATA_KEY {
            return Err(Error::ReservedName);
        }
        if self.tensors.contains_key(&name) {
            return Err(Error::DuplicateTensor { name });
        }
        let dtype = source.dtype();
        let shape = source.shape().to_vec();
        let dimensions = shape.iter().map(|&dimension| dimension as u64);
        let byte_len = dimensions
            .clone()
            .try_for_each(check_integer)
            .and_then(|()| byte_len(dtype, dimensions))
            .map_err(|error| Error::layout(name.clone(), error))?;
        self.tensors.insert(
            name,
            Entry {
                source: Box::new(source),
                dtype,
                shape,
                byte_len,
            },
        );
        Ok(self)
    }

    /// Writes the file to memory.
    ///
    /// # Errors
    ///
    /// Fails if the header is too large, or if a [`TensorSource`] fails.
    pub fn to_vec(&self) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        self.write_to(&mut bytes)?;
        Ok(bytes)
    }

    /// Writes the file to a path, replacing any file that is there.
    ///
    /// The data goes to a temporary file in the same folder, which is then
    /// renamed. If anything fails, an existing file is left as it was. A
    /// replaced file's permissions are kept. If `path` is a symbolic link, the
    /// link is replaced, not the file it points to.
    ///
    /// On Windows this fails while the existing file is memory-mapped. Some
    /// network and object-store mounts do not support renaming: there, use
    /// [`write_to`](Self::write_to) with a [`File`].
    ///
    /// # Errors
    ///
    /// Fails for the same reasons as [`write_to`](Self::write_to), or if the
    /// file cannot be created or renamed.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        self.save_atomic(path).map_err(|error| error.in_file(path))
    }

    fn save_atomic(&self, path: &Path) -> Result<()> {
        let temporary = temporary_path(path)?;
        let file = File::create_new(&temporary)?;
        let result = (|| {
            // Set first, so that data from a private file is never public.
            if let Ok(existing) = fs::metadata(path) {
                file.set_permissions(existing.permissions())?;
            }
            self.write_to(BufWriter::with_capacity(1 << 20, &file))?;
            file.sync_all()?;
            // Windows cannot rename or remove a file that is open.
            drop(file);
            fs::rename(&temporary, path)?;
            Ok(())
        })();
        if result.is_err() {
            // The first error is the useful one.
            let _ = fs::remove_file(&temporary);
        }
        result
    }

    /// Writes the file to anything that implements [`Write`], and flushes it.
    ///
    /// Use a [`BufWriter`] for files.
    ///
    /// # Errors
    ///
    /// Fails if the header is too large, if `out` fails, or if a
    /// [`TensorSource`] fails or writes the wrong number of bytes. `out` may
    /// then hold part of a file.
    pub fn write_to(&self, mut out: impl Write) -> Result<()> {
        // Largest alignment first, so that every tensor is aligned.
        let mut tensors: Vec<_> = self.tensors.iter().collect();
        tensors.sort_by_key(|&(name, entry)| (Reverse(entry.dtype), name));

        let header = self.header(&tensors)?;
        out.write_all(&(header.len() as u64).to_le_bytes())?;
        out.write_all(&header)?;
        for (name, entry) in tensors {
            let mut exact = ExactWriter {
                out: &mut out,
                remaining: entry.byte_len,
            };
            entry.source.write_to(&mut exact)?;
            if exact.remaining != 0 {
                return Err(io::Error::other(format!(
                    "source of tensor `{name}` wrote {} bytes too few",
                    exact.remaining
                ))
                .into());
            }
        }
        out.flush()?;
        Ok(())
    }

    fn header(&self, tensors: &[(&String, &Entry<'_>)]) -> Result<Vec<u8>> {
        let mut json = b"{".to_vec();
        if !self.metadata.is_empty() {
            write_json(&mut json, METADATA_KEY)?;
            json.push(b':');
            write_json(&mut json, &self.metadata)?;
        }
        let mut position = 0_u64;
        for &(name, entry) in tensors {
            let end = position
                .checked_add(entry.byte_len)
                .ok_or(LayoutError::SizeOverflow)
                .and_then(|end| check_integer(end).map(|()| end))
                .map_err(|error| Error::layout(name.clone(), error))?;
            if json.len() > 1 {
                json.push(b',');
            }
            write_json(&mut json, name)?;
            write!(json, ":{{\"dtype\":\"{}\",\"shape\":", entry.dtype)?;
            write_json(&mut json, &entry.shape)?;
            write!(json, ",\"data_offsets\":[{position},{end}]}}")?;
            position = end;
        }
        json.push(b'}');

        // Start the data on an 8-byte boundary.
        let len = json.len().next_multiple_of(PREFIX_LEN as usize);
        json.resize(len, b' ');
        let len = len as u64;
        if len > MAX_HEADER_LEN {
            return Err(Error::HeaderTooLarge { len });
        }
        Ok(json)
    }
}

impl fmt::Debug for Writer<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Writer")
            .field("tensors", &self.tensors.keys())
            .field("metadata", &self.metadata)
            .finish()
    }
}

fn write_json(out: &mut Vec<u8>, value: &(impl serde::Serialize + ?Sized)) -> Result<()> {
    serde_json::to_writer(out, value).map_err(Error::json)
}

fn temporary_path(path: &Path) -> io::Result<PathBuf> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);

    let name = path
        .file_name()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "path has no file name"))?;
    let mut temporary = std::ffi::OsString::from(".");
    temporary.push(name);
    let count = COUNTER.fetch_add(1, Ordering::Relaxed);
    temporary.push(format!(".{}-{count}.tmp", process::id()));
    Ok(path.with_file_name(temporary))
}

/// Passes writes on, and fails once more than `remaining` bytes are written.
struct ExactWriter<'w> {
    out: &'w mut dyn Write,
    remaining: u64,
}

impl Write for ExactWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() as u64 > self.remaining {
            return Err(io::Error::other("tensor source wrote too many bytes"));
        }
        let written = self.out.write(bytes)?;
        self.remaining -= written as u64;
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.out.flush()
    }
}
