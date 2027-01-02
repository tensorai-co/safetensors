use std::{
    fs::File,
    io::{self, Read},
    path::{Path, PathBuf},
};

use crate::{Conformance, Error, Header, LayoutError, Result, header::PREFIX_LEN};

/// One file, whose tensors are read when you ask for them.
///
/// Opening reads only the header. Reading takes `&self`, so threads can share
/// one value. For a model that may be split across files, use
/// [`Checkpoint`](crate::Checkpoint).
#[derive(Debug)]
pub struct SafeTensorsFile {
    path: PathBuf,
    file: File,
    header: Header,
}

impl SafeTensorsFile {
    /// Opens a file and checks its header.
    ///
    /// # Errors
    ///
    /// Fails if the file cannot be read, or breaks any rule of
    /// [`Conformance::Spec`].
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with(path, Conformance::Spec)
    }

    /// Like [`open`](Self::open), with a chosen [`Conformance`].
    ///
    /// # Errors
    ///
    /// Fails if the file cannot be read, or breaks any rule of `conformance`.
    pub fn open_with(path: impl AsRef<Path>, conformance: Conformance) -> Result<Self> {
        let path = path.as_ref();
        let (file, header) = open_header(path, conformance).map_err(|error| error.in_file(path))?;
        Ok(Self {
            path: path.to_path_buf(),
            file,
            header,
        })
    }

    /// The path the file was opened with.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The parsed header.
    pub fn header(&self) -> &Header {
        &self.header
    }

    /// Reads one tensor's bytes into a new buffer.
    ///
    /// # Errors
    ///
    /// Fails if there is no such tensor, or if reading fails.
    pub fn read(&self, name: &str) -> Result<Vec<u8>> {
        let len = usize::try_from(self.header.require(name)?.byte_len())
            .map_err(|_| Error::layout(name.to_owned(), LayoutError::SizeOverflow))?;
        let mut data = vec![0; len];
        self.read_into(name, &mut data)?;
        Ok(data)
    }

    /// Reads one tensor's bytes into your buffer.
    ///
    /// # Errors
    ///
    /// Fails if there is no such tensor, if `buffer` is not exactly as long as
    /// the tensor, or if reading fails.
    pub fn read_into(&self, name: &str, buffer: &mut [u8]) -> Result<()> {
        let info = self.header.require(name)?;
        let actual = buffer.len() as u64;
        if info.byte_len() != actual {
            return Err(Error::BufferLength {
                expected: info.byte_len(),
                actual,
            });
        }
        let offset = self.header.data_start() + info.data_offsets.start;
        read_exact_at(&self.file, buffer, offset)
            .map_err(|error| Error::from(error).in_file(&self.path))
    }

    /// Reads a part of one tensor's bytes into your buffer, from byte `start` of the tensor on.
    /// This is for tables that are too large to read as a whole.
    ///
    /// # Errors
    ///
    /// Fails if there is no such tensor, if the part is not inside of it, or if reading fails.
    pub fn read_part(&self, name: &str, start: u64, buffer: &mut [u8]) -> Result<()> {
        let info = self.header.require(name)?;
        let actual = buffer.len() as u64;
        let expected = info.byte_len().saturating_sub(start);
        if start > info.byte_len() || actual > expected {
            return Err(Error::BufferLength { expected, actual });
        }
        let offset = self.header.data_start() + info.data_offsets.start + start;
        read_exact_at(&self.file, buffer, offset)
            .map_err(|error| Error::from(error).in_file(&self.path))
    }
}

fn open_header(path: &Path, conformance: Conformance) -> Result<(File, Header)> {
    let mut file = File::open(path)?;
    let file_len = file.metadata()?.len();
    let available = file_len
        .checked_sub(PREFIX_LEN)
        .ok_or(Error::FileTooShort)?;

    let mut prefix = [0; PREFIX_LEN as usize];
    file.read_exact(&mut prefix)?;
    let len = Header::json_len(prefix)?;
    // Checked before allocating, so a tiny file cannot ask for 100 MB.
    if len > available {
        return Err(Error::HeaderPastEnd { len, available });
    }

    let mut json = vec![0; len as usize];
    file.read_exact(&mut json)?;
    let header = Header::from_json_with(&json, conformance)?;
    header.check_file_len(file_len)?;
    Ok((file, header))
}

#[cfg(unix)]
fn read_exact_at(file: &File, buffer: &mut [u8], offset: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buffer, offset)
}

#[cfg(windows)]
fn read_exact_at(file: &File, mut buffer: &mut [u8], mut offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;

    while !buffer.is_empty() {
        match file.seek_read(buffer, offset) {
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(read) => {
                buffer = &mut buffer[read..];
                offset += read as u64;
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}
