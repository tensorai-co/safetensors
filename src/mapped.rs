use std::{fs::File, path::Path};

use memmap2::Mmap;

use crate::{Conformance, Error, Header, Result, TensorView, view};

/// A memory-mapped file.
///
/// The operating system loads data when it is first used, and views borrow
/// from the mapping without copying.
///
/// ```no_run
/// use safetensors::MappedSafeTensors;
///
/// // SAFETY: nothing changes or truncates this file while it is mapped.
/// let file = unsafe { MappedSafeTensors::open("model.safetensors")? };
/// let weight = file.tensor("weight")?;
/// println!("{}", weight.values::<f32>()?.iter().sum::<f32>());
/// # Ok::<(), safetensors::Error>(())
/// ```
#[derive(Debug)]
pub struct MappedSafeTensors {
    header: Header,
    map: Mmap,
}

impl MappedSafeTensors {
    /// Maps a file and checks its header.
    ///
    /// # Safety
    ///
    /// Nothing may change or truncate the file while this value exists, in
    /// this process or any other. If you cannot promise that, use
    /// [`SafeTensorsFile`](crate::SafeTensorsFile).
    ///
    /// # Errors
    ///
    /// Fails if the file cannot be mapped, or breaks any rule of
    /// [`Conformance::Spec`].
    pub unsafe fn open(path: impl AsRef<Path>) -> Result<Self> {
        // SAFETY: the caller makes the same promise.
        unsafe { Self::open_with(path, Conformance::Spec) }
    }

    /// Like [`open`](Self::open), with a chosen [`Conformance`].
    ///
    /// # Safety
    ///
    /// The same as for [`open`](Self::open).
    ///
    /// # Errors
    ///
    /// Fails if the file cannot be mapped, or breaks any rule of
    /// `conformance`.
    pub unsafe fn open_with(path: impl AsRef<Path>, conformance: Conformance) -> Result<Self> {
        let path = path.as_ref();
        let open = || -> Result<Self> {
            let file = File::open(path)?;
            // SAFETY: the caller promises that the file does not change.
            let map = unsafe { Mmap::map(&file)? };
            let (header, _) = view::split(&map, conformance)?;
            Ok(Self { header, map })
        };
        open().map_err(|error: Error| error.in_file(path))
    }

    /// The parsed header.
    pub fn header(&self) -> &Header {
        &self.header
    }

    /// One tensor, by name.
    ///
    /// # Errors
    ///
    /// Fails if there is no such tensor.
    pub fn tensor(&self, name: &str) -> Result<TensorView<'_>> {
        view::tensor(&self.header, self.data(), name)
    }

    /// Every tensor, in file order.
    pub fn tensors(&self) -> impl ExactSizeIterator<Item = (&str, TensorView<'_>)> {
        view::tensors(&self.header, self.data())
    }

    fn data(&self) -> &[u8] {
        // Lossless and in bounds: the header was parsed from this mapping.
        &self.map[self.header.data_start() as usize..]
    }
}
