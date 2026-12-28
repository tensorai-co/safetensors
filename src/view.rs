use std::borrow::Cow;

use crate::{
    Conformance, Dtype, Element, Error, Header, LayoutError, Result,
    header::{PREFIX_LEN, byte_len},
};

/// One tensor: its dtype, its shape and its bytes.
///
/// The bytes are little-endian and row-major.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorView<'a> {
    dtype: Dtype,
    shape: Vec<usize>,
    data: &'a [u8],
}

impl<'a> TensorView<'a> {
    /// Describes bytes as a tensor.
    ///
    /// # Errors
    ///
    /// Fails if `data` is not exactly as long as `dtype` and `shape` require.
    pub fn new(dtype: Dtype, shape: impl Into<Vec<usize>>, data: &'a [u8]) -> Result<Self> {
        let shape = shape.into();
        let actual = data.len() as u64;
        match byte_len(dtype, shape.iter().map(|&dimension| dimension as u64)) {
            Ok(expected) if expected == actual => Ok(Self { dtype, shape, data }),
            Ok(expected) => Err(LayoutError::ByteLength { expected, actual }),
            Err(error) => Err(error),
        }
        .map_err(|error| Error::layout(None, error))
    }

    /// Describes a slice as a tensor, without copying.
    ///
    /// Only available on little-endian machines, because files are
    /// little-endian.
    ///
    /// # Errors
    ///
    /// Fails if `shape` does not hold exactly `values.len()` elements.
    #[cfg(target_endian = "little")]
    pub fn from_slice<T: Element>(shape: impl Into<Vec<usize>>, values: &'a [T]) -> Result<Self> {
        Self::new(T::DTYPE, shape, bytemuck::cast_slice(values))
    }

    /// The type of the elements.
    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    /// The size of each dimension. Empty for a scalar.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The bytes. They may not be aligned for the dtype.
    pub fn data(&self) -> &'a [u8] {
        self.data
    }

    /// The elements as Rust values.
    ///
    /// Borrows if the bytes are aligned for `T`, and copies if they are not.
    /// Many files in the wild are not aligned.
    ///
    /// # Errors
    ///
    /// Fails if `T` is not the type for this tensor's dtype.
    pub fn values<T: Element>(&self) -> Result<Cow<'a, [T]>> {
        if T::DTYPE != self.dtype {
            return Err(Error::DtypeMismatch {
                requested: T::DTYPE,
                actual: self.dtype,
            });
        }
        if cfg!(target_endian = "little")
            && let Ok(values) = bytemuck::try_cast_slice(self.data)
        {
            return Ok(Cow::Borrowed(values));
        }
        let values = self.data.chunks_exact(size_of::<T>()).map(T::from_le);
        Ok(Cow::Owned(values.collect()))
    }
}

/// A file whose bytes are already in memory.
///
/// ```no_run
/// use safetensors::SafeTensors;
///
/// let bytes = std::fs::read("model.safetensors")?;
/// let file = SafeTensors::from_bytes(&bytes)?;
/// println!("{:?}", file.tensor("weight")?.shape());
/// # Ok::<(), safetensors::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct SafeTensors<'a> {
    header: Header,
    data: &'a [u8],
}

impl<'a> SafeTensors<'a> {
    /// Reads a whole file from memory.
    ///
    /// # Errors
    ///
    /// Fails if the file breaks any rule of [`Conformance::Spec`].
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self> {
        Self::from_bytes_with(bytes, Conformance::Spec)
    }

    /// Like [`from_bytes`](Self::from_bytes), with a chosen [`Conformance`].
    ///
    /// # Errors
    ///
    /// Fails if the file breaks any rule of `conformance`.
    pub fn from_bytes_with(bytes: &'a [u8], conformance: Conformance) -> Result<Self> {
        let (header, data) = split(bytes, conformance)?;
        Ok(Self { header, data })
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
    pub fn tensor(&self, name: &str) -> Result<TensorView<'a>> {
        tensor(&self.header, self.data, name)
    }

    /// Every tensor, in file order.
    pub fn tensors(&self) -> impl ExactSizeIterator<Item = (&str, TensorView<'a>)> {
        tensors(&self.header, self.data)
    }
}

/// Parses and checks a whole file, and returns its header and data section.
pub(crate) fn split(bytes: &[u8], conformance: Conformance) -> Result<(Header, &[u8])> {
    let (prefix, rest) = bytes
        .split_first_chunk::<{ PREFIX_LEN as usize }>()
        .ok_or(Error::FileTooShort)?;
    let len = Header::json_len(*prefix)?;
    // Lossless: `json_len` allows at most 100 MB.
    let (json, data) = rest
        .split_at_checked(len as usize)
        .ok_or(Error::HeaderPastEnd {
            len,
            available: rest.len() as u64,
        })?;
    let header = Header::from_json_with(json, conformance)?;
    header.check_file_len(bytes.len() as u64)?;
    Ok((header, data))
}

pub(crate) fn tensor<'a>(header: &Header, data: &'a [u8], name: &str) -> Result<TensorView<'a>> {
    Ok(view(header.require(name)?, data))
}

pub(crate) fn tensors<'h, 'a>(
    header: &'h Header,
    data: &'a [u8],
) -> impl ExactSizeIterator<Item = (&'h str, TensorView<'a>)> {
    header
        .tensors()
        .map(move |(name, info)| (name, view(info, data)))
}

fn view<'a>(info: &crate::TensorInfo, data: &'a [u8]) -> TensorView<'a> {
    // Lossless and in bounds: `split` checked that `data` holds every tensor.
    let range = info.data_offsets.start as usize..info.data_offsets.end as usize;
    TensorView {
        dtype: info.dtype,
        shape: info.shape.clone(),
        data: &data[range],
    }
}
