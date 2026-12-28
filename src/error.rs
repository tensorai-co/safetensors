use std::{
    error::Error as StdError,
    fmt, io,
    path::{Path, PathBuf},
    str::Utf8Error,
};

use crate::{Dtype, MAX_HEADER_LEN};

type Source = Box<dyn StdError + Send + Sync>;

/// A `Result` whose error is [`Error`].
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Everything that can go wrong while reading or writing.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// The file is shorter than the 8-byte header length.
    FileTooShort,
    /// The header length is above [`MAX_HEADER_LEN`].
    HeaderTooLarge {
        /// The length the file declares, or the length that would be written.
        len: u64,
    },
    /// The header is longer than the bytes that follow its length.
    HeaderPastEnd {
        /// The length the file declares.
        len: u64,
        /// The bytes that are there.
        available: u64,
    },
    /// The header does not start with `{`.
    HeaderStart,
    /// The header is padded with something other than spaces.
    HeaderPadding,
    /// The header is not UTF-8.
    HeaderUtf8(Utf8Error),
    /// The header is not valid JSON, or not a valid safetensors header.
    HeaderJson(Source),
    /// A tensor's dtype, shape and byte range do not fit together.
    Layout {
        /// The tensor's name, if it has one yet.
        tensor: Option<String>,
        /// What is wrong.
        source: LayoutError,
    },
    /// The file does not end where its last tensor ends.
    FileLength {
        /// The length the header describes.
        expected: u64,
        /// The length of the file.
        actual: u64,
    },
    /// There is no tensor with this name.
    TensorNotFound {
        /// The name that was asked for.
        name: String,
    },
    /// The tensor holds a different dtype from the one asked for.
    DtypeMismatch {
        /// The dtype of the requested Rust type.
        requested: Dtype,
        /// The dtype of the tensor.
        actual: Dtype,
    },
    /// The buffer is not exactly as long as the tensor.
    BufferLength {
        /// The tensor's length in bytes.
        expected: u64,
        /// The buffer's length in bytes.
        actual: u64,
    },
    /// Two tensors have the same name.
    DuplicateTensor {
        /// The shared name.
        name: String,
    },
    /// A tensor cannot be called `__metadata__`.
    ReservedName,
    /// A multi-file model's index is wrong.
    Index(IndexError),
    /// Reading or writing failed.
    Io(io::Error),
    /// Any of the other errors, with the file it happened in.
    InFile {
        /// The file.
        path: PathBuf,
        /// What went wrong.
        source: Box<Error>,
    },
}

/// Why a dtype, shape and byte range do not fit together.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum LayoutError {
    /// The byte range leaves a gap, overlaps another tensor or runs backwards.
    Offsets,
    /// The size does not fit in 64 bits, or not in this machine's memory.
    SizeOverflow,
    /// A dimension or offset is above 2^48 - 1.
    IntegerTooLarge,
    /// A tensor of a sub-byte dtype ends in the middle of a byte.
    PartialByte,
    /// The data is not as long as the dtype and shape require.
    ByteLength {
        /// The length the dtype and shape require.
        expected: u64,
        /// The length of the data.
        actual: u64,
    },
}

/// Why a multi-file model's index is wrong.
#[derive(Debug)]
#[non_exhaustive]
pub enum IndexError {
    /// The index is not valid JSON, or has no valid `weight_map`.
    Json(Source),
    /// A file name is empty, absolute or points into another folder.
    UnsafePath {
        /// The file name in the index.
        file: String,
    },
    /// A tensor is not in the file that the index names.
    WrongFile {
        /// The tensor.
        tensor: String,
        /// The file the index names.
        file: String,
    },
    /// A file holds a tensor that the index does not mention.
    Unlisted {
        /// The tensor.
        tensor: String,
    },
}

impl Error {
    /// The error itself, without the file it happened in.
    ///
    /// Errors from opening a file are wrapped in [`Error::InFile`]. Use this
    /// to match on what went wrong.
    pub fn inner(&self) -> &Error {
        match self {
            Error::InFile { source, .. } => source.inner(),
            other => other,
        }
    }

    pub(crate) fn json(error: serde_json::Error) -> Self {
        Error::HeaderJson(Box::new(error))
    }

    pub(crate) fn layout(tensor: impl Into<Option<String>>, source: LayoutError) -> Self {
        Error::Layout {
            tensor: tensor.into(),
            source,
        }
    }

    pub(crate) fn in_file(self, path: &Path) -> Self {
        Error::InFile {
            path: path.to_path_buf(),
            source: Box::new(self),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::FileTooShort => f.write_str("file is shorter than 8 bytes"),
            Error::HeaderTooLarge { len } => {
                write!(
                    f,
                    "header of {len} bytes is over the {MAX_HEADER_LEN} byte limit"
                )
            }
            Error::HeaderPastEnd { len, available } => {
                write!(f, "header needs {len} bytes but only {available} follow")
            }
            Error::HeaderStart => f.write_str(
                "header does not start with `{` \
                 (`Conformance::Reference` allows whitespace before it)",
            ),
            Error::HeaderPadding => f.write_str(
                "header is padded with something other than spaces \
                 (`Conformance::Reference` allows other whitespace)",
            ),
            Error::HeaderUtf8(error) => write!(f, "header is not UTF-8: {error}"),
            Error::HeaderJson(error) => write!(f, "invalid header: {error}"),
            Error::Layout {
                tensor: Some(name),
                source,
            } => write!(f, "tensor `{name}`: {source}"),
            Error::Layout {
                tensor: None,
                source,
            } => write!(f, "tensor: {source}"),
            Error::FileLength { expected, actual } => {
                write!(f, "file should be {expected} bytes long but is {actual}")
            }
            Error::TensorNotFound { name } => write!(f, "no tensor named `{name}`"),
            Error::DtypeMismatch { requested, actual } => {
                write!(
                    f,
                    "asked for {requested} values but the tensor holds {actual}"
                )
            }
            Error::BufferLength { expected, actual } => {
                write!(f, "tensor is {expected} bytes but the buffer is {actual}")
            }
            Error::DuplicateTensor { name } => write!(f, "more than one tensor named `{name}`"),
            Error::ReservedName => f.write_str("a tensor cannot be named `__metadata__`"),
            Error::Index(error) => write!(f, "invalid index: {error}"),
            Error::Io(error) => error.fmt(f),
            Error::InFile { path, source } => write!(f, "{}: {source}", path.display()),
        }
    }
}

impl fmt::Display for LayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LayoutError::Offsets => {
                f.write_str("data offsets leave a gap, overlap or run backwards")
            }
            LayoutError::SizeOverflow => f.write_str("size is too large"),
            LayoutError::IntegerTooLarge => f.write_str("dimension or offset is above 2^48 - 1"),
            LayoutError::PartialByte => f.write_str("size is not a whole number of bytes"),
            LayoutError::ByteLength { expected, actual } => {
                write!(
                    f,
                    "dtype and shape need {expected} bytes but the data has {actual}"
                )
            }
        }
    }
}

impl fmt::Display for IndexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IndexError::Json(error) => error.fmt(f),
            IndexError::UnsafePath { file } => {
                write!(f, "`{file}` is not a plain file name")
            }
            IndexError::WrongFile { tensor, file } => {
                write!(f, "tensor `{tensor}` is not in `{file}`")
            }
            IndexError::Unlisted { tensor } => {
                write!(f, "tensor `{tensor}` is in a file but not in the index")
            }
        }
    }
}

// Messages above already include their causes, so `source` skips a level
// instead of making error reporters print the same text twice.
impl StdError for Error {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        match self {
            Error::HeaderUtf8(error) => error.source(),
            Error::HeaderJson(error) => error.source(),
            Error::Index(error) => error.source(),
            Error::Io(error) => error.source(),
            Error::InFile { source, .. } => source.source(),
            _ => None,
        }
    }
}

impl StdError for LayoutError {}

impl StdError for IndexError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        match self {
            IndexError::Json(error) => error.source(),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(error: io::Error) -> Self {
        Error::Io(error)
    }
}
