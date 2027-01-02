use std::{
    collections::{BTreeMap, HashMap},
    ffi::OsStr,
    fs,
    path::{Component, Path},
};

use serde::Deserialize;

use crate::{
    Conformance, Error, IndexError, Result, SafeTensorsFile, TensorInfo, header::StringMap,
};

/// What a model is called in its folder, in one file and as an index. The second pair is
/// Mistral's own.
const NAMES: [[&str; 2]; 2] = [
    ["model.safetensors", "model.safetensors.index.json"],
    [
        "consolidated.safetensors",
        "consolidated.safetensors.index.json",
    ],
];

/// A model in one file, or split across several.
///
/// ```no_run
/// use safetensors::Checkpoint;
///
/// let model = Checkpoint::open("models/Qwen3-0.6B")?;
/// for (name, info) in model.tensors() {
///     println!("{name}: {} {:?}", info.dtype, info.shape);
/// }
/// let bytes = model.read("model.embed_tokens.weight")?;
/// # Ok::<(), safetensors::Error>(())
/// ```
///
/// # Split models
///
/// The safetensors format describes one file. Splitting a model is a Hugging
/// Face Transformers convention: `model.safetensors.index.json` maps each
/// tensor to the file that holds it. This type checks that the index and the
/// files agree completely, and that the index only names files beside it.
#[derive(Debug)]
pub struct Checkpoint {
    files: Vec<SafeTensorsFile>,
    /// Which of `files` holds each tensor.
    index: HashMap<String, usize>,
}

#[derive(Deserialize)]
struct RawIndex {
    weight_map: StringMap,
}

impl Checkpoint {
    /// Opens a model folder, an index file or a single file.
    ///
    /// In a folder, `model.safetensors` is used if it exists, and
    /// `model.safetensors.index.json` otherwise. Without either, Mistral's names
    /// count, which start with `consolidated`. A path ending in `.json` is an index.
    /// This reads only headers, and keeps every file open.
    ///
    /// # Errors
    ///
    /// Fails if a file cannot be read or breaks any rule of
    /// [`Conformance::Spec`], if two files hold a tensor with the same name,
    /// or if the index does not match the files.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with(path, Conformance::Spec)
    }

    /// Like [`open`](Self::open), with a chosen [`Conformance`].
    ///
    /// # Errors
    ///
    /// The same as for [`open`](Self::open), using the rules of `conformance`.
    pub fn open_with(path: impl AsRef<Path>, conformance: Conformance) -> Result<Self> {
        let path = path.as_ref();
        if path.is_dir() {
            for [single, index] in NAMES.map(|names| names.map(|name| path.join(name))) {
                if single.exists() {
                    return Self::open_single(&single, conformance);
                }
                if index.exists() {
                    return Self::open_index(&index, conformance);
                }
            }
            // Without any, report the name people expect to find.
            Self::open_single(&path.join(NAMES[0][0]), conformance)
        } else if path.extension() == Some(OsStr::new("json")) {
            Self::open_index(path, conformance)
        } else {
            Self::open_single(path, conformance)
        }
    }

    fn open_single(path: &Path, conformance: Conformance) -> Result<Self> {
        Self::from_files(vec![SafeTensorsFile::open_with(path, conformance)?])
    }

    fn open_index(path: &Path, conformance: Conformance) -> Result<Self> {
        let index_error = |error| Error::Index(error).in_file(path);

        let json = fs::read(path).map_err(|error| Error::from(error).in_file(path))?;
        let RawIndex {
            weight_map: StringMap(weight_map),
        } = serde_json::from_slice(&json)
            .map_err(|error| index_error(IndexError::Json(Box::new(error))))?;

        let folder = path.parent().unwrap_or(Path::new(""));
        let mut files = Vec::new();
        let mut positions = BTreeMap::new();
        for name in weight_map.values() {
            if positions.contains_key(name) {
                continue;
            }
            if !is_plain_file_name(name) {
                return Err(index_error(IndexError::UnsafePath { file: name.clone() }));
            }
            positions.insert(name, files.len());
            files.push(SafeTensorsFile::open_with(folder.join(name), conformance)?);
        }

        let checkpoint = Self::from_files(files)?;
        for (tensor, file) in &weight_map {
            if checkpoint.index.get(tensor) != Some(&positions[file]) {
                return Err(index_error(IndexError::WrongFile {
                    tensor: tensor.clone(),
                    file: file.clone(),
                }));
            }
        }
        for (tensor, _) in checkpoint.tensors() {
            if !weight_map.contains_key(tensor) {
                return Err(index_error(IndexError::Unlisted {
                    tensor: tensor.to_owned(),
                }));
            }
        }
        Ok(checkpoint)
    }

    fn from_files(files: Vec<SafeTensorsFile>) -> Result<Self> {
        let mut index = HashMap::new();
        for (position, file) in files.iter().enumerate() {
            for (name, _) in file.header().tensors() {
                if index.insert(name.to_owned(), position).is_some() {
                    let name = name.to_owned();
                    return Err(Error::DuplicateTensor { name }.in_file(file.path()));
                }
            }
        }
        Ok(Self { files, index })
    }

    /// The files that make up the model.
    pub fn files(&self) -> &[SafeTensorsFile] {
        &self.files
    }

    /// The entry for one tensor.
    pub fn get(&self, name: &str) -> Option<&TensorInfo> {
        self.files[*self.index.get(name)?].header().get(name)
    }

    /// Every tensor's name and entry, file by file, in file order.
    pub fn tensors(&self) -> impl Iterator<Item = (&str, &TensorInfo)> {
        self.files.iter().flat_map(|file| file.header().tensors())
    }

    /// Reads one tensor's bytes into a new buffer.
    ///
    /// # Errors
    ///
    /// Fails if there is no such tensor, or if reading fails.
    pub fn read(&self, name: &str) -> Result<Vec<u8>> {
        self.file(name)?.read(name)
    }

    /// Reads one tensor's bytes into your buffer, such as one a GPU can copy
    /// from. Takes `&self`, so threads can load different tensors at once.
    ///
    /// # Errors
    ///
    /// Fails if there is no such tensor, if `buffer` is not exactly as long as
    /// the tensor, or if reading fails.
    pub fn read_into(&self, name: &str, buffer: &mut [u8]) -> Result<()> {
        self.file(name)?.read_into(name, buffer)
    }

    /// Reads a part of one tensor's bytes into your buffer, from byte `start` of the tensor on.
    /// This is for tables that are too large to read as a whole.
    ///
    /// # Errors
    ///
    /// Fails if there is no such tensor, if the part is not inside of it, or if reading fails.
    pub fn read_part(&self, name: &str, start: u64, buffer: &mut [u8]) -> Result<()> {
        self.file(name)?.read_part(name, start, buffer)
    }

    fn file(&self, name: &str) -> Result<&SafeTensorsFile> {
        match self.index.get(name) {
            Some(&position) => Ok(&self.files[position]),
            None => Err(Error::TensorNotFound {
                name: name.to_owned(),
            }),
        }
    }
}

/// Whether `name` can only mean a file in the same folder, on any platform.
fn is_plain_file_name(name: &str) -> bool {
    let mut components = Path::new(name).components();
    matches!(components.next(), Some(Component::Normal(only)) if only == name)
        && components.next().is_none()
        && !name.contains(['/', '\\', ':'])
}
