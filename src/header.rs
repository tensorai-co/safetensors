//! Parsing and validation. Every rule in `SPEC.md` about the header is
//! enforced here and nowhere else.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fmt,
    ops::Range,
};

use serde::de::{
    Deserialize, DeserializeSeed, Deserializer, Error as _, IgnoredAny, MapAccess, SeqAccess,
    Visitor,
};

use crate::{Dtype, Error, LayoutError, Result};

/// The largest header that is read or written, in bytes.
pub const MAX_HEADER_LEN: u64 = 100_000_000;

/// The length of the prefix that holds the header length.
pub(crate) const PREFIX_LEN: u64 = 8;

/// The name that holds free-form metadata instead of a tensor.
pub(crate) const METADATA_KEY: &str = "__metadata__";

/// Files from some MLX tools have this, so the message says how to read them.
const NULL_METADATA: &str = "`__metadata__` is null, which the specification \
    does not allow; use `Conformance::Reference` to read this file";

/// The largest integer the official JSON schema allows.
const MAX_INTEGER: u64 = (1 << 48) - 1;

/// How closely a file must follow the specification.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Conformance {
    /// Follow the written specification and its JSON schema.
    #[default]
    Spec,
    /// Accept what the official Rust implementation accepts.
    ///
    /// Compared with [`Conformance::Spec`], this also allows:
    ///
    /// - any JSON whitespace before and after the header, not only spaces after
    /// - `"__metadata__": null`, which some MLX tools write
    /// - unknown fields in a tensor
    /// - a tensor written as an array, or a dtype written as an object
    /// - dimensions and offsets above 2^48 - 1
    ///
    /// It still rejects gaps, overlaps, duplicate names and wrong sizes.
    Reference,
}

/// One tensor's entry in the header.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct TensorInfo {
    /// The type of the elements.
    pub dtype: Dtype,
    /// The size of each dimension. Empty for a scalar.
    pub shape: Vec<usize>,
    /// The bytes that hold the tensor, counted from the start of the data.
    pub data_offsets: Range<u64>,
}

impl TensorInfo {
    /// The length of the tensor's data, in bytes.
    pub fn byte_len(&self) -> u64 {
        self.data_offsets.end - self.data_offsets.start
    }
}

/// A parsed and validated header.
///
/// Readers in this crate create one for you. Use it directly when you only
/// have the start of a file, such as from an HTTP range request:
///
/// ```
/// use safetensors::{Header, Result};
///
/// fn inspect(
///     first_8: [u8; 8],
///     file_len: u64,
///     fetch: impl Fn(u64, u64) -> Vec<u8>,
/// ) -> Result<Header> {
///     let len = Header::json_len(first_8)?;
///     let header = Header::from_json(&fetch(8, len))?;
///     header.check_file_len(file_len)?;
///     Ok(header)
/// }
/// ```
#[derive(Debug, Clone)]
pub struct Header {
    /// In file order.
    tensors: Vec<(String, TensorInfo)>,
    index: HashMap<String, usize>,
    metadata: BTreeMap<String, String>,
    json_len: u64,
}

impl Header {
    /// Reads the length of the JSON from the first 8 bytes of a file.
    ///
    /// # Errors
    ///
    /// Fails if the length is above [`MAX_HEADER_LEN`].
    pub fn json_len(prefix: [u8; 8]) -> Result<u64> {
        let len = u64::from_le_bytes(prefix);
        if len > MAX_HEADER_LEN {
            return Err(Error::HeaderTooLarge { len });
        }
        Ok(len)
    }

    /// Parses the JSON that follows the 8-byte length.
    ///
    /// This cannot see the rest of the file, so call
    /// [`check_file_len`](Self::check_file_len) too.
    ///
    /// # Errors
    ///
    /// Fails if the header breaks any rule of [`Conformance::Spec`].
    pub fn from_json(json: &[u8]) -> Result<Self> {
        Self::from_json_with(json, Conformance::Spec)
    }

    /// Like [`from_json`](Self::from_json), with a chosen [`Conformance`].
    ///
    /// # Errors
    ///
    /// Fails if the header breaks any rule of `conformance`.
    pub fn from_json_with(json: &[u8], conformance: Conformance) -> Result<Self> {
        let json_len = json.len() as u64;
        if json_len > MAX_HEADER_LEN {
            return Err(Error::HeaderTooLarge { len: json_len });
        }
        if conformance == Conformance::Spec {
            check_padding(json)?;
        }

        let text = std::str::from_utf8(json).map_err(Error::HeaderUtf8)?;
        let mut deserializer = serde_json::Deserializer::from_str(text);
        let raw = RawHeaderSeed(conformance)
            .deserialize(&mut deserializer)
            .map_err(Error::json)?;
        deserializer.end().map_err(Error::json)?;

        Self::validate(raw, json_len, conformance)
    }

    fn validate(raw: RawHeader, json_len: u64, conformance: Conformance) -> Result<Self> {
        let RawHeader {
            mut tensors,
            metadata,
        } = raw;
        // A tensor without data sorts before one that starts at the same offset.
        tensors.sort_by_key(|(_, info)| info.data_offsets);

        let mut header = Header {
            tensors: Vec::with_capacity(tensors.len()),
            index: HashMap::with_capacity(tensors.len()),
            metadata,
            json_len,
        };
        let mut position = 0;
        for (name, raw) in tensors {
            match raw.validate(position, conformance) {
                Ok(info) => {
                    position = info.data_offsets.end;
                    header.index.insert(name.clone(), header.tensors.len());
                    header.tensors.push((name, info));
                }
                Err(error) => return Err(Error::layout(name, error)),
            }
        }
        Ok(header)
    }

    /// Checks that a file of `actual` bytes ends where the last tensor ends.
    ///
    /// # Errors
    ///
    /// Fails if the file is shorter or longer than the header describes.
    pub fn check_file_len(&self, actual: u64) -> Result<()> {
        // A header is at most 100 MB, but the data length can be any u64.
        let expected = self.data_start().saturating_add(self.data_len());
        if expected != actual {
            return Err(Error::FileLength { expected, actual });
        }
        Ok(())
    }

    /// Where the tensor data starts, counted from the start of the file.
    pub fn data_start(&self) -> u64 {
        PREFIX_LEN + self.json_len
    }

    /// The length of all tensor data, in bytes.
    pub fn data_len(&self) -> u64 {
        self.tensors
            .last()
            .map_or(0, |(_, info)| info.data_offsets.end)
    }

    /// The entry for one tensor.
    pub fn get(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.tensors[i].1)
    }

    /// The bytes that hold one tensor, counted from the start of the file.
    pub fn file_range(&self, name: &str) -> Option<Range<u64>> {
        let start = self.data_start();
        let offsets = &self.get(name)?.data_offsets;
        // Only an unchecked header can describe a file this large.
        Some(start.saturating_add(offsets.start)..start.saturating_add(offsets.end))
    }

    /// Every tensor's name and entry, in file order.
    pub fn tensors(&self) -> impl ExactSizeIterator<Item = (&str, &TensorInfo)> {
        self.tensors.iter().map(|(name, info)| (&**name, info))
    }

    /// The free-form `__metadata__` map. Empty if the file has none.
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    pub(crate) fn require(&self, name: &str) -> Result<&TensorInfo> {
        self.get(name).ok_or_else(|| Error::TensorNotFound {
            name: name.to_owned(),
        })
    }
}

fn check_padding(json: &[u8]) -> Result<()> {
    if json.first() != Some(&b'{') {
        return Err(Error::HeaderStart);
    }
    match json.iter().rfind(|&&byte| byte != b' ') {
        Some(b'\n' | b'\r' | b'\t') => Err(Error::HeaderPadding),
        // Anything else that is not `}` is a JSON error, reported later.
        _ => Ok(()),
    }
}

/// The length in bytes of a tensor's data.
pub(crate) fn byte_len(
    dtype: Dtype,
    shape: impl IntoIterator<Item = u64>,
) -> Result<u64, LayoutError> {
    let mut bits = u64::from(dtype.bits());
    let mut empty = false;
    for dimension in shape {
        if dimension == 0 {
            // Keep going: the other dimensions must still not overflow.
            empty = true;
        } else {
            bits = bits
                .checked_mul(dimension)
                .ok_or(LayoutError::SizeOverflow)?;
        }
    }
    if empty {
        Ok(0)
    } else if bits.is_multiple_of(8) {
        Ok(bits / 8)
    } else {
        Err(LayoutError::PartialByte)
    }
}

pub(crate) fn check_integer(value: u64) -> Result<(), LayoutError> {
    if value > MAX_INTEGER {
        return Err(LayoutError::IntegerTooLarge);
    }
    Ok(())
}

/// A tensor entry that is valid JSON but not yet checked.
struct RawInfo {
    dtype: Dtype,
    shape: Vec<u64>,
    data_offsets: (u64, u64),
}

impl RawInfo {
    fn validate(self, position: u64, conformance: Conformance) -> Result<TensorInfo, LayoutError> {
        let (start, end) = self.data_offsets;
        if conformance == Conformance::Spec {
            self.shape
                .iter()
                .chain([&start, &end])
                .try_for_each(|&integer| check_integer(integer))?;
        }
        if start != position || end < start {
            return Err(LayoutError::Offsets);
        }
        let expected = byte_len(self.dtype, self.shape.iter().copied())?;
        let actual = end - start;
        if expected != actual {
            return Err(LayoutError::ByteLength { expected, actual });
        }
        let shape = self
            .shape
            .into_iter()
            .map(|dimension| usize::try_from(dimension).map_err(|_| LayoutError::SizeOverflow))
            .collect::<Result<_, _>>()?;
        Ok(TensorInfo {
            dtype: self.dtype,
            shape,
            data_offsets: start..end,
        })
    }
}

struct RawHeader {
    tensors: Vec<(String, RawInfo)>,
    metadata: BTreeMap<String, String>,
}

// The visitors below are written by hand because derived ones silently keep
// the last of several duplicate keys in a map, and accept arrays for structs.

struct RawHeaderSeed(Conformance);

impl<'de> DeserializeSeed<'de> for RawHeaderSeed {
    type Value = RawHeader;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<RawHeader, D::Error> {
        deserializer.deserialize_map(self)
    }
}

impl<'de> Visitor<'de> for RawHeaderSeed {
    type Value = RawHeader;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an object of tensors")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<RawHeader, A::Error> {
        let mut names = HashSet::new();
        let mut header = RawHeader {
            tensors: Vec::new(),
            metadata: BTreeMap::new(),
        };
        while let Some(name) = map.next_key::<String>()? {
            if names.contains(&name) {
                return Err(duplicate_key(&name));
            }
            if name == METADATA_KEY {
                header.metadata = match self.0 {
                    Conformance::Spec => {
                        map.next_value::<Option<StringMap>>()?
                            .ok_or_else(|| A::Error::custom(NULL_METADATA))?
                            .0
                    }
                    Conformance::Reference => map
                        .next_value::<Option<StringMap>>()?
                        .map(|metadata| metadata.0)
                        .unwrap_or_default(),
                };
            } else {
                let info = map.next_value_seed(RawInfoSeed(self.0))?;
                header.tensors.push((name.clone(), info));
            }
            names.insert(name);
        }
        Ok(header)
    }
}

fn duplicate_key<E: serde::de::Error>(key: &str) -> E {
    E::custom(format_args!("duplicate key `{key}`"))
}

const FIELDS: &[&str] = &["dtype", "shape", "data_offsets"];

#[derive(Clone, Copy)]
struct RawInfoSeed(Conformance);

impl<'de> DeserializeSeed<'de> for RawInfoSeed {
    type Value = RawInfo;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<RawInfo, D::Error> {
        // Asks for a struct, but `visit_seq` decides whether arrays are fine.
        deserializer.deserialize_struct("TensorInfo", FIELDS, self)
    }
}

impl<'de> Visitor<'de> for RawInfoSeed {
    type Value = RawInfo;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an object with `dtype`, `shape` and `data_offsets`")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<RawInfo, A::Error> {
        let mut dtype = None;
        let mut shape = None;
        let mut data_offsets = None;
        while let Some(field) = map.next_key::<String>()? {
            let duplicate = match &*field {
                "dtype" => dtype
                    .replace(map.next_value_seed(DtypeSeed(self.0))?)
                    .is_some(),
                "shape" => shape.replace(map.next_value()?).is_some(),
                "data_offsets" => data_offsets.replace(map.next_value()?).is_some(),
                _ if self.0 == Conformance::Reference => {
                    // Parsed fully, not skipped, to reject the same bad values
                    // as the official implementation.
                    map.next_value::<serde_json::Value>()?;
                    false
                }
                other => return Err(A::Error::unknown_field(other, FIELDS)),
            };
            if duplicate {
                return Err(duplicate_key(&field));
            }
        }
        Ok(RawInfo {
            dtype: dtype.ok_or_else(|| A::Error::missing_field("dtype"))?,
            shape: shape.ok_or_else(|| A::Error::missing_field("shape"))?,
            data_offsets: data_offsets.ok_or_else(|| A::Error::missing_field("data_offsets"))?,
        })
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<RawInfo, A::Error> {
        if self.0 == Conformance::Spec {
            return Err(A::Error::invalid_type(serde::de::Unexpected::Seq, &self));
        }
        Ok(RawInfo {
            dtype: seq
                .next_element_seed(DtypeSeed(self.0))?
                .ok_or_else(|| A::Error::invalid_length(0, &self))?,
            shape: seq
                .next_element()?
                .ok_or_else(|| A::Error::invalid_length(1, &self))?,
            data_offsets: seq
                .next_element()?
                .ok_or_else(|| A::Error::invalid_length(2, &self))?,
        })
    }
}

struct DtypeSeed(Conformance);

impl<'de> DeserializeSeed<'de> for DtypeSeed {
    type Value = Dtype;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Dtype, D::Error> {
        match self.0 {
            Conformance::Spec => deserializer.deserialize_str(self),
            Conformance::Reference => deserializer.deserialize_any(self),
        }
    }
}

impl<'de> Visitor<'de> for DtypeSeed {
    type Value = Dtype;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a dtype name")
    }

    fn visit_str<E: serde::de::Error>(self, name: &str) -> Result<Dtype, E> {
        name.parse().map_err(E::custom)
    }

    /// `{"U8": null}`, which the official implementation reads as `"U8"`.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Dtype, A::Error> {
        let (name, ()) = map
            .next_entry::<String, ()>()?
            .ok_or_else(|| A::Error::custom("missing dtype name"))?;
        if map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {
            return Err(A::Error::custom("more than one dtype name"));
        }
        name.parse().map_err(A::Error::custom)
    }
}

/// A map from strings to strings that rejects duplicate keys.
pub(crate) struct StringMap(pub(crate) BTreeMap<String, String>);

impl<'de> Deserialize<'de> for StringMap {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct StringMapVisitor;

        impl<'de> Visitor<'de> for StringMapVisitor {
            type Value = StringMap;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an object with only string values")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<StringMap, A::Error> {
                let mut strings = BTreeMap::new();
                while let Some(key) = map.next_key::<String>()? {
                    if strings.contains_key(&key) {
                        return Err(duplicate_key(&key));
                    }
                    strings.insert(key, map.next_value()?);
                }
                Ok(StringMap(strings))
            }
        }

        deserializer.deserialize_map(StringMapVisitor)
    }
}
