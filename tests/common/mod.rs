//! Helpers shared by the test files.
#![allow(dead_code)]

/// A file with this header and `data_len` zero bytes of data.
pub fn file(json: impl AsRef<[u8]>, data_len: usize) -> Vec<u8> {
    let json = json.as_ref();
    let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(json);
    bytes.resize(bytes.len() + data_len, 0);
    bytes
}

/// One tensor's header entry, without the surrounding braces.
pub fn entry(name: &str, dtype: &str, shape: &str, start: &str, end: &str) -> String {
    format!(r#""{name}":{{"dtype":"{dtype}","shape":{shape},"data_offsets":[{start},{end}]}}"#)
}

/// A header with one `U8` tensor named `a` that holds 4 bytes.
pub fn simple() -> String {
    format!("{{{}}}", entry("a", "U8", "[4]", "0", "4"))
}
