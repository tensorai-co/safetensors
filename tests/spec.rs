//! One group of tests for each rule in `SPEC.md`, named after the rule.

mod common;

use common::{entry, file, simple};
use safetensors::{Dtype, Error, Header, LayoutError, MAX_HEADER_LEN, SafeTensors};

#[track_caller]
fn accept(bytes: &[u8]) -> SafeTensors<'_> {
    SafeTensors::from_bytes(bytes).unwrap()
}

#[track_caller]
fn reject(bytes: &[u8]) -> Error {
    SafeTensors::from_bytes(bytes).unwrap_err()
}

#[track_caller]
fn reject_json(bytes: &[u8], message: &str) {
    let error = reject(bytes);
    assert!(matches!(error, Error::HeaderJson(_)), "{error:?}");
    assert!(error.to_string().contains(message), "{error}");
}

#[track_caller]
fn reject_layout(bytes: &[u8], tensor: &str, expected: LayoutError) {
    match reject(bytes) {
        Error::Layout {
            tensor: Some(name),
            source,
        } => assert_eq!((&*name, source), (tensor, expected)),
        error => panic!("{error:?}"),
    }
}

fn one(dtype: &str, shape: &str, end: usize) -> Vec<u8> {
    let json = format!("{{{}}}", entry("a", dtype, shape, "0", &end.to_string()));
    file(json, end)
}

#[test]
fn h1_at_least_8_bytes() {
    for len in 0..8 {
        assert!(matches!(reject(&vec![0; len]), Error::FileTooShort));
    }
}

#[test]
fn h2_length_is_little_endian() {
    assert_eq!(Header::json_len([2, 1, 0, 0, 0, 0, 0, 0]).unwrap(), 258);
    let mut bytes = file("{}", 0);
    bytes[..8].reverse();
    assert!(matches!(reject(&bytes), Error::HeaderTooLarge { .. }));
}

#[test]
fn h3_length_limit() {
    let over = MAX_HEADER_LEN + 1;
    assert_eq!(
        Header::json_len(MAX_HEADER_LEN.to_le_bytes()).unwrap(),
        MAX_HEADER_LEN
    );
    for len in [over, u64::MAX] {
        assert!(matches!(
            reject(&len.to_le_bytes()),
            Error::HeaderTooLarge { len: actual } if actual == len
        ));
    }
}

#[test]
fn h4_header_fits_in_file() {
    let mut bytes = 100_u64.to_le_bytes().to_vec();
    bytes.push(b'{');
    assert!(matches!(
        reject(&bytes),
        Error::HeaderPastEnd {
            len: 100,
            available: 1
        }
    ));
}

#[test]
fn h5_utf8() {
    assert!(matches!(
        reject(&file(b"{\"\xff\":1}", 0)),
        Error::HeaderUtf8(_)
    ));
    let json = format!("{{{}}}", entry("wéight 重み", "U8", "[4]", "0", "4"));
    accept(&file(json, 4)).tensor("wéight 重み").unwrap();
}

#[test]
fn h6_starts_with_brace() {
    for start in [" ", "\n", "\u{feff}", "["] {
        let error = reject(&file(format!("{start}{}", simple()), 4));
        assert!(matches!(error, Error::HeaderStart), "{start:?}: {error:?}");
    }
    assert!(matches!(reject(&file("", 0)), Error::HeaderStart));
}

#[test]
fn h7_padded_with_spaces() {
    accept(&file(format!("{}   ", simple()), 4));
    for padding in ["\n", "\t", "\r", " \n  "] {
        let error = reject(&file(format!("{}{padding}", simple()), 4));
        assert!(matches!(error, Error::HeaderPadding), "{padding:?}");
    }
    reject_json(&file(format!("{}\0", simple()), 4), "trailing");
    reject_json(&file(format!("{}{{}}", simple()), 4), "trailing");
}

#[test]
fn h8_no_duplicate_keys() {
    let a = entry("a", "U8", "[0]", "0", "0");
    let escaped = entry("\\u0061", "U8", "[0]", "0", "0");
    for json in [
        format!("{{{a},{a}}}"),
        format!("{{{a},{escaped}}}"),
        format!(r#"{{"__metadata__":{{}},"__metadata__":{{}},{a}}}"#),
        r#"{"__metadata__":{"x":"1","x":"1"}}"#.to_owned(),
        r#"{"a":{"dtype":"U8","dtype":"U8","shape":[0],"data_offsets":[0,0]}}"#.to_owned(),
    ] {
        reject_json(&file(json, 0), "duplicate key");
    }
}

#[test]
fn m1_metadata_maps_strings_to_strings() {
    let json = r#"{"__metadata__":{"format":"pt","a":""}}"#;
    let bytes = file(json, 0);
    let metadata = accept(&bytes).header().metadata().clone();
    assert_eq!(metadata.len(), 2);
    assert_eq!(metadata["format"], "pt");

    let bytes = file("{}", 0);
    assert!(accept(&bytes).header().metadata().is_empty());

    // The message names the fix, because real files have this.
    reject_json(
        &file(r#"{"__metadata__":null}"#, 0),
        "Conformance::Reference",
    );
    for value in ["1", "[]", r#""text""#, r#"{"x":1}"#, r#"{"x":null}"#] {
        let json = format!(r#"{{"__metadata__":{value}}}"#);
        reject_json(&file(json, 0), "invalid type");
    }
}

#[test]
fn m1_metadata_key_can_match_a_tensor() {
    let a = entry("a", "U8", "[4]", "0", "4");
    let bytes = file(format!(r#"{{"__metadata__":{{"a":"x"}},{a}}}"#), 4);
    let file = accept(&bytes);
    assert_eq!(file.header().metadata()["a"], "x");
    file.tensor("a").unwrap();
}

#[test]
fn t1_exact_fields() {
    for (json, message) in [
        (
            r#"{"a":{"shape":[4],"data_offsets":[0,4]}}"#,
            "missing field",
        ),
        (
            r#"{"a":{"dtype":"U8","data_offsets":[0,4]}}"#,
            "missing field",
        ),
        (r#"{"a":{"dtype":"U8","shape":[4]}}"#, "missing field"),
        (
            r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4],"x":1}}"#,
            "unknown field",
        ),
        (
            r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4,4]}}"#,
            "trailing",
        ),
        (
            r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0]}}"#,
            "invalid length",
        ),
        (r#"{"a":["U8",[4],[0,4]]}"#, "invalid type"),
        (
            r#"{"a":{"dtype":{"U8":null},"shape":[4],"data_offsets":[0,4]}}"#,
            "invalid type",
        ),
        (r#"{"a":null}"#, "invalid type"),
    ] {
        reject_json(&file(json, 4), message);
    }
    let any_order = r#"{"a":{"data_offsets":[0,4],"shape":[4],"dtype":"U8"}}"#;
    accept(&file(any_order, 4));
}

#[test]
fn t2_known_dtypes() {
    for &dtype in Dtype::ALL {
        // 8 elements are always a whole number of bytes.
        let bytes = one(dtype.as_str(), "[8]", dtype.bits() as usize);
        assert_eq!(accept(&bytes).tensor("a").unwrap().dtype(), dtype);
    }
    for unknown in ["u8", "U128", "F8", "", "BF16 "] {
        reject_json(&one(unknown, "[0]", 0), "unknown dtype");
    }
}

#[test]
fn t3_integers() {
    let limit = (1_u64 << 48) - 1;
    accept(&one("U8", &format!("[0,{limit}]"), 0));
    let over = one("U8", &format!("[0,{}]", limit + 1), 0);
    reject_layout(&over, "a", LayoutError::IntegerTooLarge);

    for integer in ["-1", "4.0", "4e0", "-0", "\"4\"", "18446744073709551616"] {
        reject_json(&one("U8", &format!("[{integer}]"), 4), "invalid");
    }
}

#[test]
fn t4_size_matches_shape() {
    accept(&one("F32", "[2,3]", 24));
    for actual in [0, 23, 25] {
        let error = LayoutError::ByteLength {
            expected: 24,
            actual: actual as u64,
        };
        reject_layout(&one("F32", "[2,3]", actual), "a", error);
    }
}

#[test]
fn t5_no_overflow() {
    let big = "281474976710655"; // 2^48 - 1
    for shape in [format!("[{big},{big}]"), format!("[0,{big},{big}]")] {
        reject_layout(&one("F32", &shape, 0), "a", LayoutError::SizeOverflow);
    }
}

#[test]
fn t6_whole_bytes() {
    accept(&one("F4", "[2]", 1));
    accept(&one("F6_E2M3", "[4]", 3));
    accept(&one("F4", "[3,0]", 0));
    reject_layout(&one("F4", "[3]", 2), "a", LayoutError::PartialByte);
    reject_layout(&one("F6_E3M2", "[2]", 2), "a", LayoutError::PartialByte);
}

#[test]
fn t7_scalars_and_empty_tensors() {
    let bytes = one("F32", "[]", 4);
    let scalar = accept(&bytes).tensor("a").unwrap();
    assert_eq!((scalar.shape(), scalar.data().len()), (&[][..], 4));

    let bytes = one("F32", "[2,0]", 0);
    let empty = accept(&bytes).tensor("a").unwrap();
    assert_eq!((empty.shape(), empty.data().len()), (&[2, 0][..], 0));
}

#[test]
fn d1_no_gaps_or_overlaps() {
    let a = entry("a", "U8", "[4]", "0", "4");
    let two = |b: String, len| file(format!("{{{a},{b}}}"), len);

    accept(&two(entry("b", "U8", "[2]", "4", "6"), 6));
    // The order in the header does not matter.
    let b = entry("b", "U8", "[2]", "4", "6");
    let bytes = file(format!("{{{b},{a}}}"), 6);
    let names: Vec<_> = accept(&bytes)
        .header()
        .tensors()
        .map(|(name, _)| name.to_owned())
        .collect();
    assert_eq!(names, ["a", "b"]);
    // An empty tensor can share its offset with a full one.
    accept(&two(entry("z", "U8", "[0]", "0", "0"), 4));
    accept(&two(entry("z", "U8", "[0]", "4", "4"), 4));

    for (start, end, len) in [("5", "7", 7), ("3", "5", 5), ("0", "2", 4)] {
        let bytes = two(entry("b", "U8", "[2]", start, end), len);
        assert!(matches!(
            reject(&bytes),
            Error::Layout {
                source: LayoutError::Offsets,
                ..
            }
        ));
    }
    // An empty tensor cannot sit inside another one.
    let inside = two(entry("z", "U8", "[0]", "2", "2"), 4);
    reject_layout(&inside, "z", LayoutError::Offsets);

    let gap_first = file(format!("{{{}}}", entry("a", "U8", "[4]", "1", "5")), 5);
    reject_layout(&gap_first, "a", LayoutError::Offsets);
    let backwards = file(format!("{{{}}}", entry("a", "U8", "[4]", "4", "0")), 4);
    reject_layout(&backwards, "a", LayoutError::Offsets);
}

#[test]
fn d2_ends_with_last_tensor() {
    for len in [3, 5] {
        assert!(matches!(
            reject(&file(simple(), len)),
            Error::FileLength { .. }
        ));
    }
    assert!(matches!(
        reject(&file("{}", 1)),
        Error::FileLength {
            expected: 10,
            actual: 11
        }
    ));
}

#[test]
fn d3_little_endian_values() {
    let json = format!("{{{}}}", entry("a", "U16", "[2]", "0", "4"));
    let mut bytes = file(json, 0);
    bytes.extend([1, 0, 0, 1]);
    let tensor = accept(&bytes).tensor("a").unwrap();
    assert_eq!(*tensor.values::<u16>().unwrap(), [1, 256]);
}

#[test]
fn d4_any_value() {
    let json = format!("{{{}}}", entry("a", "F32", "[2]", "0", "8"));
    let mut bytes = file(json, 0);
    bytes.extend(f32::NAN.to_le_bytes());
    bytes.extend(f32::NEG_INFINITY.to_le_bytes());
    let tensor = accept(&bytes).tensor("a").unwrap();
    let values = tensor.values::<f32>().unwrap();
    assert!(values[0].is_nan());
    assert_eq!(values[1], f32::NEG_INFINITY);
}
