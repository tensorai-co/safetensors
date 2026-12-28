//! Compares verdicts with the official implementation on awkward headers.

mod common;

use common::{entry, file, simple};
use safetensors::{Conformance, SafeTensors};

/// Whether official, `Reference` and `Spec` accept the file.
fn verdicts(bytes: &[u8]) -> [bool; 3] {
    [
        official::SafeTensors::deserialize(bytes).is_ok(),
        SafeTensors::from_bytes_with(bytes, Conformance::Reference).is_ok(),
        SafeTensors::from_bytes(bytes).is_ok(),
    ]
}

fn one(dtype: &str, shape: &str, len: usize) -> Vec<u8> {
    let json = format!("{{{}}}", entry("a", dtype, shape, "0", &len.to_string()));
    file(json, len)
}

#[test]
fn official_is_looser_here() {
    let a = &simple()[1..];
    for bytes in [
        file(format!(" {}", simple()), 4),
        file(format!("\t\n\r{}", simple()), 4),
        file(format!("{}\n\t", simple()), 4),
        file(format!(r#"{{"__metadata__":null,{a}"#), 4),
        file(
            r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4],"x":{"y":[1]}}}"#,
            4,
        ),
        file(r#"{"a":["U8",[4],[0,4]]}"#, 4),
        file(
            r#"{"a":{"dtype":{"U8":null},"shape":[4],"data_offsets":[0,4]}}"#,
            4,
        ),
        one("U8", "[0,281474976710656]", 0),
    ] {
        let text = String::from_utf8_lossy(&bytes[8..]).into_owned();
        assert_eq!(verdicts(&bytes), [true, true, false], "{text}");
    }
}

#[test]
fn everyone_accepts() {
    for bytes in [
        file("{}", 0),
        file("{}      ", 0),
        file(r#"{"__metadata__":{}}"#, 0),
        file(simple(), 4),
        one("F4", "[2]", 1),
        one("C64", "[1]", 8),
        one("F32", "[]", 4),
        one("F32", "[0]", 0),
        file(format!("{{{}}}", entry("", "U8", "[4]", "0", "4")), 4),
        file(
            format!("{{{}}}", entry("\\ud83d\\ude00", "U8", "[4]", "0", "4")),
            4,
        ),
    ] {
        let text = String::from_utf8_lossy(&bytes[8..]).into_owned();
        assert_eq!(verdicts(&bytes), [true; 3], "{text}");
    }
}

#[test]
fn everyone_rejects() {
    let a = &simple()[1..simple().len() - 1];
    for bytes in [
        vec![],
        vec![0; 7],
        vec![0; 8],
        u64::MAX.to_le_bytes().to_vec(),
        100_000_001_u64.to_le_bytes().to_vec(),
        100_000_000_u64.to_le_bytes().to_vec(),
        file("[]", 0),
        file("{}{}", 0),
        file("{}\0", 0),
        file("\u{feff}{}", 0),
        file("{}", 1),
        file(simple(), 3),
        file(simple(), 5),
        file(format!("{{{a},{a}}}"), 4),
        file(format!("{{{a},}}"), 4),
        file(r#"{"__metadata__":{"x":"1","x":"1"}}"#, 0),
        file(r#"{"__metadata__":null,"__metadata__":null}"#, 0),
        file(r#"{"__metadata__":{"x":1}}"#, 0),
        file(r#"{"a":["U8",[4],[0,4],1]}"#, 4),
        file(r#"{"a":["U8",[4]]}"#, 4),
        file(
            r#"{"a":{"dtype":{"U8":1},"shape":[4],"data_offsets":[0,4]}}"#,
            4,
        ),
        file(r#"{"a":{"dtype":{},"shape":[4],"data_offsets":[0,4]}}"#, 4),
        file(
            r#"{"a":{"dtype":{"U8":null,"I8":null},"shape":[4],"data_offsets":[0,4]}}"#,
            4,
        ),
        file(
            r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4],"x":1e999}}"#,
            4,
        ),
        file(
            r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4],"x":"\ud800"}}"#,
            4,
        ),
        one("U8", "[4.0]", 4),
        one("U8", "[-4]", 4),
        one("u8", "[4]", 4),
        one("U8", "[4]", 3),
        one("F4", "[3]", 2),
        one("F32", "[0,9223372036854775807,4]", 0),
        file(
            format!("{{{}}}", entry("\\ud800", "U8", "[4]", "0", "4")),
            4,
        ),
        file(format!("{{{}}}", entry("\u{1}", "U8", "[4]", "0", "4")), 4),
    ] {
        let text = String::from_utf8_lossy(&bytes).into_owned();
        assert_eq!(verdicts(&bytes), [false; 3], "{text}");
    }
}
