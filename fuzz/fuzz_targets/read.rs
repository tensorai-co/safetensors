//! No input may panic, and verdicts must match the official implementation.
#![no_main]

use libfuzzer_sys::fuzz_target;
use safetensors::{Conformance, SafeTensors, Writer};

fuzz_target!(|bytes: &[u8]| {
    let official = official::SafeTensors::deserialize(bytes);
    let reference = SafeTensors::from_bytes_with(bytes, Conformance::Reference);
    assert_eq!(official.is_ok(), reference.is_ok(), "{reference:?}");

    let Ok(file) = SafeTensors::from_bytes(bytes) else {
        return;
    };
    assert!(official.is_ok(), "accepted only by us");

    let mut writer = Writer::new();
    for (key, value) in file.header().metadata() {
        writer.metadata(key, value);
    }
    for (name, view) in file.tensors() {
        writer.tensor(name, view).unwrap();
    }
    let rewritten = writer.to_vec().unwrap();
    let again = SafeTensors::from_bytes(&rewritten).unwrap();
    assert_eq!(again.header().metadata(), file.header().metadata());
    for (name, view) in file.tensors() {
        assert_eq!(again.tensor(name).unwrap(), view);
    }
});
