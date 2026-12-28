//! Random valid and damaged files, compared with the official implementation.

use std::collections::{BTreeMap, HashMap};

use proptest::{prelude::*, sample::Index};
use safetensors::{Conformance, Dtype, SafeTensors, TensorView, Writer};

#[derive(Debug, Clone)]
struct Tensor {
    dtype: Dtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

type Tensors = BTreeMap<String, Tensor>;

fn tensor() -> impl Strategy<Value = Tensor> {
    let dtype = prop::sample::select(Dtype::ALL);
    let shape = prop::collection::vec(0_usize..5, 0..4);
    (dtype, shape)
        .prop_filter_map("not a whole number of bytes", |(dtype, shape)| {
            let bits = shape.iter().product::<usize>() * dtype.bits() as usize;
            bits.is_multiple_of(8).then_some((dtype, shape, bits / 8))
        })
        .prop_flat_map(|(dtype, shape, len)| {
            prop::collection::vec(any::<u8>(), len).prop_map(move |data| Tensor {
                dtype,
                shape: shape.clone(),
                data,
            })
        })
}

fn tensors() -> impl Strategy<Value = Tensors> {
    // Names with quotes, escapes, control characters and non-ASCII text.
    prop::collection::btree_map("[a-z.\"\\\\\n\u{1}é重😀]{0,6}", tensor(), 0..7)
}

fn write(tensors: &Tensors, metadata: &HashMap<String, String>) -> Vec<u8> {
    let mut writer = Writer::new();
    for (key, value) in metadata {
        writer.metadata(key, value);
    }
    for (name, tensor) in tensors {
        let view = TensorView::new(tensor.dtype, &*tensor.shape, &tensor.data).unwrap();
        writer.tensor(name, view).unwrap();
    }
    writer.to_vec().unwrap()
}

fn write_official(tensors: &Tensors, metadata: &HashMap<String, String>) -> Vec<u8> {
    let views = tensors.iter().map(|(name, tensor)| {
        let dtype = serde_json::from_value(tensor.dtype.as_str().into()).unwrap();
        let shape = tensor.shape.clone();
        let view = official::tensor::TensorView::new(dtype, shape, &tensor.data).unwrap();
        (name, view)
    });
    let metadata = (!metadata.is_empty()).then(|| metadata.clone());
    official::serialize(views, metadata).unwrap()
}

/// Checks both modes against the official implementation.
fn compare(bytes: &[u8]) -> Result<(), TestCaseError> {
    let official = official::SafeTensors::deserialize(bytes);
    let reference = SafeTensors::from_bytes_with(bytes, Conformance::Reference);
    prop_assert_eq!(official.is_ok(), reference.is_ok(), "{:?}", reference);

    if let (Ok(official), Ok(reference)) = (&official, &reference) {
        prop_assert_eq!(official.len(), reference.header().tensors().len());
        for (name, ours) in reference.tensors() {
            let theirs = official.tensor(name).unwrap();
            prop_assert_eq!(ours.dtype().to_string(), theirs.dtype().to_string());
            prop_assert_eq!(ours.shape(), theirs.shape());
            prop_assert_eq!(ours.data(), theirs.data());
        }
    }
    if let Ok(spec) = SafeTensors::from_bytes(bytes) {
        prop_assert!(official.is_ok(), "accepted only by us");
        prop_assert!(spec.tensors().eq(reference.unwrap().tensors()));
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: if cfg!(miri) { 8 } else { 2_000 },
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    #[test]
    fn writes_the_same_bytes_as_official(
        tensors in tensors(),
        metadata in prop::collection::hash_map("[a-z\"é]{1,4}", ".{0,5}", 0..4),
    ) {
        prop_assert_eq!(write(&tensors, &metadata), write_official(&tensors, &metadata));
    }

    #[test]
    fn round_trips(
        tensors in tensors(),
        metadata in prop::collection::hash_map("[a-z\"é]{1,4}", ".{0,5}", 0..4),
    ) {
        let bytes = write(&tensors, &metadata);
        let file = SafeTensors::from_bytes(&bytes).unwrap();
        prop_assert_eq!(file.header().data_start() % 8, 0);
        prop_assert_eq!(file.header().tensors().len(), tensors.len());
        prop_assert!(file.header().metadata().iter().eq(BTreeMap::from_iter(&metadata)));
        for (name, tensor) in &tensors {
            let view = file.tensor(name).unwrap();
            prop_assert_eq!(view.dtype(), tensor.dtype);
            prop_assert_eq!(view.shape(), &*tensor.shape);
            prop_assert_eq!(view.data(), &*tensor.data);
            let range = file.header().file_range(name).unwrap();
            prop_assert_eq!(&bytes[range.start as usize..range.end as usize], &*tensor.data);
        }
    }

    #[test]
    fn damaged_headers_get_the_official_verdict(
        tensors in tensors(),
        edits in prop::collection::vec(
            (any::<Index>(), prop::sample::select(&b"{}[]\",: 0123456789-.eU\\\n\t\0F"[..]), 0..3),
            1..4,
        ),
    ) {
        let mut bytes = write(&tensors, &HashMap::new());
        let start = SafeTensors::from_bytes(&bytes).unwrap().header().data_start();
        let data = bytes.split_off(start as usize);
        let mut json = bytes.split_off(8);
        for (index, byte, edit) in edits {
            let at = index.index(json.len().max(1));
            match edit {
                0 => json.insert(at, byte),
                1 if at < json.len() => json[at] = byte,
                2 if at < json.len() => { json.remove(at); }
                _ => {}
            }
        }
        let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
        bytes.extend(json);
        bytes.extend(data);
        compare(&bytes)?;
    }

    #[test]
    fn random_bytes_get_the_official_verdict(bytes in prop::collection::vec(any::<u8>(), 0..64)) {
        compare(&bytes)?;
    }
}
