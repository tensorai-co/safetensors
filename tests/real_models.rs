//! Headers of published models, and whole models if you have them.

use safetensors::Header;

/// The headers in `tests/headers`, without the 8-byte length or any weights.
#[test]
fn real_headers() {
    for (json, tensors, data_len) in [
        (&include_bytes!("headers/gpt2.json")[..], 160, 548_090_880),
        (
            &include_bytes!("headers/qwen3-0.6b.json")[..],
            311,
            1_503_264_768,
        ),
        (
            &include_bytes!("headers/all-minilm-l6-v2.json")[..],
            104,
            90_856_960,
        ),
    ] {
        let header = Header::from_json(json).unwrap();
        assert_eq!(header.tensors().len(), tensors);
        assert_eq!(header.data_len(), data_len);
        assert_eq!(header.metadata()["format"], "pt");
    }
}

/// Compares every byte of a model with the official implementation.
///
/// ```text
/// SAFETENSORS_MODEL=models/Qwen3-0.6B cargo test --release --test real_models -- --ignored
/// ```
#[test]
#[cfg(feature = "mmap")]
#[ignore = "needs SAFETENSORS_MODEL"]
fn whole_model() {
    use safetensors::{Checkpoint, MappedSafeTensors, Writer};

    let path = std::env::var("SAFETENSORS_MODEL").expect("SAFETENSORS_MODEL is not set");
    let model = Checkpoint::open(path).unwrap();
    let mut buffer = Vec::new();
    let mut count = 0;
    for file in model.files() {
        // SAFETY: nothing changes the model while the test runs.
        let (mapped, map) = unsafe {
            let handle = std::fs::File::open(file.path()).unwrap();
            let map = memmap2::Mmap::map(&handle).unwrap();
            (MappedSafeTensors::open(file.path()).unwrap(), map)
        };
        let official = official::SafeTensors::deserialize(&map).unwrap();
        assert_eq!(official.len(), file.header().tensors().len());

        let mut writer = Writer::new();
        for (key, value) in file.header().metadata() {
            writer.metadata(key, value);
        }
        for (name, view) in mapped.tensors() {
            let theirs = official.tensor(name).unwrap();
            assert_eq!(view.dtype().to_string(), theirs.dtype().to_string());
            assert_eq!(view.shape(), theirs.shape());
            assert!(view.data() == theirs.data(), "{name}: mapped data differs");
            buffer.resize(theirs.data().len(), 0);
            model.read_into(name, &mut buffer).unwrap();
            assert!(buffer == theirs.data(), "{name}: read data differs");
            writer.tensor(name, view).unwrap();
            count += 1;
        }

        // Rewriting gives the bytes the official writer would give.
        let metadata = official::SafeTensors::read_metadata(&map).unwrap().1;
        let ours = writer.to_vec().unwrap();
        let theirs = official::serialize(official.iter(), metadata.metadata().clone()).unwrap();
        assert!(
            ours == theirs,
            "{}: rewritten file differs",
            file.path().display()
        );
    }
    assert_eq!(count, model.tensors().count());
    println!("{count} tensors in {} files match", model.files().len());
}
