//! Models in one file and in several.
#![cfg(not(miri))]

mod common;

use std::{fs, path::Path};

use safetensors::{Checkpoint, Conformance, Dtype, Error, IndexError, TensorView, Writer};

const INDEX: &str = "model.safetensors.index.json";

fn write(path: impl AsRef<Path>, names: &[&str]) {
    let mut writer = Writer::new();
    for name in names {
        let view = TensorView::new(Dtype::U8, [name.len()], name.as_bytes()).unwrap();
        writer.tensor(*name, view).unwrap();
    }
    writer.save(path).unwrap();
}

/// A folder with tensors `a` and `b` in `1.safetensors`, and `c` in `2.safetensors`.
fn split(weight_map: &str) -> tempfile::TempDir {
    let folder = tempfile::tempdir().unwrap();
    write(folder.path().join("1.safetensors"), &["a", "b"]);
    write(folder.path().join("2.safetensors"), &["c"]);
    let index = format!(r#"{{"metadata":{{"total_size":3}},"weight_map":{weight_map}}}"#);
    fs::write(folder.path().join(INDEX), index).unwrap();
    folder
}

const GOOD: &str = r#"{"c":"2.safetensors","a":"1.safetensors","b":"1.safetensors"}"#;

#[track_caller]
fn index_error(weight_map: &str) -> IndexError {
    match Checkpoint::open(split(weight_map).path()).unwrap_err() {
        Error::InFile { path, source } => {
            assert!(path.ends_with(INDEX));
            match *source {
                Error::Index(error) => error,
                other => panic!("{other:?}"),
            }
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn split_model() {
    let folder = split(GOOD);
    for path in [folder.path().to_path_buf(), folder.path().join(INDEX)] {
        let model = Checkpoint::open(path).unwrap();
        assert_eq!(model.files().len(), 2);
        let names: Vec<_> = model.tensors().map(|(name, _)| name).collect();
        assert_eq!(names, ["a", "b", "c"]);
        for name in names {
            assert_eq!(model.read(name).unwrap(), name.as_bytes());
        }
        assert_eq!(model.get("c").unwrap().shape, [1]);
        assert!(model.get("d").is_none());
        assert!(matches!(model.read("d"), Err(Error::TensorNotFound { .. })));
        let mut buffer = [0];
        model.read_into("b", &mut buffer).unwrap();
        assert_eq!(buffer, *b"b");
        model.read_part("c", 0, &mut buffer).unwrap();
        assert_eq!(buffer, *b"c");
    }
}

#[test]
fn names_from_mistral() {
    let folder = split(GOOD);
    let index = folder.path().join("consolidated.safetensors.index.json");
    fs::rename(folder.path().join(INDEX), index).unwrap();
    let model = Checkpoint::open(folder.path()).unwrap();
    assert_eq!(model.tensors().count(), 3);
    write(folder.path().join("consolidated.safetensors"), &["one"]);
    let model = Checkpoint::open(folder.path()).unwrap();
    assert_eq!(model.tensors().count(), 1);
    // The usual names come first.
    write(folder.path().join("model.safetensors"), &["d", "e"]);
    let model = Checkpoint::open(folder.path()).unwrap();
    assert_eq!(model.tensors().count(), 2);
}

#[test]
fn single_file() {
    let folder = split(GOOD);
    write(folder.path().join("model.safetensors"), &["single"]);
    // A folder with both uses the single file, as Transformers does.
    let model = Checkpoint::open(folder.path()).unwrap();
    assert_eq!(model.read("single").unwrap(), b"single");
    let model = Checkpoint::open(folder.path().join("2.safetensors")).unwrap();
    assert_eq!(model.read("c").unwrap(), b"c");
}

#[test]
fn empty_folder() {
    let folder = tempfile::tempdir().unwrap();
    let error = Checkpoint::open(folder.path()).unwrap_err();
    assert!(matches!(error.inner(), Error::Io(_)));
    assert!(error.to_string().contains("model.safetensors: "), "{error}");
}

#[test]
fn only_plain_file_names() {
    for file in [
        "",
        ".",
        "..",
        "../1.safetensors",
        "./1.safetensors",
        "x/1.safetensors",
        "1.safetensors/",
        "/etc/passwd",
        r"..\\1.safetensors",
        r"C:\\1.safetensors",
        "C:1.safetensors",
    ] {
        let error = index_error(&format!(r#"{{"a":"{file}"}}"#));
        assert!(
            matches!(error, IndexError::UnsafePath { .. }),
            "{file}: {error:?}"
        );
    }
}

#[test]
fn index_must_match_files() {
    let wrong = GOOD.replace(r#""a":"1"#, r#""a":"2"#);
    assert!(matches!(
        index_error(&wrong),
        IndexError::WrongFile { tensor, file } if tensor == "a" && file == "2.safetensors"
    ));
    let extra = GOOD.replace('{', r#"{"z":"1.safetensors","#);
    assert!(matches!(
        index_error(&extra),
        IndexError::WrongFile { tensor, .. } if tensor == "z"
    ));
    let unlisted = r#"{"a":"1.safetensors","c":"2.safetensors"}"#;
    assert!(matches!(
        index_error(unlisted),
        IndexError::Unlisted { tensor } if tensor == "b"
    ));
    for json in [
        "[]",
        "null",
        r#"{"a":1}"#,
        r#"{"a":"1.safetensors","a":"2.safetensors"}"#,
    ] {
        assert!(matches!(index_error(json), IndexError::Json(_)), "{json}");
    }
}

#[test]
fn missing_file() {
    let folder = split(GOOD);
    fs::remove_file(folder.path().join("2.safetensors")).unwrap();
    let error = Checkpoint::open(folder.path()).unwrap_err();
    assert!(matches!(error.inner(), Error::Io(_)));
    assert!(error.to_string().contains("2.safetensors: "), "{error}");
}

#[test]
fn duplicate_tensor() {
    let folder = split(GOOD);
    write(folder.path().join("2.safetensors"), &["a", "c"]);
    let error = Checkpoint::open(folder.path()).unwrap_err();
    assert!(matches!(error.inner(), Error::DuplicateTensor { name } if name == "a"));
}

#[test]
fn reference_mode() {
    let folder = split(r#"{}"#);
    fs::write(
        folder.path().join("model.safetensors"),
        common::file(" {}", 0),
    )
    .unwrap();
    assert!(Checkpoint::open(folder.path()).is_err());
    Checkpoint::open_with(folder.path(), Conformance::Reference).unwrap();
}
