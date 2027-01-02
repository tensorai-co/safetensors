//! Reading from disk.
#![cfg(not(miri))]

mod common;

use std::{fs, thread};

use common::{file, simple};
use safetensors::{Conformance, Dtype, Error, SafeTensorsFile, TensorView, Writer};

fn write(path: &std::path::Path) {
    let mut writer = Writer::new();
    for (name, data) in [("a", &[1_u8, 2, 3][..]), ("b", &[4, 5]), ("empty", &[])] {
        let view = TensorView::new(Dtype::U8, [data.len()], data).unwrap();
        writer.tensor(name, view).unwrap();
    }
    writer.save(path).unwrap();
}

#[test]
fn reads_tensors() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("a.safetensors");
    write(&path);

    let file = SafeTensorsFile::open(&path).unwrap();
    assert_eq!(file.path(), path);
    assert_eq!(file.header().tensors().len(), 3);
    assert_eq!(file.read("a").unwrap(), [1, 2, 3]);
    assert!(file.read("empty").unwrap().is_empty());
    let mut buffer = [0; 2];
    file.read_into("b", &mut buffer).unwrap();
    assert_eq!(buffer, [4, 5]);

    file.read_part("a", 1, &mut buffer).unwrap();
    assert_eq!(buffer, [2, 3]);
    file.read_part("a", 3, &mut []).unwrap();
    for start in [2, 4, u64::MAX] {
        let error = file.read_part("a", start, &mut buffer).unwrap_err();
        assert!(matches!(error, Error::BufferLength { actual: 2, .. }));
    }

    assert!(matches!(
        file.read_into("a", &mut buffer),
        Err(Error::BufferLength {
            expected: 3,
            actual: 2
        })
    ));
    assert!(matches!(
        file.read("c"),
        Err(Error::TensorNotFound { name }) if name == "c"
    ));
}

#[test]
fn threads_share_a_file() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("a.safetensors");
    write(&path);
    let file = SafeTensorsFile::open(&path).unwrap();
    thread::scope(|scope| {
        for (name, expected) in [("a", &[1_u8, 2, 3][..]), ("b", &[4, 5])].repeat(4) {
            let file = &file;
            scope.spawn(move || {
                for _ in 0..500 {
                    assert_eq!(file.read(name).unwrap(), expected);
                }
            });
        }
    });
}

#[test]
fn errors_name_the_file() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("bad.safetensors");

    let missing = SafeTensorsFile::open(&path).unwrap_err();
    assert!(matches!(missing.inner(), Error::Io(_)));

    for (bytes, check) in [
        (
            vec![0; 7],
            (|e| matches!(e, Error::FileTooShort)) as fn(&Error) -> bool,
        ),
        // Claims a 99 MB header in a 9-byte file.
        ([&99_000_000_u64.to_le_bytes()[..], b"{"].concat(), |e| {
            matches!(e, Error::HeaderPastEnd { .. })
        }),
        (file(simple(), 5), |e| matches!(e, Error::FileLength { .. })),
        (file("[]", 0), |e| matches!(e, Error::HeaderStart)),
    ] {
        fs::write(&path, bytes).unwrap();
        let error = SafeTensorsFile::open(&path).unwrap_err();
        assert!(check(error.inner()), "{error:?}");
        assert!(error.to_string().contains("bad.safetensors: "), "{error}");
    }
}

#[test]
fn reference_mode() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("a.safetensors");
    fs::write(&path, file(" {}", 0)).unwrap();
    assert!(SafeTensorsFile::open(&path).is_err());
    SafeTensorsFile::open_with(&path, Conformance::Reference).unwrap();
}

#[cfg(feature = "mmap")]
mod mapped {
    use std::borrow::Cow;

    use safetensors::MappedSafeTensors;

    use super::*;

    #[test]
    fn maps_a_file() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("a.safetensors");
        write(&path);
        // SAFETY: only this test uses the file.
        let file = unsafe { MappedSafeTensors::open(&path) }.unwrap();
        assert_eq!(file.tensor("a").unwrap().data(), [1, 2, 3]);
        assert_eq!(file.tensors().len(), 3);
        // It owns everything it needs, so it can move to another thread.
        thread::spawn(move || {
            let view = file.tensor("b").unwrap();
            assert!(matches!(
                view.values::<u8>().unwrap(),
                Cow::Borrowed([4, 5])
            ));
        })
        .join()
        .unwrap();
    }

    #[test]
    fn checks_like_the_other_readers() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("a.safetensors");
        for (bytes, reference) in [
            (vec![], false),
            (file(simple(), 3), false),
            (file(" {}", 0), true),
        ] {
            fs::write(&path, bytes).unwrap();
            // SAFETY: only this test uses the file, and not while it is mapped.
            unsafe {
                assert!(MappedSafeTensors::open(&path).is_err());
                let result = MappedSafeTensors::open_with(&path, Conformance::Reference);
                assert_eq!(result.is_ok(), reference);
            }
        }
    }
}
