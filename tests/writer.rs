//! What the writer refuses, and what it leaves behind.

use std::{fs, io, io::Write};

use safetensors::{Dtype, Error, LayoutError, SafeTensors, TensorSource, TensorView, Writer};

/// A `U8` tensor of shape `[4]` that writes something else.
struct Broken(fn(&mut dyn Write) -> io::Result<()>);

impl TensorSource for Broken {
    fn dtype(&self) -> Dtype {
        Dtype::U8
    }

    fn shape(&self) -> &[usize] {
        &[4]
    }

    fn write_to(&self, out: &mut dyn Write) -> io::Result<()> {
        (self.0)(out)
    }
}

const BROKEN: [Broken; 3] = [
    Broken(|out| out.write_all(&[0; 3])),
    Broken(|out| out.write_all(&[0; 5])),
    Broken(|_| Err(io::Error::other("lost the GPU"))),
];

fn bytes(value: &[u8]) -> TensorView<'_> {
    TensorView::new(Dtype::U8, [value.len()], value).unwrap()
}

#[test]
fn empty_file() {
    let written = Writer::new().to_vec().unwrap();
    assert_eq!(written, b"\x08\0\0\0\0\0\0\0{}      ");
}

#[test]
fn rejects_bad_names() {
    let mut writer = Writer::new();
    writer.tensor("a", bytes(&[1])).unwrap();
    assert!(matches!(
        writer.tensor("a", bytes(&[2])),
        Err(Error::DuplicateTensor { name }) if name == "a"
    ));
    assert!(matches!(
        writer.tensor("__metadata__", bytes(&[2])),
        Err(Error::ReservedName)
    ));
    // The writer still works, with the first tensor.
    let written = writer.to_vec().unwrap();
    let file = SafeTensors::from_bytes(&written).unwrap();
    assert_eq!(file.tensor("a").unwrap().data(), [1]);
}

#[test]
#[cfg(target_pointer_width = "64")]
fn never_writes_what_readers_reject() {
    let empty = TensorView::new(Dtype::U8, [0, 1 << 48], &[]).unwrap();
    assert!(matches!(
        Writer::new().tensor("a", empty),
        Err(Error::Layout {
            source: LayoutError::IntegerTooLarge,
            ..
        })
    ));
}

#[test]
fn reports_broken_sources() {
    for (source, message) in BROKEN
        .into_iter()
        .zip(["1 bytes too few", "too many", "GPU"])
    {
        let mut writer = Writer::new();
        writer.tensor("a", source).unwrap();
        let error = writer.to_vec().unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
    }
}

#[test]
#[cfg_attr(miri, ignore = "slow")]
fn header_limit() {
    let mut writer = Writer::new();
    writer.metadata("a", "a".repeat(100_000_000));
    assert!(matches!(writer.to_vec(), Err(Error::HeaderTooLarge { .. })));
}

#[test]
#[cfg_attr(miri, ignore = "uses the file system")]
fn failed_save_changes_nothing() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("model.safetensors");
    let mut writer = Writer::new();
    writer.tensor("a", bytes(&[1, 2, 3])).unwrap();
    writer.save(&path).unwrap();
    let before = fs::read(&path).unwrap();
    assert_eq!(before, writer.to_vec().unwrap());

    for source in BROKEN {
        let mut writer = Writer::new();
        writer.tensor("a", source).unwrap();
        let error = writer.save(&path).unwrap_err();
        assert!(error.to_string().contains("model.safetensors"), "{error}");
        assert_eq!(fs::read(&path).unwrap(), before);
        assert_eq!(fs::read_dir(folder.path()).unwrap().count(), 1);
    }
    assert!(writer.save(folder.path().join("missing/model")).is_err());
    assert!(writer.save("/").is_err());
}

#[test]
#[cfg(unix)]
#[cfg_attr(miri, ignore = "uses the file system")]
fn save_keeps_permissions() {
    use std::os::unix::fs::PermissionsExt;

    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("model.safetensors");
    Writer::new().save(&path).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o640)).unwrap();
    Writer::new().save(&path).unwrap();
    let mode = fs::metadata(&path).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o640);
}
