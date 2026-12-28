//! `TensorView` and its element types.

use std::borrow::Cow;

use safetensors::{Dtype, Error, LayoutError, SafeTensors, TensorView};

#[test]
fn borrows_or_copies() {
    // `u64` storage makes the start aligned, so an offset of 1 never is.
    let mut storage = [0_u64; 2];
    let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut storage);
    bytes[..4].copy_from_slice(&1.5_f32.to_le_bytes());
    bytes[9..13].copy_from_slice(&2.5_f32.to_le_bytes());

    let aligned = TensorView::new(Dtype::F32, [1], &bytes[..4]).unwrap();
    let values = aligned.values::<f32>().unwrap();
    assert_eq!(*values, [1.5]);
    assert_eq!(
        matches!(values, Cow::Borrowed(_)),
        cfg!(target_endian = "little")
    );

    let unaligned = TensorView::new(Dtype::F32, [1], &bytes[9..13]).unwrap();
    let values = unaligned.values::<f32>().unwrap();
    assert_eq!(*values, [2.5]);
    assert!(matches!(values, Cow::Owned(_)));
}

#[test]
fn every_element_type() {
    macro_rules! check {
        ($($type:ty: $value:expr),*) => {$({
            let bytes = <$type>::to_le_bytes($value);
            let view = TensorView::new(<$type as safetensors::Element>::DTYPE, [1], &bytes);
            assert_eq!(*view.unwrap().values::<$type>().unwrap(), [$value]);
        })*};
    }
    check!(u8: 200, i8: -100, u16: 50_000, i16: -20_000, u32: 1 << 30, i32: -(1 << 30));
    check!(f32: -0.5, u64: 1 << 60, i64: -(1 << 60), f64: 1e300);
    #[cfg(feature = "half")]
    check!(half::f16: half::f16::from_f32(1.5), half::bf16: half::bf16::from_f32(-2.0));
}

#[test]
fn wrong_type() {
    let view = TensorView::new(Dtype::BF16, [1], &[0, 0]).unwrap();
    assert!(matches!(
        view.values::<u16>(),
        Err(Error::DtypeMismatch {
            requested: Dtype::U16,
            actual: Dtype::BF16
        })
    ));
}

#[test]
fn wrong_size() {
    let layout = |dtype, shape: &[usize], data: &[u8]| match TensorView::new(dtype, shape, data) {
        Err(Error::Layout {
            tensor: None,
            source,
        }) => source,
        other => panic!("{other:?}"),
    };
    assert_eq!(
        layout(Dtype::F32, &[2], &[0; 7]),
        LayoutError::ByteLength {
            expected: 8,
            actual: 7
        }
    );
    assert_eq!(
        layout(Dtype::U8, &[usize::MAX, usize::MAX, 16], &[]),
        LayoutError::SizeOverflow
    );
    assert_eq!(layout(Dtype::F4, &[1], &[0]), LayoutError::PartialByte);
}

#[test]
fn view_outlives_reader() {
    let mut bytes = 56_u64.to_le_bytes().to_vec();
    bytes.extend(br#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}   "#);
    bytes.extend([7, 8]);
    let view = {
        let file = SafeTensors::from_bytes(&bytes).unwrap();
        file.tensor("a").unwrap()
    };
    assert_eq!((view.shape(), view.data()), (&[2][..], &[7, 8][..]));
}

#[test]
fn dtype_names() {
    for &dtype in Dtype::ALL {
        assert_eq!(dtype.as_str().parse(), Ok(dtype));
    }
    let error = "f32".parse::<Dtype>().unwrap_err();
    assert_eq!(error.to_string(), "unknown dtype `f32`");
}
