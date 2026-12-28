use std::{fmt, str::FromStr};

use bytemuck::Pod;

macro_rules! dtypes {
    ($($(#[$doc:meta])* $name:ident = $bits:literal,)*) => {
        /// The type of a tensor's elements.
        ///
        /// Variants are in the official implementation's order, because
        /// writers sort tensors by it.
        #[allow(non_camel_case_types)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        #[non_exhaustive]
        pub enum Dtype { $($(#[$doc])* $name,)* }

        impl Dtype {
            /// Every dtype, in order.
            pub const ALL: &'static [Dtype] = &[$(Dtype::$name,)*];

            /// The size of one element, in bits.
            pub const fn bits(self) -> u32 {
                match self { $(Dtype::$name => $bits,)* }
            }

            /// The name used in files.
            pub const fn as_str(self) -> &'static str {
                match self { $(Dtype::$name => stringify!($name),)* }
            }
        }
    };
}

dtypes! {
    /// Boolean, one byte each.
    BOOL = 8,
    /// 4-bit float (OCP Microscaling).
    F4 = 4,
    /// 6-bit float, 2 exponent and 3 mantissa bits (OCP Microscaling).
    F6_E2M3 = 6,
    /// 6-bit float, 3 exponent and 2 mantissa bits (OCP Microscaling).
    F6_E3M2 = 6,
    /// Unsigned 8-bit integer.
    U8 = 8,
    /// Signed 8-bit integer.
    I8 = 8,
    /// 8-bit float, 5 exponent and 2 mantissa bits.
    F8_E5M2 = 8,
    /// 8-bit float, 4 exponent and 3 mantissa bits.
    F8_E4M3 = 8,
    /// 8-bit scale, 8 exponent bits only (OCP Microscaling).
    F8_E8M0 = 8,
    /// `F8_E4M3` with no infinities and no negative zero.
    F8_E4M3FNUZ = 8,
    /// `F8_E5M2` with no infinities and no negative zero.
    F8_E5M2FNUZ = 8,
    /// Signed 16-bit integer.
    I16 = 16,
    /// Unsigned 16-bit integer.
    U16 = 16,
    /// 16-bit float.
    F16 = 16,
    /// 16-bit brain float.
    BF16 = 16,
    /// Signed 32-bit integer.
    I32 = 32,
    /// Unsigned 32-bit integer.
    U32 = 32,
    /// 32-bit float.
    F32 = 32,
    /// Complex number made of two 32-bit floats.
    C64 = 64,
    /// 64-bit float.
    F64 = 64,
    /// Signed 64-bit integer.
    I64 = 64,
    /// Unsigned 64-bit integer.
    U64 = 64,
}

impl fmt::Display for Dtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.as_str())
    }
}

impl FromStr for Dtype {
    type Err = UnknownDtype;

    fn from_str(name: &str) -> Result<Self, UnknownDtype> {
        Dtype::ALL
            .iter()
            .copied()
            .find(|dtype| dtype.as_str() == name)
            .ok_or_else(|| UnknownDtype(name.to_owned()))
    }
}

/// The error for a dtype name that does not exist.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownDtype(String);

impl fmt::Display for UnknownDtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unknown dtype `{}`", self.0)
    }
}

impl std::error::Error for UnknownDtype {}

mod sealed {
    pub trait Sealed: Sized {
        /// Reads one value from exactly `size_of::<Self>()` little-endian bytes.
        fn from_le(bytes: &[u8]) -> Self;
    }
}

/// A Rust type with the same layout as a [`Dtype`].
///
/// This trait is sealed: only this crate implements it.
pub trait Element: sealed::Sealed + Pod {
    /// The matching dtype.
    const DTYPE: Dtype;
}

macro_rules! elements {
    ($($(#[$attr:meta])* $type:ty => $dtype:ident,)*) => {$(
        $(#[$attr])*
        impl sealed::Sealed for $type {
            fn from_le(bytes: &[u8]) -> Self {
                <$type>::from_le_bytes(bytes.try_into().expect("one element"))
            }
        }

        $(#[$attr])*
        impl Element for $type {
            const DTYPE: Dtype = Dtype::$dtype;
        }
    )*};
}

elements! {
    u8 => U8,
    i8 => I8,
    u16 => U16,
    i16 => I16,
    u32 => U32,
    i32 => I32,
    f32 => F32,
    u64 => U64,
    i64 => I64,
    f64 => F64,
    #[cfg(feature = "half")]
    half::f16 => F16,
    #[cfg(feature = "half")]
    half::bf16 => BF16,
}
