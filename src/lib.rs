//! Reads and writes files in the [safetensors] format.
//!
//! This crate turns file bytes into named tensors, each with a dtype, shape
//! and data. It contains no GPU code and knows nothing about models.
//!
//! | You have | Use |
//! |---|---|
//! | A model folder, an index file or one file | [`Checkpoint`] |
//! | One file, read on request | [`SafeTensorsFile`] |
//! | One file to memory-map | `MappedSafeTensors` (feature `mmap`) |
//! | Bytes in memory | [`SafeTensors`] |
//! | Only the header, such as from a range request | [`Header`] |
//! | Tensors to save | [`Writer`] |
//!
//! Readers follow the written specification by default. See [`Conformance`]
//! for how to accept the slightly wider set of files that the official Rust
//! implementation accepts.
//!
//! # Features
//!
//! - `mmap` (default): `MappedSafeTensors`.
//! - `half`: `half::f16` and `half::bf16` as [`Element`] types.
//!
//! [safetensors]: https://github.com/safetensors/safetensors

#![cfg_attr(docsrs, feature(doc_cfg))]

mod checkpoint;
mod dtype;
mod error;
mod file;
mod header;
#[cfg(feature = "mmap")]
mod mapped;
mod view;
mod writer;

pub use checkpoint::Checkpoint;
pub use dtype::{Dtype, Element, UnknownDtype};
pub use error::{Error, IndexError, LayoutError, Result};
pub use file::SafeTensorsFile;
pub use header::{Conformance, Header, MAX_HEADER_LEN, TensorInfo};
#[cfg(feature = "mmap")]
#[cfg_attr(docsrs, doc(cfg(feature = "mmap")))]
pub use mapped::MappedSafeTensors;
pub use view::{SafeTensors, TensorView};
pub use writer::{TensorSource, Writer};

/// Compiles the README's examples as tests.
#[cfg(all(doctest, feature = "mmap"))]
#[doc = include_str!("../README.md")]
struct Readme;
