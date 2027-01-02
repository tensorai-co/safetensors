# safetensors

A Rust library for reading and writing safetensors files.

## What is safetensors?

Safetensors is a file format for storing tensors, the arrays of numbers that
make up a machine learning model. Many published models use it for their
weights. A file has two parts:

1. **A header:** JSON text that lists each tensor's name, data type, shape and
   position in the file.
2. **The data:** the raw bytes of every tensor, one after another.

A program can read the header first, then load only the tensors it needs. The
file holds only data, so loading it does not run any code.

This library follows the latest
[official format](https://github.com/safetensors/safetensors), including its
newer 4-bit, 6-bit and 8-bit float types. [SPEC.md](SPEC.md) lists every rule.
The library handles files only. It has no GPU code and works with any framework.

## Install

```toml
[dependencies]
tensorai-safetensors = { git = "https://github.com/tensorai-co/safetensors" }
```

In code, the library is called `safetensors`. It needs Rust 1.88 or later.

## Read a model

`Checkpoint` opens a model folder, whether the model is one file or split
across several. Opening reads only the headers.

```rust,no_run
use safetensors::Checkpoint;

fn main() -> safetensors::Result<()> {
    let model = Checkpoint::open("models/Qwen3-0.6B")?;

    // List what is inside.
    for (name, info) in model.tensors() {
        println!("{name}: {} {:?}", info.dtype, info.shape);
    }

    // Load one tensor.
    let bytes = model.read("model.embed_tokens.weight")?;
    println!("{} bytes", bytes.len());
    Ok(())
}
```

## Save tensors

```rust,no_run
use safetensors::{TensorView, Writer};

fn main() -> safetensors::Result<()> {
    let weight = [1.0_f32, 2.0, 3.0, 4.0];

    let mut writer = Writer::new();
    writer.metadata("format", "pt");
    writer.tensor("weight", TensorView::from_slice([2, 2], &weight)?)?;
    writer.save("model.safetensors")
}
```

If saving fails, a file that was already there is left unchanged. To write
tensors that are not in memory as one slice, implement `TensorSource`.

## Get values instead of bytes

`MappedSafeTensors` memory-maps a file, so the system loads the data as you use
it. `values` returns the numbers in a tensor.

```rust,no_run
use safetensors::MappedSafeTensors;

fn main() -> safetensors::Result<()> {
    // SAFETY: nothing changes or truncates this file while it is mapped.
    let file = unsafe { MappedSafeTensors::open("model.safetensors")? };

    let weight = file.tensor("weight")?;
    let values = weight.values::<f32>()?;
    println!("sum: {}", values.iter().sum::<f32>());
    Ok(())
}
```

`values` borrows the data when it is aligned in memory, and copies it when it
is not.

## Reuse one buffer

`read_into` fills a buffer that you provide, such as memory that a GPU can copy
from. Threads can share one `Checkpoint` and load different tensors at once.

```rust,no_run
use safetensors::Checkpoint;

fn main() -> safetensors::Result<()> {
    let model = Checkpoint::open("models/Qwen3-0.6B")?;
    let largest = model.tensors().map(|(_, info)| info.byte_len()).max();
    let mut buffer = vec![0_u8; largest.unwrap_or(0) as usize];

    for (name, info) in model.tensors() {
        let tensor = &mut buffer[..info.byte_len() as usize];
        model.read_into(name, tensor)?;
        // Use `tensor` here.
    }
    Ok(())
}
```

`read_part` reads only some bytes of a tensor, for example a few rows of a large
table.

## Files that do not follow the format exactly

By default, a file that breaks a rule of the format gives an error. Some
published files do break one. The most common case is `"__metadata__": null`,
which some MLX tools write. `Conformance::Reference` accepts these files, as
the official Rust library does:

```rust,no_run
use safetensors::{Checkpoint, Conformance};

fn main() -> safetensors::Result<()> {
    let model = Checkpoint::open_with("models/some-mlx-model", Conformance::Reference)?;
    println!("{} tensors", model.tensors().count());
    Ok(())
}
```

Damaged files still give an error. [SPEC.md](SPEC.md#reference-mode) lists the
differences.

## Which type to use

| You have | Use |
|---|---|
| A model folder, or one file | `Checkpoint` |
| One file | `SafeTensorsFile` |
| One file to memory-map | `MappedSafeTensors` |
| Bytes already in memory | `SafeTensors` |
| Only a header, such as from an HTTP range request | `Header` |
| Tensors to save | `Writer` |

To list a model's tensors from the command line:

```bash
cargo run --example inspect -- path/to/model
```

## Features

| Feature | Default | Adds |
|---|---|---|
| `mmap` | yes | `MappedSafeTensors` |
| `half` | no | `half::f16` and `half::bf16` as element types |

## Tests

```bash
cargo test --all-features
```

The tests compare this library with the official one, so the first build
downloads the official repository (about 9 MB). They need no model weights. To
check a model that you already have:

```bash
SAFETENSORS_MODEL=path/to/model cargo test --release --test real_models -- --ignored
```

This needs free memory of about twice the size of the model's largest file.

## Tested models

Every byte of these models was compared with the official implementation, both
read from disk and memory-mapped:

| Model | Files | Tensors | Data |
|---|---|---|---|
| [GPT-2](https://huggingface.co/openai-community/gpt2) | 1 | 160 | F32, not aligned |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | 1 | 311 | BF16 |
| [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | 3 | 398 | BF16 |
| [Sage-NCP-Preview-9B-Agent](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Agent) | 5 | 961 | BF16, F32 |
| [Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit](https://huggingface.co/mlx-community/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit) | 4 | 729 | U32, BF16, F32 |
| [Inkling-2-Mini-QK-Neurons](https://huggingface.co/Goodfire/Inkling-2-Mini-QK-Neurons) | 3 | 1,442 | U8, F8_E4M3, BF16, F32 |
| [Raj-0.6B](https://huggingface.co/aungzaythant/Raj-0.6B) (MLX version) | 1 | 1,230 | U32, F16, null metadata |

In December 2026, the headers alone of 1,064 files from 612 popular and
quantized models were also checked. `Reference` mode gave the same verdict as
the official implementation on all of them. `Spec` mode rejected 24, all for
`"__metadata__": null`.

## License

[MIT](LICENSE). This is an independent project, not affiliated with
Hugging Face or the official safetensors project.
