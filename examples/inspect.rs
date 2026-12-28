//! Lists the tensors of a model: `cargo run --example inspect -- <path>`.
//!
//! The path can be a model folder, an index file or one `.safetensors` file.
//! Add `--reference` to accept files that only the official reader accepts.

use std::process::ExitCode;

use safetensors::{Checkpoint, Conformance};

fn main() -> ExitCode {
    let mut conformance = Conformance::Spec;
    let mut path = None;
    for argument in std::env::args_os().skip(1) {
        if argument == "--reference" {
            conformance = Conformance::Reference;
        } else {
            path = Some(argument);
        }
    }
    let Some(path) = path else {
        eprintln!("usage: inspect [--reference] <path>");
        return ExitCode::from(2);
    };
    let model = match Checkpoint::open_with(path, conformance) {
        Ok(model) => model,
        Err(error) => {
            eprintln!("error: {error}");
            return ExitCode::FAILURE;
        }
    };

    let mut count = 0;
    let mut bytes = 0;
    for (name, info) in model.tensors() {
        println!("{:<12}{name} {:?}", info.dtype, info.shape);
        count += 1;
        bytes += info.byte_len();
    }
    let files = model.files().len();
    println!("\n{count} tensors, {bytes} bytes, {files} file(s)");
    ExitCode::SUCCESS
}
