//! Compares header parsing with the official implementation, and the ways of
//! reading a file with each other. The file is in the page cache, so this
//! measures the cost of the code and not of the disk.

use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use safetensors::{Dtype, SafeTensors, SafeTensorsFile, TensorView, Writer};

const TENSORS: usize = 64;
const TENSOR_LEN: usize = 1 << 20;

fn header(criterion: &mut Criterion) {
    // About as many tensors as a large mixture-of-experts file.
    let mut writer = Writer::new();
    for layer in 0..2_000 {
        let name = format!("model.layers.{layer}.mlp.experts.7.down_proj.weight");
        let view = TensorView::new(Dtype::BF16, [0, 4096], &[]).unwrap();
        writer.tensor(name, view).unwrap();
    }
    let bytes = writer.to_vec().unwrap();

    let mut group = criterion.benchmark_group("header");
    group.throughput(Throughput::Bytes(bytes.len() as u64));
    group.bench_function("ours", |bencher| {
        bencher.iter(|| SafeTensors::from_bytes(black_box(&bytes)).unwrap());
    });
    group.bench_function("official", |bencher| {
        bencher.iter(|| official::SafeTensors::deserialize(black_box(&bytes)).unwrap());
    });
    group.finish();
}

fn data(criterion: &mut Criterion) {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("model.safetensors");
    let tensor = vec![1_u8; TENSOR_LEN];
    let mut writer = Writer::new();
    for index in 0..TENSORS {
        let view = TensorView::new(Dtype::U8, [TENSOR_LEN], &tensor).unwrap();
        writer.tensor(format!("{index}"), view).unwrap();
    }
    writer.save(&path).unwrap();

    let mut group = criterion.benchmark_group("data");
    group.sample_size(20);
    group.throughput(Throughput::Bytes((TENSORS * TENSOR_LEN) as u64));
    let file = SafeTensorsFile::open(&path).unwrap();
    group.bench_function("read", |bencher| {
        bencher.iter(|| {
            for (name, _) in file.header().tensors() {
                black_box(file.read(name).unwrap());
            }
        });
    });
    let mut buffer = vec![0; TENSOR_LEN];
    group.bench_function("read_into", |bencher| {
        bencher.iter(|| {
            for (name, _) in file.header().tensors() {
                file.read_into(name, &mut buffer).unwrap();
                black_box(&buffer);
            }
        });
    });
    #[cfg(feature = "mmap")]
    group.bench_function("map_and_copy", |bencher| {
        // SAFETY: nothing changes the file during the benchmark.
        let file = unsafe { safetensors::MappedSafeTensors::open(&path).unwrap() };
        bencher.iter(|| {
            for (_, view) in file.tensors() {
                buffer.copy_from_slice(view.data());
                black_box(&buffer);
            }
        });
    });
    group.finish();
}

criterion_group!(benches, header, data);
criterion_main!(benches);
