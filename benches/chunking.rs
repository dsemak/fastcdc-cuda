use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use fastcdc_cuda::FastCdc;
use rand::Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;

const SIZE_256MIB: usize = 256 << 20;

fn make_data(n: usize) -> Vec<u8> {
    let mut rng = ChaCha8Rng::seed_from_u64(0x00be_c001);
    let mut v = vec![0u8; n];
    rng.fill(&mut v[..]);
    v
}

fn bench_cpu(c: &mut Criterion) {
    let mut group = c.benchmark_group("cpu");
    let n = SIZE_256MIB;
    let data = make_data(n);
    let chunker = FastCdc::new(4096, 16384, 65535);
    group.throughput(Throughput::Bytes(n as u64));
    group.bench_with_input(BenchmarkId::from_parameter(n), &data, |b, data| {
        b.iter(|| chunker.chunk_cpu(data));
    });
    group.finish();
}

fn bench_cuda(c: &mut Criterion) {
    if !FastCdc::cuda_available() {
        return;
    }
    let mut group = c.benchmark_group("cuda");
    let n = SIZE_256MIB;
    let data = make_data(n);
    let chunker = FastCdc::new(4096, 16384, 65535);
    group.throughput(Throughput::Bytes(n as u64));
    group.bench_with_input(BenchmarkId::from_parameter(n), &data, |b, data| {
        b.iter(|| chunker.chunk(data).expect("chunk"));
    });
    group.finish();
}

fn bench_batch(c: &mut Criterion) {
    let mut group = c.benchmark_group("batch_8x32MiB");
    let part = SIZE_256MIB / 8;
    let buffers: Vec<Vec<u8>> = (0..8).map(|i| make_data(part + i * 17)).collect();
    let refs: Vec<&[u8]> = buffers.iter().map(|b| b.as_slice()).collect();
    let chunker = FastCdc::new(4096, 16384, 65535);
    let total: u64 = refs.iter().map(|b| b.len() as u64).sum();
    group.throughput(Throughput::Bytes(total));
    group.bench_function("chunk_many", |b| {
        b.iter(|| chunker.chunk_many(&refs).expect("many"));
    });
    group.finish();
}

criterion_group!(benches, bench_cpu, bench_cuda, bench_batch);
criterion_main!(benches);
