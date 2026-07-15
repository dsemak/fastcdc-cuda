use fastcdc::v2020::{FastCDC as RsFastCDC, Normalization as RsNorm};
use fastcdc_cuda::{FastCdc, Normalization};
use rand::Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn map_norm(n: Normalization) -> RsNorm {
    match n {
        Normalization::Level0 => RsNorm::Level0,
        Normalization::Level1 => RsNorm::Level1,
        Normalization::Level2 => RsNorm::Level2,
        Normalization::Level3 => RsNorm::Level3,
    }
}

fn assert_same(data: &[u8], min: u32, avg: u32, max: u32, level: Normalization, seed: u64) {
    let ours = FastCdc::with_level_and_seed(min, avg, max, level, seed).chunk_cpu(data);
    let rs = if seed == 0 {
        RsFastCDC::with_level(data, min as usize, avg as usize, max as usize, map_norm(level))
            .collect::<Vec<_>>()
    } else {
        RsFastCDC::with_level_and_seed(
            data,
            min as usize,
            avg as usize,
            max as usize,
            map_norm(level),
            seed,
        )
        .collect::<Vec<_>>()
    };

    assert_eq!(
        ours.len(),
        rs.len(),
        "chunk count mismatch min={min} avg={avg} max={max} level={level:?} seed={seed} len={}",
        data.len()
    );
    for (i, (a, b)) in ours.iter().zip(rs.iter()).enumerate() {
        assert_eq!(a.offset, b.offset, "offset mismatch at chunk {i}");
        assert_eq!(a.length, b.length, "length mismatch at chunk {i}");
        assert_eq!(a.hash, b.hash, "hash mismatch at chunk {i}");
    }
}

#[test]
fn zeros() {
    let data = vec![0u8; 256 * 1024];
    for level in [
        Normalization::Level0,
        Normalization::Level1,
        Normalization::Level2,
        Normalization::Level3,
    ] {
        assert_same(&data, 4096, 16384, 65535, level, 0);
    }
}

#[test]
fn random_and_mixed() {
    let mut rng = ChaCha8Rng::seed_from_u64(0xfa57_cdc5);
    let sizes = [8 * 1024, 64 * 1024, 512 * 1024];
    let configs = [
        (2048, 8192, 32768),
        (4096, 16384, 65535),
        (8192, 16384, 32768),
    ];

    for &n in &sizes {
        let mut random = vec![0u8; n];
        rng.fill(&mut random[..]);

        let mut mixed = vec![0u8; n];
        for (i, b) in mixed.iter_mut().enumerate() {
            *b = if i % 17 < 10 { 0 } else { rng.gen() };
        }

        let text: Vec<u8> = (0..n)
            .map(|i| b"lorem ipsum dolor sit amet "[i % 27])
            .collect();

        for &(min, avg, max) in &configs {
            for level in [
                Normalization::Level0,
                Normalization::Level1,
                Normalization::Level2,
                Normalization::Level3,
            ] {
                assert_same(&random, min, avg, max, level, 0);
                assert_same(&mixed, min, avg, max, level, 0);
                assert_same(&text, min, avg, max, level, 0);
            }
        }
    }
}

#[test]
fn seeded_gear_table() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let mut data = vec![0u8; 128 * 1024];
    rng.fill(&mut data[..]);
    assert_same(
        &data,
        4096,
        16384,
        65535,
        Normalization::Level1,
        0xDEAD_BEEF,
    );
}

#[test]
fn sub_minimum_tail() {
    let data = vec![7u8; 100];
    assert_same(&data, 4096, 16384, 65535, Normalization::Level1, 0);
}

#[cfg(feature = "cuda")]
mod cuda_tests {
    use super::*;

    #[test]
    fn cuda_matches_cpu_when_available() {
        if !FastCdc::cuda_available() {
            eprintln!("skipping CUDA test: no device");
            return;
        }
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let mut data = vec![0u8; 256 * 1024];
        rng.fill(&mut data[..]);
        let c = FastCdc::new(4096, 16384, 65535);
        let cpu = c.chunk_cpu(&data);
        let gpu = c.chunk_cuda(&data).expect("cuda chunk");
        assert_eq!(cpu.len(), gpu.len());
        for (a, b) in cpu.iter().zip(gpu.iter()) {
            assert_eq!(a, b);
        }
    }

    #[test]
    fn parallel_cut_matches_serial() {
        if !FastCdc::cuda_available() {
            eprintln!("skipping CUDA test: no device");
            return;
        }
        let mut rng = ChaCha8Rng::seed_from_u64(9);
        let mut data = vec![0u8; 64 * 1024];
        rng.fill(&mut data[..]);
        let c = FastCdc::new(4096, 16384, 65535);
        let serial = c.cut_cuda_serial(&data).unwrap();
        let parallel = c.cut_cuda_parallel(&data).unwrap();
        assert_eq!(serial, parallel);

        let cpu = c.chunk_cpu(&data);
        assert!(!cpu.is_empty());
        assert_eq!(serial.0, cpu[0].hash);
        assert_eq!(serial.1 as usize, cpu[0].length);
    }

    #[test]
    fn batch_many_matches_cpu() {
        if !FastCdc::cuda_available() {
            eprintln!("skipping CUDA test: no device");
            return;
        }
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let buffers: Vec<Vec<u8>> = (0..8)
            .map(|_| {
                let mut v = vec![0u8; 32 * 1024];
                rng.fill(&mut v[..]);
                v
            })
            .collect();
        let refs: Vec<&[u8]> = buffers.iter().map(|b| b.as_slice()).collect();
        let c = FastCdc::new(2048, 8192, 32768);
        let gpu = c.chunk_many(&refs).unwrap();
        for (buf, chunks) in refs.iter().zip(gpu.iter()) {
            assert_eq!(&c.chunk_cpu(buf), chunks);
        }
    }
}
