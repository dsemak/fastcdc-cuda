use clap::Parser;
use fastcdc_cuda::FastCdc;
use std::fs;
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(about = "Chunk a file with FastCDC v2020 (CPU or CUDA)")]
struct Args {
    /// Average chunk size target
    #[arg(long, default_value_t = 16384)]
    size: u32,

    /// Use CUDA backend when available
    #[arg(long)]
    cuda: bool,

    file: PathBuf,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let data = fs::read(&args.file)?;
    let min = args.size / 4;
    let avg = args.size;
    let max = args.size * 4;
    let chunker = FastCdc::new(min, avg, max);

    let chunks = if args.cuda {
        chunker.chunk(&data)?
    } else {
        chunker.chunk_cpu(&data)
    };

    for c in chunks {
        println!("hash={} offset={} size={}", c.hash, c.offset, c.length);
    }
    Ok(())
}
