//! CPU reference implementation — bit-exact with fastcdc-rs v2020.

use crate::tables::{GEAR, GEAR_LS, MASKS};
use crate::{Chunk, Normalization};

fn logarithm2(value: usize) -> u32 {
    (value as f64).log2().round() as u32
}

pub(crate) fn masks_for(avg_size: u32, level: Normalization) -> (u64, u64, u64, u64) {
    let bits = logarithm2(avg_size as usize);
    let normalization = level.bits();
    let mask_s = MASKS[(bits + normalization) as usize];
    let mask_l = MASKS[(bits - normalization) as usize];
    (mask_s, mask_l, mask_s << 1, mask_l << 1)
}

pub(crate) fn gear_with_seed(seed: u64) -> ([u64; 256], [u64; 256]) {
    if seed == 0 {
        return (GEAR, GEAR_LS);
    }
    let mut gear = GEAR;
    let mut gear_ls = GEAR_LS;
    let seed_ls = seed << 1;
    for v in &mut gear {
        *v ^= seed;
    }
    for v in &mut gear_ls {
        *v ^= seed_ls;
    }
    (gear, gear_ls)
}

/// Find next cut within `source` — matches `fastcdc::v2020::cut_gear`.
pub fn cut_gear(
    source: &[u8],
    min_size: usize,
    avg_size: usize,
    max_size: usize,
    mask_s: u64,
    mask_l: u64,
    mask_s_ls: u64,
    mask_l_ls: u64,
    gear: &[u64; 256],
    gear_ls: &[u64; 256],
) -> (u64, usize) {
    let mut remaining = source.len();
    if remaining <= min_size {
        return (0, remaining);
    }
    let mut center = avg_size;
    if remaining > max_size {
        remaining = max_size;
    } else if remaining < center {
        center = remaining;
    }
    let src = &source[..remaining];
    let limit1 = center / 2;
    let limit2 = remaining / 2;
    let mut index = min_size / 2;
    let mut hash: u64 = 0;
    while index < limit1 {
        let a = index * 2;
        hash = (hash << 2).wrapping_add(gear_ls[src[a] as usize]);
        if (hash & mask_s_ls) == 0 {
            return (hash, a);
        }
        hash = hash.wrapping_add(gear[src[a + 1] as usize]);
        if (hash & mask_s) == 0 {
            return (hash, a + 1);
        }
        index += 1;
    }
    while index < limit2 {
        let a = index * 2;
        hash = (hash << 2).wrapping_add(gear_ls[src[a] as usize]);
        if (hash & mask_l_ls) == 0 {
            return (hash, a);
        }
        hash = hash.wrapping_add(gear[src[a + 1] as usize]);
        if (hash & mask_l) == 0 {
            return (hash, a + 1);
        }
        index += 1;
    }
    (hash, remaining)
}

pub fn chunk_cpu(
    data: &[u8],
    min_size: u32,
    avg_size: u32,
    max_size: u32,
    level: Normalization,
    seed: u64,
) -> Vec<Chunk> {
    let (mask_s, mask_l, mask_s_ls, mask_l_ls) = masks_for(avg_size, level);
    let (gear, gear_ls) = gear_with_seed(seed);
    let mut out = Vec::new();
    let mut offset = 0usize;
    while offset < data.len() {
        let (hash, length) = cut_gear(
            &data[offset..],
            min_size as usize,
            avg_size as usize,
            max_size as usize,
            mask_s,
            mask_l,
            mask_s_ls,
            mask_l_ls,
            &gear,
            &gear_ls,
        );
        if length == 0 {
            break;
        }
        out.push(Chunk {
            hash,
            offset,
            length,
        });
        offset += length;
    }
    out
}
