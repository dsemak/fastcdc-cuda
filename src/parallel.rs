//! CPU reference for the parallel single-cut algorithm (affine gear-hash scan).
//! Used to validate the CUDA kernel math without a GPU.

use crate::cpu::{gear_with_seed, masks_for};
use crate::Normalization;

#[derive(Clone, Copy)]
struct Affine {
    s: u32,
    c: u64,
}

impl Affine {
    fn safe_shl(x: u64, s: u32) -> u64 {
        if s >= 64 {
            0
        } else {
            x << s
        }
    }

    fn compose(a: Self, b: Self) -> Self {
        // b ∘ a
        Self {
            s: a.s.wrapping_add(b.s),
            c: Self::safe_shl(a.c, b.s).wrapping_add(b.c),
        }
    }
}

/// Parallel/affine find-cut — must match [`crate::cpu::cut_gear`] results.
pub fn cut_gear_parallel(
    source: &[u8],
    min_size: usize,
    avg_size: usize,
    max_size: usize,
    level: Normalization,
    seed: u64,
) -> (u64, usize) {
    let (mask_s, mask_l, mask_s_ls, mask_l_ls) = masks_for(avg_size as u32, level);
    let (gear, gear_ls) = gear_with_seed(seed);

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

    // Serial cut_gear only hashes complete 2-byte steps (index < remaining/2).
    let start = (min_size / 2) * 2;
    let end = (remaining / 2) * 2;
    let center_pos = (center / 2) * 2;
    let n = end.saturating_sub(start);
    let mut transforms = Vec::with_capacity(n);
    for abs_pos in start..end {
        let b = source[abs_pos] as usize;
        if abs_pos & 1 == 0 {
            transforms.push(Affine {
                s: 2,
                c: gear_ls[b],
            });
        } else {
            transforms.push(Affine { s: 0, c: gear[b] });
        }
    }

    // Inclusive scan
    let mut inclusive = transforms.clone();
    for i in 1..inclusive.len() {
        inclusive[i] = Affine::compose(inclusive[i - 1], transforms[i]);
    }

    for (i, aff) in inclusive.iter().enumerate() {
        let hash = aff.c; // applied to 0
        let abs_pos = start + i;
        let match_mask = if abs_pos < center_pos {
            if abs_pos & 1 == 0 {
                mask_s_ls
            } else {
                mask_s
            }
        } else if abs_pos & 1 == 0 {
            mask_l_ls
        } else {
            mask_l
        };
        if hash & match_mask == 0 {
            return (hash, abs_pos);
        }
    }

    let final_hash = inclusive.last().map(|a| a.c).unwrap_or(0);
    (final_hash, remaining)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::cut_gear;
    use rand::Rng;
    use rand_chacha::rand_core::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn parallel_matches_serial() {
        let mut rng = ChaCha8Rng::seed_from_u64(123);
        let mut data = vec![0u8; 96 * 1024];
        rng.fill(&mut data[..]);
        let (mask_s, mask_l, mask_s_ls, mask_l_ls) = masks_for(16384, Normalization::Level1);
        let (gear, gear_ls) = gear_with_seed(0);
        let serial = cut_gear(
            &data,
            4096,
            16384,
            65535,
            mask_s,
            mask_l,
            mask_s_ls,
            mask_l_ls,
            &gear,
            &gear_ls,
        );
        let parallel = cut_gear_parallel(&data, 4096, 16384, 65535, Normalization::Level1, 0);
        assert_eq!(serial, parallel);
    }
}
