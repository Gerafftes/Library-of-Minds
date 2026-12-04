//! NumPy 2.5.5 SeedSequence, PCG64 (XSL RR), and double-precision distributions.
//! See `rng/NOTICES.md` for the upstream sources and licenses.

mod ziggurat;

use ziggurat::{DENSITIES, INV_TAIL_START, TAIL_START, THRESHOLDS, WIDTHS};

pub(crate) const SPLITMIX_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;
const PCG_MULTIPLIER: u128 = 0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645;
const TWO_TO_NEG_53: f64 = 1.0 / (1_u64 << 53) as f64;

pub(crate) fn splitmix_finalize(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

pub(crate) struct NumpyRng {
    state: u128,
    increment: u128,
}

impl NumpyRng {
    pub(crate) fn new(seed: u64) -> Self {
        let [state_high, state_low, sequence_high, sequence_low] = seed_words(seed);
        let initial_state = (u128::from(state_high) << 64) | u128::from(state_low);
        let sequence = (u128::from(sequence_high) << 64) | u128::from(sequence_low);
        let increment = (sequence << 1) | 1;
        // The first step from zero gives the increment; step again after adding the seed.
        let mut rng = Self {
            state: increment.wrapping_add(initial_state),
            increment,
        };
        rng.step();
        rng
    }

    pub(crate) fn normal(&mut self, scale: f64) -> f32 {
        // NumPy adds the zero location in f64, which also normalizes the sign of zero.
        (0.0 + scale * self.standard_normal()) as f32
    }

    pub(crate) fn uniform(&mut self, bound: f64) -> f32 {
        (-bound + (bound + bound) * self.next_unit()) as f32
    }

    fn step(&mut self) {
        self.state = self
            .state
            .wrapping_mul(PCG_MULTIPLIER)
            .wrapping_add(self.increment);
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.step();
        let high = (self.state >> 64) as u64;
        (high ^ self.state as u64).rotate_right((high >> 58) as u32)
    }

    fn next_unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * TWO_TO_NEG_53
    }

    fn standard_normal(&mut self) -> f64 {
        loop {
            let raw = self.next_u64();
            let strip = (raw & 0xFF) as usize;
            let negative = raw & 0x100 != 0;
            let magnitude = (raw >> 9) & ((1_u64 << 52) - 1);
            let x = magnitude as f64 * WIDTHS[strip];
            let x = if negative { -x } else { x };
            if magnitude < THRESHOLDS[strip] {
                return x;
            }
            if strip == 0 {
                // NumPy uses another bit of the original magnitude for the tail sign.
                return self.normal_tail(magnitude & 0x100 != 0);
            }
            let lower = DENSITIES[strip];
            let height = (DENSITIES[strip - 1] - lower) * self.next_unit() + lower;
            if height < libm::exp(-0.5 * x * x) {
                return x;
            }
        }
    }

    fn normal_tail(&mut self, negative: bool) -> f64 {
        loop {
            let excess = -INV_TAIL_START * libm::log1p(-self.next_unit());
            let y = -libm::log1p(-self.next_unit());
            if y + y > excess * excess {
                let x = TAIL_START + excess;
                return if negative { -x } else { x };
            }
        }
    }
}

fn seed_words(seed: u64) -> [u64; 4] {
    let mut hash = 0x43b0_d7e5;
    let mut pool =
        [seed as u32, (seed >> 32) as u32, 0, 0].map(|word| hash_mix(word, &mut hash, 0x931e_8875));

    // Every pool word mixes into the other words, advancing the hash each time.
    for source_index in 0..pool.len() {
        let source = pool[source_index];
        for (destination_index, destination) in pool.iter_mut().enumerate() {
            if source_index != destination_index {
                let mixed_source = hash_mix(source, &mut hash, 0x931e_8875);
                let mixed = 0xca01_f9dd_u32
                    .wrapping_mul(*destination)
                    .wrapping_sub(0x4973_f715_u32.wrapping_mul(mixed_source));
                *destination = mixed ^ (mixed >> 16);
            }
        }
    }

    let mut hash = 0x8b51_f9dd;
    std::array::from_fn(|index| {
        // SeedSequence emits eight u32 words and views each pair as a little-endian u64.
        let low = hash_mix(pool[index * 2 % 4], &mut hash, 0x58f3_8ded);
        let high = hash_mix(pool[(index * 2 + 1) % 4], &mut hash, 0x58f3_8ded);
        (u64::from(high) << 32) | u64::from(low)
    })
}

fn hash_mix(word: u32, hash: &mut u32, multiplier: u32) -> u32 {
    let word = word ^ *hash;
    *hash = hash.wrapping_mul(multiplier);
    let value = word.wrapping_mul(*hash);
    value ^ (value >> 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_numpy_pcg64_and_distribution_streams() {
        // NumPy 2.5.5 PCG64.random_raw(2), then a fresh Generator for each FNV-1a hash.
        let fixtures = [
            (
                0,
                [0xa30f_ebcf_d9c2_825f, 0x4510_bdf8_82d9_d721],
                0x0590_efc9_7d7d_3029,
            ),
            (
                1 << 32,
                [0xe3c5_ebe2_85ac_1625, 0x8ea0_9968_fe31_dbcc],
                0xa422_5970_84a6_78ff,
            ),
            (
                0x0123_4567_89ab_cdef,
                [0xb615_d4ad_31fd_27fc, 0xf53f_7b2b_881f_0ae4],
                0xfd08_a616_0183_6d9e,
            ),
            (
                u64::MAX,
                [0xae16_3a7a_8c47_568f, 0xd866_59f5_f338_2359],
                0x1284_fff6_0b41_33a4,
            ),
        ];
        let bound = (6.0_f64 / 192.0).sqrt();
        for (seed, raw, expected_hash) in fixtures {
            let mut rng = NumpyRng::new(seed);
            assert_eq!([rng.next_u64(), rng.next_u64()], raw, "seed {seed:#x}");

            let mut rng = NumpyRng::new(seed);
            let mut hash = 0xcbf2_9ce4_8422_2325_u64;
            for index in 0..32768 {
                let value = if index < 24576 {
                    rng.normal(0.02)
                } else {
                    rng.uniform(bound)
                };
                for byte in value.to_le_bytes() {
                    hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
                }
            }
            assert_eq!(hash, expected_hash, "seed {seed:#x}");
        }
    }
}
