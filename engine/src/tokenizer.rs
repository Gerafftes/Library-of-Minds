use crate::VOCAB_SIZE;

#[derive(Default)]
pub(crate) struct Utf8Constraint {
    lead: u8,
    left: usize,
    first_continuation: bool,
}

pub(crate) fn greedy(logits: &[f32; VOCAB_SIZE], tokens: impl Iterator<Item = u8>) -> u8 {
    let mut best = 0;
    let mut score = f32::NEG_INFINITY;
    for token in tokens {
        let candidate = logits[usize::from(token)];
        if candidate > score {
            score = candidate;
            best = token;
        }
    }
    best
}

impl Utf8Constraint {
    /// Mask ineligible bytes so the displayed scores and the decoder share one choice set.
    pub(crate) fn select(&mut self, logits: &mut [f32; VOCAB_SIZE], budget: usize) -> u8 {
        if self.left == 0 {
            let stop = [0xc2, 0xe0, 0xf0, 0xf5][budget.min(4) - 1];
            logits[0x80..0xc2].fill(f32::NEG_INFINITY);
            logits[stop..].fill(f32::NEG_INFINITY);
            let token = greedy(logits, 0..=u8::MAX);
            self.left = match token {
                0xc2..=0xdf => 1,
                0xe0..=0xef => 2,
                0xf0..=0xf4 => 3,
                _ => 0,
            };
            self.lead = token;
            self.first_continuation = true;
            return token;
        }

        let range = match (self.first_continuation, self.lead) {
            (true, 0xe0) => 0xa0..0xc0,
            (true, 0xed) => 0x80..0xa0,
            (true, 0xf0) => 0x90..0xc0,
            (true, 0xf4) => 0x80..0x90,
            _ => 0x80..0xc0,
        };
        logits[..range.start].fill(f32::NEG_INFINITY);
        logits[range.end..].fill(f32::NEG_INFINITY);
        self.first_continuation = false;
        self.left -= 1;
        greedy(logits, 0..=u8::MAX)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_ties_keep_the_first_byte() {
        assert_eq!(greedy(&[0.0; VOCAB_SIZE], 0..=u8::MAX), 0);
    }

    #[test]
    fn budget_and_continuation_bounds_produce_complete_utf8() {
        let mut logits = [0.0; VOCAB_SIZE];
        for (byte, score) in [
            (0xf0, 6.0),
            (0xe0, 5.0),
            (0xc2, 4.0),
            (0x80, 3.0),
            (0x90, 2.0),
            (65, 1.0),
        ] {
            logits[byte] = score;
        }
        for expected in ["A", "\u{80}", "\u{800}", "\u{10000}"] {
            let mut constraint = Utf8Constraint::default();
            let actual: Vec<_> = (1..=expected.len())
                .rev()
                .map(|budget| {
                    let mut scores = logits;
                    constraint.select(&mut scores, budget)
                })
                .collect();
            assert_eq!(actual, expected.as_bytes());
        }
        for (lead, invalid, size) in [(0xed, 0xa0, 3), (0xf4, 0x90, 4)] {
            let mut logits = [0.0; VOCAB_SIZE];
            logits[lead] = 3.0;
            logits[invalid] = 2.0;
            let mut constraint = Utf8Constraint::default();
            let actual: Vec<_> = (1..=size)
                .rev()
                .map(|budget| {
                    let mut scores = logits;
                    constraint.select(&mut scores, budget)
                })
                .collect();
            assert_eq!(&actual[..2], &[lead as u8, 0x80]);
            assert_eq!(std::str::from_utf8(&actual).unwrap().chars().count(), 1);
        }
    }
}
