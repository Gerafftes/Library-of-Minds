use crate::rng::{SPLITMIX_GAMMA, splitmix_finalize};
use serde::{Deserialize, Serialize};

pub const GENERATOR_VERSION: &str = "balanced-byte-tasks-v1";
pub const MAX_ROUNDS: u32 = 64;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Family {
    Character,
    Pattern,
    Sequence,
    Arithmetic,
    Logic,
    Copy,
    Language,
    Instruction,
    Combined,
}

impl Family {
    pub const ALL: [Self; 8] = [
        Self::Character,
        Self::Pattern,
        Self::Sequence,
        Self::Arithmetic,
        Self::Logic,
        Self::Copy,
        Self::Language,
        Self::Instruction,
    ];

    fn classes(self) -> usize {
        match self {
            Self::Character | Self::Logic | Self::Language => 2,
            Self::Pattern | Self::Copy | Self::Instruction => 4,
            Self::Sequence | Self::Arithmetic => 10,
            Self::Combined => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    Discovery,
    Validation,
    HeldOut,
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct Task {
    pub family: Family,
    pub split: Split,
    pub seed: u32,
    pub round: u32,
    pub prompt: String,
    pub target: String,
}

impl Task {
    pub fn output_budget(&self) -> usize {
        self.target.len()
    }
}

fn shuffle<T>(values: &mut [T], mut state: u64) {
    for i in (1..values.len()).rev() {
        state = state.wrapping_add(SPLITMIX_GAMMA);
        let j = (splitmix_finalize(state) % (i as u64 + 1)) as usize;
        values.swap(i, j);
    }
}

/// Each round visits every target class once. Sample input variants without replacement.
pub fn tasks(family: Family, split: Split, seed: u32, rounds: u32) -> Result<Vec<Task>, String> {
    if family == Family::Combined {
        return Err("Combined tasks require benchmark V2.".into());
    }
    if !(1..=MAX_ROUNDS).contains(&rounds) {
        return Err(format!("Benchmark rounds must be in 1..={MAX_ROUNDS}."));
    }
    let domain = ((family as u64 + 1) << 40) | ((split as u64 + 1) << 32) | u64::from(seed);
    let draw = splitmix_finalize(domain);
    let mut variants: Vec<_> = (0..MAX_ROUNDS as usize).collect();
    shuffle(&mut variants, domain ^ 0x285e_c710_96b4_dba3);
    let alphabet = [b"ABCDEFGH", b"JKLMNPQR", b"STUVWXYZ"][split as usize];
    let first = (draw >> 16) as usize % alphabet.len();
    let letters = std::array::from_fn(|i| char::from(alphabet[(first + i) % alphabet.len()]));
    let mut result = Vec::with_capacity(family.classes() * rounds as usize);
    for (round, &variant) in variants.iter().take(rounds as usize).enumerate() {
        let round = round as u32;
        let mut order: Vec<_> = (0..family.classes()).collect();
        shuffle(&mut order, domain ^ (u64::from(round) << 48));
        for class in order {
            let (prompt, target) = example(family, split, variant, class, &letters);
            debug_assert!(prompt.len() + target.len() <= crate::CONTEXT_LENGTH);
            result.push(Task {
                family,
                split,
                seed,
                round,
                prompt,
                target,
            });
        }
    }
    Ok(result)
}

fn example(
    family: Family,
    split: Split,
    variant: usize,
    class: usize,
    letters: &[char; 4],
) -> (String, String) {
    // The split tag separates instance banks. Different seeds can sample the same bank.
    let instance = 3 * variant + split as usize;
    let marker =
        char::from(b"abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_!"[variant]);
    match family {
        Family::Combined => unreachable!("V1 never generates combined tasks"),
        Family::Character => {
            let ch = letters[class];
            let prompt = match split {
                Split::Discovery => format!("{marker}:{marker} {ch}:"),
                Split::Validation => format!("Echo [{marker}]={marker}; [{ch}]="),
                Split::HeldOut => {
                    format!("Repeat the symbol. '{marker}' gives {marker}. '{ch}' gives ")
                }
            };
            (prompt, ch.to_string())
        }
        Family::Pattern => {
            let answer = format!("{}{}", letters[class], letters[(class + 1) % 4]);
            let unit = format!("{answer}{marker}");
            let prompt = match split {
                Split::Discovery => format!("Next two: {unit}{unit}{unit}"),
                Split::Validation => format!("Cycle {unit}/{unit}. Continue with two symbols:"),
                Split::HeldOut => {
                    format!("Repeat '{unit}'. After {unit}{unit}, write two symbols:")
                }
            };
            (prompt, answer)
        }
        Family::Sequence => {
            let target = class as i32;
            let magnitude = instance as i32 + 1;
            let step = if variant.is_multiple_of(2) {
                magnitude
            } else {
                -magnitude
            };
            let (a, b, c) = (target - 3 * step, target - 2 * step, target - step);
            let prompt = match split {
                Split::Discovery => format!("Fixed step: {a},{b},{c},"),
                Split::Validation => format!("Continue the arithmetic progression [{a} {b} {c}]:"),
                Split::HeldOut => format!("{a} then {b} then {c}. Add the same step. Next:"),
            };
            (prompt, target.to_string())
        }
        Family::Arithmetic => {
            let operand = instance as i32 + 1;
            let target = class as i32;
            let expression = if variant.is_multiple_of(2) {
                format!("{operand} + ({})", target - operand)
            } else {
                format!("{} - {operand}", target + operand)
            };
            let prompt = match split {
                Split::Discovery => format!("{expression} = "),
                Split::Validation => format!("Evaluate [{expression}]:"),
                Split::HeldOut => format!("What number equals {expression}? "),
            };
            (prompt, target.to_string())
        }
        Family::Logic => {
            let value = |bit: usize| (instance >> bit) & 1 == 1;
            let symbol = |t| if t { 'T' } else { 'F' };
            let mut truth = value(0);
            let mut expression = symbol(truth).to_string();
            for bit in 1..=3 {
                let operand = value(bit);
                let use_or = value(bit + 3);
                let op = if use_or { "OR" } else { "AND" };
                expression = format!("({expression} {op} {})", symbol(operand));
                truth = if use_or {
                    truth || operand
                } else {
                    truth && operand
                };
            }
            let expected = class == 1;
            let (operator, rhs) = if value(7) {
                ("EQ", truth == expected)
            } else {
                ("XOR", truth ^ expected)
            };
            let expression = format!("{expression} {operator} {}", symbol(rhs));
            let prompt = match split {
                Split::Discovery => format!("Logic T/F: {expression} = "),
                Split::Validation => format!("Evaluate {expression}. Return T or F:"),
                Split::HeldOut => format!("Is [{expression}] true? Write T/F:"),
            };
            (prompt, symbol(expected).to_string())
        }
        Family::Copy => {
            let target = format!(
                "{}{}{}",
                letters[class],
                letters[(class + 2) % 4],
                letters[(class + 1) % 4]
            );
            let other = format!(
                "{}{}{}",
                letters[variant % 4],
                letters[variant / 4 % 4],
                letters[variant / 16]
            );
            let prompt = match split {
                Split::Discovery => format!("Copy first: [{target}][{other}] => "),
                Split::Validation => format!("Ignore {other}. Copy '{target}' exactly:"),
                Split::HeldOut => format!("Read {other} | {target}. Write the right-hand word:"),
            };
            (prompt, target)
        }
        Family::Language => {
            let adjective = [
                "ready", "early", "happy", "quiet", "busy", "safe", "alone", "awake",
            ][variant % 8];
            let places = [
                [
                    "at home",
                    "at school",
                    "at work",
                    "in town",
                    "here",
                    "there",
                    "outside",
                    "inside",
                ],
                [
                    "at the library",
                    "at the shop",
                    "in the park",
                    "on the farm",
                    "upstairs",
                    "downstairs",
                    "on deck",
                    "at lunch",
                ],
                [
                    "at the station",
                    "at the beach",
                    "in the garden",
                    "by the lake",
                    "in class",
                    "on the train",
                    "in the hall",
                    "on stage",
                ],
            ];
            let place = places[split as usize][variant / 8];
            let subject = if class == 0 {
                "I"
            } else {
                ["he", "she", "Sam"][split as usize]
            };
            let clause = format!("{subject} ___ {adjective} {place}");
            let prompt = match split {
                Split::Discovery => format!("Fill am/is: {clause}. "),
                Split::Validation => format!("Supply the present form of 'be' in '{clause}'. "),
                Split::HeldOut => format!("Complete '{clause}' with am or is:"),
            };
            (prompt, if class == 0 { "am" } else { "is" }.to_owned())
        }
        Family::Instruction => {
            let position = (variant + instance / 5) % 4;
            let mut others = [
                letters[variant % 4],
                letters[(variant / 4) % 4],
                letters[variant / 16],
            ]
            .into_iter();
            let word: String = (0..4)
                .map(|i| {
                    if i == position {
                        letters[class]
                    } else {
                        others.next().unwrap()
                    }
                })
                .collect();
            let index = position + 1;
            let prompt = match split {
                Split::Discovery => format!("Pick letter {index} of {word}:"),
                Split::Validation => {
                    format!("In [{word}], return character #{index} (count from 1):")
                }
                Split::HeldOut => format!("Count from the left in {word}. Write symbol {index}:"),
            };
            (prompt, letters[class].to_string())
        }
    }
}
