use serde::{Deserialize, Serialize};

use crate::babel::BabelAddress;
use crate::research_weights::{
    MutationConfig, MutationMethod, TensorGroup, TensorInfo, mutate, tensor_catalog,
};

pub const VERSION: &str = "controlled-q8-intervention-v1";
pub const GROUPS: [&str; 9] = [
    "token_embedding",
    "position_embedding",
    "attention",
    "feedforward",
    "layer_norm",
    "biases",
    "output_head",
    "block_0",
    "block_1",
];

fn in_scope(tensor: &TensorInfo, scope: &str) -> bool {
    tensor.name == scope
        || match scope {
            "token_embedding" => tensor.name == "token_embedding.weight",
            "position_embedding" => tensor.name == "position_embedding.weight",
            "attention" => tensor.group == TensorGroup::Attention && !tensor.is_bias,
            "feedforward" => tensor.group == TensorGroup::FeedForward && !tensor.is_bias,
            "layer_norm" => tensor.name.contains(".norm") && !tensor.is_bias,
            "biases" => tensor.is_bias,
            "output_head" => tensor.name.starts_with("byte_head."),
            "block_0" => tensor.layer == "blocks.layers.0",
            "block_1" => tensor.layer == "blocks.layers.1",
            _ => false,
        }
}

pub fn tensor_names(scope: &str) -> Result<Vec<String>, String> {
    let names: Vec<_> = tensor_catalog()
        .iter()
        .filter(|t| in_scope(t, scope))
        .map(|t| t.name.into())
        .collect();
    if names.is_empty() {
        return Err("Unknown tensor or layer scope.".into());
    }
    Ok(names)
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Intervention {
    Coordinate,
    Block,
    Zero,
    Reset,
    Transplant,
}

pub fn apply(
    parent: &BabelAddress,
    scope: &str,
    intervention: Intervention,
    seed: u64,
    donor: Option<&BabelAddress>,
) -> Result<(BabelAddress, usize), String> {
    let names = tensor_names(scope)?;
    match intervention {
        Intervention::Coordinate | Intervention::Block => {
            let config = MutationConfig {
                method: if matches!(intervention, Intervention::Coordinate) {
                    MutationMethod::Single
                } else {
                    MutationMethod::Block
                },
                rate: 0.05,
                strength: 8,
                max_changes: 5414,
                tensors: names,
            };
            let (child, changes) = mutate(parent, &config, seed)?;
            Ok((child, changes.len()))
        }
        Intervention::Zero | Intervention::Reset | Intervention::Transplant => {
            let mut child = parent.clone();
            let initial;
            let source = match intervention {
                Intervention::Reset => {
                    initial = crate::research_weights::generate(
                        crate::research_weights::Distribution::ArchitectureAware,
                        seed,
                    );
                    Some(&initial)
                }
                Intervention::Transplant => Some(
                    donor.ok_or("Transplant requires an explicitly selected reference donor.")?,
                ),
                _ => None,
            };
            let mut changed = 0;
            for tensor in tensor_catalog().iter().filter(|t| in_scope(t, scope)) {
                let range = tensor.start..tensor.start + tensor.count;
                for i in range {
                    let replacement = source.map_or(0, |address| address.as_bytes()[i]);
                    let code = &mut child.as_mut_bytes()[i];
                    changed += usize::from(*code != replacement);
                    *code = replacement;
                }
            }
            Ok((child, changed))
        }
    }
}
