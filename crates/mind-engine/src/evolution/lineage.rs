//! A portable chain also supports hand-directed mutations outside a search.
use super::{Archive, MAX_ARCHIVE_BYTES, Origin};
use crate::babel::{self, BabelAddress};
use crate::parse_address;
use crate::research_weights::{Change, MUTATION_VERSION, MutationConfig, mutate};
use serde::{Deserialize, Serialize};

const FORMAT: &str = "library-of-minds-lineage-v1";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Edge {
    pub parent_id: String,
    pub model_id: String,
    pub seed: String,
    pub mutation: MutationConfig,
    pub changes: Vec<Change>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelLineage {
    pub format: String,
    pub address_version: String,
    pub mutation_version: String,
    pub root_id: String,
    pub root_hex: String,
    pub edges: Vec<Edge>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StartingLineage {
    pub slot: usize,
    pub lineage: ModelLineage,
}

impl ModelLineage {
    pub fn new(root: &BabelAddress) -> Self {
        Self {
            format: FORMAT.into(),
            address_version: babel::ADDRESS_VERSION.into(),
            mutation_version: MUTATION_VERSION.into(),
            root_id: root.model_id(),
            root_hex: root.to_hex(),
            edges: vec![],
        }
    }

    pub fn from_json(text: &str) -> Result<Self, String> {
        if text.len() > MAX_ARCHIVE_BYTES {
            return Err("Lineage exceeds the archive size limit.".into());
        }
        serde_json::from_str(text).map_err(|e| e.to_string())
    }

    pub fn restore(&self) -> Result<BabelAddress, String> {
        if self.format != FORMAT
            || self.address_version != babel::ADDRESS_VERSION
            || self.mutation_version != MUTATION_VERSION
        {
            return Err("Unsupported lineage format.".into());
        }
        let mut current = BabelAddress::from_hex(&self.root_hex).map_err(|e| e.to_string())?;
        let mut id = current.model_id();
        if id != self.root_id {
            return Err("Lineage root mismatch.".into());
        }
        for e in &self.edges {
            if e.parent_id != id {
                return Err("Broken lineage parent.".into());
            }
            let seed = parse_address(&e.seed).map_err(|e| e.to_string())?;
            let (child, changes) = mutate(&current, &e.mutation, seed)?;
            id = child.model_id();
            if e.changes != changes || e.model_id != id {
                return Err("Lineage edit replay mismatch.".into());
            }
            current = child;
        }
        Ok(current)
    }

    pub fn append(
        &mut self,
        parent: &BabelAddress,
        mutation: MutationConfig,
        seed: u64,
    ) -> Result<BabelAddress, String> {
        if self.restore()? != *parent {
            return Err("Selected address differs from the end of the lineage.".into());
        }
        let (child, changes) = mutate(parent, &mutation, seed)?;
        self.edges.push(Edge {
            parent_id: parent.model_id(),
            model_id: child.model_id(),
            mutation,
            seed: seed.to_string(),
            changes,
        });
        if serde_json::to_vec(self)
            .map_err(|error| error.to_string())?
            .len()
            > MAX_ARCHIVE_BYTES
        {
            self.edges.pop();
            return Err("The next edit would exceed the lineage export limit.".into());
        }
        Ok(child)
    }
}

impl Archive {
    pub fn lineage(&self, index: usize) -> Result<ModelLineage, String> {
        let mut path = vec![];
        let mut i = index;
        while let Origin::Mutation { parent, .. } =
            &self.records.get(i).ok_or("Unknown candidate.")?.origin
        {
            if *parent >= i {
                return Err("Invalid candidate parent.".into());
            }
            path.push(i);
            i = *parent;
        }
        let mut lineage = if let Origin::Supplied { slot } = self.records[i].origin
            && let Some(start) = self.input_lineages.iter().find(|start| start.slot == slot)
        {
            start.lineage.clone()
        } else {
            ModelLineage::new(&self.restore(i)?)
        };
        let mutation = self.config.recorded_mutation()?;
        for child in path.into_iter().rev() {
            let r = &self.records[child];
            let Origin::Mutation {
                parent,
                seed,
                changes,
                adaptive,
            } = &r.origin
            else {
                unreachable!()
            };
            lineage.edges.push(Edge {
                parent_id: self.records[*parent].id.clone(),
                model_id: r.id.clone(),
                mutation: adaptive
                    .as_ref()
                    .map_or(mutation.as_ref(), |edit| &edit.mutation)
                    .clone(),
                seed: seed.to_string(),
                changes: changes.clone(),
            });
        }
        Ok(lineage)
    }
}
