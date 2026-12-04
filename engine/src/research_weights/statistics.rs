use serde::Serialize;

use crate::babel::{BabelAddress, scale};
use crate::weights::SPECS;

use super::{TensorInfo, tensor_catalog};

#[derive(Clone, Debug, Serialize)]
pub struct WeightSummary {
    pub count: usize,
    pub mean: f64,
    pub std_dev: f64,
    pub min: f64,
    pub max: f64,
    /// Counts in signed Q8 order from −128 through +127.
    pub histogram: Vec<u32>,
    pub positive_fraction: f64,
    pub negative_fraction: f64,
    pub zero_fraction: f64,
    pub boundary_fraction: f64,
    /// Entrywise L1 norm and Euclidean (matrix Frobenius) norm of decoded values.
    pub l1_norm: f64,
    pub l2_norm: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct TensorStatistics {
    #[serde(flatten)]
    pub info: TensorInfo,
    pub stats: WeightSummary,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matrix_one_norm: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matrix_infinity_norm: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct LayerStatistics {
    pub layer: &'static str,
    pub stats: WeightSummary,
}

#[derive(Clone, Debug, Serialize)]
pub struct WeightStatistics {
    pub model: WeightSummary,
    pub tensors: Vec<TensorStatistics>,
    pub layers: Vec<LayerStatistics>,
}

struct Totals {
    count: usize,
    sum: f64,
    squared_sum: f64,
    absolute_sum: f64,
    min: f64,
    max: f64,
    histogram: Vec<u32>,
}

impl Totals {
    fn new() -> Self {
        Self {
            count: 0,
            sum: 0.0,
            squared_sum: 0.0,
            absolute_sum: 0.0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            histogram: vec![0; 256],
        }
    }

    fn add(&mut self, code: u8, value: f64) {
        self.count += 1;
        self.sum += value;
        self.squared_sum += value * value;
        self.absolute_sum += value.abs();
        self.min = self.min.min(value);
        self.max = self.max.max(value);
        self.histogram[usize::from(code ^ 0x80)] += 1;
    }

    fn merge(&mut self, other: &Self) {
        self.count += other.count;
        self.sum += other.sum;
        self.squared_sum += other.squared_sum;
        self.absolute_sum += other.absolute_sum;
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
        for (total, count) in self.histogram.iter_mut().zip(&other.histogram) {
            *total += count;
        }
    }

    fn finish(self) -> WeightSummary {
        let count = self.count as f64;
        let mean = self.sum / count;
        WeightSummary {
            count: self.count,
            mean,
            std_dev: (self.squared_sum / count - mean * mean).max(0.0).sqrt(),
            min: self.min,
            max: self.max,
            positive_fraction: f64::from(self.histogram[129..].iter().sum::<u32>()) / count,
            negative_fraction: f64::from(self.histogram[..128].iter().sum::<u32>()) / count,
            zero_fraction: f64::from(self.histogram[128]) / count,
            boundary_fraction: f64::from(self.histogram[0] + self.histogram[255]) / count,
            l1_norm: self.absolute_sum,
            l2_norm: self.squared_sum.sqrt(),
            histogram: self.histogram,
        }
    }
}

/// Moments and norms use decoded weights, while the histogram counts signed Q8 codes.
pub fn statistics(address: &BabelAddress) -> WeightStatistics {
    let mut all = Totals::new();
    let mut layers: Vec<(&str, Totals)> = Vec::new();
    let mut tensors = Vec::with_capacity(SPECS.len());
    for (index, &info) in tensor_catalog().iter().enumerate() {
        let mut totals = Totals::new();
        let scale = f64::from(scale(index, SPECS[index]));
        let codes = &address.as_bytes()[info.range()];
        let (one_norm, infinity_norm) = if let [_, columns] = *info.shape {
            let mut column_sums = vec![0.0_f64; columns];
            let mut max_row_sum = 0.0_f64;
            for row in codes.chunks_exact(columns) {
                let mut row_sum = 0.0;
                for (&code, column) in row.iter().zip(&mut column_sums) {
                    let value = f64::from(code as i8) * scale;
                    totals.add(code, value);
                    *column += value.abs();
                    row_sum += value.abs();
                }
                max_row_sum = max_row_sum.max(row_sum);
            }
            (
                Some(column_sums.into_iter().fold(0.0, f64::max)),
                Some(max_row_sum),
            )
        } else {
            for &code in codes {
                totals.add(code, f64::from(code as i8) * scale);
            }
            (None, None)
        };
        all.merge(&totals);
        if layers.last().is_none_or(|(layer, _)| *layer != info.layer) {
            layers.push((info.layer, Totals::new()));
        }
        layers
            .last_mut()
            .expect("current layer exists")
            .1
            .merge(&totals);
        tensors.push(TensorStatistics {
            info,
            stats: totals.finish(),
            matrix_one_norm: one_norm,
            matrix_infinity_norm: infinity_norm,
        });
    }
    WeightStatistics {
        model: all.finish(),
        tensors,
        layers: layers
            .into_iter()
            .map(|(layer, totals)| LayerStatistics {
                layer,
                stats: totals.finish(),
            })
            .collect(),
    }
}
