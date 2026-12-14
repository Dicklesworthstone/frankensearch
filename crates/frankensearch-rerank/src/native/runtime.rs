//! CPU operations local to the calling worker.
//!
//! A FrankenTorch session configures Rayon when constructed. Even a one-head
//! BMM can initialize a global pool while choosing a tile layout. Keep the
//! original row arithmetic and matrixmultiply SGEMM, using safe, contiguous
//! ndarray views and the shared encoder without constructing a tape.

use ndarray::{ArrayView2, ArrayViewMut2, linalg::general_mat_mul};
use tokenizers::{PaddingDirection, PaddingParams, PaddingStrategy};

use super::{EPS_F32, FUSED_ATTN_MAX_SEQ, H, Model, SearchResult, SharedWeights, rerank_err};

pub(super) fn matmul(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    rows: usize,
    inner: usize,
    cols: usize,
) {
    let lhs = ArrayView2::from_shape((rows, inner), a).expect("validated input shape");
    let rhs = ArrayView2::from_shape((inner, cols), b).expect("validated weight shape");
    let mut dst = ArrayViewMut2::from_shape((rows, cols), out).expect("validated output shape");
    general_mat_mul(1.0, &lhs, &rhs, 0.0, &mut dst);
}

/// Both activations and weights use the registered symmetric row quantizer.
#[allow(clippy::cast_possible_truncation)] // Clamped to the symmetric int8 range.
pub(super) fn quantize_per_output_channel_i8(
    values: &[f32],
    rows: usize,
    cols: usize,
) -> (Vec<i8>, Vec<f32>) {
    debug_assert_eq!(values.len(), rows * cols);
    let mut quantized = Vec::with_capacity(values.len());
    let mut scales = Vec::with_capacity(rows);
    for row in values.chunks_exact(cols) {
        let peak = row.iter().fold(0.0_f32, |acc, x| acc.max(x.abs()));
        let scale = if peak == 0.0 { 1.0 } else { peak / 127.0 };
        scales.push(scale);
        quantized.extend(
            row.iter()
                .map(|value| (value / scale).round_ties_even().clamp(-127.0, 127.0) as i8),
        );
    }
    (quantized, scales)
}

/// Match the registered f32 reduction order, including multiplication by the
/// rounded reciprocal when computing the population mean and variance.
pub(super) fn add_layer_norm(
    a: &[f32],
    b: &[f32],
    weight: &[f32],
    bias: &[f32],
    rows: usize,
) -> SearchResult<Vec<f32>> {
    if a.len() != rows * H || b.len() != a.len() || weight.len() != H || bias.len() != H {
        return Err(rerank_err("layer_norm", "incompatible tensor dimensions"));
    }
    let reciprocal = 1.0 / H as f32;
    let mut out: Vec<f32> = Vec::with_capacity(a.len());
    out.extend(a.iter().zip(b).map(|(x, y)| x + y));
    for row in out.chunks_exact_mut(H) {
        let mean = row.iter().fold(0.0_f32, |sum, x| sum + x) * reciprocal;
        let spread = row.iter().fold(0.0_f32, |sum, x| {
            let delta = x - mean;
            sum + delta * delta
        });
        let inverse_std = 1.0 / (spread * reciprocal + EPS_F32).sqrt();
        for i in 0..H {
            row[i] = (row[i] - mean) * inverse_std * weight[i] + bias[i];
        }
    }
    Ok(out)
}

pub(crate) fn build_model(shared: SharedWeights) -> SearchResult<Model> {
    let mut raw_params = std::collections::HashMap::with_capacity(shared.f32_params.len());
    for (name, (values, shape)) in shared.f32_params {
        if shape.iter().copied().try_fold(1_usize, usize::checked_mul) != Some(values.len())
            || (name.ends_with("_embeddings.weight")
                && !matches!(shape.as_slice(), [rows, H] if *rows > 0))
            || (name.contains("LayerNorm") && shape != [H])
        {
            return Err(rerank_err(
                "build_model",
                format!("invalid shape for {name}"),
            ));
        }
        raw_params.insert(name, values);
    }
    Ok(Model {
        raw_params,
        qw: shared.qw,
        encoder_layers: shared.encoder_layers,
    })
}

impl Model {
    fn gather(&self, name: &str, ids: &[i64]) -> SearchResult<Vec<f32>> {
        let table = self
            .raw_params
            .get(name)
            .ok_or_else(|| rerank_err("embed", format!("missing {name}")))?;
        let mut values = Vec::with_capacity(ids.len() * H);
        for &id in ids {
            let index = usize::try_from(id)
                .ok()
                .filter(|&i| i < table.len() / H)
                .ok_or_else(|| rerank_err("embed", format!("index outside {name}")))?;
            values.extend_from_slice(&table[index * H..(index + 1) * H]);
        }
        Ok(values)
    }

    pub(super) fn input_embeddings(
        &self,
        ids: &[i64],
        positions: &[i64],
        types: &[i64],
    ) -> SearchResult<Vec<f32>> {
        let mut combined = self.gather("bert.embeddings.word_embeddings.weight", ids)?;
        let pos = self.gather("bert.embeddings.position_embeddings.weight", positions)?;
        let typ = self.gather("bert.embeddings.token_type_embeddings.weight", types)?;
        #[cfg(test)]
        {
            super::certificate_trace::floats("embedding.word", &[ids.len(), H], &combined);
            super::certificate_trace::floats("embedding.position", &[ids.len(), H], &pos);
            super::certificate_trace::floats("embedding.type", &[ids.len(), H], &typ);
        }
        for (value, position) in combined.iter_mut().zip(pos) {
            *value += position;
        }
        let values = self.add_ln_raw(&combined, &typ, ids.len(), "bert.embeddings.LayerNorm")?;
        #[cfg(test)]
        {
            super::certificate_trace::floats(
                "embedding.word_position_sum",
                &[ids.len(), H],
                &combined,
            );
            super::certificate_trace::floats("embedding.normalized", &[ids.len(), H], &values);
        }
        Ok(values)
    }

    pub(super) fn classify(
        &self,
        ids: &[i64],
        positions: &[i64],
        types: &[i64],
        offsets: &[usize],
        lens: &[usize],
    ) -> SearchResult<Vec<f32>> {
        if lens.iter().any(|&len| len > FUSED_ATTN_MAX_SEQ) {
            return Err(rerank_err(
                "classifier",
                "input exceeds native sequence limit",
            ));
        }
        let inputs = self.input_embeddings(ids, positions, types)?;
        let cls = self.rerank_hidden(inputs, offsets, lens, ids.len())?;
        let mut pooled = self.linear_raw(&cls, lens.len(), "bert.pooler.dense")?;
        for value in &mut pooled {
            *value = value.tanh();
        }
        self.linear_raw(&pooled, lens.len(), "classifier")
    }
}

/// The tokenizer pads even a single encoding through a parallel iterator.
/// Its consumer here needs only the first `max_len` token and type IDs, so
/// reproduce the configured padding directly on those two bounded buffers.
pub(super) fn pad_ids(
    ids: &mut Vec<i64>,
    types: &mut Vec<i64>,
    padding: &PaddingParams,
    max_len: usize,
) {
    let target = match padding.strategy {
        PaddingStrategy::BatchLongest => ids.len(),
        PaddingStrategy::Fixed(size) => size,
    };
    let target = if let Some(multiple) = padding.pad_to_multiple_of.filter(|&v| v != 0) {
        target
            .checked_next_multiple_of(multiple)
            .unwrap_or(usize::MAX)
    } else {
        target
    };
    let count = target.saturating_sub(ids.len()).min(max_len);
    if count == 0 {
        return;
    }
    for (values, id) in [(ids, padding.pad_id), (types, padding.pad_type_id)] {
        if matches!(padding.direction, PaddingDirection::Left) {
            values.truncate(max_len - count);
            values.resize(values.len() + count, i64::from(id));
            values.rotate_right(count);
        } else {
            values.resize(target.min(max_len), i64::from(id));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use super::*;
    use crate::native::{INTER, LinearPrecision, LinearWeights};

    #[test]
    fn preserves_quantization_ties_and_per_row_scales() {
        let rows = [
            0.5, 1.5, -2.5, 127.0, -3.0, 5.0, 1.0, 254.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let (q, scales) = quantize_per_output_channel_i8(&rows, 3, 4);
        assert_eq!(scales, [1.0, 2.0, 1.0]);
        assert_eq!(q, [0, 2, -2, 127, -2, 2, 0, 127, 0, 0, 0, 0]);
    }

    #[test]
    fn serial_padding_preserves_both_sides_and_truncation() {
        for (direction, target, expected_ids, expected_types) in [
            (
                PaddingDirection::Left,
                3,
                vec![9, 9, 1, 2],
                vec![8, 8, 0, 1],
            ),
            (
                PaddingDirection::Right,
                3,
                vec![1, 2, 9, 9],
                vec![0, 1, 8, 8],
            ),
            (PaddingDirection::Left, usize::MAX, vec![9; 5], vec![8; 5]),
            (
                PaddingDirection::Right,
                6,
                vec![1, 2, 9, 9, 9],
                vec![0, 1, 8, 8, 8],
            ),
        ] {
            let padding = PaddingParams {
                strategy: PaddingStrategy::Fixed(target),
                direction,
                pad_to_multiple_of: Some(2),
                pad_id: 9,
                pad_type_id: 8,
                ..PaddingParams::default()
            };
            let (mut ids, mut types) = (vec![1, 2], vec![0, 1]);
            pad_ids(&mut ids, &mut types, &padding, 5);
            assert_eq!(ids, expected_ids);
            assert_eq!(types, expected_types);
        }
    }

    /// One real full-width BERT layer with zero residual projections, which
    /// makes the result independently calculable. Each token is a balanced
    /// +/-1 vector, already at unit variance. The pooler reads the first lane.
    fn fixed_model() -> Model {
        let mut f32_params = HashMap::new();
        let words = (0..2 * H)
            .map(|n| if (n / H + n % 2) % 2 == 0 { 1.0 } else { -1.0 })
            .collect::<Vec<f32>>();
        for (name, values) in [
            ("word", words),
            ("position", vec![0.0; 2 * H]),
            ("token_type", vec![0.0; 2 * H]),
        ] {
            f32_params.insert(
                format!("bert.embeddings.{name}_embeddings.weight"),
                (Arc::new(values), vec![2, H]),
            );
        }
        for prefix in [
            "bert.embeddings",
            "bert.encoder.layer.0.attention.output",
            "bert.encoder.layer.0.output",
        ] {
            for (part, value) in [("weight", 1.0), ("bias", 0.0)] {
                f32_params.insert(
                    format!("{prefix}.LayerNorm.{part}"),
                    (Arc::new(vec![value; H]), vec![H]),
                );
            }
        }
        let mut qw = HashMap::new();
        for (name, rows, cols) in [
            ("bert.encoder.layer.0.attention.self.qkv", 3 * H, H),
            ("bert.encoder.layer.0.attention.output.dense", H, H),
            ("bert.encoder.layer.0.intermediate.dense", INTER, H),
            ("bert.encoder.layer.0.output.dense", H, INTER),
            ("bert.pooler.dense", H, H),
            ("classifier", 1, H),
        ] {
            let mut weights = vec![0.0; rows * cols];
            if matches!(name, "bert.pooler.dense" | "classifier") {
                weights[0] = 1.0;
            }
            let layer = LinearWeights::from_f32(
                &weights,
                vec![0.0; rows],
                rows,
                cols,
                LinearPrecision::Int8,
            )
            .unwrap();
            qw.insert(name.to_owned(), layer);
        }
        build_model(SharedWeights {
            qw,
            f32_params,
            encoder_layers: 1,
        })
        .unwrap()
    }

    #[test]
    fn both_heads_preserve_outputs_without_initializing_rayon() {
        const CHILD: &str = "FRANKENSEARCH_RUNTIME_KERNEL_TEST_CHILD";
        if std::env::var_os(CHILD).is_none() {
            // The normal test runner shares global state with unrelated tests.
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "native::runtime::tests::both_heads_preserve_outputs_without_initializing_rayon"])
                .env(CHILD, "1")
                .output().unwrap();
            assert!(result.status.success(), "child output: {result:?}");
            assert!(String::from_utf8_lossy(&result.stdout).contains("1 passed"));
            return;
        }
        let mut model = fixed_model();
        let vectors = model.embed_forward(&[vec![0, 0], vec![1]]).unwrap();
        let first = 1.0 / (H as f32).sqrt();
        for (row, expected) in vectors.iter().zip([first, -first]) {
            assert_eq!(row.len(), H);
            for pair in row.chunks_exact(2) {
                assert_eq!(pair, [expected, -expected]);
            }
        }
        let logits = model
            .forward_batch(&[(vec![0, 1], vec![0, 1]), (vec![1], vec![0])])
            .unwrap();
        assert_eq!(logits.len(), 2);
        for (actual, expected) in logits.iter().zip([1.0_f32.tanh(), -1.0_f32.tanh()]) {
            assert!((actual - expected).abs() < 1.0e-6);
        }
        assert!(model.embed_forward(&[vec![2]]).is_err());
        assert!(model.forward_batch(&[(vec![0], vec![2])]).is_err());
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build_global()
            .expect("both load and inference must leave the global Rayon pool untouched");
    }
}
