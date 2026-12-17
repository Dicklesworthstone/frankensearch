//! Pure-Rust cross-encoder reranker backed by frankentorch (no ONNX / no `ort`).
//!
//! Reimplements the `cross-encoder/ms-marco-MiniLM-L6-v2` `BertForSequenceClassification`
//! forward pass (6 layers, hidden 384, 12 heads, exact GELU, `LayerNorm` eps 1e-12,
//! `[CLS]` pooler + classifier, `sigmoid(logit)`) on frankentorch tensors, matching the
//! ONNX dynamic-quant scheme: an **f32 substrate** (embeddings, `LayerNorm`, softmax,
//! GELU, tanh) with **int8 Linear matmuls** (bd-1nl13.10/.15). Every Linear (attention
//! QKV/output, FFN, pooler, classifier) is statically int8-quantized per output channel
//! at load; its activation is dynamically int8-quantized per row at forward
//! (`tensor_linear_int8_dynamic`). Validated against the numpy/ONNX reference
//! (bd-1nl13.2/.3): the reference ranking is preserved.
//!
//! Embedding lookups go through `tensor_index_select` rather than `tensor_embedding`:
//! `index_select` preserves the weight dtype (f32 in/f32 out, frankentorch-40i), whereas
//! `tensor_embedding`'s custom gather still materialises f64. The two are semantically
//! identical here (no `padding_idx`). `LayerNorm` hits frankentorch's f32 fused no-grad
//! fast path.
//!
//! With `native-runtime`, tensor gathering, normalization, quantization, and
//! matrix kernels stay on the admitted host worker. The same fused encoder
//! and registered model checks serve both execution policies.

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::io::Read as _;
use std::path::Path;
use std::sync::{Arc, Mutex};

use asupersync::Cx;
use asupersync::runtime::blocking_pool::BlockingPoolHandle;
use asupersync::sync::{LockError, Mutex as AsyncMutex, OwnedMutexGuard};
#[cfg(not(feature = "native-runtime"))]
use ft_api::{FrankenTorchSession, quantize_per_output_channel_i8};
#[cfg(not(feature = "native-runtime"))]
use ft_autograd::TensorNodeId;
#[cfg(not(feature = "native-runtime"))]
use ft_core::{DType, Device, ExecutionMode, TensorMeta};
#[cfg(not(feature = "native-runtime"))]
use tokenizers::{Tokenizer, TruncationParams};
use wide::f32x8;

use frankensearch_core::error::{SearchError, SearchResult};
use frankensearch_core::traits::{RerankDocument, RerankScore, SyncRerank};

#[cfg(feature = "native-runtime")]
mod runtime;
#[cfg(feature = "native-runtime")]
pub(crate) mod tokenizer;
#[cfg(feature = "native-runtime")]
pub(crate) use runtime::build_model;
#[cfg(feature = "native-runtime")]
use runtime::quantize_per_output_channel_i8;
#[cfg(feature = "native-runtime")]
use tokenizer::{NativeTokenizer as Tokenizer, PaddingParams, TruncationParams};

/// Observation of the existing public certificate execution, never another engine.
#[cfg(test)]
pub(crate) mod certificate_trace {
    use std::cell::RefCell;
    use std::io::Write;
    use std::path::PathBuf;

    struct Record {
        label: String,
        shape: Vec<usize>,
        dtype: &'static str,
        bytes: Vec<u8>,
    }

    struct Recorder {
        directory: PathBuf,
        records: Vec<Record>,
        bytes: usize,
        detail: bool,
    }

    thread_local! {
        static RECORDER: RefCell<Option<Recorder>> = const { RefCell::new(None) };
    }

    pub struct Guard;

    pub fn begin() -> Option<Guard> {
        let directory = PathBuf::from(std::env::var_os("FSFS_NATIVE_CERTIFICATE_TRACE_DIR")?);
        // create_dir refuses an existing directory, including a symlink.
        std::fs::create_dir(&directory).expect("create new certificate trace directory");
        RECORDER.with(|slot| {
            let mut slot = slot.borrow_mut();
            assert!(slot.is_none(), "certificate trace already active");
            *slot = Some(Recorder {
                directory,
                records: Vec::new(),
                bytes: 0,
                detail: false,
            });
        });
        Some(Guard)
    }

    pub fn active() -> bool {
        RECORDER.with(|slot| slot.borrow().is_some())
    }

    pub fn detail(enabled: bool) {
        RECORDER.with(|slot| {
            if let Some(recorder) = slot.borrow_mut().as_mut() {
                recorder.detail = enabled;
            }
        });
    }

    fn record(label: &str, shape: &[usize], dtype: &'static str, bytes: Vec<u8>) {
        RECORDER.with(|slot| {
            if let Some(recorder) = slot.borrow_mut().as_mut() {
                recorder.bytes += bytes.len();
                assert!(
                    recorder.bytes <= 32 * 1024 * 1024,
                    "certificate trace exceeded 32 MiB"
                );
                recorder.records.push(Record {
                    label: label.to_owned(),
                    shape: shape.to_vec(),
                    dtype,
                    bytes,
                });
            }
        });
    }

    pub fn floats(label: &str, shape: &[usize], values: &[f32]) {
        if active() {
            assert_eq!(shape.iter().product::<usize>(), values.len());
            record(
                label,
                shape,
                "f32-le",
                values
                    .iter()
                    .flat_map(|v| v.to_bits().to_le_bytes())
                    .collect(),
            );
        }
    }

    pub fn detailed(label: &str, shape: &[usize], values: &[f32]) {
        if RECORDER.with(|slot| slot.borrow().as_ref().is_some_and(|r| r.detail)) {
            floats(label, shape, values);
        }
    }

    pub fn ids(label: &str, values: &[i64]) {
        if active() {
            record(
                label,
                &[values.len()],
                "i64-le",
                values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            );
        }
    }

    impl Guard {
        pub(crate) fn flush(self) {
            let recorder = RECORDER
                .with(|slot| slot.borrow_mut().take())
                .expect("active trace");
            let mut metadata = Vec::new();
            for (ordinal, record) in recorder.records.into_iter().enumerate() {
                let filename = format!("{ordinal:04}.bin");
                let mut file = std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(recorder.directory.join(&filename))
                    .expect("create trace record");
                file.write_all(&record.bytes).expect("write trace record");
                metadata.push(serde_json::json!({
                    "ordinal": ordinal, "label": record.label, "shape": record.shape,
                    "dtype": record.dtype, "file": filename,
                }));
            }
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(recorder.directory.join("manifest.json"))
                .expect("create trace manifest");
            serde_json::to_writer_pretty(&mut file, &metadata).expect("write trace manifest");
            drop(self);
        }
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            RECORDER.with(|slot| {
                let _ = slot.borrow_mut().take();
            });
        }
    }
}

const H: usize = 384;
const RERANKER_LAYERS: usize = 6;
const NH: usize = 12;
const HD: usize = H / NH; // 32
const INTER: usize = 4 * H; // 1536 — FFN intermediate width
#[cfg(not(feature = "native-runtime"))]
const EPS: f64 = 1.0e-12;
const EPS_F32: f32 = 1.0e-12;
const ATTN_SCALE_F32: f32 = 0.176_776_69;
const CLS_Q_CACHE_MIN_SEQ: usize = 256;
pub(crate) const DEFAULT_MAX_LENGTH: usize = 512;
/// Token budget per batched forward. Documents are reranked in chunks whose total
/// token count stays under this cap so the chunk's attention intermediates (which
/// co-exist on the tape until the per-chunk truncate) stay memory-bounded, while
/// still giving the int8 GEMM a large enough row count to amortize weight loads.
/// A single document longer than this is still processed alone (one-doc chunk).
const MAX_BATCH_TOKENS: usize = 2048;
/// Max per-document sequence length that the tape-free raw forward path handles.
/// The raw path's attention is itself a cache-blocking `gemm` bmm now (see
/// [`fused_attention`]), so it has no per-query disadvantage at long sequences —
/// it's strictly the tape path minus the per-op tape overhead, plus the CLS-only
/// final layer. We therefore route everything up to the default max length through
/// it; only configurations with a larger `max_length` fall back to the tape bmm
/// path. (Was 384, the crossover of the OLD per-query fused attention vs the tape
/// bmm — obsolete since the raw attention became a gemm.)
const FUSED_ATTN_MAX_SEQ: usize = DEFAULT_MAX_LENGTH;
const MODEL_NAME: &str = "ms-marco-minilm-l-6-v2";
/// Bump when the registered tokenizer, numerical, or scoring policy changes.
#[cfg(not(feature = "native-runtime"))]
const REGISTERED_RERANKER_EXECUTION_REVISION: &str =
    "frankentorch-ms-marco-minilm-int8-f32-longest-first-cls-sigmoid-v1";
#[cfg(feature = "native-runtime")]
const REGISTERED_RERANKER_EXECUTION_REVISION: &str =
    "runtime-ms-marco-minilm-int8-f32-longest-first-cls-sigmoid-v1";
pub(crate) const SAFETENSORS_PRIMARY: &str = "model_f32.safetensors";
pub(crate) const SAFETENSORS_FALLBACK: &str = "model.safetensors";
pub(crate) const TOKENIZER_JSON: &str = "tokenizer.json";

fn rerank_err(ctx: &str, e: impl std::fmt::Display) -> SearchError {
    SearchError::RerankFailed {
        model: MODEL_NAME.to_owned(),
        source: format!("{ctx}: {e}").into(),
    }
}

fn reject_unregistered_reranker_weights(model_dir: &Path) -> SearchResult<()> {
    let shadow = model_dir.join(SAFETENSORS_PRIMARY);
    match fs::symlink_metadata(&shadow) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(SearchError::ModelLoadFailed {
            path: shadow,
            source: error.into(),
        }),
        Ok(_) => Err(SearchError::ModelLoadFailed {
            path: shadow,
            source: "unregistered preferred weights cannot replace the pinned MS MARCO producer"
                .into(),
        }),
    }
}

fn read_registered_reranker_artifact(
    model_dir: &Path,
    artifact: &frankensearch_embed::model_manifest::ModelFile,
) -> SearchResult<Vec<u8>> {
    let path = model_dir.join(&artifact.name);
    let failure = |error: std::io::Error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            SearchError::ModelNotFound {
                name: format!("missing registered reranker artifact: {}", artifact.name),
            }
        } else {
            SearchError::ModelLoadFailed {
                path: path.clone(),
                source: error.into(),
            }
        }
    };
    let metadata = fs::symlink_metadata(&path).map_err(failure)?;
    if !metadata.file_type().is_file() {
        return Err(SearchError::ModelLoadFailed {
            path,
            source:
                "registered reranker artifact must be a regular file, not a symlink or special node"
                    .into(),
        });
    }
    if metadata.len() != artifact.size {
        return Err(SearchError::HashMismatch {
            path,
            expected: format!("{} bytes", artifact.size),
            actual: format!("{} bytes", metadata.len()),
        });
    }
    let read_limit = artifact
        .size
        .checked_add(1)
        .ok_or_else(|| SearchError::InvalidConfig {
            field: "reranker.artifact_size".to_owned(),
            value: artifact.name.clone(),
            reason: "registered artifact size exceeds the bounded reader".to_owned(),
        })?;
    let capacity = usize::try_from(read_limit).map_err(|_| SearchError::InvalidConfig {
        field: "reranker.artifact_size".to_owned(),
        value: artifact.name.clone(),
        reason: "registered artifact size exceeds the addressable buffer".to_owned(),
    })?;
    let mut bytes = Vec::with_capacity(capacity);
    fs::File::open(&path)
        .map_err(failure)?
        .take(read_limit)
        .read_to_end(&mut bytes)
        .map_err(failure)?;
    let actual = frankensearch_core::sha256_checksum(&bytes);
    let expected = format!("sha256:{}", artifact.sha256);
    if u64::try_from(bytes.len()).ok() != Some(artifact.size) || actual != expected {
        return Err(SearchError::HashMismatch {
            path,
            expected: format!("{} bytes / {expected}", artifact.size),
            actual: format!("{} bytes / {actual}", bytes.len()),
        });
    }
    Ok(bytes)
}

fn registered_reranker_cache_contract(
    manifest: &frankensearch_embed::model_manifest::ModelManifest,
    execution_revision: &str,
) -> SearchResult<String> {
    manifest.validate()?;
    if !manifest.is_production_ready() || execution_revision.is_empty() {
        return Err(SearchError::InvalidConfig {
            field: "reranker.manifest".to_owned(),
            value: manifest.id.clone(),
            reason: "registered reranker cache identity requires pinned artifact checksums and an execution revision"
                .to_owned(),
        });
    }
    let bytes = serde_json::to_vec(&(
        manifest,
        execution_revision,
        env!("CARGO_PKG_VERSION"),
        DEFAULT_MAX_LENGTH,
        RERANKER_LAYERS,
    ))
    .map_err(|error| SearchError::InvalidConfig {
        field: "reranker.cache_contract".to_owned(),
        value: manifest.id.clone(),
        reason: format!("cannot encode registered reranker contract: {error}"),
    })?;
    Ok(frankensearch_core::sha256_checksum(&bytes))
}

fn index_to_i64(index: usize, ctx: &str) -> SearchResult<i64> {
    i64::try_from(index).map_err(|_| rerank_err(ctx, format!("index {index} exceeds i64::MAX")))
}

// Adapted from wide 1.7.0's f32x8::exp, polynomial_5 and vm_pow2n.
// Alteration: explicitly separate multiplication and addition on every target;
// construct exponent bits through safe scalar lane access.
//
// Copyright (c) 2020 Daniel "Lokathor" Gee.
//
// This software is provided 'as-is', without any express or implied
// warranty.  In no event will the authors be held liable for any damages
// arising from the use of this software.
//
// Permission is granted to anyone to use this software for any purpose,
// including commercial applications, and to alter it and redistribute it
// freely, subject to the following restrictions:
//
// 1. The origin of this software must not be misrepresented; you must not
// claim that you wrote the original software. If you use this software
// in a product, an acknowledgment in the product documentation would be
// appreciated but is not required.
// 2. Altered source versions must be plainly marked as such, and must not be
// misrepresented as being the original software.
// 3. This notice may not be removed or altered from any source distribution.

/// Preserve the non-FMA x86 exponential's rounding on every vector target.
/// `wide::exp` uses fused operations on NEON, which changes model output bits.
/// Keep this expression tree: reassociation or `mul_add` changes the producer.
#[inline]
fn exp_vec8_non_fused(input: f32x8) -> f32x8 {
    fn pow2(exponents: f32x8) -> f32x8 {
        f32x8::new(exponents.to_array().map(|n| {
            debug_assert!((-150.0..=127.0).contains(&n));
            if n < -149.0 {
                0.0
            } else if n < -126.0 {
                // Adding 2^23 encodes an integral shift (0..=22) in the
                // mantissa, without a float-to-integer conversion.
                let shift = (n + 149.0 + 8_388_608.0).to_bits() & 0x007f_ffff;
                f32::from_bits(1_u32 << shift)
            } else {
                f32::from_bits((n + (127.0 + 8_388_608.0)).to_bits() << 23)
            }
        }))
    }

    let lanes = input.to_array();
    // Exceptional lanes have fixed outputs. Sanitize them before reduction so
    // the exponent construction only receives finite, bounded integers.
    let bounded = f32x8::new(lanes.map(|x| {
        if (-103.63..=88.723).contains(&x) {
            x
        } else {
            0.0
        }
    }));
    let exponent = (bounded * f32x8::LOG2_E).round_ties_even();
    let max_exponent = f32x8::splat(127.0);
    let scale = pow2((exponent - max_exponent).max(f32x8::ZERO));
    let power = pow2(exponent.min(max_exponent));
    let reduced = bounded - exponent * f32x8::splat(0.693_359_4);
    let reduced = reduced - exponent * f32x8::splat(-2.121_944_4e-4);
    let squared = reduced * reduced;
    let fourth = squared * squared;
    let pair_23 = f32x8::splat(1.0 / 120.0) * reduced + f32x8::splat(1.0 / 24.0);
    let pair_45 = f32x8::splat(1.0 / 5040.0) * reduced + f32x8::splat(1.0 / 720.0);
    let pair_01 = f32x8::splat(1.0 / 6.0) * reduced + f32x8::splat(1.0 / 2.0);
    let polynomial = pair_23 * squared + (pair_45 * fourth + pair_01);
    let increment = polynomial * squared + reduced;
    let result = ((increment + f32x8::ONE) * scale * power).to_array();
    f32x8::new(std::array::from_fn(|i| {
        if lanes[i].is_nan() {
            f32::from_bits(0x7fc0_0101)
        } else if lanes[i] > 88.723 {
            f32::INFINITY
        } else if lanes[i] < -103.63 {
            0.0
        } else {
            result[i]
        }
    }))
}

// Adapted from Arm optimized-routines expf.c and exp2f_data.c at
// f2e4faf58c6c671154f472a76eaaa977bb36c870. Modified to spell out the five
// fused operations used by the validated GNU x86 producer, including range
// reduction, rather than relying on compiler contraction or host libm.
// The final f32 rounding is part of this scalar producer's arithmetic.
//
// MIT License
// Copyright (c) 1999-2022, Arm Limited.
// Copyright (c) 2017-2025, Arm Limited.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#[inline]
fn scalar_exp_fma(input: f32) -> f32 {
    const TABLE: [u64; 32] = [
        0x3ff0_0000_0000_0000,
        0x3fef_d9b0_d315_8574,
        0x3fef_b558_6cf9_890f,
        0x3fef_9301_d012_5b51,
        0x3fef_72b8_3c7d_517b,
        0x3fef_5487_3168_b9aa,
        0x3fef_387a_6e75_6238,
        0x3fef_1e9d_f51f_dee1,
        0x3fef_06fe_0a31_b715,
        0x3fee_f1a7_373a_a9cb,
        0x3fee_dea6_4c12_3422,
        0x3fee_ce08_6061_892d,
        0x3fee_bfda_d536_2a27,
        0x3fee_b42b_569d_4f82,
        0x3fee_ab07_dd48_5429,
        0x3fee_a47e_b03a_5585,
        0x3fee_a09e_667f_3bcd,
        0x3fee_9f75_e8ec_5f74,
        0x3fee_a114_73eb_0187,
        0x3fee_a589_994c_ce13,
        0x3fee_ace5_422a_a0db,
        0x3fee_b737_b0cd_c5e5,
        0x3fee_c491_82a3_f090,
        0x3fee_d503_b23e_255d,
        0x3fee_e89f_995a_d3ad,
        0x3fee_ff76_f2fb_5e47,
        0x3fef_199b_dd85_529c,
        0x3fef_3720_dcef_9069,
        0x3fef_5818_dcfb_a487,
        0x3fef_7c97_337b_9b5f,
        0x3fef_a4af_a2a4_90da,
        0x3fef_d076_5b6e_4540,
    ];
    const INV_LN2_SCALED: f64 = f64::from_bits(0x4047_1547_652b_82fe);
    const SHIFT: f64 = f64::from_bits(0x4338_0000_0000_0000);
    const CUBIC: f64 = f64::from_bits(0x3ebc_6af8_4b91_2394);
    const QUADRATIC: f64 = f64::from_bits(0x3f2e_bfce_50fa_c4f3);
    const LINEAR: f64 = f64::from_bits(0x3f96_2e42_ff0c_52d6);

    if input.is_nan() {
        return input + input;
    }
    if input > f32::from_bits(0x42b1_7217) {
        return f32::INFINITY;
    }
    if input < f32::from_bits(0xc2cf_f1b4) {
        return 0.0;
    }
    let value = f64::from(input);
    let shifted = INV_LN2_SCALED.mul_add(value, SHIFT);
    let exponent_bits = shifted.to_bits();
    let exponent = shifted - SHIFT;
    let reduced = INV_LN2_SCALED.mul_add(value, -exponent);
    let table_index = usize::from(exponent_bits.to_le_bytes()[0] & 31);
    let scale = f64::from_bits(TABLE[table_index].wrapping_add(exponent_bits.wrapping_shl(47)));
    let high = CUBIC.mul_add(reduced, QUADRATIC);
    let low = LINEAR.mul_add(reduced, 1.0);
    let polynomial = high.mul_add(reduced * reduced, low);
    // The algorithm intentionally rounds its double-precision result once to f32.
    #[allow(clippy::cast_possible_truncation)]
    let rounded = (polynomial * scale) as f32;
    rounded
}

/// In-place fused scale + numerically-stable softmax for one attention-score row.
/// Computes `softmax(scale · row)` over `row` (one head's query position), using
/// the 8-wide non-fused polynomial `exp` (~1-2 ULP) and a scalar tail with
/// explicit fused operations matching the qualified GNU producer.
/// `scale > 0`, so the argmax (hence the stabilising max-subtraction) is
/// unchanged by the scale: `exp(scale·(x − max)) == exp(scale·x)/exp(scale·max)`.
fn softmax_row_fused(row: &mut [f32], scale: f32) {
    let n = row.len();
    let mut max_raw = f32::NEG_INFINITY;
    for &x in row.iter() {
        max_raw = max_raw.max(x);
    }
    let max_v = f32x8::splat(max_raw);
    let scale_v = f32x8::splat(scale);
    let mut sum_v = f32x8::splat(0.0);
    let mut i = 0;
    // Issue 4 independent exps per iteration so the core overlaps their latency (the
    // exp is a long-latency polynomial that starves a one-group-in-flight loop). A
    // single accumulator added in the base loop's exact order keeps sum_v
    // BIT-IDENTICAL — only the exp scheduling changes. The attention softmax is the
    // dominant growing frame (~24% of the forward at seq 512); this pays a clean
    // ~3.9% there (bench softmax_exp_ilp), where it matters, and is within noise at
    // shorter rows (where softmax is a small fraction). A 4-accumulator variant that
    // breaks the sum chain wins LESS, confirming the bottleneck is exp latency (not
    // the reduction), so the bit-identical single-accumulator form is also the fastest.
    while i + 32 <= n {
        let e0 = exp_vec8_non_fused((f32x8_from_slice(&row[i..i + 8]) - max_v) * scale_v);
        let e1 = exp_vec8_non_fused((f32x8_from_slice(&row[i + 8..i + 16]) - max_v) * scale_v);
        let e2 = exp_vec8_non_fused((f32x8_from_slice(&row[i + 16..i + 24]) - max_v) * scale_v);
        let e3 = exp_vec8_non_fused((f32x8_from_slice(&row[i + 24..i + 32]) - max_v) * scale_v);
        row[i..i + 8].copy_from_slice(&e0.to_array());
        row[i + 8..i + 16].copy_from_slice(&e1.to_array());
        row[i + 16..i + 24].copy_from_slice(&e2.to_array());
        row[i + 24..i + 32].copy_from_slice(&e3.to_array());
        sum_v += e0;
        sum_v += e1;
        sum_v += e2;
        sum_v += e3;
        i += 32;
    }
    while i + 8 <= n {
        let e = exp_vec8_non_fused((f32x8_from_slice(&row[i..i + 8]) - max_v) * scale_v);
        row[i..i + 8].copy_from_slice(&e.to_array());
        sum_v += e;
        i += 8;
    }
    let mut sum: f32 = sum_v.to_array().iter().sum();
    while i < n {
        let e = scalar_exp_fma((row[i] - max_raw) * scale);
        row[i] = e;
        sum += e;
        i += 1;
    }
    let inv = 1.0 / sum;
    for x in row.iter_mut() {
        *x *= inv;
    }
}

/// Fused scale + softmax over the last dim of the attention scores `[rows, n]`
/// (row-major), returning the same buffer/layout. Replaces the separate
/// `mul_scalar` + `tensor_softmax` tape ops with one vectorized pass.
///
/// Profiling showed the attention softmax is the dominant *growing* f32 frame —
/// ~24% of the per-doc forward wall-clock at seq 512 (12·S² scalar `expf` calls,
/// which ONNX/MLAS fuses + vectorizes). Softmax normalisation makes the ~1e-6
/// relative exp error immaterial to the ranking (validated against the
/// numpy/ONNX reference: ranking + logit tolerance unchanged). Rows are
/// independent, so they parallelize across the forward's ambient rayon pool —
/// matching the multicore the stock softmax kernel had. This stays intra-forward
/// (the doc loop is sequential), so the nested-rayon + `Mutex` deadlock class
/// remains closed by construction.
fn fast_softmax_inplace(data: &mut [f32], rows: usize, n: usize, scale: f32) {
    debug_assert_eq!(data.len(), rows * n);
    if n == 0 {
        return;
    }
    // Parallelize only when there is enough work to amortise the fan-out and a
    // pool is actually available; otherwise stay serial (small seq / 1 thread).
    #[cfg(not(feature = "native-runtime"))]
    if rows >= 8 && rows * n >= 8192 && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        data.par_chunks_exact_mut(n)
            .for_each(|row| softmax_row_fused(row, scale));
        return;
    }
    data.chunks_exact_mut(n)
        .for_each(|row| softmax_row_fused(row, scale));
}

/// Exact-form GELU `0.5·x·(1 + erf(x/√2))` for one f32x8 lane group, with `erf`
/// from the Abramowitz–Stegun 7.1.26 rational×exp approximation (max abs error
/// 1.5e-7 — at the f32 precision floor, so indistinguishable from libm `erff` for
/// ranking). `erf` is odd, so it is evaluated on `|z|` and the sign is reapplied.
#[inline]
fn gelu_vec8(x: f32x8) -> f32x8 {
    const C: f32 = std::f32::consts::FRAC_1_SQRT_2;
    let one = f32x8::splat(1.0);
    let z = x * f32x8::splat(C);
    let az = z.abs();
    let t = one / (one + f32x8::splat(0.327_591_1) * az);
    // erf poly = t·(a1 + t·(a2 + t·(a3 + t·(a4 + t·a5))))  (A–S 7.1.26)
    let a1 = f32x8::splat(0.254_829_6);
    let a2 = f32x8::splat(-0.284_496_73);
    let a3 = f32x8::splat(1.421_413_7);
    let a4 = f32x8::splat(-1.453_152);
    let a5 = f32x8::splat(1.061_405_4);
    let poly = t * (a1 + t * (a2 + t * (a3 + t * (a4 + t * a5))));
    let erf_abs = one - poly * exp_vec8_non_fused(-(z * z));
    let erf = erf_abs.copysign(z);
    f32x8::splat(0.5) * x * (one + erf)
}

/// Scalar GELU matching [`gelu_vec8`] (same A–S erf) for the < 8-element tail.
#[inline]
fn gelu_scalar(x: f32) -> f32 {
    const C: f32 = std::f32::consts::FRAC_1_SQRT_2;
    let z = x * C;
    let az = z.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * az);
    let poly = t
        * (0.254_829_6
            + t * (-0.284_496_73 + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4))));
    let erf = (1.0 - poly * (-(z * z)).exp()).copysign(z);
    0.5 * x * (1.0 + erf)
}

/// Vectorized exact-GELU over a flat activation buffer, in place. Replaces the
/// `tensor_gelu` tape op (scalar libm `erff`) — profiling put GELU at ~10-14% of
/// the per-doc forward (a wide `[m, 1536]` elementwise transcendental). GELU is
/// elementwise so chunks are independent and parallelize across the forward's
/// rayon pool. A–S erf keeps the result within ~1e-7 of exact, so the ranking is
/// unchanged (validated against the numpy/ONNX reference).
fn fast_gelu_inplace(data: &mut [f32]) {
    let process = |chunk: &mut [f32]| {
        let n = chunk.len();
        let mut i = 0;
        // Process 4 independent f32x8 lane groups per iteration. GELU is a pure
        // elementwise map (no cross-lane reduction), so the four gelu_vec8 chains
        // are independent — issuing them back-to-back lets the core overlap their
        // latency (the erf Horner poly + exp, high-latency but pipelined) instead of
        // stalling one group at a time. Byte-identical to a one-group loop (same op
        // at the same position); measured ~4-5% faster on the in-cache FFN GELU
        // widths, fading toward memory-bound at multi-MB buffers (bench `gelu_ilp`).
        while i + 32 <= n {
            let g0 = gelu_vec8(f32x8_from_slice(&chunk[i..i + 8]));
            let g1 = gelu_vec8(f32x8_from_slice(&chunk[i + 8..i + 16]));
            let g2 = gelu_vec8(f32x8_from_slice(&chunk[i + 16..i + 24]));
            let g3 = gelu_vec8(f32x8_from_slice(&chunk[i + 24..i + 32]));
            chunk[i..i + 8].copy_from_slice(&g0.to_array());
            chunk[i + 8..i + 16].copy_from_slice(&g1.to_array());
            chunk[i + 16..i + 24].copy_from_slice(&g2.to_array());
            chunk[i + 24..i + 32].copy_from_slice(&g3.to_array());
            i += 32;
        }
        while i + 8 <= n {
            let g = gelu_vec8(f32x8_from_slice(&chunk[i..i + 8]));
            chunk[i..i + 8].copy_from_slice(&g.to_array());
            i += 8;
        }
        while i < n {
            chunk[i] = gelu_scalar(chunk[i]);
            i += 1;
        }
    };
    #[cfg(not(feature = "native-runtime"))]
    if data.len() >= 8192 && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        // Elementwise, so any chunking is correct; keep chunks a multiple of 8 so
        // only the final chunk has a scalar tail.
        data.par_chunks_mut(2048).for_each(process);
        return;
    }
    process(data);
}

#[inline]
fn f32x8_from_slice(slice: &[f32]) -> f32x8 {
    let mut buf = [0.0f32; 8];
    buf.copy_from_slice(&slice[..8]);
    f32x8::new(buf)
}

#[inline]
fn dot_hd(q: &[f32], k: &[f32]) -> f32 {
    debug_assert_eq!(q.len(), HD);
    debug_assert_eq!(k.len(), HD);
    (f32x8_from_slice(&q[0..]) * f32x8_from_slice(&k[0..])
        + f32x8_from_slice(&q[8..]) * f32x8_from_slice(&k[8..])
        + f32x8_from_slice(&q[16..]) * f32x8_from_slice(&k[16..])
        + f32x8_from_slice(&q[24..]) * f32x8_from_slice(&k[24..]))
    .reduce_add()
}

#[inline]
fn q_lanes(q: &[f32]) -> [f32x8; 4] {
    debug_assert_eq!(q.len(), HD);
    [
        f32x8_from_slice(&q[0..]),
        f32x8_from_slice(&q[8..]),
        f32x8_from_slice(&q[16..]),
        f32x8_from_slice(&q[24..]),
    ]
}

#[inline]
fn dot_hd_q_lanes(q: [f32x8; 4], k: &[f32]) -> f32 {
    debug_assert_eq!(k.len(), HD);
    (q[0] * f32x8_from_slice(&k[0..])
        + q[1] * f32x8_from_slice(&k[8..])
        + q[2] * f32x8_from_slice(&k[16..])
        + q[3] * f32x8_from_slice(&k[24..]))
    .reduce_add()
}

fn weighted_value_sum_hd(qkv: &[f32], probs: &[f32], s_len: usize, head: usize, out: &mut [f32]) {
    debug_assert_eq!(probs.len(), s_len);
    debug_assert_eq!(out.len(), HD);
    const STRIDE: usize = 3 * H;
    let mut acc0 = f32x8::splat(0.0);
    let mut acc1 = f32x8::splat(0.0);
    let mut acc2 = f32x8::splat(0.0);
    let mut acc3 = f32x8::splat(0.0);
    for (j, &prob) in probs.iter().enumerate() {
        let p = f32x8::splat(prob);
        let base = j * STRIDE + 2 * H + head * HD;
        acc0 += p * f32x8_from_slice(&qkv[base..base + 8]);
        acc1 += p * f32x8_from_slice(&qkv[base + 8..base + 16]);
        acc2 += p * f32x8_from_slice(&qkv[base + 16..base + 24]);
        acc3 += p * f32x8_from_slice(&qkv[base + 24..base + 32]);
    }
    out[0..8].copy_from_slice(&acc0.to_array());
    out[8..16].copy_from_slice(&acc1.to_array());
    out[16..24].copy_from_slice(&acc2.to_array());
    out[24..32].copy_from_slice(&acc3.to_array());
}

/// Reusable per-document attention scratch. Holds the head-major repack operands and
/// the two `bmm` output buffers so a whole forward's worth of attention calls (every
/// document × every layer) reuse one set of allocations instead of allocating —
/// and zero-filling — fresh `Vec`s each call. The score buffer dominates (`NH·S²`),
/// so eliding its per-call realloc is the bulk of the win. Buffers only ever grow
/// (`ensure`), and every element each `bmm`/repack touches is overwritten, so reuse
/// is bit-identical to fresh allocation.
#[derive(Default)]
struct AttnScratch {
    q_hm: Vec<f32>,
    kt: Vec<f32>,
    v_hm: Vec<f32>,
    scores: Vec<f32>,
    ctx_hm: Vec<f32>,
}

impl AttnScratch {
    /// Grow (never shrink) every buffer to hold one document's full self-attention at
    /// sequence length `s_len`. The CLS-only path uses strict prefixes of these.
    fn ensure(&mut self, s_len: usize) {
        let hm = s_len * H; // NH * s_len * HD == s_len * H
        let sc = NH * s_len * s_len;
        if self.q_hm.len() < hm {
            self.q_hm.resize(hm, 0.0);
        }
        if self.kt.len() < hm {
            self.kt.resize(hm, 0.0);
        }
        if self.v_hm.len() < hm {
            self.v_hm.resize(hm, 0.0);
        }
        if self.scores.len() < sc {
            self.scores.resize(sc, 0.0);
        }
        if self.ctx_hm.len() < hm {
            self.ctx_hm.resize(hm, 0.0);
        }
    }
}

fn attention_product(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    rows: usize,
    inner: usize,
    cols: usize,
) {
    #[cfg(feature = "native-runtime")]
    for head in 0..NH {
        runtime::matmul(
            &a[head * rows * inner..(head + 1) * rows * inner],
            &b[head * inner * cols..(head + 1) * inner * cols],
            &mut out[head * rows * cols..(head + 1) * rows * cols],
            rows,
            inner,
            cols,
        );
    }
    #[cfg(not(feature = "native-runtime"))]
    {
        let lhs = TensorMeta::from_shape(vec![NH, rows, inner], DType::F32, Device::Cpu);
        let rhs = TensorMeta::from_shape(vec![NH, inner, cols], DType::F32, Device::Cpu);
        ft_api::bmm_tensor_contiguous_f32_into(a, b, &lhs, &rhs, out)
            .expect("attention bmm: shapes are internally consistent");
    }
}

/// Multi-head self-attention for one document, writing the `[s_len, H]` context into
/// `out`. `qkv` is the fused QKV linear output `[s_len, 3H]` (Q at column 0, K at
/// column H, V at column 2H).
///
/// The per-query `f32x8` kernel was cheap to launch (no tape, no per-head gemm) but
/// runs the S² inner loop one dot at a time, which dominates at seq ≥ 256 (it was
/// ~9× over the FLOP floor — a register-blocked GEMM does the same MACs far faster).
/// So repack each head's Q/K/V into the head-major layout the batched `bmm` kernel
/// (`gemm::sgemm`, cache-blocking) wants, do `QKᵀ` and ·V as two batched GEMMs with a
/// vectorized softmax between, and transpose the context back. The repacks and both
/// GEMM outputs land in the caller's reused `scratch`, so the hot loop does not
/// allocate. The `bmm` kernel parallelizes across the NH head-batches internally and
/// stays intra-forward, so the nested-rayon + `Mutex` deadlock class remains closed.
/// Bit-exact to the bmm tape path (within f32 reassociation) — validated by parity +
/// `forward_batch_matches_per_doc`.
fn fused_attention(
    scratch: &mut AttnScratch,
    qkv: &[f32],
    s_len: usize,
    scale: f32,
    out: &mut [f32],
) {
    debug_assert_eq!(qkv.len(), s_len * 3 * H);
    debug_assert_eq!(out.len(), s_len * H);
    if s_len == 0 {
        return;
    }
    const STRIDE: usize = 3 * H;
    scratch.ensure(s_len);
    let hm = s_len * H;
    let sc = NH * s_len * s_len;
    let AttnScratch {
        q_hm,
        kt,
        v_hm,
        scores,
        ctx_hm,
    } = scratch;
    let (q_hm, kt, v_hm) = (&mut q_hm[..hm], &mut kt[..hm], &mut v_hm[..hm]);
    let scores = &mut scores[..sc];
    let ctx_hm = &mut ctx_hm[..hm];
    // Repack into head-major operands: Q/V as [NH, S, HD], K transposed to [NH, HD, S]
    // so QKᵀ is a plain `bmm(Q, Kᵀ)`. Q/V are contiguous head-major copies.
    for j in 0..s_len {
        let base = j * STRIDE;
        for h in 0..NH {
            let hmj = (h * s_len + j) * HD;
            q_hm[hmj..hmj + HD].copy_from_slice(&qkv[base + h * HD..base + h * HD + HD]);
            v_hm[hmj..hmj + HD]
                .copy_from_slice(&qkv[base + 2 * H + h * HD..base + 2 * H + h * HD + HD]);
        }
    }
    // Kᵀ: each output row `kt[h, d, :]` is written sequentially (contiguous stores)
    // from the strided source column, instead of strided stores into kt.
    for h in 0..NH {
        for d in 0..HD {
            let col = H + h * HD + d;
            let row = &mut kt[h * HD * s_len + d * s_len..h * HD * s_len + d * s_len + s_len];
            for (j, slot) in row.iter_mut().enumerate() {
                *slot = qkv[j * STRIDE + col];
            }
        }
    }
    // scores[NH, S, S] = Q @ Kᵀ, then in-place fused-scale softmax over the last dim.
    attention_product(q_hm, kt, scores, s_len, HD, s_len);
    #[cfg(test)]
    certificate_trace::detailed("attention.scores", &[NH, s_len, s_len], scores);
    fast_softmax_inplace(scores, NH * s_len, s_len, scale);
    #[cfg(test)]
    certificate_trace::detailed("attention.softmax", &[NH, s_len, s_len], scores);
    // ctx_hm[NH, S, HD] = scores @ V.
    attention_product(scores, v_hm, ctx_hm, s_len, s_len, HD);
    // Transpose the head-major context back to token-major [S, H] into `out`.
    for h in 0..NH {
        for i in 0..s_len {
            let src = (h * s_len + i) * HD;
            out[i * H + h * HD..i * H + h * HD + HD].copy_from_slice(&ctx_hm[src..src + HD]);
        }
    }
}

/// Self-attention for the `[CLS]` query ONLY (token 0), writing its `[H]` context into
/// `out`.
///
/// The reranker's logit is read solely from `[CLS]` of the final layer, so the last
/// encoder layer never needs any other token's attention output. `[CLS]` still attends
/// to every key, but the operation is rank-1 per head: one `[HD]` query row scores all
/// keys, then one probability row weights the values. Running that directly over the
/// fused QKV buffer avoids the old head-major K/V repacks plus two tiny `bmm` launches
/// whose `m = 1` shape is below the GEMM kernel's useful blocking regime. The softmax
/// kernel and output layout stay the same; only the CLS-only final layer uses this path.
fn fused_attention_cls(
    scratch: &mut AttnScratch,
    qkv: &[f32],
    s_len: usize,
    scale: f32,
    out: &mut [f32],
) {
    debug_assert_eq!(qkv.len(), s_len * 3 * H);
    debug_assert_eq!(out.len(), H);
    if s_len == 0 {
        out.fill(0.0);
        return;
    }
    const STRIDE: usize = 3 * H;
    scratch.ensure(s_len);
    let sc = NH * s_len;
    for h in 0..NH {
        let row = &mut scratch.scores[h * s_len..(h + 1) * s_len];
        if s_len >= CLS_Q_CACHE_MIN_SEQ {
            let q = q_lanes(&qkv[h * HD..h * HD + HD]);
            for (j, slot) in row.iter_mut().enumerate() {
                let k_base = j * STRIDE + H + h * HD;
                *slot = dot_hd_q_lanes(q, &qkv[k_base..k_base + HD]);
            }
        } else {
            let q = &qkv[h * HD..h * HD + HD];
            for (j, slot) in row.iter_mut().enumerate() {
                let k_base = j * STRIDE + H + h * HD;
                *slot = dot_hd(q, &qkv[k_base..k_base + HD]);
            }
        }
    }
    let scores = &mut scratch.scores[..sc];
    fast_softmax_inplace(scores, NH, s_len, scale);
    for h in 0..NH {
        let row = &scores[h * s_len..(h + 1) * s_len];
        weighted_value_sum_hd(qkv, row, s_len, h, &mut out[h * HD..h * HD + HD]);
    }
}

/// A Linear layer's weights, statically quantized to int8 with per-output-channel
/// f32 scales, plus its f32 bias. The three buffers are `Arc`-shared so the parsed
/// weights are stored once and cloned cheaply into every pooled session.
#[derive(Clone)]
struct QLinear {
    /// Int8 weights. Row-major `[out, in]` when `packed` is false; NR=4
    /// panel-interleaved (from `pack_int8_weights_nr4`) when `packed` is true.
    w_i8: Arc<Vec<i8>>,
    /// Per-output-channel f32 dequantization scales (len `out`).
    w_scales: Arc<Vec<f32>>,
    /// f32 bias (len `out`).
    bias: Arc<Vec<f32>>,
    out: usize,
    in_: usize,
    /// Whether `w_i8` is NR=4-packed (pre-packed SDOT kernel) vs row-major.
    packed: bool,
}

/// Use the index's exact integer SIMD reduction on AVX2 hosts without VNNI.
/// Activation quantization is the same public frankentorch per-row operation:
/// its weight and activation helpers use identical max/scale/ties-even rules.
/// Keep the original dequantization order, including the separate bias add.
#[cfg(any(target_arch = "x86_64", feature = "native-runtime"))]
#[allow(clippy::cast_precision_loss)] // Same i32 -> f32 conversion as the incumbent kernel.
fn linear_int8_exact_dots(x: &[f32], m: usize, q: &QLinear) -> Vec<f32> {
    let (activations, scales) = quantize_per_output_channel_i8(x, m, q.in_);
    let mut output = vec![0.0; m * q.out];
    let row = |((output_row, activation_row), &activation_scale): ((&mut [f32], &[i8]), &f32)| {
        for ((value, weights), (&weight_scale, &bias)) in output_row
            .iter_mut()
            .zip(q.w_i8.chunks_exact(q.in_))
            .zip(q.w_scales.iter().zip(q.bias.iter()))
        {
            let sum = frankensearch_index::simd::dot_i8_i8(weights, activation_row);
            let mut dequantized = sum as f32 * activation_scale * weight_scale;
            dequantized += bias;
            *value = dequantized;
        }
    };
    #[cfg(not(feature = "native-runtime"))]
    {
        use rayon::prelude::*;
        output
            .par_chunks_mut(q.out)
            .zip(activations.par_chunks(q.in_))
            .zip(scales.par_iter())
            .for_each(row);
    }
    #[cfg(feature = "native-runtime")]
    output
        .chunks_exact_mut(q.out)
        .zip(activations.chunks_exact(q.in_))
        .zip(scales.iter())
        .for_each(row);
    output
}

/// Precision is selected at load time and belongs to the embedding producer's
/// identity. Reranking and the original native embedder keep their int8 path.
#[derive(Debug, Clone, Copy)]
pub(crate) enum LinearPrecision {
    Int8,
    F32,
}

#[derive(Clone)]
enum LinearWeights {
    Int8(QLinear),
    F32 {
        /// Transposed once at load: contiguous `[in, out]` for the raw BMM kernel.
        transposed: Arc<Vec<f32>>,
        bias: Arc<Vec<f32>>,
        out: usize,
        in_: usize,
    },
}

impl LinearWeights {
    fn from_f32(
        values: &[f32],
        bias: Vec<f32>,
        out: usize,
        in_: usize,
        precision: LinearPrecision,
    ) -> SearchResult<Self> {
        if out == 0 || in_ == 0 || in_.checked_mul(out) != Some(values.len()) || bias.len() != out {
            return Err(rerank_err(
                "linear.load",
                "invalid weight or bias dimensions",
            ));
        }
        match precision {
            LinearPrecision::Int8 => {
                let (w_i8, w_scales) = quantize_per_output_channel_i8(values, out, in_);
                #[cfg(feature = "native-runtime")]
                let packed = false;
                #[cfg(not(feature = "native-runtime"))]
                let packed = cfg!(target_arch = "aarch64") && out % 4 == 0 && in_ % 16 == 0;
                #[cfg(not(feature = "native-runtime"))]
                let w_i8 = if packed {
                    ft_api::pack_int8_weights_nr4(&w_i8, out, in_)
                } else {
                    w_i8
                };
                Ok(Self::Int8(QLinear {
                    w_i8: Arc::new(w_i8),
                    w_scales: Arc::new(w_scales),
                    bias: Arc::new(bias),
                    out,
                    in_,
                    packed,
                }))
            }
            LinearPrecision::F32 => {
                let mut transposed = vec![0.0; values.len()];
                for row in 0..out {
                    for col in 0..in_ {
                        transposed[col * out + row] = values[row * in_ + col];
                    }
                }
                Ok(Self::F32 {
                    transposed: Arc::new(transposed),
                    bias: Arc::new(bias),
                    out,
                    in_,
                })
            }
        }
    }

    fn forward(&self, x: &[f32], m: usize) -> SearchResult<Vec<f32>> {
        match self {
            Self::Int8(q) => {
                if m.checked_mul(q.in_) != Some(x.len()) {
                    return Err(rerank_err("linear.int8", "input dimensions disagree"));
                }
                #[cfg(feature = "native-runtime")]
                {
                    if q.packed || q.in_ > 131_071 {
                        return Err(rerank_err("linear.int8", "unsupported runtime int8 layout"));
                    }
                    Ok(linear_int8_exact_dots(x, m, q))
                }
                #[cfg(not(feature = "native-runtime"))]
                {
                    #[cfg(target_arch = "x86_64")]
                    if !q.packed
                    // Even all -128 products fit i32 below this bound. The
                    // registered BERT linears use widths 384 and 1536.
                    && q.in_ <= 131_071
                    && std::is_x86_feature_detected!("avx2")
                    && !(std::is_x86_feature_detected!("avx512vnni")
                        && std::is_x86_feature_detected!("avx512bw")
                        && std::is_x86_feature_detected!("avx512f"))
                    {
                        return Ok(linear_int8_exact_dots(x, m, q));
                    }
                    Ok(if q.packed {
                        ft_api::linear_int8_dynamic_prepacked_f32(
                            x,
                            m,
                            q.in_,
                            &q.w_i8,
                            &q.w_scales,
                            q.out,
                            Some(&q.bias),
                        )
                    } else {
                        ft_api::linear_int8_dynamic_f32(
                            x,
                            m,
                            q.in_,
                            &q.w_i8,
                            &q.w_scales,
                            q.out,
                            Some(&q.bias),
                        )
                    })
                }
            }
            Self::F32 {
                transposed,
                bias,
                out,
                in_,
            } => {
                if m.checked_mul(*in_) != Some(x.len()) {
                    return Err(rerank_err("linear.f32", "input dimensions disagree"));
                }
                #[cfg(feature = "native-runtime")]
                let mut y = {
                    let mut y = vec![0.0; m * *out];
                    runtime::matmul(x, transposed, &mut y, m, *in_, *out);
                    y
                };
                #[cfg(not(feature = "native-runtime"))]
                let mut y = {
                    let input = TensorMeta::from_shape(vec![1, m, *in_], DType::F32, Device::Cpu);
                    let weights =
                        TensorMeta::from_shape(vec![1, *in_, *out], DType::F32, Device::Cpu);
                    ft_api::bmm_tensor_contiguous_f32(x, transposed, &input, &weights)
                        .map_err(|e| rerank_err("linear.f32", e))?
                };
                for row in y.chunks_exact_mut(*out) {
                    for (value, offset) in row.iter_mut().zip(bias.iter()) {
                        *value += offset;
                    }
                }
                Ok(y)
            }
        }
    }
}

/// Owns the frankentorch session and the loaded weight tensors. Mutated during the
/// forward pass, so it lives behind a `Mutex` in `NativeReranker`.
pub(crate) struct Model {
    #[cfg(not(feature = "native-runtime"))]
    s: FrankenTorchSession,
    /// f32 leaf nodes for the non-Linear parameters (`word/position/token_type`
    /// embeddings and every `LayerNorm` weight/bias) — these stay in f32.
    #[cfg(not(feature = "native-runtime"))]
    w: HashMap<String, TensorNodeId>,
    /// Precision-selected Linear weights (attention QKV/output, FFN, pooler,
    /// classifier), keyed by the layer prefix (the weight name minus `.weight`).
    qw: HashMap<String, LinearWeights>,
    /// Raw `LayerNorm` parameters. The tape-free runtime profile also retains
    /// the original token, type and position embedding buffers here.
    raw_params: HashMap<String, Arc<Vec<f32>>>,
    /// Contiguous encoder-layer count attested by the loaded weight set.
    encoder_layers: usize,
    /// Autograd tape node count captured right after the persistent weights are
    /// loaded. Each forward pass truncates the tape back to this boundary to free
    /// that pass's intermediate activations, so the session does not grow
    /// unbounded across many rerank calls (a single long-doc forward can allocate
    /// ~25 MB attention tensors per layer; without truncation they would
    /// accumulate for the life of the process).
    #[cfg(not(feature = "native-runtime"))]
    weights_boundary: usize,
}

impl Model {
    pub(crate) const fn encoder_layers(&self) -> usize {
        self.encoder_layers
    }

    #[cfg(not(feature = "native-runtime"))]
    fn g(&self, name: &str) -> SearchResult<TensorNodeId> {
        self.w
            .get(name)
            .copied()
            .ok_or_else(|| rerank_err("weights", format!("missing weight tensor {name}")))
    }

    /// `y = layer(x)` directly on raw f32 buffers (no tape node), using the
    /// precision selected by the producer at load time.
    fn linear_raw(&self, x: &[f32], m: usize, prefix: &str) -> SearchResult<Vec<f32>> {
        let q = self
            .qw
            .get(prefix)
            .ok_or_else(|| rerank_err("linear_raw", format!("missing linear weights {prefix}")))?;
        q.forward(x, m)
    }

    /// `layer_norm(a + b)` on raw f32 buffers.
    fn add_ln_raw(&self, a: &[f32], b: &[f32], m: usize, prefix: &str) -> SearchResult<Vec<f32>> {
        let w = self
            .raw_params
            .get(&format!("{prefix}.weight"))
            .ok_or_else(|| rerank_err("add_ln_raw", format!("missing {prefix}.weight")))?;
        let bias = self
            .raw_params
            .get(&format!("{prefix}.bias"))
            .ok_or_else(|| rerank_err("add_ln_raw", format!("missing {prefix}.bias")))?;
        #[cfg(feature = "native-runtime")]
        return runtime::add_layer_norm(a, b, w, bias, m);
        #[cfg(not(feature = "native-runtime"))]
        Ok(ft_api::add_layer_norm_forward_f32(
            a,
            b,
            Some(w),
            Some(bias),
            m,
            H,
            EPS_F32,
        ))
    }

    /// One encoder layer entirely on raw f32 buffers — no tape nodes or session
    /// round-trips. The loaded precision selects int8 or F32 linears; attention,
    /// add+LN and vectorized GELU use the same kernels as the tape path.
    /// Self-attention is per document (each `[lenₙ, H]` slice) via
    /// [`fused_attention`], so this path is for chunks where every doc is short. The
    /// `scratch` is reused across documents and layers to avoid per-call allocation.
    fn encoder_layer_raw(
        &self,
        emb: &[f32],
        total: usize,
        offsets: &[usize],
        lens: &[usize],
        p: &str,
        scale: f32,
        scratch: &mut AttnScratch,
    ) -> SearchResult<Vec<f32>> {
        // Fused QKV projection (batched over all the chunk's tokens).
        // Fused QKV projection output shape: [total, 3H].
        let qkv = self.linear_raw(emb, total, &format!("{p}.attention.self.qkv"))?;
        #[cfg(test)]
        certificate_trace::detailed("layer.qkv", &[total, 3 * H], &qkv);
        // Per-document self-attention written straight into one re-concatenated
        // [total, H] context (no per-doc temporary).
        let mut ctx = vec![0.0f32; total * H];
        for (&off, &len) in offsets.iter().zip(lens) {
            let qkv_doc = &qkv[off * 3 * H..(off + len) * 3 * H];
            fused_attention(
                scratch,
                qkv_doc,
                len,
                scale,
                &mut ctx[off * H..(off + len) * H],
            );
        }
        let attn = self.linear_raw(&ctx, total, &format!("{p}.attention.output.dense"))?;
        #[cfg(test)]
        {
            certificate_trace::detailed("layer.context", &[total, H], &ctx);
            certificate_trace::detailed("layer.attention_projection", &[total, H], &attn);
        }
        let emb = self.add_ln_raw(
            emb,
            &attn,
            total,
            &format!("{p}.attention.output.LayerNorm"),
        )?;
        // FFN: [total, H] -> [total, INTER] -> GELU -> [total, H].
        let mut inter = self.linear_raw(&emb, total, &format!("{p}.intermediate.dense"))?;
        #[cfg(test)]
        {
            certificate_trace::detailed("layer.attention_norm", &[total, H], &emb);
            certificate_trace::detailed("layer.ffn_projection", &[total, INTER], &inter);
        }
        debug_assert_eq!(inter.len(), total * INTER);
        fast_gelu_inplace(&mut inter);
        #[cfg(test)]
        certificate_trace::detailed("layer.gelu", &[total, INTER], &inter);
        let ffn = self.linear_raw(&inter, total, &format!("{p}.output.dense"))?;
        #[cfg(test)]
        certificate_trace::detailed("layer.ffn_output", &[total, H], &ffn);
        self.add_ln_raw(&emb, &ffn, total, &format!("{p}.output.LayerNorm"))
    }

    /// The FINAL encoder layer, computing ONLY each document's `[CLS]` row.
    ///
    /// The pooler reads the logit from `[CLS]` of the last layer alone, so the other
    /// tokens' layer outputs are dead. The QKV projection still runs over all tokens
    /// (CLS attends to every key, so K/V are needed in full), but attention is the
    /// CLS-query-only [`fused_attention_cls`], and the attn-out projection, residual
    /// add+LN, and the whole FFN then run on just `n_docs` rows (one `[CLS]` per doc)
    /// instead of `total`. Returns `[n_docs, H]` — exactly the pooler's input, so no
    /// post-hoc CLS gather is needed. Bit-exact to the `[CLS]` rows of
    /// [`encoder_layer_raw`] (same kernels, same reductions).
    fn encoder_layer_cls(
        &self,
        emb: &[f32],
        offsets: &[usize],
        lens: &[usize],
        total: usize,
        p: &str,
        scale: f32,
        scratch: &mut AttnScratch,
    ) -> SearchResult<Vec<f32>> {
        let n_docs = lens.len();
        // Fused QKV over all tokens (K/V needed in full for the CLS query's attention).
        // Fused QKV projection output shape: [total, 3H].
        let qkv = self.linear_raw(emb, total, &format!("{p}.attention.self.qkv"))?;
        // CLS-only self-attention per document written straight into a compact
        // [n_docs, H] context.
        let mut ctx = vec![0.0f32; n_docs * H];
        for (n, (&off, &len)) in offsets.iter().zip(lens).enumerate() {
            let qkv_doc = &qkv[off * 3 * H..(off + len) * 3 * H];
            fused_attention_cls(scratch, qkv_doc, len, scale, &mut ctx[n * H..(n + 1) * H]);
        }
        let attn = self.linear_raw(&ctx, n_docs, &format!("{p}.attention.output.dense"))?;
        // Residual is the input layer's CLS rows (the first token of each doc).
        let mut emb_cls = vec![0.0f32; n_docs * H];
        for (n, &off) in offsets.iter().enumerate() {
            emb_cls[n * H..(n + 1) * H].copy_from_slice(&emb[off * H..off * H + H]);
        }
        let emb_cls = self.add_ln_raw(
            &emb_cls,
            &attn,
            n_docs,
            &format!("{p}.attention.output.LayerNorm"),
        )?;
        // FFN on just the CLS rows: [n_docs, H] -> [n_docs, INTER] -> GELU -> [n_docs, H].
        let mut inter = self.linear_raw(&emb_cls, n_docs, &format!("{p}.intermediate.dense"))?;
        debug_assert_eq!(inter.len(), n_docs * INTER);
        fast_gelu_inplace(&mut inter);
        let ffn = self.linear_raw(&inter, n_docs, &format!("{p}.output.dense"))?;
        self.add_ln_raw(&emb_cls, &ffn, n_docs, &format!("{p}.output.LayerNorm"))
    }

    /// Runs the shared raw encoder up to each document's final CLS vector.
    fn rerank_hidden(
        &self,
        mut emb: Vec<f32>,
        offsets: &[usize],
        lens: &[usize],
        total: usize,
    ) -> SearchResult<Vec<f32>> {
        let mut scratch = AttnScratch::default();
        let last = self.encoder_layers - 1;
        for i in 0..last {
            emb = self.encoder_layer_raw(
                &emb,
                total,
                offsets,
                lens,
                &format!("bert.encoder.layer.{i}"),
                ATTN_SCALE_F32,
                &mut scratch,
            )?;
        }
        self.encoder_layer_cls(
            &emb,
            offsets,
            lens,
            total,
            &format!("bert.encoder.layer.{last}"),
            ATTN_SCALE_F32,
            &mut scratch,
        )
    }
}

#[cfg(not(feature = "native-runtime"))]
impl Model {
    /// `y = x @ Wᵀ + b` for a matrix node, using the loaded linear precision.
    /// Reranking retains dynamic int8 activation quantization and static int8
    /// weight quantization. Either path returns a detached f32 node.
    fn linear(&mut self, x: TensorNodeId, prefix: &str) -> SearchResult<TensorNodeId> {
        let q = self
            .qw
            .get(prefix)
            .ok_or_else(|| rerank_err("linear", format!("missing linear weights {prefix}")))?;
        let q = match q {
            LinearWeights::Int8(q) => q,
            LinearWeights::F32 { out, in_, .. } => {
                let values = self
                    .s
                    .tensor_values_f32_borrowed(x)
                    .map_err(|e| rerank_err("linear.f32.input", e))?;
                let rows = values.len() / in_;
                let shape = vec![rows, *out];
                let result = q.forward(values, rows)?;
                return self
                    .s
                    .tensor_variable_f32(result, shape, false)
                    .map_err(|e| rerank_err("linear.f32.output", e));
            }
        };
        // Clone the Arcs + copy the dims so the `&self.qw` borrow ends before the
        // `&mut self.s` borrow below.
        let w_i8 = Arc::clone(&q.w_i8);
        let w_scales = Arc::clone(&q.w_scales);
        let bias = Arc::clone(&q.bias);
        let (out, in_, packed) = (q.out, q.in_, q.packed);
        if packed {
            self.s
                .tensor_linear_int8_dynamic_prepacked(x, &w_i8, &w_scales, out, in_, Some(&bias))
                .map_err(|e| rerank_err("linear.int8.packed", e))
        } else {
            self.s
                .tensor_linear_int8_dynamic(x, &w_i8, &w_scales, out, in_, Some(&bias))
                .map_err(|e| rerank_err("linear.int8", e))
        }
    }

    fn idx(&mut self, vals: &[i64]) -> SearchResult<TensorNodeId> {
        let f: Vec<f64> = vals.iter().map(|&v| v as f64).collect();
        self.s
            .tensor_variable(f, vec![vals.len()], false)
            .map_err(|e| rerank_err("index_tensor", e))
    }

    /// Fused residual-add + `LayerNorm` `layer_norm(a + b)` (the "add & norm") in one
    /// op, so the residual sum is never materialized as its own tensor (2 per layer).
    fn add_ln(
        &mut self,
        a: TensorNodeId,
        b: TensorNodeId,
        prefix: &str,
    ) -> SearchResult<TensorNodeId> {
        let w = self.g(&format!("{prefix}.weight"))?;
        let bias = self.g(&format!("{prefix}.bias"))?;
        self.s
            .tensor_add_layer_norm(a, b, H, Some(w), Some(bias), EPS)
            .map_err(|e| rerank_err("add_layer_norm", e))
    }

    /// Exact GELU via the vectorized [`fast_gelu`] (A–S erf), replacing the
    /// `tensor_gelu` tape op's scalar libm `erff`. Round-trips through f32 values +
    /// a fresh leaf, consistent with the int8 linear (which already returns a
    /// detached f32 leaf), so there is no live autograd graph to preserve.
    fn gelu(&mut self, inter: TensorNodeId) -> SearchResult<TensorNodeId> {
        // In-place: `inter` is a single-use intermediate (only the next FFN linear
        // reads it), so rewrite its storage rather than round-tripping through a
        // fresh leaf — kills the per-layer extract+reinsert of the wide `[m, 1536]`.
        let slice = self
            .s
            .tensor_values_f32_mut(inter)
            .map_err(|e| rerank_err("ffn.gelu_mut", e))?;
        fast_gelu_inplace(slice);
        Ok(inter)
    }

    /// [S, H] -> [NH, S, HD]
    fn heads(&mut self, x: TensorNodeId, s_len: usize) -> SearchResult<TensorNodeId> {
        let r = self
            .s
            .tensor_reshape(x, vec![s_len, NH, HD])
            .map_err(|e| rerank_err("heads.reshape", e))?;
        self.s
            .tensor_transpose(r, 0, 1)
            .map_err(|e| rerank_err("heads.transpose", e))
    }

    /// Multi-head self-attention for one sequence: given the per-token `q`/`k`/`v`
    /// projections (each `[s_len, H]`) returns the context `[s_len, H]`. Shared by
    /// the single-pair [`Self::forward`] and the batched [`Self::forward_batch`]
    /// (which calls it on each document's contiguous token slice), so the two paths
    /// compute identical attention — the batched path is parity-exact.
    ///
    /// Hybrid: for short/medium sequences the [`fused_attention`] kernel wins (it
    /// avoids the heads-transpose materialization and the per-head `gemm` launch
    /// overhead that dominate there); for long sequences the `bmm` path wins (the
    /// `gemm` crate's cache-blocking amortizes the K/V re-reads that the naive fused
    /// loop repeats per query). `FUSED_ATTN_MAX_SEQ` is the measured crossover.
    /// Short/medium-sequence attention: `qkv` is the fused QKV linear output
    /// `[s_len, 3H]`; runs the [`fused_attention`] kernel over it (reading borrowed,
    /// writing one fresh ctx leaf). Tape-path reference for the single-pair
    /// [`Self::forward`]; production goes through the tape-free `encoder_layer_raw`.
    #[cfg(test)]
    fn attn_fused(
        &mut self,
        qkv: TensorNodeId,
        s_len: usize,
        scale: f32,
    ) -> SearchResult<TensorNodeId> {
        let ctx_vals = {
            let qkv_v = self
                .s
                .tensor_values_f32_borrowed(qkv)
                .map_err(|e| rerank_err("attn.qkv_vals", e))?;
            let mut scratch = AttnScratch::default();
            let mut ctx = vec![0.0f32; s_len * H];
            fused_attention(&mut scratch, qkv_v, s_len, scale, &mut ctx);
            ctx
        };
        self.s
            .tensor_variable_f32(ctx_vals, vec![s_len, H], false)
            .map_err(|e| rerank_err("attn.ctx", e))
    }

    /// Long-sequence attention: separate `q`/`k`/`v` `[s_len, H]` through the batched
    /// f32 `bmm` with in-place fused-scale softmax (the `gemm` crate's cache-blocking
    /// wins past `FUSED_ATTN_MAX_SEQ`).
    fn attn_bmm(
        &mut self,
        q: TensorNodeId,
        k: TensorNodeId,
        v: TensorNodeId,
        s_len: usize,
        scale: f32,
    ) -> SearchResult<TensorNodeId> {
        let q = self.heads(q, s_len)?;
        let k = self.heads(k, s_len)?;
        let v = self.heads(v, s_len)?;
        let kt = self
            .s
            .tensor_transpose(k, 1, 2)
            .map_err(|e| rerank_err("attn.kt", e))?; // [NH, HD, S]
        let scores = self
            .s
            .tensor_bmm(q, kt)
            .map_err(|e| rerank_err("attn.qk", e))?;
        {
            let slice = self
                .s
                .tensor_values_f32_mut(scores)
                .map_err(|e| rerank_err("attn.softmax_mut", e))?;
            fast_softmax_inplace(slice, NH * s_len, s_len, scale);
        }
        let ctx = self
            .s
            .tensor_bmm(scores, v)
            .map_err(|e| rerank_err("attn.ctx", e))?;
        let ctx = self
            .s
            .tensor_transpose(ctx, 0, 1)
            .map_err(|e| rerank_err("attn.ctx_t", e))?;
        self.s
            .tensor_reshape(ctx, vec![s_len, H])
            .map_err(|e| rerank_err("attn.ctx_reshape", e))
    }

    /// Self-attention for one document's `[s_len, H]` activation `emb`: routes to the
    /// fused-QKV + fused-attention kernel for short/medium sequences (one int8 GEMM
    /// for Q/K/V, no transpose/per-head-launch overhead), or the separate-QKV + bmm
    /// path for long sequences. Returns the context `[s_len, H]`. Used by the
    /// single-pair [`Self::forward`] reference; production uses `encoder_layer_raw`.
    #[cfg(test)]
    fn attention(
        &mut self,
        emb: TensorNodeId,
        p: &str,
        s_len: usize,
        scale: f32,
    ) -> SearchResult<TensorNodeId> {
        if s_len <= FUSED_ATTN_MAX_SEQ {
            let qkv = self.linear(emb, &format!("{p}.attention.self.qkv"))?;
            self.attn_fused(qkv, s_len, scale)
        } else {
            let q = self.linear(emb, &format!("{p}.attention.self.query"))?;
            let k = self.linear(emb, &format!("{p}.attention.self.key"))?;
            let v = self.linear(emb, &format!("{p}.attention.self.value"))?;
            self.attn_bmm(q, k, v, s_len, scale)
        }
    }

    /// Single-pair forward pass (batch = 1). Returns the raw logit. Retained as the
    /// per-document reference that [`Self::forward_batch`] is checked against
    /// (`forward_batch_matches_per_doc`); production reranking always goes through
    /// the batched path (which handles a one-document batch with negligible
    /// overhead), so this is `#[cfg(test)]`-only.
    ///
    /// Runs entirely in f32: weights are f32 leaves and every op preserves f32, so
    /// `embedding/matmul/softmax/layer_norm` all stay in the f32 kernels.
    #[cfg(test)]
    fn forward(&mut self, ids: &[i64], typ: &[i64]) -> SearchResult<f32> {
        let s_len = ids.len();
        // embeddings: word + position + token_type, then LayerNorm.
        // `index_select(weight, dim=0, indices)` is the embedding lookup; unlike
        // `tensor_embedding` it preserves the f32 weight dtype (frankentorch-40i).
        let id_t = self.idx(ids)?;
        let pos: Vec<i64> = (0..s_len)
            .map(|i| index_to_i64(i, "forward.position"))
            .collect::<SearchResult<_>>()?;
        let pos_t = self.idx(&pos)?;
        let typ_t = self.idx(typ)?;
        let we = self.g("bert.embeddings.word_embeddings.weight")?;
        let pe = self.g("bert.embeddings.position_embeddings.weight")?;
        let te = self.g("bert.embeddings.token_type_embeddings.weight")?;
        let e_word = self
            .s
            .tensor_index_select(we, 0, id_t)
            .map_err(|e| rerank_err("embed.word", e))?;
        let e_pos = self
            .s
            .tensor_index_select(pe, 0, pos_t)
            .map_err(|e| rerank_err("embed.pos", e))?;
        let e_typ = self
            .s
            .tensor_index_select(te, 0, typ_t)
            .map_err(|e| rerank_err("embed.type", e))?;
        let emb_wp = self
            .s
            .tensor_add(e_word, e_pos)
            .map_err(|e| rerank_err("embed.add", e))?;
        // Fuse the third-embedding add with the embedding LayerNorm.
        let mut emb = self.add_ln(emb_wp, e_typ, "bert.embeddings.LayerNorm")?;

        let scale = ATTN_SCALE_F32;
        for i in 0..self.encoder_layers {
            let p = format!("bert.encoder.layer.{i}");
            // self-attention (fused-QKV + fused kernel, or separate-QKV + bmm by len)
            let ctx = self.attention(emb, &p, s_len, scale)?;
            let attn = self.linear(ctx, &format!("{p}.attention.output.dense"))?;
            emb = self.add_ln(emb, attn, &format!("{p}.attention.output.LayerNorm"))?;
            // feed-forward
            let inter = self.linear(emb, &format!("{p}.intermediate.dense"))?;
            let inter = self.gelu(inter)?;
            let ffn = self.linear(inter, &format!("{p}.output.dense"))?;
            emb = self.add_ln(emb, ffn, &format!("{p}.output.LayerNorm"))?;
        }
        // pooler on [CLS] (row 0) + classifier
        let cls = self
            .s
            .tensor_narrow(emb, 0, 0, 1)
            .map_err(|e| rerank_err("pooler.narrow", e))?; // [1, H]
        let pooled = self.linear(cls, "bert.pooler.dense")?;
        let pooled = self
            .s
            .tensor_tanh(pooled)
            .map_err(|e| rerank_err("pooler.tanh", e))?;
        let logit_t = self.linear(pooled, "classifier")?; // [1, 1]
        let vals = self
            .s
            .tensor_values_f32(logit_t)
            .map_err(|e| rerank_err("classifier.values", e))?;
        let logit = vals
            .first()
            .copied()
            .ok_or_else(|| rerank_err("classifier", "empty logit output"))?;
        // Free this forward pass's intermediate tape nodes (everything created
        // after the weights), keeping the loaded parameters, so the session's
        // arena does not grow unbounded across rerank calls.
        self.s.truncate_autograd_graph(self.weights_boundary);
        Ok(logit)
    }
}

impl Model {
    /// Batched (multi-document) forward — the throughput lever. Returns one raw
    /// logit per document, in input order.
    ///
    /// Layout is **varlen**: the documents' tokens are concatenated end-to-end
    /// (NO padding, NO mask) into one `[Σlenₙ, H]` activation. Every per-token op
    /// (the int8 Linears, `LayerNorm`, GELU, residuals) runs once over the whole
    /// `Σlenₙ` rows, so each statically-quantized weight is loaded once and reused
    /// across all the documents' tokens instead of being re-streamed per document
    /// — that weight-reuse is what lifts the int8 GEMM toward peak and beats a
    /// per-document runtime on multi-doc rerank throughput. Self-attention is the
    /// only op that must stay within a document, so it runs per-doc on each
    /// document's contiguous token slice via the shared fused encoder.
    ///
    /// The caller chunks the batch so `Σlenₙ` stays bounded (attention
    /// intermediates for the whole chunk co-exist on the tape until the final
    /// truncate); see [`MAX_BATCH_TOKENS`].
    #[cfg_attr(feature = "native-runtime", allow(clippy::needless_pass_by_ref_mut))]
    fn forward_batch(&mut self, batch: &[(Vec<i64>, Vec<i64>)]) -> SearchResult<Vec<f32>> {
        let n_docs = batch.len();
        let lens: Vec<usize> = batch.iter().map(|(ids, _)| ids.len()).collect();
        let total: usize = lens.iter().sum();
        if total == 0 {
            return Ok(vec![0.0; n_docs]);
        }
        let mut offsets = Vec::with_capacity(n_docs);
        {
            let mut o = 0usize;
            for &l in &lens {
                offsets.push(o);
                o += l;
            }
        }
        // Flat token / position / type ids over the concatenated documents. Each
        // document's positions restart at 0 (positions are intra-document).
        let mut ids_flat = Vec::with_capacity(total);
        let mut pos_flat = Vec::with_capacity(total);
        let mut typ_flat = Vec::with_capacity(total);
        for (ids, typ) in batch {
            if ids.is_empty() || ids.len() != typ.len() {
                return Err(rerank_err("forward_batch", "empty or mismatched token ids"));
            }
            for (i, (&id, &t)) in ids.iter().zip(typ.iter()).enumerate() {
                ids_flat.push(id);
                pos_flat.push(index_to_i64(i, "forward_batch.position")?);
                typ_flat.push(t);
            }
        }
        let vals = self.classify(&ids_flat, &pos_flat, &typ_flat, &offsets, &lens)?;
        if vals.len() != n_docs {
            return Err(rerank_err(
                "classifier",
                format!("expected {n_docs} logits, got {}", vals.len()),
            ));
        }
        Ok(vals)
    }

    #[cfg(not(feature = "native-runtime"))]
    fn classify(
        &mut self,
        ids_flat: &[i64],
        pos_flat: &[i64],
        typ_flat: &[i64],
        offsets: &[usize],
        lens: &[usize],
    ) -> SearchResult<Vec<f32>> {
        let total = ids_flat.len();
        let n_docs = lens.len();
        // Embeddings → [total, H].
        let id_t = self.idx(ids_flat)?;
        let pos_t = self.idx(pos_flat)?;
        let typ_t = self.idx(typ_flat)?;
        let we = self.g("bert.embeddings.word_embeddings.weight")?;
        let pe = self.g("bert.embeddings.position_embeddings.weight")?;
        let te = self.g("bert.embeddings.token_type_embeddings.weight")?;
        let e_word = self
            .s
            .tensor_index_select(we, 0, id_t)
            .map_err(|e| rerank_err("embed.word", e))?;
        let e_pos = self
            .s
            .tensor_index_select(pe, 0, pos_t)
            .map_err(|e| rerank_err("embed.pos", e))?;
        let e_typ = self
            .s
            .tensor_index_select(te, 0, typ_t)
            .map_err(|e| rerank_err("embed.type", e))?;
        let emb_wp = self
            .s
            .tensor_add(e_word, e_pos)
            .map_err(|e| rerank_err("embed.add", e))?;
        // Fuse the third-embedding add with the embedding LayerNorm.
        let mut emb = self.add_ln(emb_wp, e_typ, "bert.embeddings.LayerNorm")?;

        let scale = ATTN_SCALE_F32;
        // True once the final layer has already collapsed the activation to one
        // `[CLS]` row per document (`[n_docs, H]`), so the pooler gathers identity
        // rows instead of the per-doc offsets.
        let cls_prepacked = if lens.iter().all(|&l| l <= FUSED_ATTN_MAX_SEQ) {
            // Tape-free fused-layer path (every doc short): extract the activation
            // once, run the encoder layers entirely on raw f32 buffers through the
            // SAME optimized kernels (fused QKV + fused attention + add&norm +
            // vectorized GELU) with no per-op tape-node creation / leaf allocation /
            // truncation, then reinsert once for the pooler. Bit-identical to the
            // tape path. The FINAL layer computes only each doc's `[CLS]` row (the
            // sole token the pooler reads), skipping ~S× of its attn-out + FFN work.
            // One attention scratch reused across every layer (and document) of this
            // chunk's forward, so the head-major repacks + the two bmm outputs are
            // allocated once instead of per attention call.
            let emb_vals = self
                .s
                .tensor_values_f32(emb)
                .map_err(|e| rerank_err("batch.emb_extract", e))?;
            let cls_vals = self.rerank_hidden(emb_vals, offsets, lens, total)?;
            emb = self
                .s
                .tensor_variable_f32(cls_vals, vec![n_docs, H], false)
                .map_err(|e| rerank_err("batch.emb_reinsert", e))?;
            true
        } else {
            // Long-document path: separate-QKV + cache-blocking bmm attention through
            // the tape (a long doc in the chunk; rare).
            for i in 0..self.encoder_layers {
                let p = format!("bert.encoder.layer.{i}");
                let q = self.linear(emb, &format!("{p}.attention.self.query"))?;
                let k = self.linear(emb, &format!("{p}.attention.self.key"))?;
                let v = self.linear(emb, &format!("{p}.attention.self.value"))?;
                let mut ctx_parts = Vec::with_capacity(n_docs);
                for n in 0..n_docs {
                    let (off, len) = (offsets[n], lens[n]);
                    let qn = self
                        .s
                        .tensor_narrow(q, 0, off, len)
                        .map_err(|e| rerank_err("batch.q_narrow", e))?;
                    let kn = self
                        .s
                        .tensor_narrow(k, 0, off, len)
                        .map_err(|e| rerank_err("batch.k_narrow", e))?;
                    let vn = self
                        .s
                        .tensor_narrow(v, 0, off, len)
                        .map_err(|e| rerank_err("batch.v_narrow", e))?;
                    ctx_parts.push(self.attn_bmm(qn, kn, vn, len, scale)?);
                }
                let ctx = self
                    .s
                    .tensor_cat(&ctx_parts, 0)
                    .map_err(|e| rerank_err("batch.ctx_cat", e))?; // [total, H]
                let attn = self.linear(ctx, &format!("{p}.attention.output.dense"))?;
                emb = self.add_ln(emb, attn, &format!("{p}.attention.output.LayerNorm"))?;
                let inter = self.linear(emb, &format!("{p}.intermediate.dense"))?;
                let inter = self.gelu(inter)?;
                let ffn = self.linear(inter, &format!("{p}.output.dense"))?;
                emb = self.add_ln(emb, ffn, &format!("{p}.output.LayerNorm"))?;
            }
            false
        };
        // Pooler on each document's [CLS] row → [N, H]. When the final layer already
        // emitted one CLS row per doc (`cls_prepacked`), those are rows 0..n_docs;
        // otherwise CLS is the first token of each doc, row `offsets[n]`.
        let cls_idx: Vec<i64> = if cls_prepacked {
            (0..n_docs)
                .map(|i| index_to_i64(i, "forward_batch.cls_idx"))
                .collect::<SearchResult<_>>()?
        } else {
            offsets
                .iter()
                .map(|&o| index_to_i64(o, "forward_batch.cls_offset"))
                .collect::<SearchResult<_>>()?
        };
        let cls_t = self.idx(&cls_idx)?;
        let cls = self
            .s
            .tensor_index_select(emb, 0, cls_t)
            .map_err(|e| rerank_err("batch.cls_gather", e))?; // [N, H]
        let pooled = self.linear(cls, "bert.pooler.dense")?;
        let pooled = self
            .s
            .tensor_tanh(pooled)
            .map_err(|e| rerank_err("pooler.tanh", e))?;
        let logit_t = self.linear(pooled, "classifier")?; // [N, 1]
        let vals = self
            .s
            .tensor_values_f32(logit_t)
            .map_err(|e| rerank_err("classifier.values", e))?;
        self.s.truncate_autograd_graph(self.weights_boundary);
        Ok(vals)
    }

    /// Sentence-embedding forward (the embedder head). Runs the SAME shared BERT
    /// encoder as the reranker over each input's tokens — identical embeddings build
    /// and `encoder_layer_raw` (same int8/SIMD kernels) — then replaces the reranker's
    /// `[CLS]` pooler + classifier with **mean-pooling over every token + L2-normalize**
    /// (the `sentence-transformers/all-MiniLM-L6-v2` head). Token-type ids are all 0
    /// (a single text, no query/doc split). Returns one `[H]` unit vector per input.
    ///
    /// Every input is ≤ `DEFAULT_MAX_LENGTH` (callers truncate at tokenization), so the
    /// whole batch goes through the tape-free raw path; there is no CLS-only shortcut
    /// because mean-pooling needs every token's final hidden state.
    #[cfg_attr(feature = "native-runtime", allow(clippy::needless_pass_by_ref_mut))]
    pub(crate) fn embed_forward(&mut self, batch: &[Vec<i64>]) -> SearchResult<Vec<Vec<f32>>> {
        let n_docs = batch.len();
        let lens: Vec<usize> = batch.iter().map(Vec::len).collect();
        let total: usize = lens.iter().sum();
        if total == 0 {
            return Ok(vec![vec![0.0; H]; n_docs]);
        }
        let mut offsets = Vec::with_capacity(n_docs);
        {
            let mut o = 0usize;
            for &l in &lens {
                offsets.push(o);
                o += l;
            }
        }
        // Flat token / position / type ids over the concatenated inputs. Positions
        // restart at 0 per input; token-type is always 0 (single text).
        let mut ids_flat = Vec::with_capacity(total);
        let mut pos_flat = Vec::with_capacity(total);
        let mut typ_flat = Vec::with_capacity(total);
        for ids in batch {
            for (i, &id) in ids.iter().enumerate() {
                ids_flat.push(id);
                pos_flat.push(index_to_i64(i, "embed_forward.position")?);
                typ_flat.push(0i64);
            }
        }
        // Embeddings → [total, H]: word + position + token_type, then LayerNorm.
        #[cfg(test)]
        {
            certificate_trace::ids("embedding.token_ids", &ids_flat);
            certificate_trace::ids("embedding.position_ids", &pos_flat);
            certificate_trace::ids("embedding.type_ids", &typ_flat);
        }
        let mut emb_vals = self.input_embeddings(&ids_flat, &pos_flat, &typ_flat)?;

        let scale = ATTN_SCALE_F32;
        let mut scratch = AttnScratch::default();
        for i in 0..self.encoder_layers {
            let p = format!("bert.encoder.layer.{i}");
            #[cfg(test)]
            certificate_trace::detail(true);
            emb_vals =
                self.encoder_layer_raw(&emb_vals, total, &offsets, &lens, &p, scale, &mut scratch)?;
            #[cfg(test)]
            certificate_trace::floats(&format!("{p}.output"), &[total, H], &emb_vals);
        }
        #[cfg(test)]
        certificate_trace::detail(false);
        #[cfg(not(feature = "native-runtime"))]
        self.s.truncate_autograd_graph(self.weights_boundary);
        Ok(Self::mean_pool(&emb_vals, &offsets, &lens))
    }

    #[cfg(not(feature = "native-runtime"))]
    fn input_embeddings(
        &mut self,
        ids: &[i64],
        positions: &[i64],
        types: &[i64],
    ) -> SearchResult<Vec<f32>> {
        let id_t = self.idx(ids)?;
        let pos_t = self.idx(positions)?;
        let typ_t = self.idx(types)?;
        let we = self.g("bert.embeddings.word_embeddings.weight")?;
        let pe = self.g("bert.embeddings.position_embeddings.weight")?;
        let te = self.g("bert.embeddings.token_type_embeddings.weight")?;
        let e_word = self
            .s
            .tensor_index_select(we, 0, id_t)
            .map_err(|e| rerank_err("embed.word", e))?;
        let e_pos = self
            .s
            .tensor_index_select(pe, 0, pos_t)
            .map_err(|e| rerank_err("embed.pos", e))?;
        let e_typ = self
            .s
            .tensor_index_select(te, 0, typ_t)
            .map_err(|e| rerank_err("embed.type", e))?;
        let emb_wp = self
            .s
            .tensor_add(e_word, e_pos)
            .map_err(|e| rerank_err("embed.add", e))?;
        let emb = self.add_ln(emb_wp, e_typ, "bert.embeddings.LayerNorm")?;

        let emb_vals = self
            .s
            .tensor_values_f32(emb)
            .map_err(|e| rerank_err("embed.extract", e))?;
        #[cfg(test)]
        {
            if certificate_trace::active() {
                let total = ids.len();
                for (label, node) in [
                    ("embedding.word", e_word),
                    ("embedding.position", e_pos),
                    ("embedding.type", e_typ),
                    ("embedding.word_position_sum", emb_wp),
                ] {
                    let values = self
                        .s
                        .tensor_values_f32(node)
                        .map_err(|e| rerank_err("embed.trace", e))?;
                    certificate_trace::floats(label, &[total, H], &values);
                }
                certificate_trace::floats("embedding.normalized", &[total, H], &emb_vals);
            }
        }
        Ok(emb_vals)
    }

    fn mean_pool(emb_vals: &[f32], offsets: &[usize], lens: &[usize]) -> Vec<Vec<f32>> {
        // Mean-pool each input's token rows → [H], then L2-normalize to a unit vector.
        let mut out = Vec::with_capacity(lens.len());
        for (&off, &len) in offsets.iter().zip(lens) {
            let mut acc = vec![0.0f32; H];
            if len > 0 {
                let doc = &emb_vals[off * H..(off + len) * H];
                for t in 0..len {
                    let row = &doc[t * H..t * H + H];
                    for (a, &r) in acc.iter_mut().zip(row) {
                        *a += r;
                    }
                }
                let inv = 1.0 / len as f32;
                for a in &mut acc {
                    *a *= inv;
                }
            }
            let norm = acc.iter().map(|x| x * x).sum::<f32>().sqrt();
            #[cfg(test)]
            certificate_trace::floats("embedding.mean_pool", &[H], &acc);
            if norm > 0.0 {
                let inv = 1.0 / norm;
                for a in &mut acc {
                    *a *= inv;
                }
            }
            #[cfg(test)]
            certificate_trace::floats("embedding.output", &[H], &acc);
            out.push(acc);
        }
        out
    }
}

/// Pure-Rust frankentorch cross-encoder reranker.
///
/// Clones share the loaded model and serialize inference. For async
/// [`Reranker`](frankensearch_core::traits::Reranker) use, attach a caller-owned
/// pool with [`Self::with_blocking_pool`]. Synchronous use needs no runtime.
#[derive(Clone)]
pub struct NativeReranker {
    /// Clones share weight storage and admission. Only the standard native
    /// profile parallelizes kernels within a forward.
    inner: Arc<Mutex<Model>>,
    tokenizer: Arc<Tokenizer>,
    #[cfg(feature = "native-runtime")]
    padding: Option<PaddingParams>,
    admission: Arc<AsyncMutex<()>>,
    blocking_pool: Option<BlockingPoolHandle>,
    max_length: usize,
    name: String,
    id: String,
}

impl std::fmt::Debug for NativeReranker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeReranker")
            .field("name", &self.name)
            .field("max_length", &self.max_length)
            .finish_non_exhaustive()
    }
}

impl NativeReranker {
    /// Load an explicitly chosen custom model directory containing a safetensors weight file
    /// (`model_f32.safetensors` preferred, else `model.safetensors`) and `tokenizer.json`.
    ///
    /// This generic loader does not establish registered artifact provenance.
    /// Applications selecting the pinned MS MARCO producer must use
    /// [`Self::load_registered`], which verifies the exact bytes it consumes.
    ///
    /// # Errors
    /// `SearchError::ModelNotFound` when required files are missing;
    /// `SearchError::ModelLoadFailed` when the tokenizer or weights fail to load.
    pub fn load(model_dir: impl AsRef<Path>) -> SearchResult<Self> {
        let dir = model_dir.as_ref();

        let tok_path = dir.join(TOKENIZER_JSON);
        if !tok_path.is_file() {
            return Err(SearchError::ModelNotFound {
                name: format!(
                    "{MODEL_NAME} (missing {TOKENIZER_JSON} in {})",
                    dir.display()
                ),
            });
        }
        let tokenizer =
            Tokenizer::from_file(&tok_path).map_err(|e| SearchError::ModelLoadFailed {
                path: tok_path.clone(),
                source: format!("tokenizer load failed: {e}").into(),
            })?;
        let weights_path = {
            let primary = dir.join(SAFETENSORS_PRIMARY);
            if primary.is_file() {
                primary
            } else {
                dir.join(SAFETENSORS_FALLBACK)
            }
        };
        if !weights_path.is_file() {
            return Err(SearchError::ModelNotFound {
                name: format!(
                    "{MODEL_NAME} (missing {SAFETENSORS_PRIMARY} or {SAFETENSORS_FALLBACK} in {})",
                    dir.display()
                ),
            });
        }

        // Parse and quantize just once. Clones share the ~47 MB embedding table.
        let shared = parse_weights(&weights_path, LinearPrecision::Int8)?;
        Self::from_artifacts(dir, &weights_path, tokenizer, shared)
    }

    /// Load the pinned MS MARCO producer from its registered installation.
    ///
    /// The tokenizer and `model.safetensors` are read once into owned buffers,
    /// checked against the registered size and SHA-256, and parsed from those
    /// same bytes. A receipt for another path or a later file replacement cannot
    /// authorize different inference inputs. An unregistered preferred weight
    /// file is an ambiguous installation and is rejected, even with a valid receipt.
    /// The `native-runtime` profile needs only these two pinned inputs. The
    /// optional ONNX graph and its configuration are never consulted.
    ///
    /// # Errors
    ///
    /// Returns the registered verifier's typed error for unavailable or changed
    /// artifacts, or `ModelLoadFailed` for ambiguous layouts or invalid model data.
    pub fn load_registered(model_dir: impl AsRef<Path>) -> SearchResult<Self> {
        Self::load_registered_checked(model_dir.as_ref(), || Ok(()))
    }

    /// Load and verify the pinned producer on the host's blocking pool.
    ///
    /// File reads, hashing, tokenization setup and weight conversion run on one
    /// worker. The returned driver uses the same pool for async inference.
    /// Cancellation is observed between construction stages and before delivery.
    /// A synchronous stage already running finishes before its next checkpoint.
    /// Cancellation waits for admitted construction to retire. Dropping a queued
    /// load prevents its model work from starting; its runtime region retains
    /// ownership until the pool retires it. Keep the host pool alive until its
    /// work drains.
    ///
    /// # Errors
    /// Preserves the errors from [`Self::load_registered`]. Refuses cancellation,
    /// a stopped pool or unavailable runtime worker admission.
    pub async fn load_registered_on_pool(
        cx: &Cx,
        model_dir: impl AsRef<Path>,
        pool: BlockingPoolHandle,
    ) -> SearchResult<Self> {
        let directory = model_dir.as_ref().to_owned();
        let inference_pool = pool.clone();
        crate::native_loading::run(cx, pool, move |checkpoint| {
            Self::load_registered_checked(&directory, checkpoint)
                .map(|model| model.with_blocking_pool(inference_pool))
        })
        .await
    }

    fn load_registered_checked(
        dir: &Path,
        checkpoint: impl Fn() -> SearchResult<()>,
    ) -> SearchResult<Self> {
        use frankensearch_embed::model_manifest::ModelManifest;

        checkpoint()?;
        reject_unregistered_reranker_weights(dir)?;
        let manifest = ModelManifest::ms_marco_reranker();
        #[cfg(not(feature = "native-runtime"))]
        frankensearch_embed::model_manifest::verify_dir_cached(&manifest, dir)?;
        #[cfg(feature = "native-runtime")]
        {
            // Validate the registry entry and then authenticate the exact
            // byte buffers consumed below. No ONNX installation is required.
            manifest.validate()?;
            if !manifest.is_production_ready() {
                return Err(SearchError::InvalidConfig {
                    field: "reranker.manifest".to_owned(),
                    value: manifest.id.clone(),
                    reason: "native reranking requires pinned artifacts".to_owned(),
                });
            }
        }
        let read_artifact = |name: &str| {
            checkpoint()?;
            let file = manifest
                .files
                .iter()
                .find(|file| file.name == name)
                .ok_or_else(|| SearchError::InvalidConfig {
                    field: "reranker.manifest".to_owned(),
                    value: name.to_owned(),
                    reason: "registered reranker input is missing from its manifest".to_owned(),
                })?;
            let bytes = read_registered_reranker_artifact(dir, file)?;
            checkpoint()?;
            Ok::<_, SearchError>(bytes)
        };
        let tokenizer_bytes = read_artifact(TOKENIZER_JSON)?;
        let tokenizer = Tokenizer::from_bytes(&tokenizer_bytes).map_err(|error| {
            SearchError::ModelLoadFailed {
                path: dir.join(TOKENIZER_JSON),
                source: format!("registered tokenizer load failed: {error}").into(),
            }
        })?;
        drop(tokenizer_bytes);
        checkpoint()?;
        let weights = read_artifact(SAFETENSORS_FALLBACK)?;
        let weights_path = dir.join(SAFETENSORS_FALLBACK);
        let shared = parse_weight_bytes(&weights_path, weights, LinearPrecision::Int8)?;
        checkpoint()?;
        reject_unregistered_reranker_weights(dir)?;
        let model = Self::from_artifacts(dir, &weights_path, tokenizer, shared)?;
        checkpoint()?;
        Ok(model)
    }

    /// Fingerprint of the registered artifacts and the native scoring policy.
    ///
    /// Answer caches use this alongside the selected model ID. The operation
    /// performs no model I/O or initialization and does not attest availability.
    ///
    /// # Errors
    ///
    /// Returns `InvalidConfig` if the registered manifest cannot be validated
    /// or serialized.
    pub fn registered_cache_contract() -> SearchResult<String> {
        registered_reranker_cache_contract(
            &frankensearch_embed::model_manifest::ModelManifest::ms_marco_reranker(),
            REGISTERED_RERANKER_EXECUTION_REVISION,
        )
    }

    fn from_artifacts(
        dir: &Path,
        weights_path: &Path,
        mut tokenizer: Tokenizer,
        shared: SharedWeights,
    ) -> SearchResult<Self> {
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: DEFAULT_MAX_LENGTH,
                ..Default::default()
            }))
            .map_err(|error| SearchError::ModelLoadFailed {
                path: dir.join(TOKENIZER_JSON),
                source: format!("failed to enable truncation: {error}").into(),
            })?;
        if shared.encoder_layers != RERANKER_LAYERS {
            return Err(SearchError::ModelLoadFailed {
                path: weights_path.to_path_buf(),
                source: format!(
                    "reranker weights contain {} encoder layers, expected {RERANKER_LAYERS}",
                    shared.encoder_layers
                )
                .into(),
            });
        }
        #[cfg(feature = "native-runtime")]
        let padding = {
            let padding = tokenizer.get_padding().cloned();
            tokenizer.with_padding(None);
            padding
        };
        let linear_int8 = shared.qw.len();
        let f32_params = shared.f32_params.len();
        let model = build_model(shared)?;

        tracing::info!(
            model = MODEL_NAME,
            linear_int8,
            f32_params,
            max_length = DEFAULT_MAX_LENGTH,
            model_dir = %dir.display(),
            runtime_owned = cfg!(feature = "native-runtime"),
            "native reranker loaded (int8 linear)"
        );

        Ok(Self {
            inner: Arc::new(Mutex::new(model)),
            tokenizer: Arc::new(tokenizer),
            #[cfg(feature = "native-runtime")]
            padding,
            admission: Arc::new(AsyncMutex::new(())),
            blocking_pool: None,
            max_length: DEFAULT_MAX_LENGTH,
            name: MODEL_NAME.to_owned(),
            id: MODEL_NAME.to_owned(),
        })
    }

    /// Attach the caller's bounded blocking pool for async reranking.
    ///
    /// The caller retains and drains the pool at shutdown. Cancellation cannot
    /// preempt a tensor kernel: the request waits for actual worker retirement,
    /// with checks between tokenizations and inference chunks. Dropping the
    /// request leaves its worker and model admission owned by the runtime until
    /// retirement. No runtime or pool is created internally; without a pool
    /// async calls fail.
    #[must_use]
    pub fn with_blocking_pool(mut self, pool: BlockingPoolHandle) -> Self {
        self.blocking_pool = Some(pool);
        self
    }

    async fn infer(
        &self,
        cx: &Cx,
        query: &str,
        documents: &[RerankDocument],
    ) -> SearchResult<Vec<RerankScore>> {
        rerank_checkpoint(cx)?;
        let pool = self.blocking_pool.clone().ok_or_else(|| {
            rerank_err(
                "async inference",
                "requires a caller-owned blocking pool; attach it with NativeReranker::with_blocking_pool",
            )
        })?;
        if pool.is_shutdown() {
            return Err(rerank_err(
                "async inference",
                "caller-owned blocking pool is shut down",
            ));
        }
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        // Cancelled waiters must not occupy pool workers waiting for the model.
        let admission = OwnedMutexGuard::lock(Arc::clone(&self.admission), cx)
            .await
            .map_err(|error| match error {
                LockError::Cancelled => SearchError::Cancelled {
                    phase: "native.rerank".to_owned(),
                    reason: "native reranker admission cancelled".to_owned(),
                },
                error => rerank_err("model admission", error),
            })?;
        let owner = self.clone();
        let query = query.to_owned();
        let documents = documents.to_vec();
        run_native_inference(
            cx,
            pool,
            "native.rerank",
            rerank_checkpoint,
            |message| rerank_err("inference worker", message),
            move |check| {
                let _admission = admission;
                let mut scores = owner.rerank_checked(&query, &documents, check)?;
                scores.sort_by(|lhs, rhs| {
                    rhs.score
                        .total_cmp(&lhs.score)
                        .then_with(|| lhs.original_rank.cmp(&rhs.original_rank))
                        .then_with(|| lhs.doc_id.cmp(&rhs.doc_id))
                });
                Ok(scores)
            },
        )
        .await
    }
}

/// Keep native work and its model admission owned until the closure and its
/// captures actually retire. Drained dispatch cannot run rejected work inline.
/// Both native adapters retain their own error mapping and checkpoint labels.
pub(super) async fn run_native_inference<T, F, E>(
    cx: &Cx,
    pool: BlockingPoolHandle,
    phase: &'static str,
    checkpoint: fn(&Cx) -> SearchResult<()>,
    failed: E,
    infer: F,
) -> SearchResult<T>
where
    T: Send + 'static,
    F: FnOnce(&dyn Fn() -> SearchResult<()>) -> SearchResult<T> + Send + 'static,
    E: Fn(String) -> SearchError + Send,
{
    checkpoint(cx)?;
    // The pool may have stopped while the adapter waited for model admission.
    if pool.is_shutdown() {
        return Err(failed("caller-owned blocking pool is shut down".to_owned()));
    }
    let request_cx = cx.clone();
    let worker_cx = cx.clone().with_blocking_pool_handle(Some(pool.clone()));
    let mut worker = worker_cx
        .spawn_blocking_drained(move |child| {
            let check = || {
                checkpoint(&request_cx)?;
                checkpoint(&child)
            };
            check()?;
            let result = infer(&check);
            check()?;
            result
        })
        .map_err(|error| failed(format!("cannot admit native inference worker: {error}")))?;
    let joined =
        frankensearch_core::with_cancellation(cx, phase, async { Ok(worker.join().await) }).await;
    let outcome = match joined {
        Ok(outcome) => outcome,
        Err(error) => {
            // A request can be cancelled before the first join poll. Abort
            // explicitly, then retain the real kernel/capture retirement wait.
            worker.abort();
            let _ = worker.join().await;
            return Err(error);
        }
    };
    // Cancellation dominates successful work and failures, including the final
    // chunk or score sort. No native result is published after cancellation.
    checkpoint(cx)?;
    outcome.map_err(|error| match error {
        asupersync::runtime::JoinError::Cancelled(_) if pool.is_shutdown() => failed(
            "caller-owned blocking pool shut down during native inference admission".to_owned(),
        ),
        asupersync::runtime::JoinError::Cancelled(_) => SearchError::Cancelled {
            phase: phase.to_owned(),
            reason: "native inference worker cancelled".to_owned(),
        },
        error => failed(format!("native inference worker failed: {error}")),
    })?
}

/// A weight tensor is a Linear weight iff it is a `.weight`
/// that is neither a `LayerNorm` gain nor an embedding table.
fn is_linear_weight(name: &str) -> bool {
    name.ends_with(".weight") && !name.contains("LayerNorm") && !name.contains("embeddings")
}

/// Decode complete little-endian F32 values without per-element work when the
/// host byte order and input alignment already match. The checked cast never
/// assumes that a byte buffer or a safetensors data offset is F32-aligned.
fn decode_f32_le(bytes: &[u8]) -> Vec<f32> {
    let (chunks, _) = bytes.as_chunks::<4>();
    if cfg!(target_endian = "little")
        && let Ok(values) = bytemuck::try_cast_slice::<[u8; 4], f32>(chunks)
    {
        return values.to_vec();
    }
    chunks
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect()
}

/// Parsed weight data: precision-selected Linear weights keyed by layer prefix, plus the f32
/// `embedding/LayerNorm` parameter values. [`build_model`] consumes this staging
/// representation so large embedding tables move into the session without a
/// second resident copy.
pub(crate) struct SharedWeights {
    qw: HashMap<String, LinearWeights>,
    f32_params: HashMap<String, (Arc<Vec<f32>>, Vec<usize>)>,
    encoder_layers: usize,
}

/// Parse a safetensors file: retain or quantize the Linear weights according to
/// the explicit precision, and keep embeddings + `LayerNorm` as f32. Non-F32 tensors (e.g. the
/// I64 `position_ids` buffer) are skipped — those indices are regenerated at forward.
pub(crate) fn parse_weights(
    path: &Path,
    precision: LinearPrecision,
) -> SearchResult<SharedWeights> {
    let bytes = fs::read(path).map_err(|e| SearchError::ModelLoadFailed {
        path: path.to_path_buf(),
        source: format!("read safetensors: {e}").into(),
    })?;
    parse_weight_bytes(path, bytes, precision)
}

fn parse_weight_bytes(
    path: &Path,
    bytes: Vec<u8>,
    precision: LinearPrecision,
) -> SearchResult<SharedWeights> {
    if bytes.len() < 8 {
        return Err(SearchError::ModelLoadFailed {
            path: path.to_path_buf(),
            source: "safetensors file too small".into(),
        });
    }
    let header_len = usize::try_from(u64::from_le_bytes(bytes[0..8].try_into().expect("8 bytes")))
        .map_err(|_| SearchError::ModelLoadFailed {
            path: path.to_path_buf(),
            source: "safetensors header length exceeds usize::MAX".into(),
        })?;
    let header_end = 8usize
        .checked_add(header_len)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| SearchError::ModelLoadFailed {
            path: path.to_path_buf(),
            source: "safetensors header length out of range".into(),
        })?;
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..header_end]).map_err(|e| {
        SearchError::ModelLoadFailed {
            path: path.to_path_buf(),
            source: format!("safetensors header parse: {e}").into(),
        }
    })?;
    let data = &bytes[header_end..];
    let obj = header
        .as_object()
        .ok_or_else(|| SearchError::ModelLoadFailed {
            path: path.to_path_buf(),
            source: "safetensors header is not an object".into(),
        })?;

    // First pass: read every F32 tensor into raw (name -> (values, shape)).
    let mut raw: HashMap<String, (Vec<f32>, Vec<usize>)> = HashMap::new();
    for (name, info) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype = info
            .get("dtype")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        if dtype != "F32" {
            continue; // skip I64 position_ids and any non-float buffers
        }
        let shape: Vec<usize> = info
            .get("shape")
            .and_then(serde_json::Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(serde_json::Value::as_u64)
                    .map(|u| {
                        usize::try_from(u).map_err(|_| SearchError::ModelLoadFailed {
                            path: path.to_path_buf(),
                            source: format!(
                                "safetensors tensor {name} shape dimension exceeds usize::MAX"
                            )
                            .into(),
                        })
                    })
                    .collect::<SearchResult<_>>()
            })
            .transpose()?
            .unwrap_or_default();
        let offsets = info
            .get("data_offsets")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| SearchError::ModelLoadFailed {
                path: path.to_path_buf(),
                source: format!("safetensors tensor {name} missing data_offsets").into(),
            })?;
        let start = usize::try_from(
            offsets
                .first()
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0),
        )
        .map_err(|_| SearchError::ModelLoadFailed {
            path: path.to_path_buf(),
            source: format!("safetensors tensor {name} start offset exceeds usize::MAX").into(),
        })?;
        let end = usize::try_from(
            offsets
                .get(1)
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0),
        )
        .map_err(|_| SearchError::ModelLoadFailed {
            path: path.to_path_buf(),
            source: format!("safetensors tensor {name} end offset exceeds usize::MAX").into(),
        })?;
        if start > end || end > data.len() {
            return Err(SearchError::ModelLoadFailed {
                path: path.to_path_buf(),
                source: format!("safetensors tensor {name} has out-of-range offsets").into(),
            });
        }
        let vals = decode_f32_le(&data[start..end]);
        // Normalize HuggingFace BERT key conventions to the `bert.`-prefixed scheme
        // the shared encoder/`build_model` use. sentence-transformers all-MiniLM-L6-v2
        // ships bare `embeddings.*` / `encoder.*` keys; cross-encoder/ms-marco ships
        // `bert.`-prefixed ones — so this is a strict no-op there (those keys start with
        // `bert.embeddings`/`bert.encoder`, not bare `embeddings.`/`encoder.`). Backbone
        // keys only; `pooler`/`classifier` are left untouched.
        let key = if name.starts_with("embeddings.") || name.starts_with("encoder.") {
            format!("bert.{name}")
        } else {
            name.clone()
        };
        raw.insert(key, (vals, shape));
    }
    if raw.is_empty() {
        return Err(SearchError::ModelLoadFailed {
            path: path.to_path_buf(),
            source: "no F32 tensors found in safetensors".into(),
        });
    }

    // Every retained tensor is now owned by `raw`; release the original 449 MiB
    // safetensors byte buffer before quantization creates another set of weights.
    drop(bytes);

    let encoder_layer_indices = raw
        .keys()
        .filter_map(|name| {
            name.strip_prefix("bert.encoder.layer.")?
                .split_once('.')?
                .0
                .parse::<usize>()
                .ok()
        })
        .collect::<BTreeSet<_>>();
    let encoder_layers = encoder_layer_indices
        .last()
        .copied()
        .and_then(|last| last.checked_add(1))
        .ok_or_else(|| SearchError::ModelLoadFailed {
            path: path.to_path_buf(),
            source: "safetensors has no numbered BERT encoder layers".into(),
        })?;
    if encoder_layer_indices.len() != encoder_layers
        || !(0..encoder_layers).all(|index| encoder_layer_indices.contains(&index))
    {
        return Err(SearchError::ModelLoadFailed {
            path: path.to_path_buf(),
            source: "safetensors BERT encoder layers are not contiguous from zero".into(),
        });
    }

    // Second pass, part one: fuse each layer's Q/K/V projections while the raw
    // tensors are still present. Missing or malformed projections are a hard
    // topology failure: every attested BERT encoder layer must be executable.
    let mut qw: HashMap<String, LinearWeights> = HashMap::new();
    // Fuse each layer's Q/K/V projections into one `[3H, H]` linear
    // (key `…attention.self.qkv`). In int8 mode the forward quantizes `emb` once and runs a
    // single int8 GEMM instead of three — cutting the per-call quant / rayon-launch
    // / dequant / tape-node overhead that is a real fraction of the short-sequence
    // forward (the SDOT math itself is at its M4 throughput ceiling). The stacked
    // weight re-quantizes per output channel, so each of the 3H rows keeps its own
    // scale and the fused output is byte-identical to the three separate linears.
    for i in 0..encoder_layers {
        let p = format!("bert.encoder.layer.{i}");
        let parts = ["query", "key", "value"];
        let mut stacked: Vec<f32> = Vec::with_capacity(3 * H * H);
        let mut bias: Vec<f32> = Vec::with_capacity(3 * H);
        for part in parts {
            let wn = format!("{p}.attention.self.{part}.weight");
            match raw.get(&wn) {
                Some((vals, shape)) if shape.len() == 2 && shape[0] == H && shape[1] == H => {
                    stacked.extend_from_slice(vals);
                    let b = raw
                        .get(&format!("{p}.attention.self.{part}.bias"))
                        .map(|(b, _)| b.clone())
                        .unwrap_or_else(|| vec![0.0f32; H]);
                    bias.extend_from_slice(&b);
                }
                _ => {
                    return Err(SearchError::ModelLoadFailed {
                        path: path.to_path_buf(),
                        source: format!(
                            "encoder layer {i} has missing or malformed {part} projection"
                        )
                        .into(),
                    });
                }
            }
        }
        let (out, in_) = (3 * H, H);
        qw.insert(
            format!("{p}.attention.self.qkv"),
            LinearWeights::from_f32(&stacked, bias, out, in_, precision)?,
        );
        // Only the tape path for oversized documents needs separate Q/K/V.
        // Avoid transposing or quantizing all three a second time on the
        // bounded runtime path, where the maximum sequence is always fused.
        #[cfg(feature = "native-runtime")]
        for part in parts {
            raw.remove(&format!("{p}.attention.self.{part}.weight"));
            raw.remove(&format!("{p}.attention.self.{part}.bias"));
        }
    }

    // Second pass, part two: remove and prepare each Linear weight together
    // with its bias. Removing entries lets the large f32 vectors move into their
    // final owners instead of being cloned from the staging map.
    let linear_weight_names = raw
        .keys()
        .filter(|name| is_linear_weight(name))
        .cloned()
        .collect::<Vec<_>>();
    for name in linear_weight_names {
        let (vals, shape) = raw
            .remove(&name)
            .expect("linear weight name was collected from raw");
        let prefix = name.strip_suffix(".weight").expect("ends_with .weight");
        let out = *shape.first().unwrap_or(&0);
        let in_ = *shape.get(1).unwrap_or(&0);
        if out == 0 || in_ == 0 || out.checked_mul(in_) != Some(vals.len()) {
            return Err(SearchError::ModelLoadFailed {
                path: path.to_path_buf(),
                source: format!(
                    "linear weight {name} bad shape {shape:?} for {} values",
                    vals.len()
                )
                .into(),
            });
        }
        let bias = raw
            .remove(&format!("{prefix}.bias"))
            .map_or_else(|| vec![0.0f32; out], |(bias, _)| bias);
        // The int8 mode pre-packs eligible aarch64 weights once; the F32 mode
        // transposes once. Neither layout is rebuilt during inference.
        qw.insert(
            prefix.to_string(),
            LinearWeights::from_f32(&vals, bias, out, in_, precision)?,
        );
    }
    if qw.is_empty() {
        return Err(SearchError::ModelLoadFailed {
            path: path.to_path_buf(),
            source: "no Linear weights found".into(),
        });
    }

    let mut f32_params: HashMap<String, (Arc<Vec<f32>>, Vec<usize>)> = HashMap::new();
    for (name, (vals, shape)) in raw {
        if name.strip_suffix(".bias").is_some() && !name.contains("LayerNorm") {
            // Bias for a non-Linear auxiliary tensor; it is not a model leaf.
            continue;
        }
        f32_params.insert(name, (Arc::new(vals), shape));
    }

    Ok(SharedWeights {
        qw,
        f32_params,
        encoder_layers,
    })
}

/// Build a session by consuming parsed weights. Large embedding tables transfer
/// directly into the session; only the small `LayerNorm` values are duplicated
/// because the tape-free path also needs their raw buffers.
#[cfg(not(feature = "native-runtime"))]
pub(crate) fn build_model(shared: SharedWeights) -> SearchResult<Model> {
    let SharedWeights {
        qw,
        f32_params,
        encoder_layers,
    } = shared;
    let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
    session.no_grad_enter();
    let mut w = HashMap::with_capacity(f32_params.len());
    let mut raw_params = HashMap::with_capacity(f32_params.len());
    for (name, (vals, shape)) in f32_params {
        let raw_layer_norm = name.contains("LayerNorm").then(|| Arc::clone(&vals));
        let vals = Arc::try_unwrap(vals).unwrap_or_else(|vals| vals.as_ref().clone());
        let node = session
            .tensor_variable_f32(vals, shape, false)
            .map_err(|e| rerank_err("build_model", format!("create f32 tensor {name}: {e}")))?;
        if let Some(raw) = raw_layer_norm {
            raw_params.insert(name.clone(), raw);
        }
        w.insert(name, node);
    }
    // Tape boundary AFTER the persistent f32 leaves are created; each forward
    // truncates back to here to free intermediates while keeping parameters.
    let weights_boundary = session.autograd_graph_node_count();
    Ok(Model {
        s: session,
        w,
        qw,
        raw_params,
        encoder_layers,
        weights_boundary,
    })
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn rerank_checkpoint(cx: &Cx) -> SearchResult<()> {
    cx.checkpoint().map_err(|error| SearchError::Cancelled {
        phase: "native.rerank".to_owned(),
        reason: cx
            .cancel_reason()
            .map_or_else(|| error.to_string(), |reason| reason.to_string()),
    })
}

/// Retain only the next forward's token pairs and one lookahead pair. The
/// greedy partition and input order match the eager reranker. A pair larger
/// than the budget still runs alone. Empty or mismatched pairs cannot reach
/// the model, and each forward must return exactly one logit per pair.
/// Caller-owned text and the final logits are outside this token-storage bound.
fn rerank_native_batches(
    documents: &[RerankDocument],
    checkpoint: impl Fn() -> SearchResult<()>,
    mut tokenize: impl FnMut(&RerankDocument) -> SearchResult<(Vec<i64>, Vec<i64>)>,
    mut forward: impl FnMut(&[(Vec<i64>, Vec<i64>)]) -> SearchResult<Vec<f32>>,
) -> SearchResult<Vec<f32>> {
    checkpoint()?;
    let mut logits = Vec::with_capacity(documents.len());
    {
        let mut flush = |batch: &mut Vec<(Vec<i64>, Vec<i64>)>| -> SearchResult<()> {
            checkpoint()?;
            let scores = forward(batch)?;
            checkpoint()?;
            if scores.len() != batch.len() {
                return Err(rerank_err(
                    "classifier",
                    format!("expected {} logits, got {}", batch.len(), scores.len()),
                ));
            }
            logits.extend(scores);
            batch.clear();
            Ok(())
        };
        let mut batch = Vec::new();
        let mut tokens = 0_usize;
        for document in documents {
            checkpoint()?;
            let (ids, types) = tokenize(document)?;
            checkpoint()?;
            if ids.is_empty() || ids.len() != types.len() {
                return Err(rerank_err("forward_batch", "empty or mismatched token ids"));
            }
            let width = ids.len();
            if !batch.is_empty()
                && tokens
                    .checked_add(width)
                    .is_none_or(|total| total > MAX_BATCH_TOKENS)
            {
                flush(&mut batch)?;
                tokens = 0;
            }
            // The checked admission above either proved this sum fits the
            // budget or flushed the previous group, leaving only this pair.
            tokens += width;
            batch.push((ids, types));
        }
        if !batch.is_empty() {
            flush(&mut batch)?;
        }
    }
    checkpoint()?;
    Ok(logits)
}

impl NativeReranker {
    /// Tokenize a `(query, document)` pair into `(input_ids, token_type_ids)`
    /// using the exact truncation and padding policy executed by reranking.
    ///
    /// # Errors
    /// Returns [`SearchError::RerankFailed`] if tokenization fails.
    pub fn tokenize_pair_ids(
        &self,
        query: &str,
        document: &str,
    ) -> SearchResult<(Vec<i64>, Vec<i64>)> {
        let encoding = self
            .tokenizer
            .encode((query, document), true)
            .map_err(|e| rerank_err("tokenize", e))?;
        // Bound the materialized i64 ids before applying any native
        // serial padding. Both profiles preserve their tokenizer policy.
        let ids = crate::ids_to_truncated_i64(encoding.get_ids(), self.max_length);
        let typ = crate::ids_to_truncated_i64(encoding.get_type_ids(), self.max_length);
        #[cfg(feature = "native-runtime")]
        let (ids, typ) = {
            let (mut ids, mut typ) = (ids, typ);
            if let Some(padding) = &self.padding {
                runtime::pad_ids(&mut ids, &mut typ, padding, self.max_length);
            }
            (ids, typ)
        };
        Ok((ids, typ))
    }

    fn rerank_checked(
        &self,
        query: &str,
        documents: &[RerankDocument],
        checkpoint: impl Fn() -> SearchResult<()>,
    ) -> SearchResult<Vec<RerankScore>> {
        checkpoint()?;
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        // Acquire on the first prepared group and retain model admission for
        // the request. Later tokenization cannot accumulate an entire corpus
        // before its first forward or conceal a failed/cancelled early group.
        let mut model: Option<std::sync::MutexGuard<'_, Model>> = None;
        let logits = rerank_native_batches(
            documents,
            &checkpoint,
            |doc| self.tokenize_pair_ids(query, doc.text.as_str()),
            |batch| {
                if model.is_none() {
                    model = Some(self.inner.lock().map_err(|error| {
                        rerank_err("lock", format!("reranker mutex poisoned: {error}"))
                    })?);
                }
                // A synchronous caller can hold this mutex while the async
                // request is cancelled. Recheck after acquiring admission.
                checkpoint()?;
                model
                    .as_mut()
                    .expect("model guard acquired above")
                    .forward_batch(batch)
            },
        )?;
        drop(model);

        checkpoint()?;

        let out = documents
            .iter()
            .zip(logits)
            .enumerate()
            .map(|(rank, (doc, logit))| {
                let (score, raw_logit) = if logit.is_finite() {
                    (sigmoid(logit), Some(logit))
                } else {
                    (0.0, None)
                };
                RerankScore {
                    doc_id: doc.doc_id.clone(),
                    score,
                    original_rank: rank,
                    raw_logit,
                }
            })
            .collect();
        Ok(out)
    }
}

impl SyncRerank for NativeReranker {
    fn rerank_sync(
        &self,
        query: &str,
        documents: &[RerankDocument],
    ) -> SearchResult<Vec<RerankScore>> {
        self.rerank_checked(query, documents, || Ok(()))
    }

    fn id(&self) -> &str {
        &self.id
    }

    fn model_name(&self) -> &str {
        &self.name
    }

    fn max_length(&self) -> usize {
        self.max_length
    }

    fn is_available(&self) -> bool {
        true
    }
}

impl frankensearch_core::traits::Reranker for NativeReranker {
    fn rerank<'a>(
        &'a self,
        cx: &'a Cx,
        query: &'a str,
        documents: &'a [RerankDocument],
    ) -> frankensearch_core::traits::SearchFuture<'a, Vec<RerankScore>> {
        Box::pin(self.infer(cx, query, documents))
    }

    fn id(&self) -> &str {
        &self.id
    }

    fn model_name(&self) -> &str {
        &self.name
    }

    fn max_length(&self) -> usize {
        self.max_length
    }

    fn is_available(&self) -> bool {
        self.blocking_pool
            .as_ref()
            .is_some_and(|pool| !pool.is_shutdown())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod inference_dispatch {
        use std::future::poll_fn;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::task::Poll;
        use std::time::{Duration, Instant};

        use asupersync::runtime::RuntimeBuilder;
        use asupersync::runtime::blocking_pool::BlockingPool;
        use asupersync::types::Budget;

        use super::*;

        async fn dispatch<T, F>(cx: &Cx, pool: BlockingPoolHandle, work: F) -> SearchResult<T>
        where
            T: Send + 'static,
            F: FnOnce(&dyn Fn() -> SearchResult<()>) -> SearchResult<T> + Send + 'static,
        {
            run_native_inference(
                cx,
                pool,
                "native.rerank",
                rerank_checkpoint,
                |message| rerank_err("inference worker", message),
                work,
            )
            .await
        }

        struct Retired(Arc<AtomicBool>);

        impl Drop for Retired {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        #[test]
        fn preserves_results_and_refuses_shutdown_admission() {
            let runtime = RuntimeBuilder::current_thread()
                .blocking_threads(0, 1)
                .build()
                .unwrap();
            let cx = runtime.request_cx_with_budget(Budget::INFINITE);
            let pool = runtime.blocking_handle().unwrap();
            let caller = std::thread::current().id();
            let worker = runtime
                .block_on(dispatch(&cx, pool.clone(), |_| {
                    assert!(!Cx::is_active());
                    Ok(std::thread::current().id())
                }))
                .unwrap();
            assert_ne!(worker, caller);
            let error = runtime
                .block_on(dispatch(&cx, pool, |_| {
                    Err::<(), _>(SearchError::ModelNotFound {
                        name: "typed-worker-error".to_owned(),
                    })
                }))
                .unwrap_err();
            assert!(matches!(
                error,
                SearchError::ModelNotFound { name } if name == "typed-worker-error"
            ));

            let stopped = BlockingPool::new(0, 1);
            assert!(stopped.shutdown_and_wait(Duration::from_secs(2)));
            let result: SearchResult<()> =
                runtime.block_on(dispatch(&cx, stopped.handle(), |_| {
                    panic!("a stopped pool must not invoke native work")
                }));
            assert!(matches!(result, Err(SearchError::RerankFailed { .. })));
            let cancelled = runtime.request_cx_with_budget(Budget::INFINITE);
            cancelled.cancel_fast(asupersync::CancelKind::User);
            let result: SearchResult<()> =
                runtime.block_on(dispatch(&cancelled, stopped.handle(), |_| {
                    panic!("cancellation must prevent native work")
                }));
            assert!(matches!(result, Err(SearchError::Cancelled { .. })));

            let racing = BlockingPool::new(0, 1);
            let calls = Arc::new(AtomicUsize::new(0));
            runtime.block_on(async {
                let observed = Arc::clone(&calls);
                let mut pending = Box::pin(dispatch(&cx, racing.handle(), move |_| {
                    observed.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                }));
                poll_fn(|task| {
                    assert!(pending.as_mut().poll(task).is_pending());
                    Poll::Ready(())
                })
                .await;
                // The current-thread runtime has admitted the child, but has
                // not polled its pool submission before this shutdown.
                assert!(racing.shutdown_and_wait(Duration::from_secs(2)));
                let error = pending.await.unwrap_err();
                assert!(matches!(error, SearchError::RerankFailed { .. }));
                assert!(error.to_string().contains("shut down during"));
            });
            assert_eq!(calls.load(Ordering::SeqCst), 0);
            assert!(runtime.shutdown_timeout(Duration::from_secs(5)));
        }

        #[test]
        fn cancellation_retains_model_admission_until_work_retires() {
            let runtime = RuntimeBuilder::current_thread()
                .blocking_threads(0, 1)
                .build()
                .unwrap();
            let inspector =
                runtime.task_inspector(asupersync::observability::TaskInspectorConfig::default());
            for fail in [false, true] {
                let cx = runtime.request_cx_with_budget(Budget::INFINITE);
                let admission = Arc::new(AsyncMutex::new(()));
                let started = Arc::new(AtomicBool::new(false));
                let retired = Arc::new(AtomicBool::new(false));
                let (release_tx, release_rx) = std::sync::mpsc::channel();
                runtime.block_on(async {
                    let before: Vec<_> = inspector
                        .list_active_tasks()
                        .into_iter()
                        .map(|task| task.id)
                        .collect();
                    let guard = OwnedMutexGuard::lock(Arc::clone(&admission), &cx)
                        .await
                        .unwrap();
                    let entered = Arc::clone(&started);
                    let retirement = Retired(Arc::clone(&retired));
                    let mut pending = Box::pin(dispatch(
                        &cx,
                        runtime.blocking_handle().unwrap(),
                        move |_| {
                            let _admission = guard;
                            let _retirement = retirement;
                            entered.store(true, Ordering::Release);
                            release_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                            if fail {
                                Err(SearchError::ModelNotFound {
                                    name: "late-worker-error".to_owned(),
                                })
                            } else {
                                Ok(17)
                            }
                        },
                    ));
                    let deadline = Instant::now() + Duration::from_secs(2);
                    poll_fn(|task| {
                        assert!(pending.as_mut().poll(task).is_pending());
                        if started.load(Ordering::Acquire) {
                            Poll::Ready(())
                        } else {
                            assert!(Instant::now() < deadline, "worker did not start");
                            task.waker().wake_by_ref();
                            Poll::Pending
                        }
                    })
                    .await;
                    let admitted: Vec<_> = inspector
                        .list_active_tasks()
                        .into_iter()
                        .filter(|task| !before.contains(&task.id))
                        .collect();
                    assert_eq!(admitted.len(), 1);
                    let admitted = &admitted[0];

                    cx.cancel_fast(asupersync::CancelKind::User);
                    let deadline = Instant::now() + Duration::from_secs(2);
                    poll_fn(|task| {
                        assert!(
                            pending.as_mut().poll(task).is_pending(),
                            "cancellation must await actual native work retirement"
                        );
                        let current = inspector
                            .inspect_task(admitted.id)
                            .expect("the paused worker remains region-owned");
                        assert!(!current.is_terminal());
                        // A first Pending alone also passes with a soft wrapper.
                        // Require this exact worker to dispatch cancellation.
                        if current.poll_count > admitted.poll_count {
                            Poll::Ready(())
                        } else {
                            assert!(Instant::now() < deadline, "cancellation was not dispatched");
                            task.waker().wake_by_ref();
                            Poll::Pending
                        }
                    })
                    .await;
                    assert!(!retired.load(Ordering::Acquire));
                    assert!(admission.try_lock().is_err());
                    release_tx.send(()).unwrap();
                    assert!(matches!(pending.await, Err(SearchError::Cancelled { .. })));
                    assert!(retired.load(Ordering::Acquire));
                    assert!(admission.try_lock().is_ok());
                });
            }
            assert!(runtime.shutdown_timeout(Duration::from_secs(5)));
        }

        #[test]
        fn dropped_queued_work_never_runs_or_releases_admission_early() {
            let runtime = RuntimeBuilder::current_thread()
                .blocking_threads(0, 1)
                .build()
                .unwrap();
            let inspector =
                runtime.task_inspector(asupersync::observability::TaskInspectorConfig::default());
            let pool = BlockingPool::new(0, 1);
            let cx = runtime.request_cx_with_budget(Budget::INFINITE);
            let admission = Arc::new(AsyncMutex::new(()));
            let calls = Arc::new(AtomicUsize::new(0));
            let retired = Arc::new(AtomicBool::new(false));
            let (entered_tx, entered_rx) = std::sync::mpsc::channel();
            let (release_tx, release_rx) = std::sync::mpsc::channel();
            let blocker = pool.spawn(move || {
                entered_tx.send(()).unwrap();
                release_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            });
            entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            runtime.block_on(async {
                let before: Vec<_> = inspector
                    .list_active_tasks()
                    .into_iter()
                    .map(|task| task.id)
                    .collect();
                let guard = OwnedMutexGuard::lock(Arc::clone(&admission), &cx)
                    .await
                    .unwrap();
                let observed = Arc::clone(&calls);
                let retirement = Retired(Arc::clone(&retired));
                let mut pending = Box::pin(dispatch(&cx, pool.handle(), move |_| {
                    let _admission = guard;
                    let _retirement = retirement;
                    observed.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                }));
                let deadline = Instant::now() + Duration::from_secs(2);
                poll_fn(|task| {
                    assert!(pending.as_mut().poll(task).is_pending());
                    if pool.pending_count() == 1 {
                        Poll::Ready(())
                    } else {
                        assert!(Instant::now() < deadline, "native work was not queued");
                        task.waker().wake_by_ref();
                        Poll::Pending
                    }
                })
                .await;
                let admitted: Vec<_> = inspector
                    .list_active_tasks()
                    .into_iter()
                    .filter(|task| !before.contains(&task.id))
                    .collect();
                assert_eq!(admitted.len(), 1);
                let admitted = &admitted[0];
                drop(pending);
                let deadline = Instant::now() + Duration::from_secs(2);
                poll_fn(|task| {
                    let current = inspector
                        .inspect_task(admitted.id)
                        .expect("queued captures remain region-owned");
                    assert!(!current.is_terminal());
                    if current.poll_count > admitted.poll_count {
                        Poll::Ready(())
                    } else {
                        assert!(Instant::now() < deadline, "abandonment was not dispatched");
                        task.waker().wake_by_ref();
                        Poll::Pending
                    }
                })
                .await;
                assert_eq!(calls.load(Ordering::SeqCst), 0);
                assert!(!retired.load(Ordering::Acquire));
                assert!(admission.try_lock().is_err());

                release_tx.send(()).unwrap();
                let deadline = Instant::now() + Duration::from_secs(2);
                poll_fn(|task| {
                    if inspector
                        .inspect_task(admitted.id)
                        .is_none_or(|task| task.is_terminal())
                    {
                        Poll::Ready(())
                    } else {
                        assert!(Instant::now() < deadline, "queued captures did not retire");
                        task.waker().wake_by_ref();
                        Poll::Pending
                    }
                })
                .await;
                assert_eq!(calls.load(Ordering::SeqCst), 0);
                assert!(retired.load(Ordering::Acquire));
                assert!(admission.try_lock().is_ok());
                assert_eq!(dispatch(&cx, pool.handle(), |_| Ok(19)).await.unwrap(), 19);
            });
            assert!(blocker.wait_timeout(Duration::from_secs(2)));
            assert!(pool.shutdown_and_wait(Duration::from_secs(2)));
            assert!(runtime.shutdown_timeout(Duration::from_secs(5)));
        }
    }

    #[test]
    fn registered_artifact_reader_rejects_changed_bytes_even_with_restored_mtime() {
        use frankensearch_embed::model_manifest::ModelFile;

        for name in [TOKENIZER_JSON, SAFETENSORS_FALLBACK] {
            let temp = tempfile::tempdir().unwrap();
            let path = temp.path().join(name);
            let original = b"registered artifact bytes";
            fs::write(&path, original).unwrap();
            let original_mtime = fs::metadata(&path).unwrap().modified().unwrap();
            let artifact = ModelFile {
                name: name.to_owned(),
                sha256: frankensearch_core::sha256_checksum(original)
                    .strip_prefix("sha256:")
                    .unwrap()
                    .to_owned(),
                size: u64::try_from(original.len()).unwrap(),
                url: None,
            };
            assert_eq!(
                read_registered_reranker_artifact(temp.path(), &artifact).unwrap(),
                original
            );
            let mut changed = original.to_vec();
            changed[0] ^= 1;
            for bytes in [changed, original[..original.len() - 1].to_vec(), {
                let mut longer = original.to_vec();
                longer.push(0);
                longer
            }] {
                fs::write(&path, bytes).unwrap();
                fs::File::open(&path)
                    .unwrap()
                    .set_modified(original_mtime)
                    .unwrap();
                assert!(matches!(
                    read_registered_reranker_artifact(temp.path(), &artifact),
                    Err(SearchError::HashMismatch { .. })
                ));
            }
            fs::write(&path, original).unwrap();
            assert_eq!(
                read_registered_reranker_artifact(temp.path(), &artifact).unwrap(),
                original
            );
            fs::rename(&path, temp.path().join("retained-original")).unwrap();
            assert!(matches!(
                read_registered_reranker_artifact(temp.path(), &artifact),
                Err(SearchError::ModelNotFound { .. })
            ));
        }
    }

    #[cfg(unix)]
    #[test]
    fn registered_artifact_reader_rejects_symlinks_to_matching_bytes() {
        let temp = tempfile::tempdir().unwrap();
        let original = b"registered artifact bytes";
        let retained = temp.path().join("retained-original");
        fs::write(&retained, original).unwrap();
        for name in [TOKENIZER_JSON, SAFETENSORS_FALLBACK] {
            std::os::unix::fs::symlink(&retained, temp.path().join(name)).unwrap();
            let artifact = frankensearch_embed::model_manifest::ModelFile {
                name: name.to_owned(),
                sha256: frankensearch_core::sha256_checksum(original)[7..].to_owned(),
                size: u64::try_from(original.len()).unwrap(),
                url: None,
            };
            assert!(matches!(
                read_registered_reranker_artifact(temp.path(), &artifact),
                Err(SearchError::ModelLoadFailed { .. })
            ));
        }
    }

    #[test]
    fn registered_loader_rejects_preferred_shadow_weights_before_construction() {
        for directory in [false, true] {
            let temp = tempfile::tempdir().unwrap();
            let shadow = temp.path().join(SAFETENSORS_PRIMARY);
            if directory {
                fs::create_dir(&shadow).unwrap();
            } else {
                fs::write(&shadow, b"unregistered preferred weights").unwrap();
            }
            let error = NativeReranker::load_registered(temp.path()).unwrap_err();
            assert!(
                matches!(error, SearchError::ModelLoadFailed { ref path, .. }
                if path == &shadow)
            );
            assert!(error.to_string().contains("unregistered preferred weights"));
        }
        #[cfg(unix)]
        {
            let temp = tempfile::tempdir().unwrap();
            let shadow = temp.path().join(SAFETENSORS_PRIMARY);
            std::os::unix::fs::symlink("missing-shadow-target", &shadow).unwrap();
            let error = NativeReranker::load_registered(temp.path()).unwrap_err();
            assert!(
                matches!(error, SearchError::ModelLoadFailed { ref path, .. }
                if path == &shadow)
            );
        }
    }

    #[test]
    fn registered_cache_contract_invalidates_same_id_artifact_and_execution_changes() {
        let manifest = frankensearch_embed::model_manifest::ModelManifest::ms_marco_reranker();
        let fingerprint = NativeReranker::registered_cache_contract().unwrap();
        assert_eq!(
            fingerprint,
            registered_reranker_cache_contract(&manifest, REGISTERED_RERANKER_EXECUTION_REVISION)
                .unwrap()
        );
        let mut revisions = Vec::new();
        let mut changed = manifest.clone();
        changed.revision = "a".repeat(40);
        revisions.push(changed);
        for name in [SAFETENSORS_FALLBACK, TOKENIZER_JSON] {
            let mut changed = manifest.clone();
            changed
                .files
                .iter_mut()
                .find(|file| file.name == name)
                .unwrap()
                .sha256 = "a".repeat(64);
            revisions.push(changed);
        }
        for changed in revisions {
            assert_eq!(changed.id, manifest.id);
            assert_ne!(
                fingerprint,
                registered_reranker_cache_contract(
                    &changed,
                    REGISTERED_RERANKER_EXECUTION_REVISION
                )
                .unwrap()
            );
        }
        assert_ne!(
            fingerprint,
            registered_reranker_cache_contract(&manifest, "different-numerical-policy").unwrap()
        );
        assert!(registered_reranker_cache_contract(&manifest, "").is_err());
        let mut unpinned = manifest;
        unpinned.revision = "main".to_owned();
        assert!(
            registered_reranker_cache_contract(&unpinned, REGISTERED_RERANKER_EXECUTION_REVISION)
                .is_err()
        );
    }

    // Explicit producer qualification, not a promise about every GNU libc or
    // x86 CPU. Run on the retained GNU x86 producer with its resolved expf
    // implementation and executable provenance recorded by the RCH driver.
    #[cfg(all(target_os = "linux", target_env = "gnu", target_arch = "x86_64"))]
    #[test]
    #[ignore = "requires the qualified GNU x86 live expf producer"]
    fn scalar_exp_matches_live_qualified_gnu_x86_producer() {
        fn compare(input_bits: u32, sample: &str) {
            let input = f32::from_bits(input_bits);
            if !input.is_finite() {
                return;
            }
            // Keep the oracle a runtime library operation, independent of
            // the candidate implementation and its table/constants.
            let expected = std::hint::black_box(input).exp().to_bits();
            let observed = scalar_exp_fma(input).to_bits();
            assert_eq!(
                observed, expected,
                "sample={sample} input_bits={input_bits:#010x} input={input:?} \
                 candidate_bits={observed:#010x} oracle_bits={expected:#010x}",
            );
        }

        // The conversion intentionally selects the nearest representable
        // f32 input around a mathematical grid or reduction boundary.
        #[allow(clippy::cast_possible_truncation)]
        fn input_bits(value: f64) -> u32 {
            (value as f32).to_bits()
        }

        // An odd additive stride traverses all u32 patterns before repeating.
        // This bounded prefix spans signs, exponents and significands; the
        // comparison helper excludes only non-finite inputs.
        let mut bits = 0_u32;
        for _ in 0..65_536 {
            compare(bits, "finite-bit-stride");
            bits = bits.wrapping_add(0x9e37_79b9);
        }

        // Dense practical stable-softmax range: [-128, 0] at exact 1/256
        // spacing, including the subnormal-output and zero-output region.
        for step in -32_768..=0 {
            compare(input_bits(f64::from(step) / 256.0), "softmax-grid");
        }

        // Neighbors on both sides of every half-integer reduction boundary
        // throughout the finite expf output range. Use a separate literal
        // here so this sampling does not read the candidate's constants.
        let reduction_scale = 32.0 / std::f64::consts::LN_2;
        for integer in -4_800..=4_096 {
            let center = input_bits((f64::from(integer) + 0.5) / reduction_scale);
            for offset in -2..=2 {
                compare(center.wrapping_add_signed(offset), "reduction-neighbor");
            }
        }

        // Directly cover representable neighbors at both range thresholds,
        // the normal/subnormal input boundary, signed zero, and the captured
        // hard model input where promotion to f64 exp chooses another bit.
        for center in [
            0x42b1_7217_u32,
            0xc2cf_f1b4,
            0x0080_0000,
            0x8080_0000,
            0x0000_0000,
            0x8000_0000,
            0xc088_10e8,
        ] {
            for offset in -8..=8 {
                compare(center.wrapping_add_signed(offset), "edge-neighbor");
            }
        }
    }

    #[test]
    fn scalar_exp_preserves_recorded_rounding_and_extremes() {
        // Retained GNU FMA producer outputs, including a captured model input
        // for which exp(f64(input)) rounded to f32 chooses the other adjacent bit.
        for (input, expected) in [
            (0x0000_0000, 0x3f80_0000),
            (0x8000_0000, 0x3f80_0000),
            (0x3f80_0000, 0x402d_f854),
            (0xbf80_0000, 0x3ebc_5ab2),
            (0xc088_10e8, 0x3c69_3931),
            (0x42b1_7217, 0x7f7f_ff84),
            (0x42b1_7218, 0x7f80_0000),
            (0xc2cf_f1b4, 0x0000_0001),
            (0xc2cf_f1b5, 0x0000_0000),
            (0x7f80_0000, 0x7f80_0000),
            (0xff80_0000, 0x0000_0000),
        ] {
            assert_eq!(scalar_exp_fma(f32::from_bits(input)).to_bits(), expected);
        }
        for input in [0x7fc0_0001, 0xffc0_0001, 0x7fa0_0001] {
            assert!(scalar_exp_fma(f32::from_bits(input)).is_nan());
        }
    }

    #[test]
    fn non_fused_exp_preserves_exceptional_lanes() {
        let input = f32x8::new([
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc0_1234),
            f32::from_bits(0xff80_0001),
            f32::MAX,
            -f32::MAX,
        ]);
        assert_eq!(
            exp_vec8_non_fused(input).to_array().map(f32::to_bits),
            [
                1.0_f32.to_bits(),
                1.0_f32.to_bits(),
                f32::INFINITY.to_bits(),
                0,
                0x7fc0_0101,
                0x7fc0_0101,
                f32::INFINITY.to_bits(),
                0,
            ]
        );
        assert_eq!(
            exp_vec8_non_fused(f32x8::splat(-104.0))
                .to_array()
                .map(f32::to_bits),
            [0; 8]
        );
    }

    // The oracle is the existing producer's actual separately rounded wide
    // implementation. FMA-enabled builds use a different oracle and must not
    // silently replace this comparison with a tolerance or another polynomial.
    #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
    #[test]
    fn non_fused_exp_matches_existing_x86_producer_bits() {
        fn check(lanes: [f32; 8]) {
            let input = f32x8::new(lanes);
            assert_eq!(
                exp_vec8_non_fused(input).to_array().map(f32::to_bits),
                input.exp().to_array().map(f32::to_bits),
                "input bits: {:?}",
                lanes.map(f32::to_bits)
            );
        }

        for sample in 0_u16..=u16::MAX {
            let x = -104.0 + f32::from(sample) * (193.0 / 65_535.0);
            check([x, x.next_down(), x.next_up(), -x, 0.0, -0.0, 1.0, -1.0]);
        }
        check([
            (-103.63_f32).next_down(),
            -103.63,
            (-103.63_f32).next_up(),
            88.723_f32.next_down(),
            88.723,
            88.723_f32.next_up(),
            f32::INFINITY,
            f32::NEG_INFINITY,
        ]);
        for exponent in -150_i16..=128 {
            let boundary = (f32::from(exponent) + 0.5) / std::f32::consts::LOG2_E;
            let center = f32::from(exponent) / std::f32::consts::LOG2_E;
            check([
                boundary.next_down(),
                boundary,
                boundary.next_up(),
                center.next_down(),
                center,
                center.next_up(),
                f32::INFINITY,
                f32::NEG_INFINITY,
            ]);
        }
        let mut seed = 0x6d2b_79f5_u32;
        for _ in 0..8192 {
            let lanes = std::array::from_fn(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                f32::from_bits(seed)
            });
            check(lanes);
            let mut reversed = lanes;
            reversed.reverse();
            check(reversed);
        }
    }

    fn verified_async_fixture() -> NativeReranker {
        let dir = model_dir().expect("reranker fixture required");
        NativeReranker::load_registered(dir).expect("actual registered native reranker")
    }

    #[test]
    #[ignore = "requires verified FRANKENSEARCH_RERANK_MODEL_DIR; run optimized"]
    fn async_fixture_preserves_scores_and_requires_explicit_pool() {
        use frankensearch_core::traits::Reranker;

        let native = verified_async_fixture();
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .blocking_threads(0, 2)
            .build()
            .unwrap();
        let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        let query = "how to retry failed requests";
        let documents = [
            doc("bread", "A recipe for baking sourdough bread."),
            doc(
                "retry",
                "Retry failed network requests with exponential backoff and jitter.",
            ),
            doc(
                "duplicate",
                "Retry failed network requests with exponential backoff and jitter.",
            ),
        ];
        assert!(!Reranker::is_available(&native));
        let error = runtime
            .block_on(native.rerank(&cx, query, &documents))
            .expect_err("no inline inference without a pool");
        assert!(matches!(error, SearchError::RerankFailed { .. }));
        assert!(error.to_string().contains("caller-owned blocking pool"));
        assert!(matches!(
            runtime.block_on(native.rerank(&cx, query, &[])),
            Err(SearchError::RerankFailed { .. })
        ));

        let expected = native.rerank_sync(query, &documents).unwrap();
        let native = native.with_blocking_pool(runtime.blocking_handle().unwrap());
        let cloned = native.clone();
        assert!(Reranker::is_available(&cloned));
        assert_eq!(Reranker::id(&cloned), SyncRerank::id(&native));
        assert_eq!(
            Reranker::model_name(&cloned),
            SyncRerank::model_name(&native)
        );
        assert_eq!(
            Reranker::max_length(&cloned),
            SyncRerank::max_length(&native)
        );
        let actual = runtime
            .block_on(cloned.rerank(&cx, query, &documents))
            .unwrap();
        assert_eq!(actual.len(), documents.len());
        assert_eq!(
            actual
                .iter()
                .map(|score| score.doc_id.as_str())
                .collect::<Vec<_>>(),
            ["retry", "duplicate", "bread"]
        );
        assert!(actual[0].score > actual[2].score);
        assert_eq!(actual[0].score, actual[1].score);
        for score in &actual {
            let reference = &expected[score.original_rank];
            assert_eq!(score.doc_id, reference.doc_id);
            assert_eq!(score.score.to_bits(), reference.score.to_bits());
            assert_eq!(
                score.raw_logit.map(f32::to_bits),
                reference.raw_logit.map(f32::to_bits)
            );
        }
        assert!(
            runtime
                .block_on(native.rerank(&cx, query, &[]))
                .unwrap()
                .is_empty()
        );
        let cancelled = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        cancelled.cancel_fast(asupersync::CancelKind::User);
        for input in [documents.as_slice(), &[]] {
            assert!(matches!(
                runtime.block_on(native.rerank(&cancelled, query, input)),
                Err(SearchError::Cancelled { .. })
            ));
        }
        assert!(native.admission.try_lock().is_ok());
        let stopped_pool = asupersync::runtime::blocking_pool::BlockingPool::new(0, 1);
        let stopped = native.clone().with_blocking_pool(stopped_pool.handle());
        assert!(stopped_pool.shutdown_and_wait(std::time::Duration::from_secs(2)));
        assert!(!Reranker::is_available(&stopped));
        let error = runtime
            .block_on(stopped.rerank(&cx, query, &documents))
            .unwrap_err();
        assert!(matches!(error, SearchError::RerankFailed { .. }));
        assert!(error.to_string().contains("blocking pool is shut down"));
        assert!(native.admission.try_lock().is_ok());

        // Shutdown after the initial pool check but before admission must be
        // refused before native work can reach the live scheduler.
        let racing_pool = asupersync::runtime::blocking_pool::BlockingPool::new(0, 1);
        let racing = native.clone().with_blocking_pool(racing_pool.handle());
        runtime.block_on(async {
            let admission = OwnedMutexGuard::lock(Arc::clone(&native.admission), &cx)
                .await
                .unwrap();
            let mut pending = racing.rerank(&cx, query, &documents);
            std::future::poll_fn(|task_cx| {
                assert!(pending.as_mut().poll(task_cx).is_pending());
                std::task::Poll::Ready(())
            })
            .await;
            assert!(racing_pool.shutdown_and_wait(std::time::Duration::from_secs(2)));
            drop(admission);
            let error = pending.await.unwrap_err();
            assert!(matches!(error, SearchError::RerankFailed { .. }));
            assert!(error.to_string().contains("blocking pool is shut down"));
        });
        assert!(native.admission.try_lock().is_ok());
        assert!(runtime.shutdown_timeout(std::time::Duration::from_secs(5)));
    }

    #[test]
    #[ignore = "requires verified FRANKENSEARCH_RERANK_MODEL_DIR; run optimized"]
    fn async_fixture_request_cancellation_after_admission_never_publishes_scores() {
        use frankensearch_core::traits::Reranker;
        use std::time::{Duration, Instant};

        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .blocking_threads(0, 1)
            .build()
            .unwrap();
        let pool = runtime.blocking_handle().unwrap();
        let native = verified_async_fixture().with_blocking_pool(pool.clone());
        let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        let documents = [doc(
            "retry",
            "Retry failed requests with exponential backoff.",
        )];
        let (held_tx, held_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let model = Arc::clone(&native.inner);
            scope.spawn(move || {
                let _model = model.lock().unwrap();
                held_tx.send(()).unwrap();
                let _ = release_rx.recv_timeout(Duration::from_secs(5));
            });
            held_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            runtime.block_on(async {
                let mut running = native.rerank(&cx, "retry", &documents);
                std::future::poll_fn(|task_cx| {
                    assert!(running.as_mut().poll(task_cx).is_pending());
                    std::task::Poll::Ready(())
                })
                .await;
                let started = Instant::now();
                while pool.busy_threads() != 1 {
                    assert!(
                        started.elapsed() < Duration::from_secs(2),
                        "worker did not start"
                    );
                    asupersync::time::sleep(cx.now(), Duration::from_millis(1)).await;
                }
                cx.cancel_fast(asupersync::CancelKind::User);
                release_tx.send(()).unwrap();
                assert!(
                    matches!(running.await, Err(SearchError::Cancelled { .. })),
                    "request cancellation after admission must not return successful scores"
                );
            });
        });
        assert!(native.admission.try_lock().is_ok());
        let fresh = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        let scores = runtime
            .block_on(native.rerank(&fresh, "retry", &documents))
            .unwrap();
        assert_eq!(scores.len(), 1);
        assert!(scores[0].score.is_finite());
        assert!(runtime.shutdown_timeout(Duration::from_secs(5)));
    }

    #[test]
    #[ignore = "requires verified FRANKENSEARCH_RERANK_MODEL_DIR; run optimized"]
    fn async_fixture_timeout_retains_admission_and_cancels_queued_waiter() {
        use frankensearch_core::traits::Reranker;
        use std::future::poll_fn;
        use std::task::Poll;
        use std::time::{Duration, Instant};

        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .blocking_threads(0, 2)
            .build()
            .unwrap();
        let pool = runtime.blocking_handle().unwrap();
        let native = verified_async_fixture().with_blocking_pool(pool.clone());
        let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        let waiting_cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        let documents = [doc(
            "retry",
            "Retry failed requests with exponential backoff.",
        )];
        let (held_tx, held_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            // Hold the actual model. The fuse turns accidental inline execution
            // into a failed responsiveness assertion rather than a test hang.
            let model = Arc::clone(&native.inner);
            scope.spawn(move || {
                let _model = model.lock().unwrap();
                held_tx.send(()).unwrap();
                let _ = release_rx.recv_timeout(Duration::from_secs(5));
            });
            held_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            runtime.block_on(async {
                let started = Instant::now();
                let mut running = native.rerank(&cx, "retry", &documents);
                poll_fn(|task_cx| {
                    assert!(running.as_mut().poll(task_cx).is_pending());
                    Poll::Ready(())
                })
                .await;
                while pool.busy_threads() != 1 {
                    assert!(
                        started.elapsed() < Duration::from_secs(2),
                        "worker did not start"
                    );
                    asupersync::time::sleep(cx.now(), Duration::from_millis(1)).await;
                }
                assert!(native.admission.try_lock().is_err());
                assert!(
                    asupersync::time::timeout(cx.now(), Duration::from_millis(20), running)
                        .await
                        .is_err()
                );
                assert!(
                    started.elapsed() < Duration::from_secs(2),
                    "executor was blocked"
                );
                assert_eq!(pool.busy_threads(), 1);
                assert!(
                    native.admission.try_lock().is_err(),
                    "dropped future must leave admission with its worker"
                );

                let cloned = native.clone();
                let mut waiting = cloned.rerank(&waiting_cx, "retry", &documents);
                poll_fn(|task_cx| {
                    assert!(waiting.as_mut().poll(task_cx).is_pending());
                    Poll::Ready(())
                })
                .await;
                waiting_cx.cancel_fast(asupersync::CancelKind::User);
                assert!(matches!(waiting.await, Err(SearchError::Cancelled { .. })));
                assert_eq!(
                    pool.busy_threads(),
                    1,
                    "cancelled admission used another worker"
                );
                assert_eq!(pool.pending_count(), 0);
                release_tx.send(()).unwrap();
                let drain_started = Instant::now();
                while pool.busy_threads() != 0 {
                    assert!(
                        drain_started.elapsed() < Duration::from_secs(2),
                        "worker did not drain"
                    );
                    asupersync::time::sleep(cx.now(), Duration::from_millis(1)).await;
                }
                assert!(native.admission.try_lock().is_ok());
                let healthy = cloned.rerank(&cx, "retry", &documents).await.unwrap();
                let sync = native.rerank_sync("retry", &documents).unwrap();
                assert_eq!(healthy.len(), 1);
                assert_eq!(healthy[0].doc_id, "retry");
                assert_eq!(healthy[0].raw_logit, sync[0].raw_logit);
                assert_eq!(healthy[0].score, sync[0].score);
            });
        });
        assert!(runtime.shutdown_timeout(Duration::from_secs(5)));
    }

    #[test]
    fn f32_weight_decode_preserves_bits_for_aligned_and_unaligned_storage() {
        // Signed zero, subnormals, finite extremes, infinities, and NaN payloads
        // must survive loading without any floating-point arithmetic.
        let bits = [
            0_u32,
            0x8000_0000,
            1,
            0x8000_0001,
            0x007f_ffff,
            0x0080_0000,
            0x7f7f_ffff,
            0xff7f_ffff,
            0x7f80_0000,
            0xff80_0000,
            0x7fc0_1234,
            0x7f80_0001,
            0xffc0_4321,
        ];
        let bytes = bits
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        // u32 storage supplies a known aligned base; the offsets exercise every
        // possible alignment, including the scalar fallback, on either endian.
        let mut storage = vec![0_u32; bits.len() + 1];
        for offset in 0..4 {
            let storage_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut storage);
            storage_bytes[offset..offset + bytes.len()].copy_from_slice(&bytes);
            let input = &storage_bytes[offset..offset + bytes.len()];
            assert_eq!(
                decode_f32_le(input)
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                bits,
                "byte offset {offset}"
            );
        }
        assert!(decode_f32_le(&[]).is_empty());
        for len in 1..4 {
            assert!(decode_f32_le(&bytes[..len]).is_empty());
            assert_eq!(decode_f32_le(&bytes[..4 + len])[0].to_bits(), bits[0]);
            assert_eq!(decode_f32_le(&bytes[..4 + len]).len(), 1);
        }
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", feature = "native"))]
    fn exact_int8_dot_linear_matches_frankentorch_bits() {
        for k in [1, 7, 8, 31, 32, 33, 384, 1536] {
            for m in [0, 1, 3] {
                let n = 9;
                let mut input = (0..m * k)
                    .map(|i| f32::from(i16::try_from(i * 17 % 255).unwrap() - 127) / 3.0)
                    .collect::<Vec<_>>();
                if input.len() >= 8 {
                    input[..8].copy_from_slice(&[0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 127.0, -127.0]);
                }
                let q = QLinear {
                    w_i8: Arc::new(
                        (0..n * k)
                            .map(|i| {
                                i8::try_from(i16::try_from(i * 37 % 255).unwrap() - 127).unwrap()
                            })
                            .collect(),
                    ),
                    w_scales: Arc::new(
                        (0..n)
                            .map(|i| f32::from(u16::try_from(i + 1).unwrap()) / 127.0)
                            .collect(),
                    ),
                    bias: Arc::new(
                        (0..n)
                            .map(|i| f32::from(u16::try_from(i).unwrap()) / 16.0 - 0.25)
                            .collect(),
                    ),
                    out: n,
                    in_: k,
                    packed: false,
                };
                for values in [input, vec![0.0; m * k]] {
                    let expected = ft_api::linear_int8_dynamic_f32(
                        &values,
                        m,
                        k,
                        &q.w_i8,
                        &q.w_scales,
                        n,
                        Some(&q.bias),
                    )
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>();
                    assert_eq!(
                        linear_int8_exact_dots(&values, m, &q)
                            .into_iter()
                            .map(f32::to_bits)
                            .collect::<Vec<_>>(),
                        expected,
                        "direct exact SIMD: m={m} k={k}"
                    );
                    assert_eq!(
                        LinearWeights::Int8(q.clone())
                            .forward(&values, m)
                            .unwrap()
                            .into_iter()
                            .map(f32::to_bits)
                            .collect::<Vec<_>>(),
                        expected,
                        "production dispatch: m={m} k={k}"
                    );
                }
            }
        }
        let q = QLinear {
            w_i8: Arc::new(vec![i8::MIN; 1536]),
            w_scales: Arc::new(vec![1.0]),
            bias: Arc::new(vec![0.125]),
            out: 1,
            in_: 1536,
            packed: false,
        };
        let input = vec![127.0; 1536];
        assert_eq!(
            linear_int8_exact_dots(&input, 1, &q)[0].to_bits(),
            ft_api::linear_int8_dynamic_f32(
                &input,
                1,
                1536,
                &q.w_i8,
                &q.w_scales,
                1,
                Some(&q.bias),
            )[0]
            .to_bits()
        );
        assert!(LinearWeights::Int8(q).forward(&input[..1535], 1).is_err());
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", feature = "native"))]
    #[ignore = "same-invocation native linear cost diagnosis; run explicitly with --nocapture"]
    fn exact_int8_dot_linear_paired_cost_control() {
        use std::hint::black_box;
        use std::time::Instant;

        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| {
                for (m, k, n) in [(1, 384, 384), (32, 384, 1152), (32, 384, 1536), (32, 1536, 384)] {
                    let input = (0..m * k)
                        .map(|i| f32::from(i16::try_from(i * 17 % 255).unwrap() - 127) / 3.0)
                        .collect::<Vec<_>>();
                    let q = QLinear {
                        w_i8: Arc::new(
                            (0..n * k)
                                .map(|i| {
                                    i8::try_from(i16::try_from(i * 37 % 255).unwrap() - 127).unwrap()
                                })
                                .collect(),
                        ),
                        w_scales: Arc::new(vec![0.125; n]),
                        bias: Arc::new(vec![0.25; n]),
                        out: n,
                        in_: k,
                        packed: false,
                    };
                    let incumbent = || {
                        ft_api::linear_int8_dynamic_f32(
                            black_box(&input), m, k, &q.w_i8, &q.w_scales, n, Some(&q.bias),
                        )
                    };
                    let candidate = || linear_int8_exact_dots(black_box(&input), m, &q);
                    let mut samples = [Vec::new(), Vec::new()];
                    for round in 0..23 {
                        let mut outputs = [Vec::new(), Vec::new()];
                        for arm in if round % 2 == 0 { [0, 1] } else { [1, 0] } {
                            let started = Instant::now();
                            outputs[arm] = black_box(if arm == 0 { incumbent() } else { candidate() });
                            if round >= 3 {
                                samples[arm].push(started.elapsed().as_nanos());
                            }
                        }
                        assert_eq!(
                            outputs[0].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            outputs[1].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            "m={m} k={k} n={n} round={round}"
                        );
                    }
                    for (arm, values) in samples.iter_mut().enumerate() {
                        values.sort_unstable();
                        println!(
                            "native_linear_cost arm={arm} m={m} k={k} n={n} threads=1 samples=20 p50_ns={} p95_ns={} max_ns={} exact_bits=true",
                            values[10], values[18], values[19]
                        );
                    }
                }
            });
    }

    #[test]
    fn f32_linear_matches_nonsquare_scalar_oracle_and_rejects_bad_storage() {
        let weights = [1.0, -2.0, 0.5, 3.0, 4.0, -1.0];
        let bias = [0.25, -0.75];
        let input = [2.0, 3.0, -1.0, -4.0, 0.5, 2.0];
        let layer = LinearWeights::from_f32(&weights, bias.to_vec(), 2, 3, LinearPrecision::F32)
            .expect("load 2x3 weight matrix");
        let actual = layer.forward(&input, 2).expect("two rows");
        let mut expected = Vec::new();
        for row in input.as_chunks::<3>().0 {
            for (output, &offset) in weights.as_chunks::<3>().0.iter().zip(&bias) {
                expected.push(row.iter().zip(output).map(|(a, b)| a * b).sum::<f32>() + offset);
            }
        }
        assert_eq!(actual, expected);
        assert!(layer.forward(&[], 0).expect("empty batch").is_empty());
        assert!(layer.forward(&input[..5], 2).is_err());
        assert!(
            layer.forward(&input, 1).is_err(),
            "extra rows must not be ignored"
        );
        assert!(LinearWeights::from_f32(&weights, vec![0.0], 2, 3, LinearPrecision::F32).is_err());
        assert!(
            LinearWeights::from_f32(&weights[..5], bias.to_vec(), 2, 3, LinearPrecision::F32)
                .is_err()
        );
    }

    /// Legacy hand-ported fixture location (the macOS port that produced the
    /// parity reference). Kept last in the search order so a registered cache
    /// on any host wins.
    const LEGACY_MODEL_DIR: &str = "/private/tmp/ee-reranker-port/model";
    /// Install dir of the `ms-marco-minilm-l-6-v2` manifest inside the
    /// frankensearch model cache (`fsfs download-models ms-marco-minilm-l-6-v2`).
    const CACHE_MODEL_DIR_NAME: &str = "ms-marco-MiniLM-L-6-v2";

    fn dir_has_model(dir: &Path) -> bool {
        dir.join(TOKENIZER_JSON).is_file()
            && (dir.join(SAFETENSORS_PRIMARY).is_file() || dir.join(SAFETENSORS_FALLBACK).is_file())
    }

    /// Resolve the model directory the real-model tests load from:
    /// `FRANKENSEARCH_RERANK_MODEL_DIR`, else the registered model cache
    /// (`FRANKENSEARCH_MODEL_DIR` / XDG / `~/.local/share/frankensearch/models`),
    /// else the legacy port fixture. Only a directory that actually carries the
    /// tokenizer and weights is returned.
    fn model_dir() -> Option<std::path::PathBuf> {
        let mut candidates = Vec::new();
        if let Ok(explicit) = std::env::var("FRANKENSEARCH_RERANK_MODEL_DIR")
            && !explicit.trim().is_empty()
        {
            candidates.push(std::path::PathBuf::from(explicit));
        }
        candidates.push(
            frankensearch_embed::model_cache::resolve_cache_root().join(CACHE_MODEL_DIR_NAME),
        );
        candidates.push(
            std::path::PathBuf::from("/root/.local/share/frankensearch/models")
                .join(CACHE_MODEL_DIR_NAME),
        );
        candidates.push(std::path::PathBuf::from("/root/claude-models").join(CACHE_MODEL_DIR_NAME));
        candidates.push(
            std::path::PathBuf::from("/home/ubuntu/.local/share/frankensearch/models")
                .join(CACHE_MODEL_DIR_NAME),
        );
        candidates.push(std::path::PathBuf::from(LEGACY_MODEL_DIR));
        candidates.into_iter().find(|dir| dir_has_model(dir))
    }

    // (query, document, reference logit) from the validated parity_cases.json
    // (numpy reference in f64, itself validated bit-for-ranking against the real ONNX
    // model). The forward runs int8 Linear matmuls on an f32 substrate, so logits track
    // the f64 reference only within an int8 quantization tolerance (PARITY_TOL); the
    // ranking is what must stay identical (as it did for the original int8 ONNX model).
    const PARITY_TOL: f64 = 0.6;
    const CASES: &[(&str, &str, f64)] = &[
        (
            "how to fix a failing release workflow",
            "the release pipeline builds cross platform binaries and uploads them to github",
            -9.808_567,
        ),
        (
            "how to fix a failing release workflow",
            "bananas are a good source of potassium and taste sweet",
            -11.332_987,
        ),
        (
            "what is the capital of france",
            "paris is the capital and most populous city of france",
            7.472_003,
        ),
        (
            "rust memory safety",
            "the borrow checker enforces ownership rules at compile time",
            -11.367_251,
        ),
    ];

    fn model_available() -> bool {
        model_dir().is_some()
    }

    fn doc(id: &str, text: &str) -> RerankDocument {
        RerankDocument {
            doc_id: id.to_owned(),
            text: text.to_owned(),
        }
    }

    #[test]
    fn parity_logits_and_ranking_match_reference() {
        if !model_available() {
            eprintln!(
                "[native_reranker] SKIP parity: no model dir (FRANKENSEARCH_RERANK_MODEL_DIR, the model cache, or {LEGACY_MODEL_DIR})"
            );
            return;
        }
        let reranker = NativeReranker::load(model_dir().expect("reranker model dir"))
            .expect("load native reranker");
        let mut logits = Vec::new();
        let mut max_diff = 0.0_f64;
        eprintln!("[native_reranker] idx |     ft_logit |    ref_logit |     diff");
        for (i, (query, document, ref_logit)) in CASES.iter().enumerate() {
            let scored = reranker
                .rerank_sync(query, &[doc("d", document)])
                .expect("rerank_sync");
            assert_eq!(scored.len(), 1, "one doc in, one score out");
            let logit = f64::from(scored[0].raw_logit.expect("raw logit present"));
            let diff = (logit - ref_logit).abs();
            max_diff = max_diff.max(diff);
            logits.push(logit);
            eprintln!("[native_reranker] {i:3} | {logit:12.6} | {ref_logit:12.6} | {diff:8.5}");
            assert!(
                diff < PARITY_TOL,
                "case {i} logit {logit} differs from reference {ref_logit} by {diff} (>{PARITY_TOL})"
            );
        }
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
        eprintln!(
            "[native_reranker] ranking(desc)={order:?} expected=[2, 0, 1, 3] max_diff={max_diff:.6}"
        );
        assert_eq!(order, vec![2usize, 0, 1, 3], "ranking must match reference");
    }

    #[test]
    fn forward_batch_matches_per_doc() {
        // The batched (varlen) forward must produce the same logits as running each
        // document through the single-pair `forward`: it reuses the same attention
        // per document and every other op is row-wise, so batching is exact, not an
        // approximation. This is the contract that lets the throughput lever ship
        // without touching the validated ranking.
        if !model_available() {
            eprintln!("[native_reranker] SKIP batch-equiv: model dir not present");
            return;
        }
        let reranker = NativeReranker::load(model_dir().expect("reranker model dir"))
            .expect("load native reranker");
        let query = CASES[0].0;
        let mut batch: Vec<(Vec<i64>, Vec<i64>)> = Vec::new();
        for (_, document, _) in CASES {
            let enc = reranker
                .tokenizer
                .encode((query, *document), true)
                .expect("tokenize");
            let ids: Vec<i64> = enc.get_ids().iter().map(|&x| i64::from(x)).collect();
            let typ: Vec<i64> = enc.get_type_ids().iter().map(|&x| i64::from(x)).collect();
            batch.push((ids, typ));
        }
        let mut model = reranker.inner.lock().expect("lock");
        #[cfg(not(feature = "native-runtime"))]
        let per_doc: Vec<f32> = batch
            .iter()
            .map(|(ids, typ)| model.forward(ids, typ).expect("forward"))
            .collect();
        #[cfg(feature = "native-runtime")]
        let per_doc: Vec<f32> = batch
            .iter()
            .map(|document| model.forward_batch(std::slice::from_ref(document)).unwrap()[0])
            .collect();
        let batched = model.forward_batch(&batch).expect("forward_batch");
        drop(model);
        assert_eq!(batched.len(), per_doc.len());
        for (i, (b, p)) in batched.iter().zip(&per_doc).enumerate() {
            let diff = (f64::from(*b) - f64::from(*p)).abs();
            eprintln!("[native_reranker] doc {i}: batched={b:.6} per_doc={p:.6} diff={diff:.2e}");
            assert!(
                diff < 1e-3,
                "doc {i}: batched {b} vs per-doc {p} diff {diff} too large"
            );
        }
    }

    #[test]
    fn empty_documents_yield_empty_scores() {
        if !model_available() {
            eprintln!("[native_reranker] SKIP empty-docs: model dir not present");
            return;
        }
        let reranker =
            NativeReranker::load(model_dir().expect("reranker model dir")).expect("load");
        let scored = reranker.rerank_sync("any query", &[]).expect("empty ok");
        assert!(scored.is_empty());
        eprintln!("[native_reranker] empty-docs -> empty scores OK");
    }

    #[test]
    fn whitespace_and_long_documents_do_not_panic() {
        if !model_available() {
            eprintln!("[native_reranker] SKIP whitespace/long: model dir not present");
            return;
        }
        let reranker =
            NativeReranker::load(model_dir().expect("reranker model dir")).expect("load");
        // whitespace-only doc
        let ws = reranker
            .rerank_sync("q", &[doc("ws", "   ")])
            .expect("whitespace ok");
        assert_eq!(ws.len(), 1);
        // very long doc (forces truncation well beyond max_length)
        let long_text = "memory safety ".repeat(400);
        let lng = reranker
            .rerank_sync("rust", &[doc("long", &long_text)])
            .expect("long ok");
        assert_eq!(lng.len(), 1);
        assert!(lng[0].score.is_finite());
        eprintln!(
            "[native_reranker] whitespace score={:.6}, truncated-long score={:.6} OK",
            ws[0].score, lng[0].score
        );
    }

    #[test]
    fn ranking_is_deterministic_across_runs() {
        if !model_available() {
            eprintln!("[native_reranker] SKIP determinism: model dir not present");
            return;
        }
        let reranker =
            NativeReranker::load(model_dir().expect("reranker model dir")).expect("load");
        let docs: Vec<RerankDocument> = CASES
            .iter()
            .enumerate()
            .map(|(i, (_, d, _))| doc(&format!("d{i}"), d))
            .collect();
        let run1 = reranker
            .rerank_sync("what is the capital of france", &docs)
            .expect("run1");
        let run2 = reranker
            .rerank_sync("what is the capital of france", &docs)
            .expect("run2");
        assert_eq!(run1.len(), run2.len());
        for (a, b) in run1.iter().zip(run2.iter()) {
            assert_eq!(a.doc_id, b.doc_id);
            assert_eq!(a.raw_logit, b.raw_logit, "logits must be deterministic");
        }
        eprintln!("[native_reranker] determinism across 2 runs OK");
    }

    #[test]
    fn many_documents_rerank_without_deadlock() {
        // Regression guard for the nested-rayon + Mutex deadlock. The fix runs
        // each forward on its slot's dedicated single-thread rayon pool, so no
        // frankentorch op (int8 linear, the f32 attention bmm, softmax,
        // layer_norm, ...) can fan rayon work back onto the doc-dispatch pool
        // while a worker holds a session Mutex. Reranking far more documents
        // than the pool size forces multiple rayon workers onto the same slot —
        // the exact collision that previously hung the multi-doc path. If a
        // future change re-introduces nesting (a forward spawning rayon work
        // onto the doc-dispatch pool while holding its session Mutex), this test
        // deadlocks (CI timeout) rather than silently shipping a hang.
        if !model_available() {
            eprintln!("[native_reranker] SKIP many-docs: model dir not present");
            return;
        }
        let reranker =
            NativeReranker::load(model_dir().expect("reranker model dir")).expect("load");
        // 24 docs >> the 8-session pool cap, so several workers share a slot.
        let docs: Vec<RerankDocument> = (0..24)
            .map(|i| doc(&format!("d{i}"), CASES[i % CASES.len()].1))
            .collect();
        let scored = reranker
            .rerank_sync("what is the capital of france", &docs)
            .expect("many-doc rerank completes (no deadlock)");
        assert_eq!(scored.len(), docs.len(), "one score per doc");
        for (i, s) in scored.iter().enumerate() {
            assert_eq!(s.original_rank, i, "original_rank preserves input order");
            assert_eq!(s.doc_id, format!("d{i}"));
            assert!(s.score.is_finite());
        }
        // Same input twice -> identical scores (the parallel path is deterministic).
        let again = reranker
            .rerank_sync("what is the capital of france", &docs)
            .expect("rerun");
        for (a, b) in scored.iter().zip(again.iter()) {
            assert_eq!(
                a.raw_logit, b.raw_logit,
                "parallel rerank must be deterministic"
            );
        }
        eprintln!(
            "[native_reranker] {}-doc concurrent rerank OK (no deadlock, deterministic)",
            docs.len()
        );
    }

    #[test]
    fn load_missing_dir_errors() {
        let err = NativeReranker::load("/private/tmp/definitely-not-a-model-dir-xyz");
        assert!(err.is_err(), "loading a missing dir must error, not panic");
        eprintln!("[native_reranker] missing-dir load error OK: {err:?}");
    }

    fn rerank_token_fixture(document: &RerankDocument) -> (Vec<i64>, Vec<i64>) {
        let marker = i64::from(document.doc_id.parse::<u16>().unwrap());
        let length = document.text.parse::<usize>().unwrap();
        (vec![marker; length], vec![marker + 100; length])
    }

    fn rerank_fixture_logits(batch: &[(Vec<i64>, Vec<i64>)]) -> Vec<f32> {
        batch
            .iter()
            .map(|(ids, types)| {
                assert!(ids.iter().all(|id| *id == ids[0]));
                assert_eq!(types.len(), ids.len());
                assert!(types.iter().all(|id| *id == ids[0] + 100));
                f32::from(u16::try_from(ids[0]).unwrap())
            })
            .collect()
    }

    #[test]
    fn rerank_streaming_preserves_greedy_chunk_boundaries_and_pair_order() {
        // Exact fits, an over-budget singleton, and a short final group. These
        // explicit groups are the eager reranker's independent expected order.
        assert_eq!(MAX_BATCH_TOKENS, 2048);
        let lengths = [2048, 1, 2047, 2049, 1024, 1024, 1];
        let docs: Vec<_> = lengths
            .iter()
            .enumerate()
            .map(|(index, length)| doc(&index.to_string(), &length.to_string()))
            .collect();
        let mut observed = Vec::new();
        let output = rerank_native_batches(
            &docs,
            || Ok(()),
            |document| Ok(rerank_token_fixture(document)),
            |batch| {
                observed.push(batch.iter().map(|(ids, _)| ids.len()).collect::<Vec<_>>());
                Ok(rerank_fixture_logits(batch))
            },
        )
        .unwrap();
        assert_eq!(
            observed,
            [
                vec![2048],
                vec![1, 2047],
                vec![2049],
                vec![1024, 1024],
                vec![1]
            ]
        );
        assert_eq!(output, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn rerank_streaming_forwards_before_tokenizing_the_whole_request() {
        use std::cell::Cell;

        let docs: Vec<_> = (0..64)
            .map(|index| doc(&index.to_string(), "512"))
            .collect();
        let encoded = Cell::new(0_usize);
        let consumed = Cell::new(0_usize);
        let mut forwards = 0;
        let mut first_forward = None;
        let output = rerank_native_batches(
            &docs,
            || Ok(()),
            |document| {
                encoded.set(encoded.get() + 1);
                assert!(encoded.get() - consumed.get() <= 5);
                Ok(rerank_token_fixture(document))
            },
            |batch| {
                first_forward.get_or_insert_with(|| encoded.get());
                forwards += 1;
                assert_eq!(batch.len(), 4);
                assert_eq!(batch.iter().map(|(ids, _)| ids.len()).sum::<usize>(), 2048);
                consumed.set(consumed.get() + batch.len());
                Ok(rerank_fixture_logits(batch))
            },
        )
        .unwrap();
        assert_eq!(first_forward, Some(5));
        assert_eq!((encoded.get(), consumed.get(), forwards), (64, 64, 16));
        assert_eq!(output, (0_u16..64).map(f32::from).collect::<Vec<_>>());
    }

    #[test]
    fn rerank_streaming_stops_on_first_tokenizer_or_model_failure() {
        use std::cell::Cell;

        let docs: Vec<_> = (0..20)
            .map(|index| doc(&index.to_string(), "512"))
            .collect();
        for tokenizer_failure in [true, false] {
            let encoded = Cell::new(0_usize);
            let forwards = Cell::new(0_usize);
            let result = rerank_native_batches(
                &docs,
                || Ok(()),
                |document| {
                    encoded.set(encoded.get() + 1);
                    if tokenizer_failure && document.doc_id == "5" {
                        return Err(rerank_err("test", "tokenizer failure sentinel"));
                    }
                    Ok(rerank_token_fixture(document))
                },
                |batch| {
                    forwards.set(forwards.get() + 1);
                    if !tokenizer_failure {
                        return Err(rerank_err("test", "model failure sentinel"));
                    }
                    Ok(rerank_fixture_logits(batch))
                },
            );
            let error = result.unwrap_err().to_string();
            assert!(error.contains(if tokenizer_failure {
                "tokenizer failure sentinel"
            } else {
                "model failure sentinel"
            }));
            assert_eq!(forwards.get(), 1);
            assert_eq!(encoded.get(), if tokenizer_failure { 6 } else { 5 });
        }
    }

    #[test]
    fn rerank_streaming_refuses_malformed_pairs_and_per_chunk_logit_counts() {
        use std::cell::Cell;

        let docs: Vec<_> = (0..12)
            .map(|index| doc(&index.to_string(), "512"))
            .collect();
        for malformed in 0..4 {
            let encoded = Cell::new(0_usize);
            let forwards = Cell::new(0_usize);
            let result = rerank_native_batches(
                &docs,
                || Ok(()),
                |document| {
                    encoded.set(encoded.get() + 1);
                    let (ids, mut types) = rerank_token_fixture(document);
                    if malformed == 0 {
                        return Ok((Vec::new(), Vec::new()));
                    }
                    if malformed == 1 {
                        types.pop();
                    }
                    Ok((ids, types))
                },
                |batch| {
                    forwards.set(forwards.get() + 1);
                    let mut scores = rerank_fixture_logits(batch);
                    if malformed == 2 {
                        scores.pop();
                    } else {
                        scores.push(99.0);
                    }
                    Ok(scores)
                },
            );
            assert!(matches!(result, Err(SearchError::RerankFailed { .. })));
            assert_eq!(encoded.get(), if malformed < 2 { 1 } else { 5 });
            assert_eq!(forwards.get(), usize::from(malformed >= 2));
        }
    }

    #[test]
    fn rerank_streaming_observes_cancellation_at_each_work_boundary() {
        use std::cell::Cell;

        let docs: Vec<_> = (0..6).map(|index| doc(&index.to_string(), "512")).collect();
        for (cancel_at, expected_encoded, expected_forwards) in
            [(0, 0, 0), (1, 5, 0), (2, 5, 1), (3, 6, 2)]
        {
            let cancelled = Cell::new(cancel_at == 0);
            let encoded = Cell::new(0_usize);
            let forwards = Cell::new(0_usize);
            let result = rerank_native_batches(
                &docs,
                || {
                    if cancelled.get() {
                        Err(SearchError::Cancelled {
                            phase: "native.rerank.test".to_owned(),
                            reason: "cancelled at a work boundary".to_owned(),
                        })
                    } else {
                        Ok(())
                    }
                },
                |document| {
                    encoded.set(encoded.get() + 1);
                    if cancel_at == 1 && document.doc_id == "4" {
                        cancelled.set(true);
                    }
                    Ok(rerank_token_fixture(document))
                },
                |batch| {
                    forwards.set(forwards.get() + 1);
                    if cancel_at == 2 || (cancel_at == 3 && forwards.get() == 2) {
                        cancelled.set(true);
                    }
                    Ok(rerank_fixture_logits(batch))
                },
            );
            assert!(matches!(result, Err(SearchError::Cancelled { .. })));
            assert_eq!(encoded.get(), expected_encoded);
            assert_eq!(forwards.get(), expected_forwards);
        }
        let empty = rerank_native_batches(
            &[],
            || Ok(()),
            |_| panic!("an empty request cannot tokenize"),
            |_| panic!("an empty request cannot infer"),
        )
        .unwrap();
        assert!(empty.is_empty());
    }

    #[test]
    #[ignore = "requires verified FRANKENSEARCH_RERANK_MODEL_DIR; run optimized"]
    fn rerank_streaming_preserves_registered_logits_across_chunk_boundaries() {
        let reranker = verified_async_fixture();
        let query = CASES[0].0;
        let docs: Vec<_> = (0..96)
            .map(|index| doc(&index.to_string(), CASES[index % 2].1))
            .collect();
        let total_tokens: usize = docs
            .iter()
            .map(|document| {
                reranker
                    .tokenizer
                    .encode((query, document.text.as_str()), true)
                    .unwrap()
                    .get_ids()
                    .len()
            })
            .sum();
        assert!(
            total_tokens > MAX_BATCH_TOKENS,
            "fixture must require multiple forwards"
        );
        let scores = reranker.rerank_sync(query, &docs).unwrap();
        assert_eq!(scores.len(), docs.len());
        for (rank, (score, document)) in scores.iter().zip(&docs).enumerate() {
            assert_eq!(score.original_rank, rank);
            assert_eq!(score.doc_id, document.doc_id);
            let expected = CASES[rank % 2].2;
            let actual = f64::from(score.raw_logit.unwrap());
            assert!(
                (actual - expected).abs() < PARITY_TOL,
                "logit divergence at {rank}"
            );
        }
    }
}
