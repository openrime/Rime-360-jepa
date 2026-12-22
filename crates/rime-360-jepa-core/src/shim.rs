//! `jepa360-core` Shim layer:
//! - Isolated headless `JepaGpu` initialization with `TierPreference` (`Auto`/`Wmma`/`F16`/`F32`)
//! - Direct wrapping of `jepa360_core::VitEngine` (`encode`, `warp_erp`, `profile_forward`, `bench`)
//! - GPU 4-layer intermediate feature Tap runner producing `[K, D, 16, 32]` CHW tensors after
//!   `final_norm` with the 5 prefix tokens stripped (default `[3,6,9,12]` for ViT-S/B, `[6,12,18,24]` for ViT-L)
//! - `.safetensors` feature pack save/load for zero-inference replay & Tier-C provider handoff.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use bytemuck::{Pod, Zeroable};
use half::f16;
use jepa360_core::{
    ComputeTier, JepaError, JepaGpu, StageProfile, VitArch, VitEncodeOutput, VitEngine, VitWeights,
    compute_dinov3_rope_2d,
};
use safetensors::tensor::{Dtype, TensorView};
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;

const TAP_OPS_WGSL: &str = include_str!("../wgsl/tap_ops.wgsl");
const TAP_GEMM_F32_WGSL: &str = include_str!("../wgsl/tap_gemm_f32.wgsl");
const TAP_GEMM_F16_WGSL: &str = include_str!("../wgsl/tap_gemm_f16.wgsl");
const UNIFORM_STRIDE: usize = 256;

/// Hardware tier override for `--tier auto|wmma|f16|f32`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TierPreference {
    #[default]
    Auto,
    Wmma,
    F16,
    F32,
}

impl TierPreference {
    pub fn from_cli_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "wmma" => Ok(Self::Wmma),
            "f16" => Ok(Self::F16),
            "f32" => Ok(Self::F32),
            other => bail!("unknown tier '{other}' (expected auto, wmma, f16, or f32)"),
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Wmma => "wmma",
            Self::F16 => "f16",
            Self::F32 => "f32",
        }
    }
}

/// Initializes an isolated headless `JepaGpu` respecting `TierPreference`.
///
/// `Auto` delegates straight to `jepa360_core::JepaGpu::new_headless()` so Vulkan
/// `VK_KHR_cooperative_matrix` (Tier 0 WMMA) is chosen automatically when supported.
pub fn create_jepa_gpu(pref: TierPreference) -> Result<JepaGpu> {
    if pref == TierPreference::Auto {
        return JepaGpu::new_headless().map_err(Into::into);
    }
    if pref == TierPreference::Wmma {
        let gpu = JepaGpu::new_headless()?;
        ensure!(
            gpu.tier == ComputeTier::WmmaCoopMat,
            "requested --tier wmma, but adapter '{}' ({:?}) resolved to {}",
            gpu.adapter_info.name,
            gpu.adapter_info.backend,
            gpu.tier.name()
        );
        return Ok(gpu);
    }

    // Explicit F16 or F32 headless device without mutating global env vars.
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
    if std::env::var_os("WGPU_BACKEND").is_none() {
        desc.backends = wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12;
    }
    let instance = wgpu::Instance::new(desc);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .map_err(|e| JepaError::NoAdapter(e.to_string()))?;

    let info = adapter.get_info();
    let avail = adapter.features();
    let adapter_limits = adapter.limits();

    let mut req_features = wgpu::Features::empty();
    let tier = match pref {
        TierPreference::F16 => {
            ensure!(
                avail.contains(wgpu::Features::SHADER_F16),
                "adapter '{}' does not support SHADER_F16",
                info.name
            );
            req_features |= wgpu::Features::SHADER_F16;
            if avail.contains(wgpu::Features::SUBGROUP) {
                req_features |= wgpu::Features::SUBGROUP;
                ComputeTier::F16Subgroup
            } else {
                ComputeTier::F16
            }
        }
        TierPreference::F32 => ComputeTier::PortableF32,
        _ => unreachable!(),
    };

    if avail.contains(wgpu::Features::TIMESTAMP_QUERY) {
        req_features |= wgpu::Features::TIMESTAMP_QUERY;
    }

    let req_limits = wgpu::Limits {
        max_compute_workgroup_storage_size: adapter_limits
            .max_compute_workgroup_storage_size
            .min(65_536),
        max_storage_buffer_binding_size: adapter_limits
            .max_storage_buffer_binding_size
            .min(2048 * 1024 * 1024 - 256),
        max_buffer_size: adapter_limits.max_buffer_size.min(4 * 1024 * 1024 * 1024),
        ..wgpu::Limits::default()
    };

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("rime-360-jepa-compute"),
        required_features: req_features,
        required_limits: req_limits.clone(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::default(),
    }))
    .map_err(|e| JepaError::Device(format!("{} ({:?}): {e}", info.name, info.backend)))?;

    Ok(JepaGpu {
        device: Arc::new(device),
        queue: Arc::new(queue),
        adapter_info: info,
        tier,
        limits: req_limits,
        features: req_features,
        coop_matrix_props: Vec::new(),
    })
}

/// Default 4 evenly spaced 1-indexed intermediate tap layers (`[3,6,9,12]` or `[6,12,18,24]`).
pub fn default_tap_layers(arch: VitArch) -> Vec<usize> {
    match arch {
        VitArch::VitS | VitArch::VitB => vec![3, 6, 9, 12],
        VitArch::VitL => vec![6, 12, 18, 24],
    }
}

/// Output from a 4-layer (or custom `K`-layer) intermediate feature tap forward pass.
#[derive(Clone, Debug)]
pub struct MultiTapOutput {
    pub arch: VitArch,
    pub tap_layers: Vec<usize>,
    /// `[D]` final CLS token after `final_norm`.
    pub cls_token: Vec<f32>,
    /// `[K * D * 16 * 32]` CHW feature taps after `final_norm`, prefix stripped.
    pub taps_chw: Vec<f32>,
    /// `[16 * 32 * D]` HWC patch features from the last tapped layer (for PCA / similarity / probes).
    pub last_patch_hwc: Vec<f32>,
    pub wall_ms: f64,
}

impl MultiTapOutput {
    /// Converts tap slot `slot` from `[D, 16, 32]` CHW to `[16, 32, D]` HWC.
    pub fn tap_as_hwc(&self, slot: usize) -> Vec<f32> {
        let d = self.arch.hidden_size();
        let base = slot * d * 512;
        let mut hwc = vec![0.0f32; 512 * d];
        for p in 0..512 {
            for c in 0..d {
                hwc[p * d + c] = self.taps_chw[base + c * 512 + p];
            }
        }
        hwc
    }
}

/// Benchmark telemetry JSON report (aligned with `jepa360-cli bench --json`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchReport {
    pub arch: String,
    pub tier: String,
    pub tier_name: String,
    pub adapter: String,
    pub backend: String,
    pub driver: String,
    pub iters: u32,
    pub warmup: u32,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub tokens: usize,
    pub patch_grid: [usize; 2],
    pub total_flops: f64,
    pub median_ms: f64,
    pub p95_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
    pub wall_median_ms: f64,
    pub panos_per_sec: f64,
    pub effective_tflops: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GemmParamsGpu {
    m_pad: u32,
    n_dim: u32,
    k_dim: u32,
    act_gelu: u32,
    a_off_v: u32,
    b_off_v: u32,
    c_off_v: u32,
    bias_off: u32,
    lambda_off: u32,
    res_scale: f32,
    use_bias: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct OpsParamsGpu {
    d_model: u32,
    n_tokens: u32,
    m_pad: u32,
    n_heads: u32,
    off_a: u32,
    off_b: u32,
    off_c: u32,
    use_f16: u32,
    mode: u32,
    n_prefix: u32,
    tap_slot: u32,
    _pad1: u32,
}

#[derive(Clone, Copy)]
enum TapStepKind {
    InitPrefix,
    PatchEmbed,
    LayerNorm,
    TapFinalNorm,
    GemmAct,
    QkvRope,
    Sdpa,
    GemmRes,
}

struct TapDispatchStep {
    kind: TapStepKind,
    dyn_off: u32,
    wg_x: u32,
    wg_y: u32,
}

struct MultiTapRunner {
    gpu: JepaGpu,
    arch: VitArch,
    tap_layers: Vec<usize>,
    pixel_buf: wgpu::Buffer,
    hidden_buf: wgpu::Buffer,
    tap_out_buf: wgpu::Buffer,
    _act_buf: wgpu::Buffer,
    _weights_mat_buf: wgpu::Buffer,
    _weights_vec_buf: wgpu::Buffer,
    _qkv_buf: wgpu::Buffer,
    _gemm_params_buf: wgpu::Buffer,
    _ops_params_buf: wgpu::Buffer,
    bg_gemm: wgpu::BindGroup,
    bg_ops: wgpu::BindGroup,
    pl_gemm_act: wgpu::ComputePipeline,
    pl_gemm_res: wgpu::ComputePipeline,
    pl_init: wgpu::ComputePipeline,
    pl_patch_embed: wgpu::ComputePipeline,
    pl_layernorm: wgpu::ComputePipeline,
    pl_tap_norm: wgpu::ComputePipeline,
    pl_qkv_rope: wgpu::ComputePipeline,
    pl_sdpa: wgpu::ComputePipeline,
    steps: Vec<TapDispatchStep>,
}

fn push_padded_pod<T: Pod>(dst: &mut Vec<u8>, val: &T) -> u32 {
    let off = dst.len() as u32;
    dst.extend_from_slice(bytemuck::bytes_of(val));
    let rem = dst.len() % UNIFORM_STRIDE;
    if rem != 0 {
        dst.resize(dst.len() + (UNIFORM_STRIDE - rem), 0);
    }
    off
}

fn pack_matrix_vec4(data: &[f32], use_f16: bool) -> Vec<[u32; 4]> {
    if use_f16 {
        data.as_chunks::<8>()
            .0
            .iter()
            .map(|c| {
                let p = |a: f32, b: f32| -> u32 {
                    (f16::from_f32(a).to_bits() as u32)
                        | ((f16::from_f32(b).to_bits() as u32) << 16)
                };
                [p(c[0], c[1]), p(c[2], c[3]), p(c[4], c[5]), p(c[6], c[7])]
            })
            .collect()
    } else {
        data.as_chunks::<4>()
            .0
            .iter()
            .map(|c| {
                [
                    c[0].to_bits(),
                    c[1].to_bits(),
                    c[2].to_bits(),
                    c[3].to_bits(),
                ]
            })
            .collect()
    }
}

impl MultiTapRunner {
    fn new(gpu: JepaGpu, weights: &VitWeights, tap_layers: Vec<usize>) -> Result<Self> {
        let arch = weights.arch;
        let max_l = arch.num_layers();
        ensure!(!tap_layers.is_empty(), "tap_layers must not be empty");
        for &l in &tap_layers {
            ensure!(
                (1..=max_l).contains(&l),
                "tap layer {l} out of range 1..={max_l} for {}",
                arch.slug()
            );
        }

        let d = arch.hidden_size();
        let mlp = arch.intermediate_size();
        let n_heads = arch.num_heads();
        let n_tokens = arch.num_tokens();
        let m_pad = arch.m_pad();
        let n_prefix = arch.num_prefix_tokens();
        let use_f16 = gpu.has_f16() && gpu.tier.uses_f16();
        let elems_per_v = if use_f16 { 8usize } else { 4usize };

        let mut weights_mat_v: Vec<[u32; 4]> = Vec::new();
        let mut weights_vec: Vec<f32> = Vec::new();

        let off_prefix = weights_vec.len() as u32;
        weights_vec.extend_from_slice(&weights.prefix_tokens);
        let off_patch_w = weights_vec.len() as u32;
        weights_vec.extend_from_slice(&weights.patch_w_t);
        let off_patch_b = weights_vec.len() as u32;
        weights_vec.extend_from_slice(&weights.patch_b);

        let (rope_cos, rope_sin) = compute_dinov3_rope_2d(
            arch.patch_grid_h(),
            arch.patch_grid_w(),
            arch.head_dim(),
            100.0,
        );
        let off_rope_cos = weights_vec.len() as u32;
        weights_vec.extend_from_slice(&rope_cos);
        let off_rope_sin = weights_vec.len() as u32;
        weights_vec.extend_from_slice(&rope_sin);

        struct Lo {
            norm1_w: u32,
            norm1_b: u32,
            qkv_w_v: u32,
            qkv_b: u32,
            out_w_v: u32,
            out_b: u32,
            ls1: u32,
            norm2_w: u32,
            norm2_b: u32,
            fc1_w_v: u32,
            fc1_b: u32,
            fc2_w_v: u32,
            fc2_b: u32,
            ls2: u32,
        }

        let mut layer_offs = Vec::with_capacity(weights.layers.len());
        for lw in &weights.layers {
            let norm1_w = weights_vec.len() as u32;
            weights_vec.extend_from_slice(&lw.norm1_w);
            let norm1_b = weights_vec.len() as u32;
            weights_vec.extend_from_slice(&lw.norm1_b);
            let qkv_w_v = weights_mat_v.len() as u32;
            weights_mat_v.extend(pack_matrix_vec4(&lw.qkv_w_t, use_f16));
            let qkv_b = weights_vec.len() as u32;
            weights_vec.extend_from_slice(&lw.qkv_b);
            let out_w_v = weights_mat_v.len() as u32;
            weights_mat_v.extend(pack_matrix_vec4(&lw.out_w_t, use_f16));
            let out_b = weights_vec.len() as u32;
            weights_vec.extend_from_slice(&lw.out_b);
            let ls1 = weights_vec.len() as u32;
            weights_vec.extend_from_slice(&lw.ls1);
            let norm2_w = weights_vec.len() as u32;
            weights_vec.extend_from_slice(&lw.norm2_w);
            let norm2_b = weights_vec.len() as u32;
            weights_vec.extend_from_slice(&lw.norm2_b);
            let fc1_w_v = weights_mat_v.len() as u32;
            weights_mat_v.extend(pack_matrix_vec4(&lw.fc1_w_t, use_f16));
            let fc1_b = weights_vec.len() as u32;
            weights_vec.extend_from_slice(&lw.fc1_b);
            let fc2_w_v = weights_mat_v.len() as u32;
            weights_mat_v.extend(pack_matrix_vec4(&lw.fc2_w_t, use_f16));
            let fc2_b = weights_vec.len() as u32;
            weights_vec.extend_from_slice(&lw.fc2_b);
            let ls2 = weights_vec.len() as u32;
            weights_vec.extend_from_slice(&lw.ls2);
            layer_offs.push(Lo {
                norm1_w,
                norm1_b,
                qkv_w_v,
                qkv_b,
                out_w_v,
                out_b,
                ls1,
                norm2_w,
                norm2_b,
                fc1_w_v,
                fc1_b,
                fc2_w_v,
                fc2_b,
                ls2,
            });
        }

        let off_final_norm_w = weights_vec.len() as u32;
        weights_vec.extend_from_slice(&weights.final_norm_w);
        let off_final_norm_b = weights_vec.len() as u32;
        weights_vec.extend_from_slice(&weights.final_norm_b);

        let off_norm_v = 0u32;
        let off_qkv_v = ((m_pad * d) / elems_per_v) as u32;
        let act_vec4_len = (m_pad * 5 * d) / elems_per_v;

        let mut gemm_uniforms = Vec::new();
        let mut ops_uniforms = Vec::new();
        let mut steps = Vec::new();
        let wg_m = (m_pad as u32).div_ceil(64);
        let wg_sdpa_x = (n_tokens as u32).div_ceil(16);

        let base_ops = OpsParamsGpu {
            d_model: d as u32,
            n_tokens: n_tokens as u32,
            m_pad: m_pad as u32,
            n_heads: n_heads as u32,
            use_f16: u32::from(use_f16),
            n_prefix: n_prefix as u32,
            ..Default::default()
        };

        let dyn_init = push_padded_pod(
            &mut ops_uniforms,
            &OpsParamsGpu {
                off_a: off_prefix,
                ..base_ops
            },
        );
        steps.push(TapDispatchStep {
            kind: TapStepKind::InitPrefix,
            dyn_off: dyn_init,
            wg_x: (m_pad * d).div_ceil(64) as u32,
            wg_y: 1,
        });

        let dyn_pe = push_padded_pod(
            &mut ops_uniforms,
            &OpsParamsGpu {
                off_a: off_patch_w,
                off_b: off_patch_b,
                ..base_ops
            },
        );
        steps.push(TapDispatchStep {
            kind: TapStepKind::PatchEmbed,
            dyn_off: dyn_pe,
            wg_x: 1,
            wg_y: 512,
        });

        let last_needed_layer = *tap_layers.iter().max().unwrap_or(&max_l);
        for (idx, lo) in layer_offs.iter().enumerate() {
            let layer_num = idx + 1;
            if layer_num > last_needed_layer {
                break;
            }
            let dyn_ln1 = push_padded_pod(
                &mut ops_uniforms,
                &OpsParamsGpu {
                    off_a: lo.norm1_w,
                    off_b: lo.norm1_b,
                    off_c: off_norm_v,
                    ..base_ops
                },
            );
            steps.push(TapDispatchStep {
                kind: TapStepKind::LayerNorm,
                dyn_off: dyn_ln1,
                wg_x: m_pad as u32,
                wg_y: 1,
            });
            let dyn_qkv = push_padded_pod(
                &mut gemm_uniforms,
                &GemmParamsGpu {
                    m_pad: m_pad as u32,
                    n_dim: (3 * d) as u32,
                    k_dim: d as u32,
                    a_off_v: off_norm_v,
                    b_off_v: lo.qkv_w_v,
                    c_off_v: off_qkv_v,
                    bias_off: lo.qkv_b,
                    use_bias: 1,
                    ..Default::default()
                },
            );
            steps.push(TapDispatchStep {
                kind: TapStepKind::GemmAct,
                dyn_off: dyn_qkv,
                wg_x: (3 * d / 64) as u32,
                wg_y: wg_m,
            });
            let dyn_rope = push_padded_pod(
                &mut ops_uniforms,
                &OpsParamsGpu {
                    off_a: off_qkv_v,
                    off_b: off_rope_cos,
                    off_c: off_rope_sin,
                    ..base_ops
                },
            );
            steps.push(TapDispatchStep {
                kind: TapStepKind::QkvRope,
                dyn_off: dyn_rope,
                wg_x: n_heads as u32,
                wg_y: n_tokens as u32,
            });
            let dyn_sdpa = push_padded_pod(
                &mut ops_uniforms,
                &OpsParamsGpu {
                    off_c: off_norm_v,
                    ..base_ops
                },
            );
            steps.push(TapDispatchStep {
                kind: TapStepKind::Sdpa,
                dyn_off: dyn_sdpa,
                wg_x: wg_sdpa_x,
                wg_y: n_heads as u32,
            });
            let dyn_out = push_padded_pod(
                &mut gemm_uniforms,
                &GemmParamsGpu {
                    m_pad: m_pad as u32,
                    n_dim: d as u32,
                    k_dim: d as u32,
                    a_off_v: off_norm_v,
                    b_off_v: lo.out_w_v,
                    bias_off: lo.out_b,
                    lambda_off: lo.ls1,
                    res_scale: 1.0,
                    use_bias: 1,
                    ..Default::default()
                },
            );
            steps.push(TapDispatchStep {
                kind: TapStepKind::GemmRes,
                dyn_off: dyn_out,
                wg_x: (d / 64) as u32,
                wg_y: wg_m,
            });
            let dyn_ln2 = push_padded_pod(
                &mut ops_uniforms,
                &OpsParamsGpu {
                    off_a: lo.norm2_w,
                    off_b: lo.norm2_b,
                    off_c: off_norm_v,
                    ..base_ops
                },
            );
            steps.push(TapDispatchStep {
                kind: TapStepKind::LayerNorm,
                dyn_off: dyn_ln2,
                wg_x: m_pad as u32,
                wg_y: 1,
            });
            let dyn_fc1 = push_padded_pod(
                &mut gemm_uniforms,
                &GemmParamsGpu {
                    m_pad: m_pad as u32,
                    n_dim: mlp as u32,
                    k_dim: d as u32,
                    act_gelu: 1,
                    a_off_v: off_norm_v,
                    b_off_v: lo.fc1_w_v,
                    c_off_v: off_qkv_v,
                    bias_off: lo.fc1_b,
                    use_bias: 1,
                    ..Default::default()
                },
            );
            steps.push(TapDispatchStep {
                kind: TapStepKind::GemmAct,
                dyn_off: dyn_fc1,
                wg_x: (mlp / 64) as u32,
                wg_y: wg_m,
            });
            let dyn_fc2 = push_padded_pod(
                &mut gemm_uniforms,
                &GemmParamsGpu {
                    m_pad: m_pad as u32,
                    n_dim: d as u32,
                    k_dim: mlp as u32,
                    a_off_v: off_qkv_v,
                    b_off_v: lo.fc2_w_v,
                    bias_off: lo.fc2_b,
                    lambda_off: lo.ls2,
                    res_scale: 1.0,
                    use_bias: 1,
                    ..Default::default()
                },
            );
            steps.push(TapDispatchStep {
                kind: TapStepKind::GemmRes,
                dyn_off: dyn_fc2,
                wg_x: (d / 64) as u32,
                wg_y: wg_m,
            });

            // Emit tap snapshot(s) if this 1-indexed layer is requested.
            for (slot, &target_l) in tap_layers.iter().enumerate() {
                if target_l == layer_num {
                    let dyn_tap = push_padded_pod(
                        &mut ops_uniforms,
                        &OpsParamsGpu {
                            off_a: off_final_norm_w,
                            off_b: off_final_norm_b,
                            tap_slot: slot as u32,
                            ..base_ops
                        },
                    );
                    steps.push(TapDispatchStep {
                        kind: TapStepKind::TapFinalNorm,
                        dyn_off: dyn_tap,
                        wg_x: 512,
                        wg_y: 1,
                    });
                }
            }
        }

        // Final LayerNorm on token 0 (CLS) for the last executed layer.
        let dyn_cls_ln = push_padded_pod(
            &mut ops_uniforms,
            &OpsParamsGpu {
                off_a: off_final_norm_w,
                off_b: off_final_norm_b,
                mode: 1,
                ..base_ops
            },
        );
        steps.push(TapDispatchStep {
            kind: TapStepKind::LayerNorm,
            dyn_off: dyn_cls_ln,
            wg_x: 1,
            wg_y: 1,
        });

        let dev = &gpu.device;
        let pixel_buf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tap-pixel-in"),
            size: (3 * 256 * 512 * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let hidden_buf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tap-hidden-f32"),
            size: (m_pad * d * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let tap_out_buf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tap-out-chw"),
            size: (tap_layers.len() * d * 512 * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let act_buf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tap-act"),
            size: (act_vec4_len * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let weights_mat_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tap-weights-mat"),
            contents: bytemuck::cast_slice(&weights_mat_v),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let weights_vec_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tap-weights-vec"),
            contents: bytemuck::cast_slice(&weights_vec),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let qkv_buf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tap-qkv"),
            size: (3 * n_heads * n_tokens * 64 * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let gemm_params_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tap-gemm-params"),
            contents: &gemm_uniforms,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let ops_params_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tap-ops-params"),
            contents: &ops_uniforms,
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let u_dyn = |binding: u32, size: u64| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: wgpu::BufferSize::new(size),
            },
            count: None,
        };
        let ro = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let rw = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let bgl_gemm = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tap-bgl-gemm"),
            entries: &[
                u_dyn(0, std::mem::size_of::<GemmParamsGpu>() as u64),
                rw(1),
                ro(2),
                ro(3),
                rw(4),
            ],
        });
        let bg_gemm = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tap-bg-gemm"),
            layout: &bgl_gemm,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &gemm_params_buf,
                        offset: 0,
                        size: wgpu::BufferSize::new(std::mem::size_of::<GemmParamsGpu>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: act_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: weights_mat_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: weights_vec_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: hidden_buf.as_entire_binding(),
                },
            ],
        });

        let bgl_ops = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tap-bgl-ops"),
            entries: &[
                u_dyn(0, std::mem::size_of::<OpsParamsGpu>() as u64),
                rw(1),
                ro(2),
                rw(3),
                rw(4),
                ro(5),
                rw(6),
            ],
        });
        let bg_ops = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tap-bg-ops"),
            layout: &bgl_ops,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &ops_params_buf,
                        offset: 0,
                        size: wgpu::BufferSize::new(std::mem::size_of::<OpsParamsGpu>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: act_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: weights_vec_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: hidden_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: qkv_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: pixel_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: tap_out_buf.as_entire_binding(),
                },
            ],
        });

        let pl_lay_gemm = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tap-pl-gemm"),
            bind_group_layouts: &[Some(&bgl_gemm)],
            immediate_size: 0,
        });
        let pl_lay_ops = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tap-pl-ops"),
            bind_group_layouts: &[Some(&bgl_ops)],
            immediate_size: 0,
        });
        let mk_pl =
            |label: &str, layout: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, ep: &str| {
                dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(layout),
                    module,
                    entry_point: Some(ep),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };

        let (pl_gemm_act, pl_gemm_res) = if use_f16 {
            let m = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("tap-gemm-f16"),
                source: wgpu::ShaderSource::Wgsl(TAP_GEMM_F16_WGSL.into()),
            });
            (
                mk_pl("tap-gemm-f16-act", &pl_lay_gemm, &m, "gemm_f16_act"),
                mk_pl("tap-gemm-f16-res", &pl_lay_gemm, &m, "gemm_f16_res"),
            )
        } else {
            let m = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("tap-gemm-f32"),
                source: wgpu::ShaderSource::Wgsl(TAP_GEMM_F32_WGSL.into()),
            });
            (
                mk_pl("tap-gemm-f32-act", &pl_lay_gemm, &m, "gemm_f32_act"),
                mk_pl("tap-gemm-f32-res", &pl_lay_gemm, &m, "gemm_f32_res"),
            )
        };

        let ops_mod = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tap-ops"),
            source: wgpu::ShaderSource::Wgsl(TAP_OPS_WGSL.into()),
        });
        let pl_init = mk_pl("tap-init", &pl_lay_ops, &ops_mod, "init_prefix_and_zero");
        let pl_patch_embed = mk_pl("tap-patch", &pl_lay_ops, &ops_mod, "patch_embed");
        let pl_layernorm = mk_pl("tap-ln", &pl_lay_ops, &ops_mod, "layernorm");
        let pl_tap_norm = mk_pl("tap-norm", &pl_lay_ops, &ops_mod, "tap_final_norm");
        let pl_qkv_rope = mk_pl("tap-rope", &pl_lay_ops, &ops_mod, "qkv_rope");
        let pl_sdpa = mk_pl("tap-sdpa", &pl_lay_ops, &ops_mod, "sdpa");

        Ok(Self {
            gpu,
            arch,
            tap_layers,
            pixel_buf,
            hidden_buf,
            tap_out_buf,
            _act_buf: act_buf,
            _weights_mat_buf: weights_mat_buf,
            _weights_vec_buf: weights_vec_buf,
            _qkv_buf: qkv_buf,
            _gemm_params_buf: gemm_params_buf,
            _ops_params_buf: ops_params_buf,
            bg_gemm,
            bg_ops,
            pl_gemm_act,
            pl_gemm_res,
            pl_init,
            pl_patch_embed,
            pl_layernorm,
            pl_tap_norm,
            pl_qkv_rope,
            pl_sdpa,
            steps,
        })
    }

    fn run(&self, pixel_values: &[f32]) -> Result<MultiTapOutput> {
        ensure!(
            pixel_values.len() == 3 * 256 * 512,
            "expected 3x256x512 CHW f32 panorama"
        );
        let t0 = Instant::now();
        self.gpu
            .queue
            .write_buffer(&self.pixel_buf, 0, bytemuck::cast_slice(pixel_values));
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("jepa-multitap-pass"),
                timestamp_writes: None,
            });
            for step in &self.steps {
                match step.kind {
                    TapStepKind::InitPrefix => {
                        pass.set_bind_group(0, &self.bg_ops, &[step.dyn_off]);
                        pass.set_pipeline(&self.pl_init);
                    }
                    TapStepKind::PatchEmbed => {
                        pass.set_bind_group(0, &self.bg_ops, &[step.dyn_off]);
                        pass.set_pipeline(&self.pl_patch_embed);
                    }
                    TapStepKind::LayerNorm => {
                        pass.set_bind_group(0, &self.bg_ops, &[step.dyn_off]);
                        pass.set_pipeline(&self.pl_layernorm);
                    }
                    TapStepKind::TapFinalNorm => {
                        pass.set_bind_group(0, &self.bg_ops, &[step.dyn_off]);
                        pass.set_pipeline(&self.pl_tap_norm);
                    }
                    TapStepKind::GemmAct => {
                        pass.set_bind_group(0, &self.bg_gemm, &[step.dyn_off]);
                        pass.set_pipeline(&self.pl_gemm_act);
                    }
                    TapStepKind::QkvRope => {
                        pass.set_bind_group(0, &self.bg_ops, &[step.dyn_off]);
                        pass.set_pipeline(&self.pl_qkv_rope);
                    }
                    TapStepKind::Sdpa => {
                        pass.set_bind_group(0, &self.bg_ops, &[step.dyn_off]);
                        pass.set_pipeline(&self.pl_sdpa);
                    }
                    TapStepKind::GemmRes => {
                        pass.set_bind_group(0, &self.bg_gemm, &[step.dyn_off]);
                        pass.set_pipeline(&self.pl_gemm_res);
                    }
                }
                pass.dispatch_workgroups(step.wg_x, step.wg_y, 1);
            }
        }
        self.gpu.queue.submit([enc.finish()]);
        let taps_chw: Vec<f32> = self.gpu.read_pod(&self.tap_out_buf)?;
        let hidden_all: Vec<f32> = self.gpu.read_pod(&self.hidden_buf)?;
        let d = self.arch.hidden_size();
        let cls_token = hidden_all[0..d].to_vec();
        let last_slot = self.tap_layers.len() - 1;
        let last_base = last_slot * d * 512;
        let mut last_patch_hwc = vec![0.0f32; 512 * d];
        for p in 0..512 {
            for c in 0..d {
                last_patch_hwc[p * d + c] = taps_chw[last_base + c * 512 + p];
            }
        }
        Ok(MultiTapOutput {
            arch: self.arch,
            tap_layers: self.tap_layers.clone(),
            cls_token,
            taps_chw,
            last_patch_hwc,
            wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

/// High-level Shim wrapping `jepa360_core::VitEngine` + lazily compiled 4-layer intermediate Tap runner.
pub struct JepaShimEngine {
    pub gpu: JepaGpu,
    pub model_id: String,
    pub engine: VitEngine,
    weights: VitWeights,
    tap_runner: Option<MultiTapRunner>,
}

/// Loads DINOv3 / 360-JEPA `VitWeights` from either `.safetensors` or GGUF v2/v3 (`.gguf`),
/// auto-detecting the container format via magic bytes / file extension.
pub fn load_vit_weights(path: &Path) -> Result<VitWeights> {
    if crate::gguf::is_gguf_path(path) {
        crate::gguf::load_vit_weights_from_gguf(path)
    } else {
        VitWeights::from_safetensors(path)
            .map(|(weights, _)| weights)
            .with_context(|| format!("load SafeTensors ViT weights {}", path.display()))
    }
}

impl JepaShimEngine {
    pub fn from_weights(gpu: JepaGpu, model_id: String, weights: VitWeights) -> Result<Self> {
        let engine = VitEngine::new(gpu.clone(), &weights)?;
        Ok(Self {
            gpu,
            model_id,
            engine,
            weights,
            tap_runner: None,
        })
    }

    /// Loads backbone weights from `.safetensors` or GGUF v2/v3 (`.gguf`).
    pub fn from_file(gpu: JepaGpu, model_id: String, path: &Path) -> Result<Self> {
        let weights = load_vit_weights(path)?;
        Self::from_weights(gpu, model_id, weights)
    }

    pub fn from_safetensors(gpu: JepaGpu, model_id: String, path: &Path) -> Result<Self> {
        Self::from_file(gpu, model_id, path)
    }

    pub fn arch(&self) -> VitArch {
        self.engine.arch
    }

    /// Standard fast single-layer forward pass delegating directly to `jepa360_core::VitEngine` (Tier 0 WMMA).
    pub fn encode(&self, pixel_values: &[f32]) -> Result<VitEncodeOutput> {
        self.engine.encode(pixel_values).map_err(Into::into)
    }

    /// GPU spherical ERP ray warp delegating directly to `jepa360_core::VitEngine::warp_erp`.
    pub fn warp_erp(
        &self,
        src: &[f32],
        height: usize,
        width: usize,
        channels: usize,
        is_hwc: bool,
        rotation: [f32; 9],
    ) -> Result<Vec<f32>> {
        self.engine
            .warp_erp(src, height, width, channels, is_hwc, rotation)
            .map_err(Into::into)
    }

    /// Per-stage hardware timestamp breakdown via `jepa360_core::VitEngine::profile_forward`.
    pub fn profile_forward(&self, pixel_values: &[f32]) -> Result<StageProfile> {
        self.engine.upload_image(pixel_values)?;
        self.engine.profile_forward().map_err(Into::into)
    }

    /// Runs a forward pass capturing intermediate layers (1-indexed, e.g. `[3,6,9,12]` or `[6,12,18,24]`)
    /// after `final_norm` with the 5 prefix tokens stripped, returning `[K, D, 16, 32]` CHW tensors.
    pub fn encode_with_taps(
        &mut self,
        pixel_values: &[f32],
        tap_layers: &[usize],
    ) -> Result<MultiTapOutput> {
        let target: Vec<usize> = if tap_layers.is_empty() {
            default_tap_layers(self.arch())
        } else {
            tap_layers.to_vec()
        };
        let needs_build = self
            .tap_runner
            .as_ref()
            .is_none_or(|r| r.tap_layers != target);
        if needs_build {
            let runner = MultiTapRunner::new(self.gpu.clone(), &self.weights, target)?;
            self.tap_runner = Some(runner);
        }
        self.tap_runner.as_ref().unwrap().run(pixel_values)
    }

    /// Benchmarks `VitEngine` throughput & latency using hardware `TIMESTAMP_QUERY`.
    pub fn benchmark(&self, warmup: u32, iters: u32) -> Result<BenchReport> {
        let dummy: Vec<f32> = (0..(3 * 256 * 512))
            .map(|i| ((i % 251) as f32 / 251.0) - 0.5)
            .collect();
        self.engine.upload_image(&dummy)?;
        for _ in 0..warmup {
            let _ = self.engine.dispatch_forward_only()?;
        }
        let mut gpu_samples = Vec::with_capacity(iters.max(1) as usize);
        let mut wall_samples = Vec::with_capacity(iters.max(1) as usize);
        for _ in 0..iters.max(1) {
            let t0 = Instant::now();
            let gpu_ms = self.engine.dispatch_forward_only()?;
            let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
            wall_samples.push(wall_ms);
            gpu_samples.push(gpu_ms.unwrap_or(wall_ms));
        }
        gpu_samples.sort_by(|a, b| a.total_cmp(b));
        wall_samples.sort_by(|a, b| a.total_cmp(b));
        let pct = |s: &[f64], p: f64| {
            let idx = ((s.len() - 1) as f64 * p).round() as usize;
            s[idx.min(s.len() - 1)]
        };
        let median_ms = pct(&gpu_samples, 0.50);
        let p95_ms = pct(&gpu_samples, 0.95);
        let min_ms = *gpu_samples.first().unwrap_or(&0.0);
        let max_ms = *gpu_samples.last().unwrap_or(&0.0);
        let wall_median_ms = pct(&wall_samples, 0.50);
        let arch = self.arch();
        let total_flops = arch.total_flops();
        let panos_per_sec = if median_ms > 0.0 {
            1000.0 / median_ms
        } else {
            0.0
        };
        let effective_tflops = if median_ms > 0.0 {
            (total_flops / (median_ms * 1e-3)) / 1e12
        } else {
            0.0
        };
        Ok(BenchReport {
            arch: arch.slug().into(),
            tier: self.gpu.tier.slug().into(),
            tier_name: self.gpu.tier.name().into(),
            adapter: self.gpu.adapter_info.name.clone(),
            backend: format!("{:?}", self.gpu.adapter_info.backend),
            driver: self.gpu.adapter_info.driver_info.clone(),
            iters,
            warmup,
            hidden_size: arch.hidden_size(),
            num_layers: arch.num_layers(),
            num_heads: arch.num_heads(),
            tokens: arch.num_tokens(),
            patch_grid: [arch.patch_grid_h(), arch.patch_grid_w()],
            total_flops,
            median_ms,
            p95_ms,
            min_ms,
            max_ms,
            wall_median_ms,
            panos_per_sec,
            effective_tflops,
        })
    }
}

/// Decoded `.safetensors` feature pack for zero-inference replay & external providers.
#[derive(Clone, Debug)]
pub struct SavedFeatures {
    pub cls_token: Vec<f32>,
    pub patch_features_hwc: Vec<f32>,
    pub hidden_size: usize,
    pub taps_chw: Option<Vec<f32>>,
    pub tap_layers: Vec<usize>,
}

/// Serializes CLS token, `[16, 32, D]` patch grid, and optional `[K, D, 16, 32]` taps to `.safetensors` bytes.
pub fn serialize_features_safetensors(
    cls_token: &[f32],
    patch_hwc: &[f32],
    hidden_size: usize,
    taps: Option<(&[usize], &[f32])>,
    arch_slug: &str,
) -> Result<Vec<u8>> {
    ensure!(cls_token.len() == hidden_size, "cls_token length mismatch");
    ensure!(
        patch_hwc.len() == 16 * 32 * hidden_size,
        "patch_features length mismatch"
    );
    let cls_bytes = bytemuck::cast_slice(cls_token);
    let patch_bytes = bytemuck::cast_slice(patch_hwc);
    let mut tensors: Vec<(String, TensorView<'_>)> = vec![
        (
            "cls_token".into(),
            TensorView::new(Dtype::F32, vec![hidden_size], cls_bytes)?,
        ),
        (
            "patch_features".into(),
            TensorView::new(Dtype::F32, vec![16, 32, hidden_size], patch_bytes)?,
        ),
    ];
    let mut meta = HashMap::new();
    meta.insert("arch".to_string(), arch_slug.to_string());
    if let Some((layers, tap_chw)) = taps {
        ensure!(
            tap_chw.len() == layers.len() * hidden_size * 16 * 32,
            "tap_features length mismatch"
        );
        let tap_bytes = bytemuck::cast_slice(tap_chw);
        tensors.push((
            "tap_features".into(),
            TensorView::new(
                Dtype::F32,
                vec![layers.len(), hidden_size, 16, 32],
                tap_bytes,
            )?,
        ));
        let layer_csv = layers
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        meta.insert("tap_layers".to_string(), layer_csv);
    }
    Ok(safetensors::serialize(tensors, &Some(meta))?)
}

/// Loads saved JEPA360 features from `.safetensors` bytes.
pub fn deserialize_features_safetensors(bytes: &[u8]) -> Result<SavedFeatures> {
    let st = safetensors::SafeTensors::deserialize(bytes)?;
    let read_f32 = |name: &str| -> Result<(Vec<usize>, Vec<f32>)> {
        let tv = st.tensor(name)?;
        ensure!(tv.dtype() == Dtype::F32, "expected F32 tensor for {name}");
        let vals = tv
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        Ok((tv.shape().to_vec(), vals))
    };
    let (cls_shape, cls_token) = read_f32("cls_token")?;
    let (patch_shape, patch_features_hwc) = read_f32("patch_features")?;
    ensure!(
        cls_shape.len() == 1 && patch_shape == [16, 32, cls_shape[0]],
        "unexpected feature tensor shapes: cls={cls_shape:?} patch={patch_shape:?}"
    );
    let hidden_size = cls_shape[0];
    let (taps_chw, tap_layers) = if let Ok((t_shape, t_vals)) = read_f32("tap_features") {
        let k = t_shape.first().copied().unwrap_or(0);
        let default = if k == 4 {
            if hidden_size == 1024 {
                vec![6, 12, 18, 24]
            } else {
                vec![3, 6, 9, 12]
            }
        } else {
            (1..=k).collect()
        };
        (Some(t_vals), default)
    } else {
        (None, Vec::new())
    };
    Ok(SavedFeatures {
        cls_token,
        patch_features_hwc,
        hidden_size,
        taps_chw,
        tap_layers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn features_safetensors_roundtrip() -> Result<()> {
        let d = 384usize;
        let cls = vec![0.25f32; d];
        let patch = vec![0.5f32; 16 * 32 * d];
        let taps = vec![0.75f32; 4 * d * 16 * 32];
        let bytes = serialize_features_safetensors(
            &cls,
            &patch,
            d,
            Some((&[3, 6, 9, 12], &taps)),
            "vit-s",
        )?;
        let decoded = deserialize_features_safetensors(&bytes)?;
        assert_eq!(decoded.hidden_size, d);
        assert_eq!(decoded.cls_token, cls);
        assert_eq!(decoded.patch_features_hwc.len(), patch.len());
        assert_eq!(decoded.taps_chw.as_ref().unwrap().len(), taps.len());
        Ok(())
    }

    #[test]
    fn gpu_hardware_multitap_matches_vit_engine() -> Result<()> {
        let Ok(gpu) = create_jepa_gpu(TierPreference::Auto) else {
            return Ok(());
        };
        let weights = VitWeights::deterministic(VitArch::VitS);
        let mut shim = JepaShimEngine::from_weights(gpu, "deterministic-vits".into(), weights)?;
        let img: Vec<f32> = (0..(3 * 256 * 512))
            .map(|i| ((i * 17 % 251) as f32 / 251.0) - 0.5)
            .collect();
        let ref_out = shim.encode(&img)?;
        let tap_out = shim.encode_with_taps(&img, &[3, 6, 9, 12])?;
        assert_eq!(tap_out.taps_chw.len(), 4 * 384 * 512);
        assert_eq!(tap_out.last_patch_hwc.len(), ref_out.patch_features.len());

        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&a, &b) in tap_out.last_patch_hwc.iter().zip(&ref_out.patch_features) {
            dot += a as f64 * b as f64;
            na += (a as f64).powi(2);
            nb += (b as f64).powi(2);
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        assert!(
            cos > 0.998,
            "MultiTapRunner last tap diverged from VitEngine: cos={cos}"
        );
        Ok(())
    }
}
