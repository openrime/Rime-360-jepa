//! 360RepBench 14-track downstream task implementations (Tier A zero-head diagnostics +
//! Tier B lightweight native `.safetensors` restoration & dense perception heads).

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};

use crate::metrics::{
    SphericalQualityReport, amplified_residual_rgb, compute_spherical_quality, euler_zyx_f32,
    transpose_3x3_f32,
};
use crate::run_bundle::OverlayArtifacts;
use crate::shim::{JepaShimEngine, default_tap_layers};

/// All supported 360-JEPA / 360RepBench downstream tasks across Tier A, Tier B, and Tier C.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DownstreamTask {
    // Tier A — zero extra head weights
    Pca,
    RaySimilarity,
    Equivariance,
    HeadingRecovery,
    RoomRetrieval,
    // Tier B — lightweight native heads (PanoEnhance-10K Tracks 5–7 + Tracks 1–4, 11)
    Derain,
    Dehaze,
    Denoise,
    Depth,
    Normal,
    Semantic,
    Scene,
    // Tier C — external provider protocol `jepa360-task-v1` (Tracks 8–10)
    Detection,
    InstanceSeg,
    Pose2d,
}

impl DownstreamTask {
    pub const STUDIO_TASKS: [Self; 12] = [
        Self::Pca,
        Self::RaySimilarity,
        Self::Equivariance,
        Self::HeadingRecovery,
        Self::RoomRetrieval,
        Self::Derain,
        Self::Dehaze,
        Self::Denoise,
        Self::Depth,
        Self::Normal,
        Self::Semantic,
        Self::Scene,
    ];

    pub fn slug(self) -> &'static str {
        match self {
            Self::Pca => "pca",
            Self::RaySimilarity => "ray-similarity",
            Self::Equivariance => "equivariance",
            Self::HeadingRecovery => "heading-recovery",
            Self::RoomRetrieval => "room-retrieval",
            Self::Derain => "derain",
            Self::Dehaze => "dehaze",
            Self::Denoise => "denoise",
            Self::Depth => "depth",
            Self::Normal => "normal",
            Self::Semantic => "semantic",
            Self::Scene => "scene",
            Self::Detection => "detection",
            Self::InstanceSeg => "instance-seg",
            Self::Pose2d => "pose-2d",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Pca => "PCA-RGB Features (Tier A)",
            Self::RaySimilarity => "Ray Cosine Probe (Tier A)",
            Self::Equivariance => "SO(3) Equivariance / Track 12 (Tier A)",
            Self::HeadingRecovery => "Heading Recovery / Track 13 (Tier A)",
            Self::RoomRetrieval => "Room Retrieval / Track 14 (Tier A)",
            Self::Derain => "Restoration: Derain / Track 5 (Tier B)",
            Self::Dehaze => "Restoration: Dehaze / Track 6 (Tier B)",
            Self::Denoise => "Restoration: Denoise / Track 7 (Tier B)",
            Self::Depth => "Depth Estimation / Track 1 (Tier B)",
            Self::Normal => "Surface Normals / Track 2 (Tier B)",
            Self::Semantic => "Semantic & Polar / Tracks 3,11 (Tier B)",
            Self::Scene => "Scene Classification / Track 4 (Tier B)",
            Self::Detection => "Object Detection / Track 8 (Tier C)",
            Self::InstanceSeg => "Instance Seg / Track 9 (Tier C)",
            Self::Pose2d => "2D Human Pose / Track 10 (Tier C)",
        }
    }

    pub fn from_cli_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "pca" | "pca-rgb" => Ok(Self::Pca),
            "ray" | "ray-similarity" | "similarity" | "probe" => Ok(Self::RaySimilarity),
            "equivariance" | "so3" | "track12" => Ok(Self::Equivariance),
            "heading" | "heading-recovery" | "track13" => Ok(Self::HeadingRecovery),
            "retrieval" | "room-retrieval" | "track14" => Ok(Self::RoomRetrieval),
            "derain" | "track5" => Ok(Self::Derain),
            "dehaze" | "track6" => Ok(Self::Dehaze),
            "denoise" | "track7" => Ok(Self::Denoise),
            "depth" | "track1" => Ok(Self::Depth),
            "normal" | "normals" | "track2" => Ok(Self::Normal),
            "semantic" | "segmentation" | "track3" | "track11" => Ok(Self::Semantic),
            "scene" | "room" | "classification" | "track4" => Ok(Self::Scene),
            "detection" | "detect" | "track8" => Ok(Self::Detection),
            "instance" | "instance-seg" | "track9" => Ok(Self::InstanceSeg),
            "pose" | "pose-2d" | "track10" => Ok(Self::Pose2d),
            other => bail!("unknown task '{other}'"),
        }
    }

    pub fn needs_multitap(self) -> bool {
        matches!(self, Self::Derain | Self::Dehaze | Self::Denoise)
    }

    pub fn is_restoration(self) -> bool {
        matches!(self, Self::Derain | Self::Dehaze | Self::Denoise)
    }

    pub fn is_tier_c(self) -> bool {
        matches!(self, Self::Detection | Self::InstanceSeg | Self::Pose2d)
    }
}

/// Honest head-weight state surfaced in both Studio UI and persisted manifests.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HeadStatus {
    NativeZeroHead,
    Trained(String),
    UntrainedFeaturePreview,
    ExternalProvider(String),
}

impl HeadStatus {
    pub fn label(&self) -> String {
        match self {
            Self::NativeZeroHead => "Native · Zero-Head (Tier A)".into(),
            Self::Trained(name) => format!("Trained Head · {name}"),
            Self::UntrainedFeaturePreview => "Untrained / Feature Preview".into(),
            Self::ExternalProvider(name) => format!("External Provider · {name}"),
        }
    }
}

/// SO(3) rotation equivariance & Track 12 dense directional matching report.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EquivarianceReport {
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub roll_deg: f32,
    pub overall_cosine: f64,
    pub lat_0_30_cosine: f64,
    pub lat_30_60_cosine: f64,
    pub lat_60_90_cosine: f64,
    pub median_angular_error_deg: f64,
    pub mean_angular_error_deg: f64,
    pub p90_angular_error_deg: f64,
}

/// Track 13 heading recovery summary (90° FoV query sliding across 360° gallery).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HeadingRecoveryReport {
    pub query_true_heading_deg: f64,
    pub predicted_heading_deg: f64,
    pub angular_error_deg: f64,
    pub peak_cosine: f64,
    pub similarity_curve_32: Vec<f32>,
}

/// Track 14 room retrieval ranked match.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RetrievalMatch {
    pub label: String,
    pub cosine_similarity: f32,
}

/// Parameters controlling interactive & batch task evaluation.
#[derive(Clone, Debug)]
pub struct TaskConfig {
    pub task: DownstreamTask,
    pub head_path: Option<std::path::PathBuf>,
    /// Anchor ERP UV `(u, v)` for `RaySimilarity` probe.
    pub ray_anchor_uv: [f32; 2],
    /// Virtual SO(3) rotation `(yaw, pitch, roll)` in degrees for `Equivariance` and polar semantic checks.
    pub rotation_deg: [f32; 3],
    /// When true on restoration tasks, output `|Restored - RGB| × 4` amplified residual image.
    pub show_residual_x4: bool,
    /// Optional 90° query horizontal offset (patch columns 0..32) for `HeadingRecovery`.
    pub heading_query_col: usize,
    /// Optional reference gallery `(label, cls_or_pooled_vec)` for `RoomRetrieval`.
    pub retrieval_gallery: Vec<(String, Vec<f32>)>,
}

impl Default for TaskConfig {
    fn default() -> Self {
        Self {
            task: DownstreamTask::Pca,
            head_path: None,
            ray_anchor_uv: [0.5, 0.5],
            rotation_deg: [0.0, 30.0, 0.0],
            show_residual_x4: false,
            heading_query_col: 8,
            retrieval_gallery: Vec::new(),
        }
    }
}

/// Unified result emitted by any downstream task execution.
#[derive(Clone, Debug)]
pub struct TaskOutput {
    pub task: DownstreamTask,
    pub head_status: HeadStatus,
    pub width: u32,
    pub height: u32,
    /// Primary visual output rendered in the JEPA360 channel (`width × height × 3` RGB8).
    pub jepa_rgb: Vec<u8>,
    /// Optional `|Restored - RGB| × 4` map for restoration tasks.
    pub residual_x4_rgb: Option<Vec<u8>>,
    pub depth_f32: Option<Vec<f32>>,
    pub depth_unit: Option<String>,
    pub normal_f32: Option<Vec<f32>>,
    pub semantic_u8: Option<Vec<u8>>,
    pub class_names: Vec<String>,
    pub scene_topk: Vec<(String, f32)>,
    pub equivariance: Option<EquivarianceReport>,
    pub heading: Option<HeadingRecoveryReport>,
    pub retrieval: Vec<RetrievalMatch>,
    pub quality: Option<SphericalQualityReport>,
    pub overlays: OverlayArtifacts,
    pub cls_token: Vec<f32>,
    pub patch_features_hwc: Vec<f32>,
    pub hidden_size: usize,
    pub inference_ms: f64,
    pub metrics_json: serde_json::Value,
}

const DEFAULT_SEMANTIC_CLASSES: [&str; 12] = [
    "wall",
    "floor",
    "ceiling",
    "window",
    "door",
    "furniture",
    "sky",
    "ground",
    "building",
    "vegetation",
    "vehicle",
    "person",
];

const DEFAULT_SCENE_CLASSES: [&str; 10] = [
    "living_room",
    "bedroom",
    "kitchen",
    "office",
    "corridor",
    "bathroom",
    "lobby",
    "outdoor_street",
    "park",
    "plaza",
];

/// Executes any Tier-A or Tier-B task on a `256×512` RGB8 ERP image + ImageNet-normalized CHW tensor.
pub fn run_native_task(
    shim: &mut JepaShimEngine,
    rgb_256x512: &[u8],
    chw_norm: &[f32],
    cfg: &TaskConfig,
) -> Result<TaskOutput> {
    ensure!(
        rgb_256x512.len() == 512 * 256 * 3 && chw_norm.len() == 3 * 256 * 512,
        "run_native_task expects 512x256 RGB8 and 3x256x512 CHW f32 inputs"
    );
    let t0 = Instant::now();
    let d = shim.arch().hidden_size();

    if cfg.task.is_restoration() {
        let tap_layers = default_tap_layers(shim.arch());
        let taps = shim.encode_with_taps(chw_norm, &tap_layers)?;
        let (restored_rgb, head_status) = run_restoration_decoder(
            rgb_256x512,
            &taps.taps_chw,
            d,
            cfg.task,
            cfg.head_path.as_deref(),
        )?;
        let residual = amplified_residual_rgb(rgb_256x512, &restored_rgb, 4.0)?;
        let quality = compute_spherical_quality(512, 256, rgb_256x512, &restored_rgb)?;
        let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
        let display_rgb = if cfg.show_residual_x4 {
            residual.clone()
        } else {
            restored_rgb.clone()
        };
        let metrics_json = serde_json::json!({
            "task": cfg.task.slug(),
            "head_status": head_status.label(),
            "tap_layers": tap_layers,
            "inference_ms": elapsed,
            "spherical_quality": quality,
        });
        return Ok(TaskOutput {
            task: cfg.task,
            head_status,
            width: 512,
            height: 256,
            jepa_rgb: display_rgb,
            residual_x4_rgb: Some(residual),
            depth_f32: None,
            depth_unit: None,
            normal_f32: None,
            semantic_u8: None,
            class_names: Vec::new(),
            scene_topk: Vec::new(),
            equivariance: None,
            heading: None,
            retrieval: Vec::new(),
            quality: Some(quality),
            overlays: OverlayArtifacts::default(),
            cls_token: taps.cls_token,
            patch_features_hwc: taps.last_patch_hwc,
            hidden_size: d,
            inference_ms: elapsed,
            metrics_json,
        });
    }

    let enc = shim.encode(chw_norm)?;
    match cfg.task {
        DownstreamTask::Pca => {
            let jepa_rgb = pca_rgb_erp(&enc.patch_features, 16, 32, d, 512, 256);
            let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
            let metrics_json = serde_json::json!({
                "task": "pca",
                "head_status": HeadStatus::NativeZeroHead.label(),
                "gpu_ms": enc.gpu_ms,
                "inference_ms": elapsed,
            });
            Ok(TaskOutput {
                task: DownstreamTask::Pca,
                head_status: HeadStatus::NativeZeroHead,
                width: 512,
                height: 256,
                jepa_rgb,
                residual_x4_rgb: None,
                depth_f32: None,
                depth_unit: None,
                normal_f32: None,
                semantic_u8: None,
                class_names: Vec::new(),
                scene_topk: Vec::new(),
                equivariance: None,
                heading: None,
                retrieval: Vec::new(),
                quality: None,
                overlays: OverlayArtifacts::default(),
                cls_token: enc.cls_token,
                patch_features_hwc: enc.patch_features,
                hidden_size: d,
                inference_ms: elapsed,
                metrics_json,
            })
        }
        DownstreamTask::RaySimilarity => {
            let (jepa_rgb, min_sim, max_sim) =
                ray_similarity_erp(&enc.patch_features, 16, 32, d, cfg.ray_anchor_uv, 512, 256);
            let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
            let metrics_json = serde_json::json!({
                "task": "ray-similarity",
                "anchor_uv": cfg.ray_anchor_uv,
                "min_cosine": min_sim,
                "max_cosine": max_sim,
                "inference_ms": elapsed,
            });
            Ok(TaskOutput {
                task: DownstreamTask::RaySimilarity,
                head_status: HeadStatus::NativeZeroHead,
                width: 512,
                height: 256,
                jepa_rgb,
                residual_x4_rgb: None,
                depth_f32: None,
                depth_unit: None,
                normal_f32: None,
                semantic_u8: None,
                class_names: Vec::new(),
                scene_topk: Vec::new(),
                equivariance: None,
                heading: None,
                retrieval: Vec::new(),
                quality: None,
                overlays: OverlayArtifacts::default(),
                cls_token: enc.cls_token,
                patch_features_hwc: enc.patch_features,
                hidden_size: d,
                inference_ms: elapsed,
                metrics_json,
            })
        }
        DownstreamTask::Equivariance => {
            let [yaw, pitch, roll] = cfg.rotation_deg;
            let rot = euler_zyx_f32(yaw, pitch, roll);
            let rot_inv = transpose_3x3_f32(rot);
            let warped_img = shim.warp_erp(chw_norm, 256, 512, 3, false, rot)?;
            let enc_rot = shim.encode(&warped_img)?;
            let unwarped_feat = shim.warp_erp(&enc_rot.patch_features, 16, 32, d, true, rot_inv)?;
            let (report, residual_rgb) = evaluate_equivariance(
                &enc.patch_features,
                &unwarped_feat,
                16,
                32,
                d,
                yaw,
                pitch,
                roll,
            );
            let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
            let metrics_json = serde_json::json!({
                "task": "equivariance",
                "equivariance": report,
                "inference_ms": elapsed,
            });
            Ok(TaskOutput {
                task: DownstreamTask::Equivariance,
                head_status: HeadStatus::NativeZeroHead,
                width: 512,
                height: 256,
                jepa_rgb: residual_rgb,
                residual_x4_rgb: None,
                depth_f32: None,
                depth_unit: None,
                normal_f32: None,
                semantic_u8: None,
                class_names: Vec::new(),
                scene_topk: Vec::new(),
                equivariance: Some(report),
                heading: None,
                retrieval: Vec::new(),
                quality: None,
                overlays: OverlayArtifacts::default(),
                cls_token: enc.cls_token,
                patch_features_hwc: enc.patch_features,
                hidden_size: d,
                inference_ms: elapsed,
                metrics_json,
            })
        }
        DownstreamTask::HeadingRecovery => {
            let (report, vis_rgb) =
                evaluate_heading_recovery(&enc.patch_features, 16, 32, d, cfg.heading_query_col);
            let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
            let metrics_json = serde_json::json!({
                "task": "heading-recovery",
                "heading_recovery": report,
                "inference_ms": elapsed,
            });
            Ok(TaskOutput {
                task: DownstreamTask::HeadingRecovery,
                head_status: HeadStatus::NativeZeroHead,
                width: 512,
                height: 256,
                jepa_rgb: vis_rgb,
                residual_x4_rgb: None,
                depth_f32: None,
                depth_unit: None,
                normal_f32: None,
                semantic_u8: None,
                class_names: Vec::new(),
                scene_topk: Vec::new(),
                equivariance: None,
                heading: Some(report),
                retrieval: Vec::new(),
                quality: None,
                overlays: OverlayArtifacts::default(),
                cls_token: enc.cls_token,
                patch_features_hwc: enc.patch_features,
                hidden_size: d,
                inference_ms: elapsed,
                metrics_json,
            })
        }
        DownstreamTask::RoomRetrieval => {
            let desc = global_descriptor(&enc.cls_token, &enc.patch_features, d);
            let matches = rank_room_retrieval(&desc, &cfg.retrieval_gallery, 10);
            let vis_rgb = pca_rgb_erp(&enc.patch_features, 16, 32, d, 512, 256);
            let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
            let metrics_json = serde_json::json!({
                "task": "room-retrieval",
                "gallery_size": cfg.retrieval_gallery.len(),
                "top_matches": matches,
                "inference_ms": elapsed,
            });
            Ok(TaskOutput {
                task: DownstreamTask::RoomRetrieval,
                head_status: HeadStatus::NativeZeroHead,
                width: 512,
                height: 256,
                jepa_rgb: vis_rgb,
                residual_x4_rgb: None,
                depth_f32: None,
                depth_unit: None,
                normal_f32: None,
                semantic_u8: None,
                class_names: Vec::new(),
                scene_topk: Vec::new(),
                equivariance: None,
                heading: None,
                retrieval: matches,
                quality: None,
                overlays: OverlayArtifacts::default(),
                cls_token: enc.cls_token,
                patch_features_hwc: enc.patch_features,
                hidden_size: d,
                inference_ms: elapsed,
                metrics_json,
            })
        }
        DownstreamTask::Depth => {
            let (depth_grid, head_status, unit) =
                run_depth_head(&enc.patch_features, 16, 32, d, cfg.head_path.as_deref())?;
            let depth_full = upsample_f32_erp(&depth_grid, 32, 16, 512, 256);
            let vis_rgb = colormap_scalar_erp(&depth_full, 512, 256);
            let (dmin, dmax) = min_max(&depth_full);
            let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
            let metrics_json = serde_json::json!({
                "task": "depth",
                "head_status": head_status.label(),
                "unit": unit,
                "min_depth": dmin,
                "max_depth": dmax,
                "inference_ms": elapsed,
            });
            Ok(TaskOutput {
                task: DownstreamTask::Depth,
                head_status,
                width: 512,
                height: 256,
                jepa_rgb: vis_rgb,
                residual_x4_rgb: None,
                depth_f32: Some(depth_full),
                depth_unit: Some(unit),
                normal_f32: None,
                semantic_u8: None,
                class_names: Vec::new(),
                scene_topk: Vec::new(),
                equivariance: None,
                heading: None,
                retrieval: Vec::new(),
                quality: None,
                overlays: OverlayArtifacts::default(),
                cls_token: enc.cls_token,
                patch_features_hwc: enc.patch_features,
                hidden_size: d,
                inference_ms: elapsed,
                metrics_json,
            })
        }
        DownstreamTask::Normal => {
            let (norm_grid, head_status) =
                run_normal_head(&enc.patch_features, 16, 32, d, cfg.head_path.as_deref())?;
            let norm_full = upsample_vec3_erp(&norm_grid, 32, 16, 512, 256);
            let vis_rgb = normals_to_rgb(&norm_full);
            let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
            let metrics_json = serde_json::json!({
                "task": "normal",
                "head_status": head_status.label(),
                "inference_ms": elapsed,
            });
            Ok(TaskOutput {
                task: DownstreamTask::Normal,
                head_status,
                width: 512,
                height: 256,
                jepa_rgb: vis_rgb,
                residual_x4_rgb: None,
                depth_f32: None,
                depth_unit: None,
                normal_f32: Some(norm_full),
                semantic_u8: None,
                class_names: Vec::new(),
                scene_topk: Vec::new(),
                equivariance: None,
                heading: None,
                retrieval: Vec::new(),
                quality: None,
                overlays: OverlayArtifacts::default(),
                cls_token: enc.cls_token,
                patch_features_hwc: enc.patch_features,
                hidden_size: d,
                inference_ms: elapsed,
                metrics_json,
            })
        }
        DownstreamTask::Semantic => {
            let (sem_grid, class_names, head_status) =
                run_semantic_head(&enc.patch_features, 16, 32, d, cfg.head_path.as_deref())?;
            let sem_full = upsample_u8_nearest(&sem_grid, 32, 16, 512, 256);
            let vis_rgb = semantic_to_rgb(&sem_full);

            // Track 11: Polar semantic preservation consistency when rotation is non-zero
            let [yaw, pitch, roll] = cfg.rotation_deg;
            let polar_miou = if yaw.abs() + pitch.abs() + roll.abs() > 0.1 {
                let rot = euler_zyx_f32(yaw, pitch, roll);
                let rot_inv = transpose_3x3_f32(rot);
                let warped_img = shim.warp_erp(chw_norm, 256, 512, 3, false, rot)?;
                let enc_rot = shim.encode(&warped_img)?;
                let unwarped_feat =
                    shim.warp_erp(&enc_rot.patch_features, 16, 32, d, true, rot_inv)?;
                let (sem_rot, _, _) =
                    run_semantic_head(&unwarped_feat, 16, 32, d, cfg.head_path.as_deref())?;
                Some(compute_polar_miou(
                    &sem_grid,
                    &sem_rot,
                    16,
                    32,
                    class_names.len(),
                ))
            } else {
                None
            };

            let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
            let metrics_json = serde_json::json!({
                "task": "semantic",
                "head_status": head_status.label(),
                "num_classes": class_names.len(),
                "polar_consistency_miou": polar_miou,
                "inference_ms": elapsed,
            });
            Ok(TaskOutput {
                task: DownstreamTask::Semantic,
                head_status,
                width: 512,
                height: 256,
                jepa_rgb: vis_rgb,
                residual_x4_rgb: None,
                depth_f32: None,
                depth_unit: None,
                normal_f32: None,
                semantic_u8: Some(sem_full),
                class_names,
                scene_topk: Vec::new(),
                equivariance: None,
                heading: None,
                retrieval: Vec::new(),
                quality: None,
                overlays: OverlayArtifacts::default(),
                cls_token: enc.cls_token,
                patch_features_hwc: enc.patch_features,
                hidden_size: d,
                inference_ms: elapsed,
                metrics_json,
            })
        }
        DownstreamTask::Scene => {
            let (topk, head_status) = run_scene_head(&enc.cls_token, d, cfg.head_path.as_deref())?;
            let vis_rgb = pca_rgb_erp(&enc.patch_features, 16, 32, d, 512, 256);
            let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
            let metrics_json = serde_json::json!({
                "task": "scene",
                "head_status": head_status.label(),
                "top_k": topk,
                "inference_ms": elapsed,
            });
            Ok(TaskOutput {
                task: DownstreamTask::Scene,
                head_status,
                width: 512,
                height: 256,
                jepa_rgb: vis_rgb,
                residual_x4_rgb: None,
                depth_f32: None,
                depth_unit: None,
                normal_f32: None,
                semantic_u8: None,
                class_names: Vec::new(),
                scene_topk: topk,
                equivariance: None,
                heading: None,
                retrieval: Vec::new(),
                quality: None,
                overlays: OverlayArtifacts::default(),
                cls_token: enc.cls_token,
                patch_features_hwc: enc.patch_features,
                hidden_size: d,
                inference_ms: elapsed,
                metrics_json,
            })
        }
        DownstreamTask::Derain | DownstreamTask::Dehaze | DownstreamTask::Denoise => unreachable!(),
        DownstreamTask::Detection | DownstreamTask::InstanceSeg | DownstreamTask::Pose2d => {
            bail!(
                "task '{}' is a Tier-C external provider task; supply --provider <EXE> via jepa360-task-v1",
                cfg.task.slug()
            )
        }
    }
}

// ── Tier A implementations ──────────────────────────────────────────────────

/// Computes top-3 principal components via deflated power iteration on `[H*W, D]` features
/// and upsamples with circular horizontal wrap to `out_w × out_h` RGB8.
pub fn pca_rgb_erp(
    patch_hwc: &[f32],
    h: usize,
    w: usize,
    d: usize,
    out_w: usize,
    out_h: usize,
) -> Vec<u8> {
    let n = h * w;
    let mut mean = vec![0.0f64; d];
    for i in 0..n {
        let row = &patch_hwc[i * d..(i + 1) * d];
        for c in 0..d {
            mean[c] += row[c] as f64;
        }
    }
    for m in &mut mean {
        *m /= n.max(1) as f64;
    }
    let mut centered = vec![0.0f64; n * d];
    for i in 0..n {
        for c in 0..d {
            centered[i * d + c] = patch_hwc[i * d + c] as f64 - mean[c];
        }
    }

    let mut proj = vec![[0.0f32; 3]; n];
    for comp in 0..3 {
        let mut v: Vec<f64> = (0..d)
            .map(|i| (((i + 1) * (comp + 3)) as f64).sin())
            .collect();
        normalize_f64(&mut v);
        for _ in 0..16 {
            let mut scores = vec![0.0f64; n];
            for i in 0..n {
                let row = &centered[i * d..(i + 1) * d];
                let mut s = 0.0;
                for c in 0..d {
                    s += row[c] * v[c];
                }
                scores[i] = s;
            }
            let mut next = vec![0.0f64; d];
            for i in 0..n {
                let row = &centered[i * d..(i + 1) * d];
                let sc = scores[i];
                for c in 0..d {
                    next[c] += sc * row[c];
                }
            }
            normalize_f64(&mut next);
            v = next;
        }
        let mut vals = vec![0.0f64; n];
        let mut vmin = f64::INFINITY;
        let mut vmax = f64::NEG_INFINITY;
        for i in 0..n {
            let row = &centered[i * d..(i + 1) * d];
            let s: f64 = row.iter().zip(&v).map(|(a, b)| a * b).sum();
            vals[i] = s;
            vmin = vmin.min(s);
            vmax = vmax.max(s);
            // Deflate centered matrix along v
            for c in 0..d {
                centered[i * d + c] -= s * v[c];
            }
        }
        let span = (vmax - vmin).max(1e-9);
        for (p, &val) in proj.iter_mut().zip(&vals) {
            p[comp] = ((val - vmin) / span).clamp(0.0, 1.0) as f32;
        }
    }

    let mut grid = Vec::with_capacity(n * 3);
    for p in proj {
        grid.extend_from_slice(&p);
    }
    let full = upsample_rgb01_erp(&grid, w, h, out_w, out_h);
    full.into_iter()
        .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect()
}

/// Interactive spherical ray cosine similarity heatmap from `anchor_uv` across the full 360° grid.
pub fn ray_similarity_erp(
    patch_hwc: &[f32],
    h: usize,
    w: usize,
    d: usize,
    anchor_uv: [f32; 2],
    out_w: usize,
    out_h: usize,
) -> (Vec<u8>, f32, f32) {
    let ax = ((anchor_uv[0].rem_euclid(1.0) * w as f32).floor() as usize).min(w - 1);
    let ay = ((anchor_uv[1].clamp(0.0, 0.9999) * h as f32).floor() as usize).min(h - 1);
    let anchor = &patch_hwc[(ay * w + ax) * d..(ay * w + ax + 1) * d];
    let anorm = l2_norm(anchor).max(1e-12);

    let mut grid = vec![0.0f32; h * w];
    let mut min_s = f32::INFINITY;
    let mut max_s = f32::NEG_INFINITY;
    for i in 0..(h * w) {
        let row = &patch_hwc[i * d..(i + 1) * d];
        let dot: f32 = row.iter().zip(anchor).map(|(a, b)| a * b).sum();
        let sim = (dot / (l2_norm(row).max(1e-12) * anorm)).clamp(-1.0, 1.0);
        grid[i] = sim;
        min_s = min_s.min(sim);
        max_s = max_s.max(sim);
    }
    let full = upsample_f32_erp(&grid, w, h, out_w, out_h);
    let rgb = colormap_cosine_erp(&full);
    (rgb, min_s, max_s)
}

/// Track 12: Dense directional matching & SO(3) rotation equivariance diagnostics.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_equivariance(
    orig_hwc: &[f32],
    unwarped_hwc: &[f32],
    h: usize,
    w: usize,
    d: usize,
    yaw_deg: f32,
    pitch_deg: f32,
    roll_deg: f32,
) -> (EquivarianceReport, Vec<u8>) {
    let n = h * w;
    // Precompute unit sphere rays & normalized features for dense directional matching.
    let mut rays = Vec::with_capacity(n);
    let mut orig_normed = vec![0.0f32; n * d];
    let mut unw_normed = vec![0.0f32; n * d];
    let mut cos_grid = vec![0.0f32; n];
    let mut sums = [0.0f64; 4];
    let mut weights = [0.0f64; 4];

    for r in 0..h {
        let colat = (r as f64 + 0.5) * std::f64::consts::PI / h as f64;
        let lat_abs = (std::f64::consts::FRAC_PI_2 - colat).abs().to_degrees();
        let cos_w = colat.sin().max(1e-9);
        let band = if lat_abs < 30.0 {
            1
        } else if lat_abs < 60.0 {
            2
        } else {
            3
        };
        for c in 0..w {
            let lon = (c as f64 + 0.5) * std::f64::consts::TAU / w as f64 - std::f64::consts::PI;
            rays.push([
                colat.sin() * lon.cos(),
                colat.sin() * lon.sin(),
                colat.cos(),
            ]);
            let idx = r * w + c;
            let a = &orig_hwc[idx * d..(idx + 1) * d];
            let b = &unwarped_hwc[idx * d..(idx + 1) * d];
            let na = l2_norm(a).max(1e-12);
            let nb = l2_norm(b).max(1e-12);
            let mut dot = 0.0f32;
            for k in 0..d {
                let ua = a[k] / na;
                let ub = b[k] / nb;
                orig_normed[idx * d + k] = ua;
                unw_normed[idx * d + k] = ub;
                dot += ua * ub;
            }
            let sim = dot.clamp(-1.0, 1.0);
            cos_grid[idx] = 1.0 - sim; // residual error for heatmap
            for b_idx in [0, band] {
                sums[b_idx] += cos_w * sim as f64;
                weights[b_idx] += cos_w;
            }
        }
    }

    // Track 12 dense directional nearest-neighbor angular error across all 512 patches.
    let mut ang_errors = Vec::with_capacity(n);
    for i in 0..n {
        let q = &unw_normed[i * d..(i + 1) * d];
        let mut best_j = i;
        let mut best_sim = f32::NEG_INFINITY;
        for j in 0..n {
            let k = &orig_normed[j * d..(j + 1) * d];
            let sim: f32 = q.iter().zip(k).map(|(x, y)| x * y).sum();
            if sim > best_sim {
                best_sim = sim;
                best_j = j;
            }
        }
        let ra = rays[i];
        let rb = rays[best_j];
        let dot_ray = (ra[0] * rb[0] + ra[1] * rb[1] + ra[2] * rb[2]).clamp(-1.0, 1.0);
        ang_errors.push(dot_ray.acos().to_degrees());
    }
    ang_errors.sort_by(|a, b| a.total_cmp(b));
    let median_err = ang_errors[n / 2];
    let p90_err = ang_errors[(n * 9) / 10];
    let mean_err = ang_errors.iter().sum::<f64>() / n as f64;

    let report = EquivarianceReport {
        yaw_deg,
        pitch_deg,
        roll_deg,
        overall_cosine: sums[0] / weights[0].max(1e-9),
        lat_0_30_cosine: sums[1] / weights[1].max(1e-9),
        lat_30_60_cosine: sums[2] / weights[2].max(1e-9),
        lat_60_90_cosine: sums[3] / weights[3].max(1e-9),
        median_angular_error_deg: median_err,
        mean_angular_error_deg: mean_err,
        p90_angular_error_deg: p90_err,
    };

    let err_full = upsample_f32_erp(&cos_grid, w, h, 512, 256);
    let residual_rgb = colormap_scalar_erp(&err_full, 512, 256);
    (report, residual_rgb)
}

/// Track 13: 90° FoV horizontal slice query matched across circularly shifted 360° gallery.
pub fn evaluate_heading_recovery(
    patch_hwc: &[f32],
    h: usize,
    w: usize,
    d: usize,
    query_col: usize,
) -> (HeadingRecoveryReport, Vec<u8>) {
    let fov_cols = (w / 4).max(1); // 90° out of 360° = 8 columns on 16x32
    let true_col = query_col % w;
    let slice_norm = |start_col: usize| -> Vec<f32> {
        let mut out = Vec::with_capacity(h * fov_cols * d);
        for r in 0..h {
            for dc in 0..fov_cols {
                let c = (start_col + dc) % w;
                let row = &patch_hwc[(r * w + c) * d..(r * w + c + 1) * d];
                let n = l2_norm(row).max(1e-12);
                out.extend(row.iter().map(|v| v / n));
            }
        }
        out
    };
    let query = slice_norm(true_col);
    let mut curve = Vec::with_capacity(w);
    let mut best_col = 0usize;
    let mut best_sim = f32::NEG_INFINITY;
    for shift in 0..w {
        let cand = slice_norm(shift);
        let sim: f32 =
            query.iter().zip(&cand).map(|(a, b)| a * b).sum::<f32>() / (h * fov_cols) as f32;
        curve.push(sim);
        if sim > best_sim {
            best_sim = sim;
            best_col = shift;
        }
    }
    let true_deg = (true_col as f64 / w as f64) * 360.0 - 180.0;
    let pred_deg = (best_col as f64 / w as f64) * 360.0 - 180.0;
    let mut diff = (pred_deg - true_deg).abs();
    if diff > 180.0 {
        diff = 360.0 - diff;
    }

    // Visualize heading confidence horizontally across the ERP.
    let mut grid = vec![0.0f32; h * w];
    for r in 0..h {
        for c in 0..w {
            grid[r * w + c] = curve[c];
        }
    }
    let full = upsample_f32_erp(&grid, w, h, 512, 256);
    let vis_rgb = colormap_cosine_erp(&full);

    (
        HeadingRecoveryReport {
            query_true_heading_deg: true_deg,
            predicted_heading_deg: pred_deg,
            angular_error_deg: diff,
            peak_cosine: best_sim as f64,
            similarity_curve_32: curve,
        },
        vis_rgb,
    )
}

/// Computes an L2-normalized global descriptor combining CLS + mean patch embedding for Track 14.
pub fn global_descriptor(cls_token: &[f32], patch_hwc: &[f32], d: usize) -> Vec<f32> {
    let n = patch_hwc.len() / d.max(1);
    let mut out = vec![0.0f32; d];
    for c in 0..d {
        let mut mean_p = 0.0f32;
        for i in 0..n {
            mean_p += patch_hwc[i * d + c];
        }
        if n > 0 {
            mean_p /= n as f32;
        }
        out[c] = 0.5 * (cls_token[c] + mean_p);
    }
    let norm = l2_norm(&out).max(1e-12);
    for v in &mut out {
        *v /= norm;
    }
    out
}

/// Track 14: Top-K cosine retrieval across a room gallery.
pub fn rank_room_retrieval(
    query_desc: &[f32],
    gallery: &[(String, Vec<f32>)],
    top_k: usize,
) -> Vec<RetrievalMatch> {
    let qn = l2_norm(query_desc).max(1e-12);
    let mut scored: Vec<RetrievalMatch> = gallery
        .iter()
        .filter(|(_, v)| v.len() == query_desc.len())
        .map(|(label, v)| {
            let vn = l2_norm(v).max(1e-12);
            let dot: f32 = query_desc.iter().zip(v).map(|(a, b)| a * b).sum();
            RetrievalMatch {
                label: label.clone(),
                cosine_similarity: (dot / (qn * vn)).clamp(-1.0, 1.0),
            }
        })
        .collect();
    scored.sort_by(|a, b| b.cosine_similarity.total_cmp(&a.cosine_similarity));
    scored.truncate(top_k);
    scored
}

// ── Tier B: Restoration Decoder (Circular Horizontal Padding, PanoEnhance-10K) ──

/// Circular-horizontal-padded 3x3 convolution on `[C_in, H, W]` -> `[C_out, H, W]`.
/// Longitudes wrap periodically (`(x + dx) mod W`) while latitudes clamp at poles.
#[allow(clippy::too_many_arguments)]
pub fn conv3x3_circular_x(
    input: &[f32],
    c_in: usize,
    h: usize,
    w: usize,
    weight: &[f32], // [C_out, C_in, 3, 3]
    bias: &[f32],   // [C_out]
    c_out: usize,
    gelu: bool,
) -> Vec<f32> {
    let mut out = vec![0.0f32; c_out * h * w];
    let hw = h * w;
    for oc in 0..c_out {
        let b = bias.get(oc).copied().unwrap_or(0.0);
        for y in 0..h {
            for x in 0..w {
                let mut acc = b;
                for ic in 0..c_in {
                    let w_base = (oc * c_in + ic) * 9;
                    let in_plane = ic * hw;
                    for ky in 0..3isize {
                        let sy = (y as isize + ky - 1).clamp(0, h as isize - 1) as usize;
                        let row_off = in_plane + sy * w;
                        for kx in 0..3isize {
                            let sx = (x as isize + kx - 1).rem_euclid(w as isize) as usize;
                            let kw = weight[w_base + (ky as usize) * 3 + kx as usize];
                            acc += input[row_off + sx] * kw;
                        }
                    }
                }
                if gelu {
                    acc = gelu_f32(acc);
                }
                out[oc * hw + y * w + x] = acc;
            }
        }
    }
    out
}

fn run_restoration_decoder(
    rgb_256x512: &[u8],
    taps_chw: &[f32], // [4, D, 16, 32]
    d: usize,
    _task: DownstreamTask,
    head_path: Option<&Path>,
) -> Result<(Vec<u8>, HeadStatus)> {
    let in_ch = 4 * d;
    ensure!(
        taps_chw.len() == in_ch * 512,
        "expected 4-layer tap tensor [4, D, 16, 32]"
    );

    if let Some(path) = head_path {
        let file = std::fs::File::open(path)
            .with_context(|| format!("open restoration head {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        let st = SafeTensors::deserialize(&mmap)?;

        let tap_w = read_tensor_f32(&st, "tap_proj.weight")?;
        let tap_b = read_tensor_f32(&st, "tap_proj.bias")?;
        let c_mid = tap_b.len();
        ensure!(
            c_mid > 0 && tap_w.len() == c_mid * in_ch,
            "tap_proj.weight shape mismatch (expected [{c_mid}, {in_ch}])"
        );
        let conv1_w = read_tensor_f32(&st, "conv1.weight")?;
        let conv1_b = read_tensor_f32(&st, "conv1.bias")?;
        let conv2_w = read_tensor_f32(&st, "conv2.weight")?;
        let conv2_b = read_tensor_f32(&st, "conv2.bias")?;
        let out_w = read_tensor_f32(&st, "out_conv.weight")?;
        let out_b = read_tensor_f32(&st, "out_conv.bias")?;
        ensure!(out_b.len() == 3, "out_conv.bias must have 3 RGB channels");

        // 1x1 fusion over [4*D, 16, 32] -> [c_mid, 16, 32]
        let mut f0 = vec![0.0f32; c_mid * 512];
        for oc in 0..c_mid {
            let b = tap_b[oc];
            for p in 0..512 {
                let mut acc = b;
                for ic in 0..in_ch {
                    acc += taps_chw[ic * 512 + p] * tap_w[oc * in_ch + ic];
                }
                f0[oc * 512 + p] = gelu_f32(acc);
            }
        }
        // Circular-horizontal-padded Conv blocks + progressive upsampling 16x32 -> 32x64 -> 64x128 -> 256x512
        let f1 = conv3x3_circular_x(&f0, c_mid, 16, 32, &conv1_w, &conv1_b, conv1_b.len(), true);
        let up1 = upsample_chw_erp(&f1, conv1_b.len(), 16, 32, 32, 64);
        let f2 = conv3x3_circular_x(
            &up1,
            conv1_b.len(),
            32,
            64,
            &conv2_w,
            &conv2_b,
            conv2_b.len(),
            true,
        );
        let up2 = upsample_chw_erp(&f2, conv2_b.len(), 32, 64, 64, 128);
        let delta_64 = conv3x3_circular_x(&up2, conv2_b.len(), 64, 128, &out_w, &out_b, 3, false);
        let delta_full = upsample_chw_erp(&delta_64, 3, 64, 128, 256, 512);

        let hw = 256 * 512;
        let mut restored = vec![0u8; hw * 3];
        for i in 0..hw {
            for c in 0..3 {
                let base = rgb_256x512[i * 3 + c] as f32 / 255.0;
                let v = (base + delta_full[c * hw + i]).clamp(0.0, 1.0);
                restored[i * 3 + c] = (v * 255.0).round() as u8;
            }
        }
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        return Ok((restored, HeadStatus::Trained(name)));
    }

    // Honest Untrained / Feature Preview mode: runs the exact circular-padded architecture with
    // gentle zero-centered preview weights modulated by 4-layer feature energy so residual & metrics work
    // end-to-end without making false trained-restoration claims.
    let c_mid = 8usize;
    let mut f0 = vec![0.0f32; c_mid * 512];
    for oc in 0..c_mid {
        for p in 0..512 {
            let mut acc = 0.0f32;
            let stride = (in_ch / c_mid).max(1);
            let start = oc * stride;
            let end = (start + stride).min(in_ch);
            for ic in start..end {
                acc += taps_chw[ic * 512 + p];
            }
            f0[oc * 512 + p] = (acc / (end - start).max(1) as f32).tanh();
        }
    }
    let mut w_smooth = vec![0.0f32; 3 * c_mid * 9];
    for oc in 0..3 {
        for ic in 0..c_mid {
            let sign = if (oc + ic) % 2 == 0 { 1.0 } else { -1.0 };
            for k in 0..9 {
                w_smooth[(oc * c_mid + ic) * 9 + k] = sign * 0.0025;
            }
        }
    }
    let delta_16 = conv3x3_circular_x(&f0, c_mid, 16, 32, &w_smooth, &[0.0; 3], 3, false);
    let delta_full = upsample_chw_erp(&delta_16, 3, 16, 32, 256, 512);

    let hw = 256 * 512;
    let mut preview = vec![0u8; hw * 3];
    for i in 0..hw {
        for c in 0..3 {
            let base = rgb_256x512[i * 3 + c] as f32 / 255.0;
            let v = (base + delta_full[c * hw + i]).clamp(0.0, 1.0);
            preview[i * 3 + c] = (v * 255.0).round() as u8;
        }
    }
    Ok((preview, HeadStatus::UntrainedFeaturePreview))
}

// ── Tier B: Dense Perception & Scene Linear/Conv Heads ──────────────────────

fn run_depth_head(
    patch_hwc: &[f32],
    h: usize,
    w: usize,
    d: usize,
    head_path: Option<&Path>,
) -> Result<(Vec<f32>, HeadStatus, String)> {
    let n = h * w;
    if let Some(path) = head_path {
        let (weight, bias, unit) = load_linear_head(path, 1, d, "relative")?;
        let mut out = vec![0.0f32; n];
        for i in 0..n {
            let row = &patch_hwc[i * d..(i + 1) * d];
            let raw: f32 = bias[0] + row.iter().zip(&weight).map(|(a, b)| a * b).sum::<f32>();
            out[i] = softplus(raw).max(1e-3);
        }
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        return Ok((out, HeadStatus::Trained(name), unit));
    }

    // Feature-preview relative depth proxy from L2 feature magnitude + vertical horizon prior
    let mut out = vec![0.0f32; n];
    for r in 0..h {
        let lat_prior = ((r as f32 + 0.5) / h as f32 - 0.5).abs() * 2.0;
        for c in 0..w {
            let i = r * w + c;
            let row = &patch_hwc[i * d..(i + 1) * d];
            let mag = (l2_norm(row) / (d as f32).sqrt()).clamp(0.05, 5.0);
            out[i] = (0.5 + mag + 0.6 * (1.0 - lat_prior)).max(0.05);
        }
    }
    Ok((out, HeadStatus::UntrainedFeaturePreview, "relative".into()))
}

fn run_normal_head(
    patch_hwc: &[f32],
    h: usize,
    w: usize,
    d: usize,
    head_path: Option<&Path>,
) -> Result<(Vec<f32>, HeadStatus)> {
    let n = h * w;
    if let Some(path) = head_path {
        let (weight, bias, _) = load_linear_head(path, 3, d, "unit")?;
        let mut out = vec![0.0f32; n * 3];
        for i in 0..n {
            let row = &patch_hwc[i * d..(i + 1) * d];
            let mut v = [0.0f32; 3];
            for o in 0..3 {
                v[o] = bias[o]
                    + row
                        .iter()
                        .zip(&weight[o * d..(o + 1) * d])
                        .map(|(a, b)| a * b)
                        .sum::<f32>();
            }
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
            out[i * 3] = v[0] / len;
            out[i * 3 + 1] = v[1] / len;
            out[i * 3 + 2] = v[2] / len;
        }
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        return Ok((out, HeadStatus::Trained(name)));
    }

    // Untrained feature preview: project 3 orthogonal feature groups to unit normals.
    let mut out = vec![0.0f32; n * 3];
    let chunk = (d / 3).max(1);
    for i in 0..n {
        let row = &patch_hwc[i * d..(i + 1) * d];
        let mut v = [0.0f32; 3];
        for (o, slot) in v.iter_mut().enumerate() {
            let s = o * chunk;
            let e = ((o + 1) * chunk).min(d);
            *slot = row[s..e].iter().sum::<f32>() / (e - s).max(1) as f32;
        }
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
        out[i * 3] = v[0] / len;
        out[i * 3 + 1] = v[1] / len;
        out[i * 3 + 2] = v[2] / len;
    }
    Ok((out, HeadStatus::UntrainedFeaturePreview))
}

fn run_semantic_head(
    patch_hwc: &[f32],
    h: usize,
    w: usize,
    d: usize,
    head_path: Option<&Path>,
) -> Result<(Vec<u8>, Vec<String>, HeadStatus)> {
    let n = h * w;
    if let Some(path) = head_path {
        let file = std::fs::File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let st = SafeTensors::deserialize(&mmap)?;
        let weight = read_tensor_f32(&st, "head.weight")?;
        let bias = read_tensor_f32(&st, "head.bias")?;
        let num_classes = bias.len().clamp(1, 255);
        ensure!(
            weight.len() == num_classes * d,
            "semantic head.weight shape mismatch"
        );
        let mut labels = load_sidecar_labels(path, num_classes);
        if labels.is_empty() {
            labels = (0..num_classes).map(|i| format!("class_{i}")).collect();
        }
        let mut out = vec![0u8; n];
        for i in 0..n {
            let row = &patch_hwc[i * d..(i + 1) * d];
            let mut best_c = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for c in 0..num_classes {
                let v: f32 = bias[c]
                    + row
                        .iter()
                        .zip(&weight[c * d..(c + 1) * d])
                        .map(|(a, b)| a * b)
                        .sum::<f32>();
                if v > best_v {
                    best_v = v;
                    best_c = c;
                }
            }
            out[i] = best_c as u8;
        }
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        return Ok((out, labels, HeadStatus::Trained(name)));
    }

    // Untrained feature preview: deterministic 12-cluster feature argmax preview.
    let num_classes = DEFAULT_SEMANTIC_CLASSES.len();
    let stride = (d / num_classes).max(1);
    let mut out = vec![0u8; n];
    for i in 0..n {
        let row = &patch_hwc[i * d..(i + 1) * d];
        let mut best_c = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for c in 0..num_classes {
            let s = c * stride;
            let e = ((c + 1) * stride).min(d);
            let mean = row[s..e].iter().sum::<f32>() / (e - s).max(1) as f32;
            if mean > best_v {
                best_v = mean;
                best_c = c;
            }
        }
        out[i] = best_c as u8;
    }
    let names = DEFAULT_SEMANTIC_CLASSES
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    Ok((out, names, HeadStatus::UntrainedFeaturePreview))
}

fn run_scene_head(
    cls_token: &[f32],
    d: usize,
    head_path: Option<&Path>,
) -> Result<(Vec<(String, f32)>, HeadStatus)> {
    if let Some(path) = head_path {
        let file = std::fs::File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let st = SafeTensors::deserialize(&mmap)?;
        let weight = read_tensor_f32(&st, "head.weight")?;
        let bias = read_tensor_f32(&st, "head.bias")?;
        let num_classes = bias.len().max(1);
        ensure!(
            weight.len() == num_classes * d,
            "scene head.weight shape mismatch"
        );
        let labels = {
            let mut l = load_sidecar_labels(path, num_classes);
            if l.is_empty() {
                l = (0..num_classes).map(|i| format!("scene_{i}")).collect();
            }
            l
        };
        let logits: Vec<f32> = (0..num_classes)
            .map(|c| {
                bias[c]
                    + cls_token
                        .iter()
                        .zip(&weight[c * d..(c + 1) * d])
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
            })
            .collect();
        let probs = softmax(&logits);
        let mut ranked: Vec<(String, f32)> = labels.into_iter().zip(probs).collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        ranked.truncate(5);
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        return Ok((ranked, HeadStatus::Trained(name)));
    }

    let num_classes = DEFAULT_SCENE_CLASSES.len();
    let stride = (d / num_classes).max(1);
    let logits: Vec<f32> = (0..num_classes)
        .map(|c| {
            let s = c * stride;
            let e = ((c + 1) * stride).min(d);
            cls_token[s..e].iter().sum::<f32>() / (e - s).max(1) as f32
        })
        .collect();
    let probs = softmax(&logits);
    let mut ranked: Vec<(String, f32)> = DEFAULT_SCENE_CLASSES
        .iter()
        .map(|s| (*s).to_string())
        .zip(probs)
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.truncate(5);
    Ok((ranked, HeadStatus::UntrainedFeaturePreview))
}

/// Track 11: Polar-band (`|lat| >= 60°`) semantic mIoU between original and rotated-unwarped predictions.
pub fn compute_polar_miou(a: &[u8], b: &[u8], h: usize, w: usize, num_classes: usize) -> f64 {
    let mut inter = vec![0usize; num_classes];
    let mut union = vec![0usize; num_classes];
    for r in 0..h {
        let lat_abs = ((0.5 - (r as f64 + 0.5) / h as f64).abs()) * 180.0;
        if lat_abs < 60.0 {
            continue;
        }
        for c in 0..w {
            let i = r * w + c;
            let ca = a[i] as usize;
            let cb = b[i] as usize;
            if ca < num_classes && cb < num_classes {
                if ca == cb {
                    inter[ca] += 1;
                    union[ca] += 1;
                } else {
                    union[ca] += 1;
                    union[cb] += 1;
                }
            }
        }
    }
    let mut sum = 0.0;
    let mut active = 0usize;
    for c in 0..num_classes {
        if union[c] > 0 {
            sum += inter[c] as f64 / union[c] as f64;
            active += 1;
        }
    }
    if active == 0 {
        1.0
    } else {
        sum / active as f64
    }
}

// ── Shared helpers & colormaps ──────────────────────────────────────────────

fn read_tensor_f32(st: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>> {
    let tv = st
        .tensor(name)
        .with_context(|| format!("missing tensor '{name}' in head safetensors"))?;
    match tv.dtype() {
        Dtype::F32 => Ok(tv
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()),
        Dtype::F16 => Ok(tv
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::f16::from_le_bytes(*c).to_f32())
            .collect()),
        Dtype::BF16 => Ok(tv
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::bf16::from_le_bytes(*c).to_f32())
            .collect()),
        other => bail!("unsupported head tensor dtype {other:?}"),
    }
}

fn load_linear_head(
    path: &Path,
    out_dim: usize,
    in_dim: usize,
    default_unit: &str,
) -> Result<(Vec<f32>, Vec<f32>, String)> {
    let file = std::fs::File::open(path)?;
    let mmap = unsafe { Mmap::map(&file)? };
    let st = SafeTensors::deserialize(&mmap)?;
    let w = read_tensor_f32(&st, "head.weight")?;
    let b = read_tensor_f32(&st, "head.bias")?;
    ensure!(
        w.len() == out_dim * in_dim && b.len() == out_dim,
        "head linear shape mismatch: expected [{out_dim}, {in_dim}] + [{out_dim}]"
    );
    let sidecar = path.with_file_name(format!(
        "{}.head.json",
        path.file_stem().unwrap_or_default().to_string_lossy()
    ));
    let unit = if sidecar.is_file()
        && let Ok(v) = std::fs::read(&sidecar)
            .ok()
            .and_then(|raw| serde_json::from_slice::<serde_json::Value>(&raw).ok())
            .ok_or(())
    {
        v.get("unit")
            .and_then(|s| s.as_str())
            .unwrap_or(default_unit)
            .to_string()
    } else {
        default_unit.to_string()
    };
    Ok((w, b, unit))
}

fn load_sidecar_labels(path: &Path, expected: usize) -> Vec<String> {
    let sidecar = path.with_file_name(format!(
        "{}.head.json",
        path.file_stem().unwrap_or_default().to_string_lossy()
    ));
    let Ok(bytes) = std::fs::read(sidecar) else {
        return Vec::new();
    };
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return Vec::new();
    };
    v.get("labels")
        .or_else(|| v.get("classes"))
        .and_then(|a| a.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|s| s.as_str().map(str::to_owned))
                .take(expected)
                .collect()
        })
        .unwrap_or_default()
}

fn gelu_f32(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

fn softmax(xs: &[f32]) -> Vec<f32> {
    let max_v = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = xs.iter().map(|&x| (x - max_v).exp()).collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-12);
    exps.into_iter().map(|e| e / sum).collect()
}

fn l2_norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

fn normalize_f64(v: &mut [f64]) {
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
    for x in v {
        *x /= n;
    }
}

fn min_max(vals: &[f32]) -> (f32, f32) {
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    for &v in vals {
        if v.is_finite() {
            mn = mn.min(v);
            mx = mx.max(v);
        }
    }
    (mn, mx)
}

fn upsample_f32_erp(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; dw * dh];
    for y in 0..dh {
        let fy = ((y as f32 + 0.5) * (sh as f32 / dh as f32) - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f32;
        for x in 0..dw {
            let fx = (x as f32 + 0.5) * (sw as f32 / dw as f32) - 0.5;
            let x0_i = fx.floor() as isize;
            let wx = fx - x0_i as f32;
            let x0 = x0_i.rem_euclid(sw as isize) as usize;
            let x1 = (x0 + 1) % sw;
            let v0 = src[y0 * sw + x0] * (1.0 - wx) + src[y0 * sw + x1] * wx;
            let v1 = src[y1 * sw + x0] * (1.0 - wx) + src[y1 * sw + x1] * wx;
            out[y * dw + x] = v0 * (1.0 - wy) + v1 * wy;
        }
    }
    out
}

fn upsample_rgb01_erp(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; dw * dh * 3];
    for y in 0..dh {
        let fy = ((y as f32 + 0.5) * (sh as f32 / dh as f32) - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f32;
        for x in 0..dw {
            let fx = (x as f32 + 0.5) * (sw as f32 / dw as f32) - 0.5;
            let x0_i = fx.floor() as isize;
            let wx = fx - x0_i as f32;
            let x0 = x0_i.rem_euclid(sw as isize) as usize;
            let x1 = (x0 + 1) % sw;
            for c in 0..3 {
                let p00 = src[(y0 * sw + x0) * 3 + c];
                let p01 = src[(y0 * sw + x1) * 3 + c];
                let p10 = src[(y1 * sw + x0) * 3 + c];
                let p11 = src[(y1 * sw + x1) * 3 + c];
                let v0 = p00 * (1.0 - wx) + p01 * wx;
                let v1 = p10 * (1.0 - wx) + p11 * wx;
                out[(y * dw + x) * 3 + c] = v0 * (1.0 - wy) + v1 * wy;
            }
        }
    }
    out
}

fn upsample_vec3_erp(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut out = upsample_rgb01_erp(src, sw, sh, dw, dh);
    for px in out.as_chunks_mut::<3>().0 {
        let len = (px[0] * px[0] + px[1] * px[1] + px[2] * px[2])
            .sqrt()
            .max(1e-6);
        px[0] /= len;
        px[1] /= len;
        px[2] /= len;
    }
    out
}

fn upsample_chw_erp(
    src: &[f32],
    ch: usize,
    sh: usize,
    sw: usize,
    dh: usize,
    dw: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; ch * dh * dw];
    let s_hw = sh * sw;
    let d_hw = dh * dw;
    for c in 0..ch {
        let plane = upsample_f32_erp(&src[c * s_hw..(c + 1) * s_hw], sw, sh, dw, dh);
        out[c * d_hw..(c + 1) * d_hw].copy_from_slice(&plane);
    }
    out
}

fn upsample_u8_nearest(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut out = vec![0u8; dw * dh];
    for y in 0..dh {
        let sy = ((y * sh) / dh).min(sh - 1);
        for x in 0..dw {
            let sx = ((x * sw) / dw).min(sw - 1);
            out[y * dw + x] = src[sy * sw + sx];
        }
    }
    out
}

/// Turbo-like perceptual colormap for depth / residual scalar maps.
pub fn turbo_color(t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    let r = (0.1357
        + t * (4.6154 + t * (-42.6603 + t * (132.1311 + t * (-152.9424 + t * 59.2864)))))
        .clamp(0.0, 1.0);
    let g = (0.0914 + t * (2.1942 + t * (4.8430 + t * (-14.1850 + t * (4.2773 + t * 2.8296)))))
        .clamp(0.0, 1.0);
    let b = (0.1067
        + t * (12.6419 + t * (-60.5820 + t * (110.3628 + t * (-89.9031 + t * 27.3482)))))
        .clamp(0.0, 1.0);
    [
        (r * 255.0).round() as u8,
        (g * 255.0).round() as u8,
        (b * 255.0).round() as u8,
    ]
}

pub fn colormap_scalar_erp(vals: &[f32], w: usize, h: usize) -> Vec<u8> {
    let (mn, mx) = min_max(vals);
    let span = (mx - mn).max(1e-6);
    let mut rgb = Vec::with_capacity(w * h * 3);
    for &v in vals {
        rgb.extend_from_slice(&turbo_color((v - mn) / span));
    }
    rgb
}

fn colormap_cosine_erp(vals: &[f32]) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(vals.len() * 3);
    for &v in vals {
        rgb.extend_from_slice(&turbo_color(((v + 0.2) / 1.2).clamp(0.0, 1.0)));
    }
    rgb
}

pub fn normals_to_rgb(normals: &[f32]) -> Vec<u8> {
    normals
        .iter()
        .map(|&v| ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect()
}

pub fn semantic_to_rgb(classes: &[u8]) -> Vec<u8> {
    const PALETTE: [[u8; 3]; 16] = [
        [180, 120, 120],
        [80, 140, 200],
        [200, 200, 160],
        [120, 210, 230],
        [210, 140, 70],
        [160, 100, 200],
        [90, 170, 250],
        [110, 140, 90],
        [140, 140, 155],
        [70, 185, 95],
        [220, 75, 75],
        [250, 215, 70],
        [235, 110, 180],
        [90, 210, 175],
        [170, 125, 85],
        [210, 210, 225],
    ];
    let mut rgb = Vec::with_capacity(classes.len() * 3);
    for &c in classes {
        rgb.extend_from_slice(&PALETTE[c as usize % PALETTE.len()]);
    }
    rgb
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circular_conv_wraps_seam_across_longitude() {
        let h = 4usize;
        let w = 8usize;
        let mut inp = vec![0.0f32; h * w];
        inp[0] = 1.0; // pixel at x=0, y=0
        let mut wt = vec![0.0f32; 9];
        wt[5] = 1.0; // kernel offset dx=+1, dy=0 (reads x+1)
        let out = conv3x3_circular_x(&inp, 1, h, w, &wt, &[0.0], 1, false);
        // Output at x = w - 1 should read wrapped x = 0!
        assert!((out[w - 1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn heading_recovery_finds_exact_zero_error_on_distinct_columns() {
        let (h, w, d) = (16usize, 32usize, 16usize);
        let mut feat = vec![0.0f32; h * w * d];
        for r in 0..h {
            for c in 0..w {
                let ang = (c as f32 / w as f32) * std::f32::consts::TAU;
                for k in 0..d {
                    feat[(r * w + c) * d + k] = (ang * (k as f32 + 1.0)).cos();
                }
            }
        }
        let (rep, _) = evaluate_heading_recovery(&feat, h, w, d, 11);
        assert!(rep.angular_error_deg < 1e-6);
        assert!(rep.peak_cosine > 0.9999);
    }

    #[test]
    fn equivariance_identical_features_score_one_and_zero_deg() {
        let (h, w, d) = (16usize, 32usize, 16usize);
        let mut feat = vec![0.0f32; h * w * d];
        for r in 0..h {
            for c in 0..w {
                let idx = r * w + c;
                for k in 0..d {
                    feat[idx * d + k] = ((idx * 13 + k * 7) as f32).sin();
                }
            }
        }
        let (rep, vis) = evaluate_equivariance(&feat, &feat, h, w, d, 0.0, 0.0, 0.0);
        assert!((rep.overall_cosine - 1.0).abs() < 1e-5);
        assert!(rep.median_angular_error_deg < 1e-5);
        assert_eq!(vis.len(), 512 * 256 * 3);
    }
}
