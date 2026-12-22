//! Three-vendor dual-fisheye calibration extraction, RIMV MEI normalization,
//! stabilization quaternion helpers, and 102(+12)-float Direct Stitch packing.
//!
//! Reference algorithms follow `openrime/RimeCut` (`convert.rs`, `calibration.ts`,
//! `panorama-direct-shader.ts`) and keep strict separation from proprietary container parsers.

use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use telemetry_parser::tags_impl::{GroupId, GroupedTagMap, TagDescription, TagId, TagValue};

use crate::telemetry_abi::{self, ExtensionTelemetry, QuaternionSample};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LensProjectionModel {
    Equidistant,
    Mei,
    DoubleSphere,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PerLensCalibration {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub xi: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f64>,
    #[serde(default)]
    pub radial_distortion: Vec<f64>,
    #[serde(default)]
    pub tangential_distortion: Vec<f64>,
    pub calib_width: u32,
    pub calib_height: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InsvOmniLens {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crop_size: Option<[f64; 2]>,
    pub focal: [f64; 2],
    pub center: [f64; 2],
    pub angles_deg: [f64; 3],
    pub xi: f64,
    pub distortion: [f64; 13],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DualLensCalibration {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub insv_omni_v6: Option<[InsvOmniLens; 2]>,
    pub projection_model: LensProjectionModel,
    pub primary: PerLensCalibration,
    pub secondary: PerLensCalibration,
    pub secondary_to_primary_q: [f64; 4],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_world_to_camera_q: Option<[f64; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secondary_world_to_camera_q: Option<[f64; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coordinate_fingerprint_static: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_world_to_camera_t: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secondary_world_to_camera_t: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_basis: Option<[f64; 4]>,
}

/// Source format / vendor detected for a panoramic input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SourceKind {
    Insta360Insv,
    DjiOsv,
    OpenRimeRimv,
    OpenRimeLrp,
    EquirectangularMedia,
    JepaRun,
}

impl SourceKind {
    pub fn from_path(path: &Path) -> Self {
        if path.is_dir() && path.join("manifest.json").is_file() {
            return Self::JepaRun;
        }
        match path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            Some("insv") => Self::Insta360Insv,
            Some("osv") => Self::DjiOsv,
            Some("rimv") => Self::OpenRimeRimv,
            Some("lrp") => Self::OpenRimeLrp,
            _ => Self::EquirectangularMedia,
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Insta360Insv => "INSV",
            Self::DjiOsv => "OSV",
            Self::OpenRimeRimv => "RIMV",
            Self::OpenRimeLrp => "LRP",
            Self::EquirectangularMedia => "RGB-ERP",
            Self::JepaRun => "JEPA-Run",
        }
    }
}

/// Provenance of the active calibration so UI badges remain transparent.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CalibrationOrigin {
    ExplicitJson(String),
    SidecarJson(String),
    NativeExtension(String),
    EmbeddedProfile(String),
    TelemetryParser(String),
    DevicePreset(String),
    EquirectangularAuto,
}

/// Resolved calibration + optional attitude/stabilization tracks for a media source.
#[derive(Clone, Debug)]
pub struct ResolvedCalibration {
    pub source_kind: SourceKind,
    pub origin: CalibrationOrigin,
    pub direct: DirectCalibration,
    pub dual_lens: Option<DualLensCalibration>,
    pub diagnostic: Option<String>,
    pub current_orientations: Vec<QuaternionSample>,
    pub stabilization_targets: Vec<QuaternionSample>,
    pub dji_attitudes: Vec<QuaternionSample>,
    pub frame_readout_time_ms: Option<f64>,
    pub is_side_by_side_single_track: bool,
}

impl ResolvedCalibration {
    /// Human-readable toolbar badge (e.g. `RIMV · Mei(Ext)`, `OSV · Equidistant`, `INSV · OmniV6`).
    pub fn badge(&self) -> String {
        let model = match &self.direct {
            DirectCalibration::Equirectangular => "ERP".to_string(),
            DirectCalibration::Fisheye {
                model,
                omni_v6: Some(_),
                ..
            } => {
                let _ = model;
                "OmniV6".to_string()
            }
            DirectCalibration::Fisheye { model, .. } => match model {
                LensProjectionModel::Equidistant => "Equidistant".to_string(),
                LensProjectionModel::Mei => "Mei".to_string(),
                LensProjectionModel::DoubleSphere => "DoubleSphere".to_string(),
            },
            DirectCalibration::DoubleSphere(_) => "DoubleSphere".to_string(),
        };
        let suffix = match &self.origin {
            CalibrationOrigin::NativeExtension(_) => "(Ext)",
            CalibrationOrigin::ExplicitJson(_) => "(JSON)",
            CalibrationOrigin::SidecarJson(_) => "(Sidecar)",
            CalibrationOrigin::EmbeddedProfile(_) => "(Profile)",
            CalibrationOrigin::DevicePreset(_) => "(Preset)",
            CalibrationOrigin::TelemetryParser(_) | CalibrationOrigin::EquirectangularAuto => "",
        };
        if matches!(
            self.source_kind,
            SourceKind::EquirectangularMedia | SourceKind::JepaRun
        ) && matches!(self.direct, DirectCalibration::Equirectangular)
        {
            return self.source_kind.short_label().to_string();
        }
        format!("{} · {model}{suffix}", self.source_kind.short_label())
    }

    /// Computes stabilization correction quaternion `[w, x, y, z]` at `pts_us` when available.
    ///
    /// - For RIMV (`CurQ` + `TarQ`): `inv(TarQ) * CurQ`.
    /// - For DJI attitude quaternions: normalized interpolated attitude relative to first frame.
    pub fn stabilization_quat_at(&self, pts_us: i64) -> Option<[f64; 4]> {
        if !self.current_orientations.is_empty() && !self.stabilization_targets.is_empty() {
            let cur = sample_quat_slerp(&self.current_orientations, pts_us)?;
            let tar = sample_quat_slerp(&self.stabilization_targets, pts_us)?;
            return Some(rimv_stabilization_correction(cur, tar));
        }
        if let Some(first) = self.dji_attitudes.first() {
            let cur = sample_quat_slerp(&self.dji_attitudes, pts_us)?;
            let q0 = quat_normalize(first.wxyz());
            return Some(quat_normalize(quat_mul(quat_conj(q0), cur)));
        }
        None
    }
}

#[derive(Clone, Debug)]
pub struct FisheyeIntrinsics {
    pub focal_norm: f64,
    pub cx: f64,
    pub cy: f64,
    pub k1: f64,
    pub k2: f64,
    pub k3: f64,
    pub k4: f64,
    pub k5: f64,
    pub p1: f64,
    pub p2: f64,
    pub circle_radius: f64,
    pub xi: f64,
}

#[derive(Clone, Debug)]
pub struct DualFisheyeCalibration {
    pub projection_model: LensProjectionModel,
    pub front: FisheyeIntrinsics,
    pub rear: FisheyeIntrinsics,
    pub rear_rotation: [f64; 4],
}

#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum DirectCalibration {
    Equirectangular,
    Fisheye {
        model: LensProjectionModel,
        fisheye: DualFisheyeCalibration,
        source: Option<DualLensCalibration>,
        omni_v6: Option<[InsvOmniLens; 2]>,
    },
    DoubleSphere(DualLensCalibration),
}

impl DirectCalibration {
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Equirectangular => "equirectangular",
            Self::Fisheye {
                omni_v6: Some(_), ..
            } => "omni-radtan-pro",
            Self::Fisheye {
                model: LensProjectionModel::Mei,
                ..
            } => "mei",
            Self::Fisheye { .. } => "equidistant",
            Self::DoubleSphere(_) => "double-sphere",
        }
    }

    /// View adapter matching `openrime/RimeCut` `getPanoramaViewAdapter`.
    pub fn view_adapter(&self) -> crate::camera::PanoramaAdapter {
        match self {
            Self::Equirectangular => crate::camera::PanoramaAdapter::equirectangular(),
            Self::DoubleSphere(_) => crate::camera::PanoramaAdapter::double_sphere(),
            Self::Fisheye { .. } => crate::camera::PanoramaAdapter::fisheye(),
        }
    }

    /// Packs the 102-float Direct Stitch calibration storage buffer (+ 12-float `OmniRadtanPro`
    /// tail when `omni_v6` is present, setting `calibration[0] = 6.0`).
    pub fn pack_direct_storage(&self, seam_width_override: Option<f32>) -> Result<Vec<f32>> {
        let mut lens_model = 0.0f32;
        let seam_width = seam_width_override.unwrap_or(0.07).clamp(0.001, 0.5);
        let mut primary_crop = 0.0f32;
        let mut secondary_crop = 0.0f32;
        let mut primary_lens = [0.0f32; 17];
        let mut secondary_lens = [0.0f32; 17];
        let mut primary_camera = IDENTITY_MAT3_COL;
        let mut secondary_camera = IDENTITY_MAT3_COL;
        let adapter = self.view_adapter();
        let pre_view = mat3_row_to_col_f32(
            &adapter
                .pre_view
                .unwrap_or([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
        );
        let mut mid_stab = IDENTITY_MAT3_COL;
        let mut post_stab = IDENTITY_MAT3_COL;
        let mid_unstab = IDENTITY_MAT3_COL;
        let mut post_unstab = IDENTITY_MAT3_COL;
        let pan_direction = adapter.pan_direction as f32;
        let mut omni_tail: Option<[f32; 12]> = None;

        match self {
            Self::Equirectangular => {}
            Self::Fisheye {
                model,
                fisheye,
                source,
                omni_v6,
            } => {
                if let Some([eye0, eye1]) = omni_v6 {
                    lens_model = 6.0;
                    primary_lens = pack_omni_v6_lens(eye0, 102.0);
                    secondary_lens = pack_omni_v6_lens(eye1, 108.0);
                    primary_crop = (fisheye.front.circle_radius * 0.5) as f32;
                    secondary_crop = (fisheye.rear.circle_radius * 0.5) as f32;
                    let q_rel = euler_pair_to_quaternion(
                        eye0.angles_deg[0],
                        eye0.angles_deg[1],
                        eye0.angles_deg[2],
                        eye1.angles_deg[0],
                        eye1.angles_deg[1],
                        eye1.angles_deg[2],
                    );
                    secondary_camera = mat3_mul_col(&REAR_FLIP_COL, &quat_to_mat3_col(q_rel));
                    post_stab =
                        mat3_mul_col(&RX_POS_90_COL, &mat3_mul_col(&FLIP_X_COL, &RX_NEG_90_COL));
                    post_unstab = post_stab;
                    let mut tail = [0.0f32; 12];
                    for i in 0..6 {
                        tail[i] = eye0.distortion[7 + i] as f32;
                        tail[6 + i] = eye1.distortion[7 + i] as f32;
                    }
                    omni_tail = Some(tail);
                } else {
                    lens_model = if *model == LensProjectionModel::Mei {
                        3.0
                    } else {
                        1.0
                    };
                    if let Some(src) = source {
                        primary_lens = pack_pixel_lens(&src.primary);
                        secondary_lens = pack_pixel_lens(&src.secondary);
                    } else {
                        primary_lens = pack_normalized_lens(&fisheye.front);
                        secondary_lens = pack_normalized_lens(&fisheye.rear);
                    }
                    primary_crop = (fisheye.front.circle_radius * 0.5) as f32;
                    secondary_crop = (fisheye.rear.circle_radius * 0.5) as f32;
                    secondary_camera =
                        mat3_mul_col(&REAR_FLIP_COL, &quat_to_mat3_col(fisheye.rear_rotation));
                    // If RIMV MEI normalized absolute poses exist, apply them directly.
                    if let Some(src) = source
                        && src.target_basis.is_some()
                        && let (Some(q0), Some(q1)) = (
                            src.primary_world_to_camera_q,
                            src.secondary_world_to_camera_q,
                        )
                    {
                        primary_camera = quat_to_mat3_col(q0);
                        secondary_camera = quat_to_mat3_col(q1);
                    }
                    post_stab =
                        mat3_mul_col(&RX_POS_90_COL, &mat3_mul_col(&FLIP_X_COL, &RX_NEG_90_COL));
                    post_unstab = post_stab;
                }
            }
            Self::DoubleSphere(dlc) => {
                lens_model = 2.0;
                primary_lens = pack_pixel_lens(&dlc.primary);
                secondary_lens = pack_pixel_lens(&dlc.secondary);
                let (Some(q0), Some(q1)) = (
                    dlc.primary_world_to_camera_q,
                    dlc.secondary_world_to_camera_q,
                ) else {
                    bail!(
                        "Double Sphere extrinsics are incomplete (missing world-to-camera quaternions)"
                    );
                };
                primary_camera = quat_to_mat3_col(q0);
                secondary_camera = quat_to_mat3_col(q1);
                mid_stab = FLIP_X_COL;
                post_stab =
                    mat3_mul_col(&RX_POS_90_COL, &mat3_mul_col(&FLIP_X_COL, &RX_NEG_90_COL));
                post_unstab = R4_COL;
            }
        }

        let mut packed = Vec::with_capacity(if omni_tail.is_some() { 114 } else { 102 });
        packed.extend_from_slice(&[lens_model, seam_width, primary_crop, secondary_crop]);
        packed.extend_from_slice(&primary_lens);
        packed.extend_from_slice(&secondary_lens);
        packed.extend_from_slice(&primary_camera);
        packed.extend_from_slice(&secondary_camera);
        packed.extend_from_slice(&pre_view);
        packed.extend_from_slice(&mid_stab);
        packed.extend_from_slice(&post_stab);
        packed.extend_from_slice(&mid_unstab);
        packed.extend_from_slice(&post_unstab);
        packed.push(pan_direction);
        debug_assert_eq!(packed.len(), 102);
        if let Some(tail) = omni_tail {
            packed.extend_from_slice(&tail);
        }
        Ok(packed)
    }
}

/// Column-major 3x3 constants matching WGSL `mat3x3f(col0, col1, col2)`.
const IDENTITY_MAT3_COL: [f32; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
const FLIP_X_COL: [f32; 9] = [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
const REAR_FLIP_COL: [f32; 9] = [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0];
const R4_COL: [f32; 9] = [-1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0];
const RX_POS_90_COL: [f32; 9] = [1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0];
const RX_NEG_90_COL: [f32; 9] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0];

fn mat3_row_to_col_f32(m: &[f64; 9]) -> [f32; 9] {
    [
        m[0] as f32,
        m[3] as f32,
        m[6] as f32,
        m[1] as f32,
        m[4] as f32,
        m[7] as f32,
        m[2] as f32,
        m[5] as f32,
        m[8] as f32,
    ]
}

fn mat3_mul_col(a: &[f32; 9], b: &[f32; 9]) -> [f32; 9] {
    let mut out = [0.0f32; 9];
    for col in 0..3 {
        for row in 0..3 {
            out[col * 3 + row] =
                a[row] * b[col * 3] + a[3 + row] * b[col * 3 + 1] + a[6 + row] * b[col * 3 + 2];
        }
    }
    out
}

fn quat_to_mat3_col(q: [f64; 4]) -> [f32; 9] {
    let [w, x, y, z] = quat_normalize(q);
    [
        (1.0 - 2.0 * (y * y + z * z)) as f32,
        (2.0 * (x * y + w * z)) as f32,
        (2.0 * (x * z - w * y)) as f32,
        (2.0 * (x * y - w * z)) as f32,
        (1.0 - 2.0 * (x * x + z * z)) as f32,
        (2.0 * (y * z + w * x)) as f32,
        (2.0 * (x * z + w * y)) as f32,
        (2.0 * (y * z - w * x)) as f32,
        (1.0 - 2.0 * (x * x + y * y)) as f32,
    ]
}

fn pack_pixel_lens(lens: &PerLensCalibration) -> [f32; 17] {
    let w = (lens.calib_width.max(1)) as f64;
    let h = (lens.calib_height.max(1)) as f64;
    let r = |i: usize| lens.radial_distortion.get(i).copied().unwrap_or(0.0) as f32;
    let t = |i: usize| lens.tangential_distortion.get(i).copied().unwrap_or(0.0) as f32;
    [
        (lens.fx / w) as f32,
        (lens.fy / h) as f32,
        (lens.cx / w) as f32,
        (lens.cy / h) as f32,
        lens.xi as f32,
        lens.alpha.unwrap_or(0.0) as f32,
        r(0),
        r(1),
        r(2),
        r(3),
        r(4),
        0.0,
        0.0,
        0.0,
        0.0,
        t(0),
        t(1),
    ]
}

fn pack_normalized_lens(lens: &FisheyeIntrinsics) -> [f32; 17] {
    [
        lens.focal_norm as f32,
        lens.focal_norm as f32,
        (0.5 + lens.cx) as f32,
        (0.5 + lens.cy) as f32,
        lens.xi as f32,
        0.0,
        lens.k1 as f32,
        lens.k2 as f32,
        lens.k3 as f32,
        lens.k4 as f32,
        lens.k5 as f32,
        0.0,
        0.0,
        0.0,
        0.0,
        lens.p1 as f32,
        lens.p2 as f32,
    ]
}

fn pack_omni_v6_lens(eye: &InsvOmniLens, tail_offset: f32) -> [f32; 17] {
    [
        eye.focal[0] as f32,
        eye.focal[1] as f32,
        eye.center[0] as f32,
        eye.center[1] as f32,
        eye.xi as f32,
        tail_offset,
        eye.distortion[0] as f32,
        eye.distortion[1] as f32,
        eye.distortion[2] as f32,
        eye.distortion[3] as f32,
        eye.distortion[4] as f32,
        0.0,
        0.0,
        0.0,
        0.0,
        eye.distortion[5] as f32,
        eye.distortion[6] as f32,
    ]
}

// ── Quaternion & rotation math ──────────────────────────────────────────────

pub fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

pub fn quat_conj(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

pub fn quat_normalize(q: [f64; 4]) -> [f64; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if !n.is_finite() || n <= 1e-12 {
        [1.0, 0.0, 0.0, 0.0]
    } else {
        [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
    }
}

/// RIMV stabilization correction: `inv(TarQ) * CurQ`.
pub fn rimv_stabilization_correction(cur_q: [f64; 4], tar_q: [f64; 4]) -> [f64; 4] {
    quat_normalize(quat_mul(
        quat_conj(quat_normalize(tar_q)),
        quat_normalize(cur_q),
    ))
}

/// Idempotent RIMV MEI calibration normalization.
///
/// When `projection_model == Mei`, both absolute `primary/secondary_world_to_camera_q`
/// exist, and `target_basis` is `None`:
/// - Left-multiplies `secondary_world_to_camera_q` by `Ry(180°)` (`[0, 0, 1, 0]`) exactly once.
/// - Computes `target_basis = Rx(180°) · conj(q0) · conj(Rx(180°))` where `Rx(180°) = [0, 1, 0, 0]`.
///
/// If `target_basis` is already populated, returns the calibration unchanged (prevents double flip).
pub fn normalize_rimv_calibration(mut cal: DualLensCalibration) -> DualLensCalibration {
    if cal.projection_model == LensProjectionModel::Mei
        && cal.target_basis.is_none()
        && let (Some(q0), Some(q1)) = (
            cal.primary_world_to_camera_q,
            cal.secondary_world_to_camera_q,
        )
    {
        let rx180 = [0.0, 1.0, 0.0, 0.0];
        let ry180 = [0.0, 0.0, 1.0, 0.0];
        cal.target_basis = Some(quat_normalize(quat_mul(
            quat_mul(rx180, quat_conj(q0)),
            quat_conj(rx180),
        )));
        cal.secondary_world_to_camera_q = Some(quat_normalize(quat_mul(ry180, q1)));
    }
    cal
}

fn sample_quat_slerp(samples: &[QuaternionSample], pts_us: i64) -> Option<[f64; 4]> {
    if samples.is_empty() {
        return None;
    }
    let idx = samples.partition_point(|s| s.timestamp_us < pts_us);
    if idx == 0 {
        return Some(quat_normalize(samples[0].wxyz()));
    }
    if idx >= samples.len() {
        return Some(quat_normalize(samples[samples.len() - 1].wxyz()));
    }
    let a = samples[idx - 1];
    let b = samples[idx];
    let span = (b.timestamp_us - a.timestamp_us) as f64;
    if span <= 0.0 {
        return Some(quat_normalize(a.wxyz()));
    }
    let t = ((pts_us - a.timestamp_us) as f64 / span).clamp(0.0, 1.0);
    let qa = quat_normalize(a.wxyz());
    let mut qb = quat_normalize(b.wxyz());
    let dot = qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3];
    if dot < 0.0 {
        qb = qb.map(|v| -v);
    }
    Some(quat_normalize([
        qa[0] + (qb[0] - qa[0]) * t,
        qa[1] + (qb[1] - qa[1]) * t,
        qa[2] + (qb[2] - qa[2]) * t,
        qa[3] + (qb[3] - qa[3]) * t,
    ]))
}

// ── Device presets & PerLensCalibration conversion ──────────────────────────

fn focal_norm_for_fov(fov_deg: f64, circle_radius: f64, k1: f64, k2: f64, k3: f64) -> f64 {
    let theta = (fov_deg * 0.5).to_radians();
    let t2 = theta * theta;
    let t4 = t2 * t2;
    let t6 = t4 * t2;
    let theta_d = theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t6);
    (circle_radius * 0.5) / theta_d
}

fn make_preset_intrinsics(fov_deg: f64, circle_radius: f64, k1: f64, k2: f64) -> FisheyeIntrinsics {
    FisheyeIntrinsics {
        focal_norm: focal_norm_for_fov(fov_deg, circle_radius, k1, k2, 0.0),
        cx: 0.0,
        cy: 0.0,
        k1,
        k2,
        k3: 0.0,
        k4: 0.0,
        k5: 0.0,
        p1: 0.0,
        p2: 0.0,
        circle_radius,
        xi: 0.0,
    }
}

pub fn preset_calibration(device: &str) -> DualFisheyeCalibration {
    match device.to_ascii_lowercase().as_str() {
        "insta360" | "insv" => DualFisheyeCalibration {
            projection_model: LensProjectionModel::Equidistant,
            front: make_preset_intrinsics(200.0, 0.97, -0.018, 0.003),
            rear: make_preset_intrinsics(200.0, 0.97, -0.018, 0.003),
            rear_rotation: [1.0, 0.0, 0.0, 0.0],
        },
        "dji" | "osv" => DualFisheyeCalibration {
            projection_model: LensProjectionModel::Equidistant,
            front: make_preset_intrinsics(200.0, 0.97, -0.02, 0.004),
            rear: make_preset_intrinsics(200.0, 0.97, -0.02, 0.004),
            rear_rotation: [1.0, 0.0, 0.0, 0.0],
        },
        _ => DualFisheyeCalibration {
            projection_model: LensProjectionModel::Equidistant,
            front: make_preset_intrinsics(200.0, 1.0, 0.0, 0.0),
            rear: make_preset_intrinsics(200.0, 1.0, 0.0, 0.0),
            rear_rotation: [1.0, 0.0, 0.0, 0.0],
        },
    }
}

pub fn per_lens_to_fisheye(
    lens: &PerLensCalibration,
    model: LensProjectionModel,
) -> FisheyeIntrinsics {
    let w = (lens.calib_width.max(1)) as f64;
    let h = (lens.calib_height.max(1)) as f64;
    let focal_norm = lens.fx / w;
    let cx = lens.cx / w - 0.5;
    let cy = lens.cy / h - 0.5;
    let k: [f64; 5] =
        std::array::from_fn(|i| lens.radial_distortion.get(i).copied().unwrap_or(0.0));
    let p1 = lens.tangential_distortion.first().copied().unwrap_or(0.0);
    let p2 = lens.tangential_distortion.get(1).copied().unwrap_or(0.0);
    let theta_max = 100.0_f64.to_radians();
    let circle_radius = if model == LensProjectionModel::Mei {
        let rho = theta_max.sin() / (theta_max.cos() + lens.xi);
        let r2 = rho * rho;
        2.0 * focal_norm
            * rho
            * (1.0
                + k[0] * r2
                + k[1] * r2.powi(2)
                + k[2] * r2.powi(3)
                + k[3] * r2.powi(4)
                + k[4] * r2.powi(5))
    } else {
        let t2 = theta_max * theta_max;
        2.0 * focal_norm
            * theta_max
            * (1.0
                + k[0] * t2
                + k[1] * t2.powi(2)
                + k[2] * t2.powi(3)
                + k[3] * t2.powi(4)
                + k[4] * t2.powi(5))
    };
    FisheyeIntrinsics {
        focal_norm,
        cx,
        cy,
        k1: k[0],
        k2: k[1],
        k3: k[2],
        k4: k[3],
        k5: k[4],
        p1,
        p2,
        circle_radius: circle_radius.clamp(0.1, 1.5),
        xi: lens.xi,
    }
}

pub fn dual_lens_to_direct(cal: DualLensCalibration) -> Result<DirectCalibration> {
    match cal.projection_model {
        LensProjectionModel::DoubleSphere => {
            ensure!(
                cal.primary_world_to_camera_q.is_some()
                    && cal.secondary_world_to_camera_q.is_some(),
                "DoubleSphere (Dsph) calibration requires primary and secondary world-to-camera quaternions; refusing to fabricate a fallback preset"
            );
            Ok(DirectCalibration::DoubleSphere(cal))
        }
        model @ (LensProjectionModel::Equidistant | LensProjectionModel::Mei) => {
            let fisheye = DualFisheyeCalibration {
                projection_model: model,
                front: per_lens_to_fisheye(&cal.primary, model),
                rear: per_lens_to_fisheye(&cal.secondary, model),
                rear_rotation: cal.secondary_to_primary_q,
            };
            let omni_v6 = cal.insv_omni_v6.clone();
            Ok(DirectCalibration::Fisheye {
                model,
                fisheye,
                source: Some(cal),
                omni_v6,
            })
        }
    }
}

// ── Three-vendor extraction (INSV / OSV / RIMV+LRP) ─────────────────────────

fn euler_to_rotation(yaw_deg: f64, pitch_deg: f64, roll_deg: f64) -> [[f64; 3]; 3] {
    let (sy, cy) = yaw_deg.to_radians().sin_cos();
    let (sp, cp) = pitch_deg.to_radians().sin_cos();
    let (sr, cr) = roll_deg.to_radians().sin_cos();
    [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
}

fn mat3_mul_3x3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut c = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    c
}

fn mat3_transpose_3x3(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

fn rotation_to_quaternion(m: &[[f64; 3]; 3]) -> [f64; 4] {
    let trace = m[0][0] + m[1][1] + m[2][2];
    if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        [
            s / 4.0,
            (m[2][1] - m[1][2]) / s,
            (m[0][2] - m[2][0]) / s,
            (m[1][0] - m[0][1]) / s,
        ]
    } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
        let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt() * 2.0;
        [
            (m[2][1] - m[1][2]) / s,
            s / 4.0,
            (m[0][1] + m[1][0]) / s,
            (m[0][2] + m[2][0]) / s,
        ]
    } else if m[1][1] > m[2][2] {
        let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt() * 2.0;
        [
            (m[0][2] - m[2][0]) / s,
            (m[0][1] + m[1][0]) / s,
            s / 4.0,
            (m[1][2] + m[2][1]) / s,
        ]
    } else {
        let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt() * 2.0;
        [
            (m[1][0] - m[0][1]) / s,
            (m[0][2] + m[2][0]) / s,
            (m[1][2] + m[2][1]) / s,
            s / 4.0,
        ]
    }
}

pub fn euler_pair_to_quaternion(
    yaw0: f64,
    pitch0: f64,
    roll0: f64,
    yaw1: f64,
    pitch1: f64,
    roll1: f64,
) -> [f64; 4] {
    let r0 = euler_to_rotation(yaw0, pitch0, roll0);
    let r1 = euler_to_rotation(yaw1, pitch1, roll1);
    let r_rel = mat3_mul_3x3(&r1, &mat3_transpose_3x3(&r0));
    quat_normalize(rotation_to_quaternion(&r_rel))
}

/// Extract Insta360 INSV dual-lens calibration (`offset_v3` MEI + optional `offset_v6` type-113).
pub fn extract_dual_lens_insv(json: &serde_json::Value) -> Option<DualLensCalibration> {
    let vals: Vec<f64> = json
        .get("offset_v3")?
        .as_array()?
        .iter()
        .filter_map(|v| v.as_f64())
        .collect();
    if vals.len() < 39 || (vals[0] as u32) < 2 {
        return None;
    }
    let fisheye_size = vals[1 + 17];
    if !fisheye_size.is_finite() || fisheye_size <= 0.0 {
        return None;
    }
    let out_w = json
        .pointer("/dimension/x")
        .and_then(|v| v.as_u64())
        .map(|v| v as f64)
        .unwrap_or(fisheye_size);
    let out_h = json
        .pointer("/dimension/y")
        .and_then(|v| v.as_u64())
        .map(|v| v as f64)
        .unwrap_or(fisheye_size);
    let crop_w = json
        .pointer("/window_crop_info/dst_width")
        .and_then(|v| v.as_u64())
        .map(|v| v as f64)
        .unwrap_or(fisheye_size);
    let crop_h = json
        .pointer("/window_crop_info/dst_height")
        .and_then(|v| v.as_u64())
        .map(|v| v as f64)
        .unwrap_or(fisheye_size);
    let focal_scale = (out_w / crop_w, out_h / crop_h);
    let center_scale = (out_w / fisheye_size, out_h / fisheye_size);

    let parse_lens = |base: usize, cx_off: f64| PerLensCalibration {
        xi: vals[base],
        alpha: None,
        fx: vals[base + 1] * focal_scale.0,
        fy: vals[base + 2] * focal_scale.1,
        cx: (vals[base + 3] - cx_off) * center_scale.0,
        cy: vals[base + 4] * center_scale.1,
        radial_distortion: vec![vals[base + 11], vals[base + 12], vals[base + 13]],
        tangential_distortion: vec![vals[base + 14], vals[base + 15]],
        calib_width: out_w as u32,
        calib_height: out_h as u32,
    };

    let primary = parse_lens(1, 0.0);
    let secondary = parse_lens(20, fisheye_size);
    let q = euler_pair_to_quaternion(
        vals[1 + 5],
        vals[1 + 6],
        vals[1 + 7],
        vals[20 + 5],
        vals[20 + 6],
        vals[20 + 7],
    );
    let primary_q = rotation_to_quaternion(&euler_to_rotation(vals[1 + 5], vals[1 + 6], 0.0));
    let secondary_q = rotation_to_quaternion(&euler_to_rotation(vals[20 + 5], vals[20 + 6], 0.0));

    Some(DualLensCalibration {
        insv_omni_v6: parse_insv_omni_v6(json, [crop_w, crop_h]),
        projection_model: LensProjectionModel::Mei,
        primary,
        secondary,
        secondary_to_primary_q: q,
        primary_world_to_camera_q: Some(primary_q),
        secondary_world_to_camera_q: Some(secondary_q),
        coordinate_fingerprint_static: None,
        primary_world_to_camera_t: None,
        secondary_world_to_camera_t: None,
        target_basis: None,
    })
}

pub fn parse_insv_omni_v6(json: &serde_json::Value, crop: [f64; 2]) -> Option<[InsvOmniLens; 2]> {
    let raw = json.get("offset_v6")?.as_array()?;
    if !(raw.len() == 55 || raw.len() == 56)
        || raw[0].as_f64()? != 2.0
        || !crop.iter().all(|n| n.is_finite() && *n > 1.0)
    {
        return None;
    }
    let eye = |index: usize| {
        let start = 1 + index * 27;
        let values: Vec<f64> = raw[start..start + 27]
            .iter()
            .map(serde_json::Value::as_f64)
            .collect::<Option<_>>()?;
        let side = values[25];
        if !values.iter().all(|x| x.is_finite())
            || values[26] != 113.0
            || side <= 0.0
            || values[24] != 2.0 * side
            || values[1] <= 0.0
            || values[2] <= 0.0
        {
            return None;
        }
        let border = [(side - crop[0]) * 0.5, (side - crop[1]) * 0.5];
        Some(InsvOmniLens {
            crop_size: Some(crop),
            focal: [values[1] / (crop[0] - 1.0), values[2] / (crop[1] - 1.0)],
            center: [
                (values[3] - side * index as f64 - border[0]) / (crop[0] - 1.0),
                (values[4] - border[1]) / (crop[1] - 1.0),
            ],
            angles_deg: values[5..8].try_into().ok()?,
            xi: values[0],
            distortion: values[11..24].try_into().ok()?,
        })
    };
    Some([eye(0)?, eye(1)?])
}

/// Extract DJI Osmo 360 dual-lens calibration (`pano_dewarp_params`).
///
/// Important: OSV track order is **slave first (primary), master second (secondary)**.
pub fn extract_dual_lens_dji(json: &serde_json::Value) -> Option<DualLensCalibration> {
    let pano = json.get("pano_dewarp_params")?;
    let master = pano.get("native_refine_master")?;
    let slave = pano.get("native_refine_slave")?;

    let parse_dji_lens = |obj: &serde_json::Value| -> Option<PerLensCalibration> {
        let fx = obj.get("fx")?.as_f64()?;
        let fy = obj.get("fy")?.as_f64()?;
        let cx = obj.get("cx")?.as_f64()?;
        let cy = obj.get("cy")?.as_f64()?;
        let xi = obj.get("xi").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let width = obj.get("width").and_then(|v| v.as_f64()).unwrap_or(0.0) as u32;
        let height = obj.get("height").and_then(|v| v.as_f64()).unwrap_or(0.0) as u32;
        let radial: Vec<f64> = ["k1", "k2", "k3", "k4", "k5", "k6", "k7", "k8", "k9"]
            .iter()
            .map(|name| obj.get(*name).and_then(|v| v.as_f64()).unwrap_or(0.0))
            .collect();
        let tangential: Vec<f64> = obj
            .get("p")
            .or_else(|| obj.get("tangent_coeff"))
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().filter_map(|v| v.as_f64()).collect())
            .unwrap_or_default();
        Some(PerLensCalibration {
            fx,
            fy,
            cx,
            cy,
            xi,
            alpha: None,
            radial_distortion: radial,
            tangential_distortion: tangential,
            calib_width: width,
            calib_height: height,
        })
    };

    // OSV texture order: slave = track 0 (primary), master = track 1 (secondary).
    let primary = parse_dji_lens(slave)?;
    let secondary = parse_dji_lens(master)?;

    let extract_q = |obj: &serde_json::Value| -> Option<[f64; 4]> {
        let q = obj.get("cam_extri_q")?;
        let val = [
            q.get("quaternion_w")?.as_f64()?,
            q.get("quaternion_x")?.as_f64()?,
            q.get("quaternion_y")?.as_f64()?,
            q.get("quaternion_z")?.as_f64()?,
        ];
        (val != [0.0; 4]).then_some(val)
    };
    let master_q = extract_q(master);
    let slave_q = extract_q(slave);
    let q = match (master_q, slave_q) {
        (Some(mq), Some(sq)) => {
            let full_rel = quat_mul(mq, quat_conj(sq));
            let mut residual = quat_normalize(quat_mul([0.0, 0.0, -1.0, 0.0], full_rel));
            if residual[0] < 0.0 {
                residual = residual.map(|v| -v);
            }
            residual
        }
        _ => [1.0, 0.0, 0.0, 0.0],
    };

    Some(DualLensCalibration {
        insv_omni_v6: None,
        projection_model: LensProjectionModel::Equidistant,
        primary,
        secondary,
        secondary_to_primary_q: q,
        primary_world_to_camera_q: slave_q,
        secondary_world_to_camera_q: master_q,
        coordinate_fingerprint_static: None,
        primary_world_to_camera_t: None,
        secondary_world_to_camera_t: None,
        target_basis: None,
    })
}

pub fn extract_dual_lens_from_tags(
    tags: &GroupedTagMap,
    camera_brand: &str,
) -> Option<DualLensCalibration> {
    if camera_brand == "DJI"
        && let Some(TagDescription {
            value: TagValue::Json(stream),
            ..
        }) = tags
            .get(&GroupId::Custom("StreamMetadata".into()))
            .and_then(|g| g.get(&TagId::Data))
        && let Some(cal) = extract_dual_lens_dji(stream.get())
    {
        return Some(cal);
    }
    let meta = tags.get(&GroupId::Default)?.get(&TagId::Metadata)?;
    let TagValue::Json(v) = &meta.value else {
        return None;
    };
    let json = v.get();
    match camera_brand {
        "Insta360" => extract_dual_lens_insv(json),
        "DJI" => extract_dual_lens_dji(json),
        _ => None,
    }
}

/// Loads a `DualLensCalibration` directly from a JSON file or an object containing `"dualLensCalibration"`.
pub fn load_calibration_json(path: &Path) -> Result<DualLensCalibration> {
    let val: serde_json::Value = serde_json::from_reader(
        File::open(path).with_context(|| format!("open calibration JSON {}", path.display()))?,
    )?;
    if let Some(inner) = val.get("dualLensCalibration") {
        return Ok(serde_json::from_value(inner.clone())?);
    }
    if let Some(inner) = val.get("dual_lens_calibration") {
        return Ok(serde_json::from_value(inner.clone())?);
    }
    Ok(serde_json::from_value(val)?)
}

/// Resolves calibration + telemetry attitude tracks for `media_path`.
///
/// Precedence:
/// 1. Explicit `--calib <JSON>` override
/// 2. For `.rimv` / `.lrp`:
///    a) Public `rimecut_telemetry_extension_v1` C ABI dynamic extension (applies idempotent MEI normalization)
///    b) `<stem>.calib.json` sidecar
///    c) `profiles/rimv.json` embedded `dualLensCalibration`
///    d) Generic equidistant preset (with diagnostic)
/// 3. For `.insv` / `.osv`:
///    a) `telemetry-parser` (`offset_v3`/`offset_v6` or `pano_dewarp_params` + DJI attitude)
///    b) `<stem>.calib.json` sidecar
///    c) Vendor preset (`insta360` / `dji` 200° Equidistant)
/// 4. For standard RGB images / single-track videos:
///    a) Auto-detect `|W/H - 2.0| < 0.1` as `Equirectangular` passthrough (unless sidecar overrides)
pub fn resolve_calibration(
    media_path: &Path,
    explicit_calib: Option<&Path>,
    frame_dims: Option<[usize; 2]>,
    video_track_count: usize,
) -> Result<ResolvedCalibration> {
    let source_kind = SourceKind::from_path(media_path);
    let is_sbs = source_kind == SourceKind::OpenRimeLrp
        || (source_kind == SourceKind::OpenRimeRimv && video_track_count == 1);

    // 1. Explicit calibration JSON override
    if let Some(calib_path) = explicit_calib {
        let mut dlc = load_calibration_json(calib_path)?;
        if matches!(
            source_kind,
            SourceKind::OpenRimeRimv | SourceKind::OpenRimeLrp
        ) {
            dlc = normalize_rimv_calibration(dlc);
        }
        let direct = dual_lens_to_direct(dlc.clone())?;
        return Ok(ResolvedCalibration {
            source_kind,
            origin: CalibrationOrigin::ExplicitJson(calib_path.display().to_string()),
            direct,
            dual_lens: Some(dlc),
            diagnostic: None,
            current_orientations: Vec::new(),
            stabilization_targets: Vec::new(),
            dji_attitudes: Vec::new(),
            frame_readout_time_ms: None,
            is_side_by_side_single_track: is_sbs,
        });
    }

    // 2. OpenRime RIMV / LRP
    if matches!(
        source_kind,
        SourceKind::OpenRimeRimv | SourceKind::OpenRimeLrp
    ) {
        return resolve_rimv_calibration(media_path, source_kind, is_sbs);
    }

    // 3. Insta360 INSV & DJI OSV
    if matches!(source_kind, SourceKind::Insta360Insv | SourceKind::DjiOsv) {
        return resolve_insv_or_osv(media_path, source_kind);
    }

    // 4. Generic RGB / ERP media or JEPA Run
    if let Some(sidecar) = find_sidecar_calib(media_path) {
        let dlc = load_calibration_json(&sidecar)?;
        let direct = dual_lens_to_direct(dlc.clone())?;
        return Ok(ResolvedCalibration {
            source_kind,
            origin: CalibrationOrigin::SidecarJson(sidecar.display().to_string()),
            direct,
            dual_lens: Some(dlc),
            diagnostic: None,
            current_orientations: Vec::new(),
            stabilization_targets: Vec::new(),
            dji_attitudes: Vec::new(),
            frame_readout_time_ms: None,
            is_side_by_side_single_track: false,
        });
    }

    let diagnostic = frame_dims.and_then(|[w, h]| {
        if h > 0 {
            let ratio = w as f64 / h as f64;
            if (ratio - 2.0).abs() >= 0.1 {
                Some(format!(
                    "Aspect ratio {:.2}:1 differs from 2:1 ERP; treating as Equirectangular passthrough (override with --calib if fisheye).",
                    ratio
                ))
            } else {
                None
            }
        } else {
            None
        }
    });

    Ok(ResolvedCalibration {
        source_kind,
        origin: CalibrationOrigin::EquirectangularAuto,
        direct: DirectCalibration::Equirectangular,
        dual_lens: None,
        diagnostic,
        current_orientations: Vec::new(),
        stabilization_targets: Vec::new(),
        dji_attitudes: Vec::new(),
        frame_readout_time_ms: None,
        is_side_by_side_single_track: false,
    })
}

fn resolve_rimv_calibration(
    media_path: &Path,
    source_kind: SourceKind,
    is_sbs: bool,
) -> Result<ResolvedCalibration> {
    let mut diagnostic_notes = Vec::new();

    // 2a. Public C ABI dynamic extension (rimecut_telemetry_extension_v1 + RMT1)
    match telemetry_abi::try_parse_with_discovered_extensions(media_path) {
        Ok(Some((lib_path, ext_telem))) => {
            return build_from_extension_telemetry(source_kind, is_sbs, lib_path, ext_telem);
        }
        Ok(None) => {
            diagnostic_notes.push(
                "No native telemetry extension (RIME_TELEMETRY_EXT / extensions/) claimed this RIMV/LRP."
                    .to_string(),
            );
        }
        Err(err) => {
            diagnostic_notes.push(format!("Native telemetry extension error: {err}"));
        }
    }

    // 2b. <stem>.calib.json sidecar
    if let Some(sidecar) = find_sidecar_calib(media_path) {
        let dlc = normalize_rimv_calibration(load_calibration_json(&sidecar)?);
        let direct = dual_lens_to_direct(dlc.clone())?;
        return Ok(ResolvedCalibration {
            source_kind,
            origin: CalibrationOrigin::SidecarJson(sidecar.display().to_string()),
            direct,
            dual_lens: Some(dlc),
            diagnostic: (!diagnostic_notes.is_empty()).then(|| diagnostic_notes.join(" ")),
            current_orientations: Vec::new(),
            stabilization_targets: Vec::new(),
            dji_attitudes: Vec::new(),
            frame_readout_time_ms: None,
            is_side_by_side_single_track: is_sbs,
        });
    }

    // 2c. profiles/rimv.json embedded DualLensCalibration
    for profile_path in rimv_profile_candidates() {
        if profile_path.is_file()
            && let Ok(dlc) = load_calibration_json(&profile_path)
        {
            let dlc = normalize_rimv_calibration(dlc);
            let direct = dual_lens_to_direct(dlc.clone())?;
            return Ok(ResolvedCalibration {
                source_kind,
                origin: CalibrationOrigin::EmbeddedProfile(profile_path.display().to_string()),
                direct,
                dual_lens: Some(dlc),
                diagnostic: (!diagnostic_notes.is_empty()).then(|| diagnostic_notes.join(" ")),
                current_orientations: Vec::new(),
                stabilization_targets: Vec::new(),
                dji_attitudes: Vec::new(),
                frame_readout_time_ms: None,
                is_side_by_side_single_track: is_sbs,
            });
        }
    }

    // 2d. Generic fallback preset (never fabricates DoubleSphere)
    diagnostic_notes.push(
        "Using generic 200° Equidistant fallback preset. Provide RIME_TELEMETRY_EXT, --calib <JSON>, or <stem>.calib.json for exact optics."
            .to_string(),
    );
    let fisheye = preset_calibration("generic");
    Ok(ResolvedCalibration {
        source_kind,
        origin: CalibrationOrigin::DevicePreset("generic-200deg".into()),
        direct: DirectCalibration::Fisheye {
            model: LensProjectionModel::Equidistant,
            fisheye,
            source: None,
            omni_v6: None,
        },
        dual_lens: None,
        diagnostic: Some(diagnostic_notes.join(" ")),
        current_orientations: Vec::new(),
        stabilization_targets: Vec::new(),
        dji_attitudes: Vec::new(),
        frame_readout_time_ms: None,
        is_side_by_side_single_track: is_sbs,
    })
}

fn build_from_extension_telemetry(
    source_kind: SourceKind,
    is_sbs: bool,
    lib_path: std::path::PathBuf,
    ext: ExtensionTelemetry,
) -> Result<ResolvedCalibration> {
    let origin = CalibrationOrigin::NativeExtension(
        lib_path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned(),
    );
    let Some(raw_dlc) = ext.dual_lens_calibration else {
        let fisheye = preset_calibration("generic");
        return Ok(ResolvedCalibration {
            source_kind,
            origin,
            direct: DirectCalibration::Fisheye {
                model: LensProjectionModel::Equidistant,
                fisheye,
                source: None,
                omni_v6: None,
            },
            dual_lens: None,
            diagnostic: Some(
                "Native telemetry extension parsed motion tracks without DualLensCalibration; falling back to generic Equidistant preset."
                    .into(),
            ),
            current_orientations: ext.current_orientations,
            stabilization_targets: ext.stabilization_targets,
            dji_attitudes: Vec::new(),
            frame_readout_time_ms: ext.frame_readout_time,
            is_side_by_side_single_track: is_sbs,
        });
    };

    let dlc = normalize_rimv_calibration(raw_dlc);
    // Keep Dsph diagnostic honest when extrinsics are incomplete instead of silently fabricating a preset.
    if dlc.projection_model == LensProjectionModel::DoubleSphere
        && (dlc.primary_world_to_camera_q.is_none() || dlc.secondary_world_to_camera_q.is_none())
    {
        bail!(
            "RIMV DoubleSphere (Dsph) calibration from {} lacks complete world-to-camera extrinsics; refusing to fabricate a preset",
            lib_path.display()
        );
    }
    let direct = dual_lens_to_direct(dlc.clone())?;
    Ok(ResolvedCalibration {
        source_kind,
        origin,
        direct,
        dual_lens: Some(dlc),
        diagnostic: None,
        current_orientations: ext.current_orientations,
        stabilization_targets: ext.stabilization_targets,
        dji_attitudes: Vec::new(),
        frame_readout_time_ms: ext.frame_readout_time,
        is_side_by_side_single_track: is_sbs,
    })
}

fn resolve_insv_or_osv(media_path: &Path, source_kind: SourceKind) -> Result<ResolvedCalibration> {
    let mut dji_attitudes = Vec::new();
    let mut extracted: Option<DualLensCalibration> = None;
    let mut readout = None;
    let mut diag: Option<String> = None;

    if let Ok(mut file) = File::open(media_path)
        && let Ok(meta) = file.metadata()
    {
        match telemetry_parser::Input::from_stream(
            &mut file,
            meta.len(),
            media_path,
            |_| {},
            Default::default(),
        ) {
            Ok(input) => {
                let brand = input.camera_type();
                readout = input.frame_readout_time();
                for sample in input.samples.iter().flatten() {
                    let Some(tags) = &sample.tag_map else {
                        continue;
                    };
                    if extracted.is_none() {
                        extracted = extract_dual_lens_from_tags(tags, &brand);
                    }
                    if brand.starts_with("DJI")
                        && let Some(TagValue::Vec_TimeQuaternion_f64(vals)) = tags
                            .get(&GroupId::Quaternion)
                            .and_then(|g| g.get(&TagId::Data))
                            .map(|t| &t.value)
                    {
                        for q in vals.get() {
                            dji_attitudes.push(QuaternionSample {
                                timestamp_us: (q.t * 1000.0).round() as i64,
                                w: q.v.w,
                                x: q.v.x,
                                y: q.v.y,
                                z: q.v.z,
                            });
                        }
                    }
                }
            }
            Err(err) => {
                diag = Some(format!("telemetry-parser could not read metadata: {err}"));
            }
        }
    }

    if let Some(dlc) = extracted {
        let direct = dual_lens_to_direct(dlc.clone())?;
        let label = match source_kind {
            SourceKind::Insta360Insv => {
                if dlc.insv_omni_v6.is_some() {
                    "Insta360 offset_v6 (OmniRadtanPro)"
                } else {
                    "Insta360 offset_v3 (MEI)"
                }
            }
            SourceKind::DjiOsv => "DJI pano_dewarp_params (Equidistant)",
            _ => "telemetry-parser",
        };
        return Ok(ResolvedCalibration {
            source_kind,
            origin: CalibrationOrigin::TelemetryParser(label.into()),
            direct,
            dual_lens: Some(dlc),
            diagnostic: diag,
            current_orientations: Vec::new(),
            stabilization_targets: Vec::new(),
            dji_attitudes,
            frame_readout_time_ms: readout,
            is_side_by_side_single_track: false,
        });
    }

    if let Some(sidecar) = find_sidecar_calib(media_path) {
        let dlc = load_calibration_json(&sidecar)?;
        let direct = dual_lens_to_direct(dlc.clone())?;
        return Ok(ResolvedCalibration {
            source_kind,
            origin: CalibrationOrigin::SidecarJson(sidecar.display().to_string()),
            direct,
            dual_lens: Some(dlc),
            diagnostic: diag,
            current_orientations: Vec::new(),
            stabilization_targets: Vec::new(),
            dji_attitudes,
            frame_readout_time_ms: readout,
            is_side_by_side_single_track: false,
        });
    }

    let preset_name = match source_kind {
        SourceKind::Insta360Insv => "insta360",
        SourceKind::DjiOsv => "dji",
        _ => "generic",
    };
    let fisheye = preset_calibration(preset_name);
    Ok(ResolvedCalibration {
        source_kind,
        origin: CalibrationOrigin::DevicePreset(format!("{preset_name}-200deg")),
        direct: DirectCalibration::Fisheye {
            model: LensProjectionModel::Equidistant,
            fisheye,
            source: None,
            omni_v6: None,
        },
        dual_lens: None,
        diagnostic: Some(
            diag.unwrap_or_else(|| {
                format!("No embedded dual-lens calibration found; using {preset_name} 200° Equidistant preset.")
            }),
        ),
        current_orientations: Vec::new(),
        stabilization_targets: Vec::new(),
        dji_attitudes,
        frame_readout_time_ms: readout,
        is_side_by_side_single_track: false,
    })
}

fn find_sidecar_calib(media_path: &Path) -> Option<std::path::PathBuf> {
    let stem = media_path.file_stem()?.to_string_lossy();
    let candidate = media_path.with_file_name(format!("{stem}.calib.json"));
    candidate.is_file().then_some(candidate)
}

fn rimv_profile_candidates() -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        out.push(dir.join("profiles").join("rimv.json"));
    }
    if let Ok(cwd) = std::env::current_dir() {
        out.push(cwd.join("profiles").join("rimv.json"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_lens() -> PerLensCalibration {
        PerLensCalibration {
            fx: 1000.0,
            fy: 1000.0,
            cx: 500.0,
            cy: 500.0,
            xi: 0.9,
            alpha: None,
            radial_distortion: vec![-0.1, 0.02, 0.0],
            tangential_distortion: vec![0.0, 0.0],
            calib_width: 1000,
            calib_height: 1000,
        }
    }

    #[test]
    fn rimv_mei_normalization_is_idempotent() {
        let q0 = quat_normalize([0.92388, 0.0, 0.38268, 0.0]);
        let q1 = quat_normalize([0.99, 0.01, -0.02, 0.03]);
        let cal = DualLensCalibration {
            insv_omni_v6: None,
            projection_model: LensProjectionModel::Mei,
            primary: sample_lens(),
            secondary: sample_lens(),
            secondary_to_primary_q: [1.0, 0.0, 0.0, 0.0],
            primary_world_to_camera_q: Some(q0),
            secondary_world_to_camera_q: Some(q1),
            coordinate_fingerprint_static: None,
            primary_world_to_camera_t: None,
            secondary_world_to_camera_t: None,
            target_basis: None,
        };
        let once = normalize_rimv_calibration(cal);
        assert!(once.target_basis.is_some());
        assert_ne!(once.secondary_world_to_camera_q, Some(q1));

        let twice = normalize_rimv_calibration(once.clone());
        assert_eq!(once, twice, "second normalization must not double-flip");
    }

    #[test]
    fn rimv_stabilization_correction_is_inv_tar_mul_cur() {
        let q = quat_normalize([0.9, 0.1, -0.2, 0.3]);
        let id = rimv_stabilization_correction(q, q);
        assert!((id[0] - 1.0).abs() < 1e-12);
        assert!(id[1].abs() < 1e-12 && id[2].abs() < 1e-12 && id[3].abs() < 1e-12);
    }

    #[test]
    fn dji_osv_keeps_slave_primary_and_master_secondary() {
        let meta = serde_json::json!({
            "pano_dewarp_params": {
                "native_refine_master": {
                    "fx": 1200.0, "fy": 1200.0, "cx": 1920.0, "cy": 1920.0,
                    "width": 3840.0, "height": 3840.0, "k1": -0.01, "k2": 0.002,
                    "cam_extri_q": { "quaternion_w": 0.0, "quaternion_x": 0.0, "quaternion_y": 1.0, "quaternion_z": 0.0 }
                },
                "native_refine_slave": {
                    "fx": 1150.0, "fy": 1150.0, "cx": 1900.0, "cy": 1910.0,
                    "width": 3840.0, "height": 3840.0, "k1": -0.02, "k2": 0.003,
                    "cam_extri_q": { "quaternion_w": 1.0, "quaternion_x": 0.0, "quaternion_y": 0.0, "quaternion_z": 0.0 }
                }
            }
        });
        let cal = extract_dual_lens_dji(&meta).expect("DJI calibration");
        assert_eq!(cal.projection_model, LensProjectionModel::Equidistant);
        assert_eq!(cal.primary.fx, 1150.0);
        assert_eq!(cal.secondary.fx, 1200.0);
        assert!((cal.secondary_to_primary_q[0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn insv_offset_v3_and_v6_omni_pack_114_floats() {
        let mut v3 = vec![0.0f64; 40];
        v3[0] = 2.0;
        // lens 0
        v3[1] = 0.85;
        v3[2] = 2500.0;
        v3[3] = 2500.0;
        v3[4] = 2500.0;
        v3[5] = 2500.0;
        v3[1 + 16] = 10000.0;
        v3[1 + 17] = 5000.0;
        // lens 1
        v3[20] = 0.86;
        v3[21] = 2510.0;
        v3[22] = 2510.0;
        v3[23] = 7500.0;
        v3[24] = 2500.0;
        v3[20 + 16] = 10000.0;
        v3[20 + 17] = 5000.0;

        let mut v6 = vec![0.0f64; 55];
        v6[0] = 2.0;
        for i in 0..2 {
            let e = &mut v6[1 + i * 27..1 + (i + 1) * 27];
            e[0..8].copy_from_slice(&[
                0.85,
                4000.0,
                4100.0,
                2500.0 + 5000.0 * i as f64,
                2400.0,
                0.25,
                -0.5,
                90.0,
            ]);
            e[11] = 0.1 + i as f64;
            e[23] = -0.2;
            e[24..27].copy_from_slice(&[10000.0, 5000.0, 113.0]);
        }

        let json = serde_json::json!({
            "offset_v3": v3,
            "offset_v6": v6,
            "dimension": { "x": 5000, "y": 5000 },
            "window_crop_info": { "dst_width": 5000, "dst_height": 5000 }
        });
        let cal = extract_dual_lens_insv(&json).expect("INSV calibration");
        assert!(cal.insv_omni_v6.is_some());
        let direct = dual_lens_to_direct(cal).unwrap();
        let packed = direct.pack_direct_storage(None).unwrap();
        assert_eq!(packed.len(), 114);
        assert_eq!(packed[0], 6.0);
        assert_eq!(packed[4 + 5], 102.0);
        assert_eq!(packed[21 + 5], 108.0);
    }

    #[test]
    fn incomplete_double_sphere_refuses_to_fake_preset() {
        let cal = DualLensCalibration {
            insv_omni_v6: None,
            projection_model: LensProjectionModel::DoubleSphere,
            primary: sample_lens(),
            secondary: sample_lens(),
            secondary_to_primary_q: [1.0, 0.0, 0.0, 0.0],
            primary_world_to_camera_q: None,
            secondary_world_to_camera_q: None,
            coordinate_fingerprint_static: None,
            primary_world_to_camera_t: None,
            secondary_world_to_camera_t: None,
            target_basis: None,
        };
        assert!(dual_lens_to_direct(cal).is_err());
    }
}
