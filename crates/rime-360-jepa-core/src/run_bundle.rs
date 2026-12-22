//! Verified `jepa360-run-v1` artifact bundle persistence and SHA-256 integrity checks.
//!
//! A `jepa360-run-v1` directory stores a neutral ERP RGB image together with one or more
//! JEPA360 outputs (restored RGB, depth `.f32`, surface normals `.f32`, semantic class map,
//! `[16, 32, D]` / `[4, D, 16, 32]` `.safetensors` features, cross-seam circular detections /
//! 2D pose skeletons JSON, and spherical evaluation metrics) with mandatory SHA-256 digests.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use image::{ImageBuffer, Rgb};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const RUN_BUNDLE_PROTOCOL: &str = "jepa360-run-v1";

/// Cross-seam spherical bounding box on ERP (longitude wraps across ±180°).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CircularBBox {
    pub label: String,
    pub class_id: u32,
    pub score: f32,
    /// Center longitude in degrees `[-180, 180)`.
    pub lon_deg: f32,
    /// Center latitude in degrees `[-90, 90]`.
    pub lat_deg: f32,
    /// Horizontal angular width in degrees `(0, 360]`.
    pub width_deg: f32,
    /// Vertical angular height in degrees `(0, 180]`.
    pub height_deg: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instance_id: Option<u32>,
}

/// 2D spherical keypoint in `(lon_deg, lat_deg, score)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SphericalKeypoint {
    pub name: String,
    pub lon_deg: f32,
    pub lat_deg: f32,
    pub score: f32,
}

/// 2D human pose skeleton defined in spherical coordinates (safe across ±180° seam).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SphericalSkeleton {
    pub score: f32,
    pub keypoints: Vec<SphericalKeypoint>,
    /// Pairs of indices into `keypoints`.
    pub edges: Vec<[usize; 2]>,
}

/// Combined overlay artifact produced by Tier-C providers (Tracks 8–10).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct OverlayArtifacts {
    #[serde(default)]
    pub detections: Vec<CircularBBox>,
    #[serde(default)]
    pub skeletons: Vec<SphericalSkeleton>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunManifest {
    pub protocol: String,
    pub version: u32,
    pub task: String,
    pub model_id: String,
    pub arch: String,
    pub head_status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pts_us: Option<i64>,
    pub width: u32,
    pub height: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth_unit: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub class_names: Vec<String>,
    /// Map of relative artifact filenames to lowercase hex SHA-256 digests.
    pub files: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<serde_json::Value>,
}

/// Loaded and SHA-256 verified `jepa360-run-v1` artifact bundle.
#[derive(Clone, Debug)]
pub struct LoadedRunBundle {
    pub root: PathBuf,
    pub manifest: RunManifest,
    pub rgb_erp: Vec<u8>,
    pub jepa_rgb: Option<Vec<u8>>,
    pub depth_f32: Option<Vec<f32>>,
    pub normal_f32: Option<Vec<f32>>,
    pub semantic_u8: Option<Vec<u8>>,
    pub features_path: Option<PathBuf>,
    pub overlays: OverlayArtifacts,
    pub metrics: Option<serde_json::Value>,
}

/// Data to persist into a new `jepa360-run-v1` bundle directory.
#[derive(Clone, Debug)]
pub struct RunBundleWrite<'a> {
    pub task: &'a str,
    pub model_id: &'a str,
    pub arch: &'a str,
    pub head_status: &'a str,
    pub source_label: Option<&'a str>,
    pub pts_us: Option<i64>,
    pub width: u32,
    pub height: u32,
    pub rgb_erp: &'a [u8],
    pub jepa_rgb: Option<&'a [u8]>,
    pub depth_f32: Option<(&'a [f32], &'a str)>,
    pub normal_f32: Option<&'a [f32]>,
    pub semantic_u8: Option<(&'a [u8], &'a [String])>,
    pub features_bytes: Option<&'a [u8]>,
    pub overlays: Option<&'a OverlayArtifacts>,
    pub metrics: Option<&'a serde_json::Value>,
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut h = Sha256::new();
    io::copy(&mut f, &mut h)?;
    Ok(format!("{:x}", h.finalize()))
}

pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

fn validate_rel_name(name: &str) -> Result<()> {
    let p = Path::new(name);
    ensure!(
        !name.is_empty()
            && !p.is_absolute()
            && p.components()
                .all(|c| matches!(c, std::path::Component::Normal(_))),
        "unsafe relative artifact path: {name}"
    );
    Ok(())
}

/// Saves a verified `jepa360-run-v1` bundle to `out_dir` (creating it if needed).
pub fn save_run_bundle(out_dir: &Path, spec: &RunBundleWrite<'_>) -> Result<RunManifest> {
    let n_px = (spec.width as usize)
        .checked_mul(spec.height as usize)
        .context("dimension overflow")?;
    ensure!(
        n_px > 0 && spec.rgb_erp.len() == n_px * 3,
        "invalid RGB ERP buffer length"
    );

    fs::create_dir_all(out_dir)
        .with_context(|| format!("create bundle directory {}", out_dir.display()))?;

    let mut files = BTreeMap::new();

    let rgb_path = out_dir.join("rgb_erp.png");
    let rgb_img: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_raw(spec.width, spec.height, spec.rgb_erp.to_vec())
            .context("invalid RGB ERP dimensions")?;
    rgb_img.save(&rgb_path)?;
    files.insert("rgb_erp.png".into(), sha256_file(&rgb_path)?);

    if let Some(jepa_rgb) = spec.jepa_rgb {
        ensure!(jepa_rgb.len() == n_px * 3, "invalid JEPA RGB buffer length");
        let p = out_dir.join("jepa_erp.png");
        let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
            ImageBuffer::from_raw(spec.width, spec.height, jepa_rgb.to_vec())
                .context("invalid JEPA RGB dimensions")?;
        img.save(&p)?;
        files.insert("jepa_erp.png".into(), sha256_file(&p)?);
    }

    let mut depth_unit = None;
    if let Some((depth, unit)) = spec.depth_f32 {
        ensure!(depth.len() == n_px, "depth_f32 length mismatch");
        ensure!(
            depth.iter().all(|v| v.is_finite()),
            "non-finite depth values"
        );
        let p = out_dir.join("depth.f32");
        let raw: Vec<u8> = depth.iter().flat_map(|v| v.to_le_bytes()).collect();
        fs::write(&p, &raw)?;
        files.insert("depth.f32".into(), sha256_bytes(&raw));
        depth_unit = Some(unit.to_string());
    }

    if let Some(normal) = spec.normal_f32 {
        ensure!(normal.len() == n_px * 3, "normal_f32 length mismatch");
        ensure!(
            normal.iter().all(|v| v.is_finite()),
            "non-finite normal values"
        );
        let p = out_dir.join("normal.f32");
        let raw: Vec<u8> = normal.iter().flat_map(|v| v.to_le_bytes()).collect();
        fs::write(&p, &raw)?;
        files.insert("normal.f32".into(), sha256_bytes(&raw));
    }

    let mut class_names = Vec::new();
    if let Some((sem, names)) = spec.semantic_u8 {
        ensure!(sem.len() == n_px, "semantic_u8 length mismatch");
        let p = out_dir.join("semantic.u8");
        fs::write(&p, sem)?;
        files.insert("semantic.u8".into(), sha256_bytes(sem));
        class_names = names.to_vec();
    }

    if let Some(feat_bytes) = spec.features_bytes {
        let p = out_dir.join("features.safetensors");
        fs::write(&p, feat_bytes)?;
        files.insert("features.safetensors".into(), sha256_bytes(feat_bytes));
    }

    if let Some(overlays) = spec.overlays
        && (!overlays.detections.is_empty() || !overlays.skeletons.is_empty())
    {
        let p = out_dir.join("overlays.json");
        let raw = serde_json::to_vec_pretty(overlays)?;
        fs::write(&p, &raw)?;
        files.insert("overlays.json".into(), sha256_bytes(&raw));
    }

    if let Some(metrics) = spec.metrics {
        let p = out_dir.join("metrics.json");
        let raw = serde_json::to_vec_pretty(metrics)?;
        fs::write(&p, &raw)?;
        files.insert("metrics.json".into(), sha256_bytes(&raw));
    }

    let manifest = RunManifest {
        protocol: RUN_BUNDLE_PROTOCOL.into(),
        version: 1,
        task: spec.task.into(),
        model_id: spec.model_id.into(),
        arch: spec.arch.into(),
        head_status: spec.head_status.into(),
        source_label: spec.source_label.map(str::to_owned),
        pts_us: spec.pts_us,
        width: spec.width,
        height: spec.height,
        depth_unit,
        class_names,
        files,
        summary: spec.metrics.cloned(),
    };

    fs::write(
        out_dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    Ok(manifest)
}

/// Loads and strictly verifies every SHA-256 digest in a `jepa360-run-v1` bundle directory.
pub fn load_run_bundle(root: &Path) -> Result<LoadedRunBundle> {
    let manifest_path = root.join("manifest.json");
    let manifest: RunManifest = serde_json::from_reader(
        File::open(&manifest_path).with_context(|| format!("open {}", manifest_path.display()))?,
    )?;
    ensure!(
        manifest.protocol == RUN_BUNDLE_PROTOCOL && manifest.version == 1,
        "unsupported bundle protocol {} v{}",
        manifest.protocol,
        manifest.version
    );
    ensure!(
        manifest.width > 0
            && manifest.height > 0
            && manifest.width <= 16384
            && manifest.height <= 8192,
        "invalid ERP dimensions {}x{}",
        manifest.width,
        manifest.height
    );

    // Mandatory SHA-256 verification for every manifest-declared file.
    for (rel, expected_sha) in &manifest.files {
        validate_rel_name(rel)?;
        ensure!(
            expected_sha.len() == 64 && expected_sha.bytes().all(|b| b.is_ascii_hexdigit()),
            "invalid SHA-256 entry for {rel}"
        );
        let full = root.join(rel);
        let actual = sha256_file(&full)?;
        if !actual.eq_ignore_ascii_case(expected_sha) {
            bail!(
                "SHA-256 mismatch for {}: expected {expected_sha}, got {actual}",
                full.display()
            );
        }
    }

    let n_px = manifest.width as usize * manifest.height as usize;

    ensure!(
        manifest.files.contains_key("rgb_erp.png"),
        "manifest missing required rgb_erp.png"
    );
    let rgb_img = image::open(root.join("rgb_erp.png"))?.to_rgb8();
    ensure!(
        rgb_img.width() == manifest.width && rgb_img.height() == manifest.height,
        "rgb_erp.png dimensions do not match manifest"
    );
    let rgb_erp = rgb_img.into_raw();

    let jepa_rgb = if manifest.files.contains_key("jepa_erp.png") {
        let img = image::open(root.join("jepa_erp.png"))?.to_rgb8();
        ensure!(
            img.width() == manifest.width && img.height() == manifest.height,
            "jepa_erp.png dimensions do not match manifest"
        );
        Some(img.into_raw())
    } else {
        None
    };

    let depth_f32 = if manifest.files.contains_key("depth.f32") {
        let bytes = fs::read(root.join("depth.f32"))?;
        ensure!(bytes.len() == n_px * 4, "depth.f32 byte length mismatch");
        let vals: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        ensure!(vals.iter().all(|v| v.is_finite()), "non-finite depth.f32");
        Some(vals)
    } else {
        None
    };

    let normal_f32 = if manifest.files.contains_key("normal.f32") {
        let bytes = fs::read(root.join("normal.f32"))?;
        ensure!(bytes.len() == n_px * 12, "normal.f32 byte length mismatch");
        let vals: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        ensure!(vals.iter().all(|v| v.is_finite()), "non-finite normal.f32");
        Some(vals)
    } else {
        None
    };

    let semantic_u8 = if manifest.files.contains_key("semantic.u8") {
        let bytes = fs::read(root.join("semantic.u8"))?;
        ensure!(bytes.len() == n_px, "semantic.u8 byte length mismatch");
        Some(bytes)
    } else {
        None
    };

    let features_path = manifest
        .files
        .contains_key("features.safetensors")
        .then(|| root.join("features.safetensors"));

    let overlays = if manifest.files.contains_key("overlays.json") {
        serde_json::from_slice(&fs::read(root.join("overlays.json"))?)?
    } else {
        OverlayArtifacts::default()
    };

    let metrics = if manifest.files.contains_key("metrics.json") {
        Some(serde_json::from_slice(&fs::read(
            root.join("metrics.json"),
        )?)?)
    } else {
        manifest.summary.clone()
    };

    Ok(LoadedRunBundle {
        root: root.to_path_buf(),
        manifest,
        rgb_erp,
        jepa_rgb,
        depth_f32,
        normal_f32,
        semantic_u8,
        features_path,
        overlays,
        metrics,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_bundle_roundtrip_and_tamper_rejection() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("jepa-run-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let w = 16u32;
        let h = 8u32;
        let n = (w * h) as usize;
        let rgb = vec![120u8; n * 3];
        let jepa = vec![200u8; n * 3];
        let depth = vec![2.5f32; n];
        let normal: Vec<f32> = (0..n).flat_map(|_| [0.0f32, 0.0, 1.0]).collect();
        let overlays = OverlayArtifacts {
            detections: vec![CircularBBox {
                label: "person".into(),
                class_id: 0,
                score: 0.92,
                lon_deg: 175.0,
                lat_deg: -5.0,
                width_deg: 24.0,
                height_deg: 40.0,
                instance_id: Some(1),
            }],
            skeletons: vec![],
        };
        save_run_bundle(
            &dir,
            &RunBundleWrite {
                task: "depth",
                model_id: "360-jepa-c-distill-vits16",
                arch: "vit-s",
                head_status: "Feature Preview",
                source_label: Some("synthetic"),
                pts_us: Some(0),
                width: w,
                height: h,
                rgb_erp: &rgb,
                jepa_rgb: Some(&jepa),
                depth_f32: Some((&depth, "relative")),
                normal_f32: Some(&normal),
                semantic_u8: None,
                features_bytes: None,
                overlays: Some(&overlays),
                metrics: Some(&serde_json::json!({"ws_psnr_db": 32.5})),
            },
        )?;

        let loaded = load_run_bundle(&dir)?;
        assert_eq!(loaded.rgb_erp, rgb);
        assert_eq!(loaded.depth_f32.as_deref(), Some(depth.as_slice()));
        assert_eq!(loaded.overlays.detections.len(), 1);

        // Tamper with depth.f32 and verify load fails SHA-256 validation.
        fs::write(dir.join("depth.f32"), vec![0u8; n * 4])?;
        assert!(load_run_bundle(&dir).is_err());

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
