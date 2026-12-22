//! Model catalog (`models/catalog.json`), directory precedence resolution,
//! streaming SHA-256 verified downloader (`.part` atomic rename + cancellation),
//! and auto-discovery of local `models/finetuned/` and `models/heads/` weights.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Embedded default `models/catalog.json` compiled into the crate as a fallback.
pub const DEFAULT_CATALOG_JSON: &str = include_str!("../../../models/catalog.json");

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelCatalog {
    pub schema_version: u32,
    #[serde(default)]
    pub pretrained: Vec<PretrainedModelEntry>,
    #[serde(default)]
    pub heads: Vec<HeadCatalogEntry>,
    #[serde(default)]
    pub finetuned: Vec<PretrainedModelEntry>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PretrainedModelEntry {
    pub id: String,
    pub name: String,
    pub arch: String,
    pub filename: String,
    pub url: String,
    pub bytes: u64,
    pub sha256: String,
    pub license: String,
    #[serde(default)]
    pub source_release: String,
    #[serde(default)]
    pub default_tap_layers: Vec<usize>,
    #[serde(default)]
    pub equivariance_cos: Option<f64>,
    #[serde(default)]
    pub notes: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HeadCatalogEntry {
    pub id: String,
    pub name: String,
    pub task: String,
    pub arch: String,
    pub filename: String,
    pub url: String,
    pub bytes: u64,
    pub sha256: String,
    #[serde(default)]
    pub notes: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelOrigin {
    PretrainedCatalog,
    LocalFinetuned,
    LocalHead,
}

#[derive(Clone, Debug)]
pub struct DiscoveredModel {
    pub id: String,
    pub name: String,
    pub arch: String,
    pub filename: String,
    pub origin: ModelOrigin,
    pub local_path: Option<PathBuf>,
    pub expected_bytes: Option<u64>,
    pub expected_sha256: Option<String>,
    pub download_url: Option<String>,
    pub default_tap_layers: Vec<usize>,
}

impl DiscoveredModel {
    pub fn is_cached(&self) -> bool {
        self.local_path.as_ref().is_some_and(|p| p.is_file())
    }

    /// Short weight format label (`GGUF` or `SafeTensors`).
    pub fn format_tag(&self) -> &'static str {
        if self.filename.to_ascii_lowercase().ends_with(".gguf") {
            "GGUF"
        } else {
            "SafeTensors"
        }
    }
}

#[derive(Clone, Debug)]
pub struct DiscoveredHead {
    pub id: String,
    pub path: PathBuf,
    pub task: Option<String>,
    pub arch: Option<String>,
}

/// Progress update emitted during streaming downloads.
#[derive(Clone, Copy, Debug)]
pub struct DownloadProgress {
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
}

impl DownloadProgress {
    pub fn fraction(self) -> f32 {
        if self.total_bytes == 0 {
            0.0
        } else {
            (self.downloaded_bytes as f64 / self.total_bytes as f64).clamp(0.0, 1.0) as f32
        }
    }
}

/// Resolves the active `models/` root directory according to the design spec precedence:
/// 1. `RIME_JEPA_MODELS_DIR`
/// 2. `<repo_or_exe>/models/` (checked beside exe and in current working directory)
/// 3. OS user configuration directory (`%APPDATA%/rime-360-jepa/models` / `~/.config/rime-360-jepa/models`)
pub fn resolve_models_root() -> PathBuf {
    if let Some(dir) = std::env::var_os("RIME_JEPA_MODELS_DIR")
        && !dir.is_empty()
    {
        return PathBuf::from(dir);
    }

    if let Ok(cwd) = std::env::current_dir() {
        let local = cwd.join("models");
        if local.join("catalog.json").is_file() || local.join("pretrained").is_dir() {
            return local;
        }
    }

    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let beside = dir.join("models");
        if beside.join("catalog.json").is_file() || beside.join("pretrained").is_dir() {
            return beside;
        }
    }

    if let Some(proj) = directories::ProjectDirs::from("org", "openrime", "rime-360-jepa") {
        return proj.config_dir().join("models");
    }

    PathBuf::from("models")
}

/// Loads `models/catalog.json` from `models_root` if present, otherwise uses the embedded catalog.
pub fn load_catalog(models_root: &Path) -> Result<ModelCatalog> {
    let on_disk = models_root.join("catalog.json");
    let catalog: ModelCatalog = if on_disk.is_file() {
        serde_json::from_reader(
            File::open(&on_disk).with_context(|| format!("open {}", on_disk.display()))?,
        )?
    } else {
        serde_json::from_str(DEFAULT_CATALOG_JSON).context("parse embedded default catalog.json")?
    };
    ensure!(
        catalog.schema_version == 1,
        "unsupported catalog schema_version {}",
        catalog.schema_version
    );
    Ok(catalog)
}

/// Lists all catalog pretrained models (annotated with cache state) plus discovered local
/// `models/finetuned/*.{safetensors,gguf}` backbones.
pub fn list_available_models(models_root: &Path) -> Result<Vec<DiscoveredModel>> {
    let catalog = load_catalog(models_root)?;
    let mut out = Vec::new();
    let pretrained_dir = models_root.join("pretrained");
    for entry in catalog.pretrained {
        let candidate = pretrained_dir.join(&entry.filename);
        let local_path = candidate.is_file().then_some(candidate);
        out.push(DiscoveredModel {
            id: entry.id,
            name: entry.name,
            arch: entry.arch,
            filename: entry.filename,
            origin: ModelOrigin::PretrainedCatalog,
            local_path,
            expected_bytes: Some(entry.bytes),
            expected_sha256: Some(entry.sha256),
            download_url: Some(entry.url),
            default_tap_layers: entry.default_tap_layers,
        });
    }

    // Auto-discover user fine-tuned backbones in `models/finetuned/` (.safetensors and .gguf)
    let finetuned_dir = models_root.join("finetuned");
    if finetuned_dir.is_dir() {
        let mut files: Vec<PathBuf> = fs::read_dir(&finetuned_dir)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension().is_some_and(|e| {
                        e.eq_ignore_ascii_case("safetensors") || e.eq_ignore_ascii_case("gguf")
                    })
            })
            .collect();
        files.sort();

        let mut stem_counts: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();
        for path in &files {
            let stem = path
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            *stem_counts.entry(stem).or_insert(0) += 1;
        }

        for path in files {
            let file_name = path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            let stem = path
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            let is_gguf = path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
            let arch = infer_arch_hint(&stem);
            let default_taps = if arch == "vit-l" {
                vec![6, 12, 18, 24]
            } else {
                vec![3, 6, 9, 12]
            };
            let bytes = path.metadata().map(|m| m.len()).ok();
            let unique_id = if stem_counts.get(&stem).copied().unwrap_or(0) > 1 {
                format!("finetuned/{file_name}")
            } else {
                format!("finetuned/{stem}")
            };
            let display = if is_gguf {
                format!("Finetuned · {stem} (GGUF)")
            } else {
                format!("Finetuned · {stem}")
            };
            out.push(DiscoveredModel {
                id: unique_id,
                name: display,
                arch,
                filename: file_name,
                origin: ModelOrigin::LocalFinetuned,
                local_path: Some(path),
                expected_bytes: bytes,
                expected_sha256: None,
                download_url: None,
                default_tap_layers: default_taps,
            });
        }
    }

    Ok(out)
}

/// Auto-discovers lightweight Tier-B downstream head `.safetensors` files in `models/heads/`.
pub fn list_local_heads(models_root: &Path) -> Result<Vec<DiscoveredHead>> {
    let heads_dir = models_root.join("heads");
    if !heads_dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut files: Vec<PathBuf> = fs::read_dir(&heads_dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
        })
        .collect();
    files.sort();

    let mut out = Vec::with_capacity(files.len());
    for path in files {
        let stem = path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let meta_path = path.with_file_name(format!("{stem}.head.json"));
        let (task, arch) = if meta_path.is_file()
            && let Ok(v) = fs::read(&meta_path)
                .ok()
                .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
                .ok_or(())
        {
            (
                v.get("task").and_then(|s| s.as_str()).map(str::to_owned),
                v.get("arch").and_then(|s| s.as_str()).map(str::to_owned),
            )
        } else {
            (infer_task_hint(&stem), None)
        };
        out.push(DiscoveredHead {
            id: stem,
            path,
            task,
            arch,
        });
    }
    Ok(out)
}

/// Resolves a model argument that may be an existing `.safetensors`/`.gguf` path,
/// a catalog/finetuned ID, or an exact catalog filename.
///
/// When `auto_download` is `true` and the model is a catalog ID not yet cached locally,
/// streams and SHA-256 verifies it automatically.
pub fn resolve_model_path(
    models_root: &Path,
    spec: &str,
    auto_download: bool,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(DownloadProgress),
) -> Result<PathBuf> {
    let as_path = Path::new(spec);
    if as_path.is_file() {
        return Ok(as_path.to_path_buf());
    }

    let models = list_available_models(models_root)?;
    let found = models
        .iter()
        .find(|m| m.id == spec || m.filename == spec || m.id.ends_with(&format!("/{spec}")))
        .with_context(|| {
            let known: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
            format!("unknown model '{spec}'; available: {}", known.join(", "))
        })?;

    if let Some(local) = &found.local_path
        && local.is_file()
    {
        if let Some(expected_sha) = &found.expected_sha256 {
            let actual = crate::run_bundle::sha256_file(local)?;
            ensure!(
                actual.eq_ignore_ascii_case(expected_sha),
                "cached weight {} failed SHA-256 check (expected {expected_sha}, got {actual}); delete it to re-download",
                local.display()
            );
        }
        return Ok(local.clone());
    }

    ensure!(
        auto_download,
        "model '{}' is not cached in {}; run `rime-360-jepa-cli models download {}`",
        found.id,
        models_root.display(),
        found.id
    );
    download_catalog_model(models_root, &found.id, cancel, &mut on_progress)
}

/// Streams a catalog weight into `<filename>.part`, verifies byte size + SHA-256, and atomically renames.
pub fn download_catalog_model(
    models_root: &Path,
    model_id: &str,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(DownloadProgress),
) -> Result<PathBuf> {
    let catalog = load_catalog(models_root)?;
    let entry = catalog
        .pretrained
        .iter()
        .chain(catalog.finetuned.iter())
        .find(|m| m.id == model_id || m.filename == model_id)
        .with_context(|| format!("model '{model_id}' not found in catalog.json"))?;

    let target_dir = models_root.join("pretrained");
    fs::create_dir_all(&target_dir)?;
    let final_path = target_dir.join(&entry.filename);

    if final_path.is_file() {
        let actual = crate::run_bundle::sha256_file(&final_path)?;
        if actual.eq_ignore_ascii_case(&entry.sha256) {
            on_progress(DownloadProgress {
                downloaded_bytes: entry.bytes,
                total_bytes: entry.bytes,
            });
            return Ok(final_path);
        }
        bail!(
            "existing file {} has mismatched SHA-256 ({actual} != {}); remove it before retrying",
            final_path.display(),
            entry.sha256
        );
    }

    let part_path = target_dir.join(format!("{}.part", entry.filename));
    let response = ureq::get(&entry.url)
        .call()
        .with_context(|| format!("HTTP GET {}", entry.url))?;
    let mut reader = response.into_body().into_reader();
    let result = stream_verified_to_part(
        &mut reader,
        &part_path,
        entry.bytes,
        &entry.sha256,
        cancel,
        &mut on_progress,
    );
    if let Err(err) = result {
        let _ = fs::remove_file(&part_path);
        return Err(err);
    }

    fs::rename(&part_path, &final_path).with_context(|| {
        format!(
            "atomic rename {} -> {}",
            part_path.display(),
            final_path.display()
        )
    })?;
    Ok(final_path)
}

/// Core verified streaming helper (separated from HTTP for deterministic unit testing).
pub fn stream_verified_to_part(
    reader: &mut impl Read,
    part_path: &Path,
    expected_bytes: u64,
    expected_sha256: &str,
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(DownloadProgress),
) -> Result<()> {
    let mut file = File::create(part_path)
        .with_context(|| format!("create partial download {}", part_path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    let mut downloaded = 0u64;

    loop {
        if cancel.load(Ordering::Acquire) {
            bail!("download cancelled");
        }
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        hasher.update(&buf[..n]);
        downloaded += n as u64;
        on_progress(DownloadProgress {
            downloaded_bytes: downloaded,
            total_bytes: expected_bytes,
        });
    }
    file.flush()?;
    drop(file);

    ensure!(
        downloaded == expected_bytes,
        "download byte size mismatch: expected {expected_bytes}, got {downloaded}"
    );
    let actual_sha = format!("{:x}", hasher.finalize());
    ensure!(
        actual_sha.eq_ignore_ascii_case(expected_sha256),
        "SHA-256 verification failed: expected {expected_sha256}, got {actual_sha}"
    );
    Ok(())
}

fn infer_arch_hint(name: &str) -> String {
    let lower = name.to_ascii_lowercase();
    if lower.contains("vitl") || lower.contains("vit-l") || lower.contains("vit_l") {
        "vit-l".into()
    } else if lower.contains("vitb") || lower.contains("vit-b") || lower.contains("vit_b") {
        "vit-b".into()
    } else {
        "vit-s".into()
    }
}

fn infer_task_hint(name: &str) -> Option<String> {
    let lower = name.to_ascii_lowercase();
    for t in [
        "derain", "dehaze", "denoise", "depth", "normal", "semantic", "scene",
    ] {
        if lower.contains(t) {
            return Some(t.to_string());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn embedded_catalog_has_verified_safetensors_and_gguf_pretrained_entries() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("jepa-cat-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("finetuned"))?;
        fs::create_dir_all(dir.join("heads"))?;
        fs::write(dir.join("finetuned/custom-vitb16.safetensors"), b"dummy")?;
        fs::write(dir.join("finetuned/custom-vits16-q8_0.gguf"), b"GGUF")?;
        fs::write(dir.join("heads/pano_derain_vits.safetensors"), b"dummy")?;

        let models = list_available_models(&dir)?;
        assert_eq!(models.len(), 7);
        assert_eq!(models[0].id, "360-jepa-c-distill-vits16");
        assert_eq!(models[0].expected_bytes, Some(86_407_576));
        assert_eq!(models[0].format_tag(), "SafeTensors");
        assert_eq!(models[1].id, "360-jepa-c-distill-vits16-f16");
        assert_eq!(models[1].expected_bytes, Some(43_339_136));
        assert_eq!(models[1].format_tag(), "GGUF");
        assert_eq!(models[2].id, "360-jepa-c-distill-vits16-q8_0");
        assert_eq!(models[2].expected_bytes, Some(23_432_576));
        assert_eq!(models[2].format_tag(), "GGUF");
        assert_eq!(models[5].origin, ModelOrigin::LocalFinetuned);
        assert_eq!(models[5].arch, "vit-b");
        assert_eq!(models[6].origin, ModelOrigin::LocalFinetuned);
        assert_eq!(models[6].format_tag(), "GGUF");
        assert_eq!(models[6].arch, "vit-s");

        let heads = list_local_heads(&dir)?;
        assert_eq!(heads.len(), 1);
        assert_eq!(heads[0].task.as_deref(), Some("derain"));

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn streaming_verifier_checks_sha256_size_and_cancellation() -> Result<()> {
        let payload = b"hello 360-jepa weights stream".to_vec();
        let sha = crate::run_bundle::sha256_bytes(&payload);
        let part = std::env::temp_dir().join(format!("jepa-dl-{}.part", std::process::id()));

        let cancel = AtomicBool::new(false);
        let mut last = DownloadProgress {
            downloaded_bytes: 0,
            total_bytes: 0,
        };
        stream_verified_to_part(
            &mut Cursor::new(&payload),
            &part,
            payload.len() as u64,
            &sha,
            &cancel,
            &mut |p| last = p,
        )?;
        assert_eq!(last.downloaded_bytes, payload.len() as u64);

        // Wrong checksum fails
        assert!(
            stream_verified_to_part(
                &mut Cursor::new(&payload),
                &part,
                payload.len() as u64,
                &"0".repeat(64),
                &cancel,
                &mut |_| {},
            )
            .is_err()
        );

        // Cancelled fails immediately
        cancel.store(true, Ordering::Release);
        assert!(
            stream_verified_to_part(
                &mut Cursor::new(&payload),
                &part,
                payload.len() as u64,
                &sha,
                &cancel,
                &mut |_| {},
            )
            .is_err()
        );

        let _ = fs::remove_file(&part);
        Ok(())
    }
}
