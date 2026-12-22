//! Tier-C External Heavy-Head Provider Protocol (`jepa360-task-v1`).
//!
//! Supports Tracks 8–10 (periodic ViTDet Mask R-CNN cross-seam circular bounding boxes,
//! instance segmentation, 2D human pose estimation) and custom user PyTorch research heads.
//!
//! Security contract (matching `openrime/RimeScope::runner`):
//! - Never reads an executable path or shell command from any data directory or bundle.
//! - Runs only a local, user-selected executable validated before launch.
//! - Records `request_sha256`, `exe_sha256`, `rgb_sha256`, and optional `features_sha256` in `inputs.json`.
//! - Passes optional pre-extracted `jepa360-vk` features (`features.safetensors`) so providers skip re-running the ViT backbone.
//! - Streams `run.log`, supports timeout & cancellation (terminating the child process tree), and
//!   verifies every declared output artifact's SHA-256 before publishing `manifest.json` (`jepa360-run-v1`).

use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use image::{ImageBuffer, Rgb};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::run_bundle::{
    LoadedRunBundle, OverlayArtifacts, RunBundleWrite, load_run_bundle, save_run_bundle,
    sha256_bytes, sha256_file,
};
use crate::tasks::DownstreamTask;

pub const TASK_PROVIDER_PROTOCOL: &str = "jepa360-task-v1";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProviderRequestV1 {
    pub protocol: String,
    pub version: u32,
    pub task: String,
    pub model_id: String,
    pub arch: String,
    pub width: u32,
    pub height: u32,
    pub rgb_erp_path: String,
    pub rgb_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub features_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub features_sha256: Option<String>,
    pub output_dir: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProviderResponseV1 {
    pub protocol: String,
    pub version: u32,
    pub request_sha256: String,
    pub task: String,
    pub provider_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jepa_rgb_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jepa_rgb_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlays_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlays_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth_unit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metrics: Option<serde_json::Value>,
}

/// Configuration for launching a trusted local `jepa360-task-v1` external provider.
pub struct ProviderLaunch<'a> {
    pub executable: &'a Path,
    pub output_dir: &'a Path,
    pub task: DownstreamTask,
    pub model_id: &'a str,
    pub arch: &'a str,
    pub width: u32,
    pub height: u32,
    pub rgb_erp: &'a [u8],
    pub features_bytes: Option<&'a [u8]>,
    pub timeout_secs: u64,
}

fn validate_executable(path: &Path) -> Result<PathBuf> {
    ensure!(
        path.is_file(),
        "select a local executable provider: {}",
        path.display()
    );
    #[cfg(windows)]
    ensure!(
        path.extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("exe")),
        "on Windows, only native .exe executables are permitted for jepa360-task-v1"
    );
    Ok(fs::canonicalize(path)?)
}

fn validate_rel_filename(name: &str) -> Result<()> {
    let p = Path::new(name);
    ensure!(
        !name.is_empty()
            && !p.is_absolute()
            && p.components()
                .all(|c| matches!(c, std::path::Component::Normal(_))),
        "unsafe relative output filename from provider: {name}"
    );
    Ok(())
}

fn execute_process(
    cmd: &mut Command,
    dir: &Path,
    timeout_secs: u64,
    stop: &AtomicBool,
    notify: &mut impl FnMut(String),
) -> Result<()> {
    ensure!(!stop.load(Ordering::Acquire), "cancelled");
    let log_path = dir.join("run.log");
    let out = File::options().append(true).create(true).open(&log_path)?;
    let mut reader = File::open(&log_path)?;
    io::Seek::seek(&mut reader, io::SeekFrom::End(0))?;
    notify(format!("Running {cmd:?}"));

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }

    let started = Instant::now();
    let mut child = cmd
        .current_dir(dir)
        .stdin(Stdio::null())
        .stdout(out.try_clone()?)
        .stderr(out)
        .spawn()
        .context("failed to spawn jepa360-task-v1 provider")?;

    let mut buf = [0u8; 8192];
    loop {
        if stop.load(Ordering::Acquire) || started.elapsed().as_secs() >= timeout_secs {
            terminate_tree(&mut child);
            let _ = child.wait();
            bail!(if stop.load(Ordering::Acquire) {
                "cancelled"
            } else {
                "timeout"
            });
        }
        let status = child.try_wait()?;
        if let Ok(n) = reader.read(&mut buf)
            && n > 0
        {
            notify(String::from_utf8_lossy(&buf[..n]).into_owned());
            continue;
        }
        if let Some(s) = status {
            ensure!(s.success(), "provider exited with {s}; see run.log");
            break;
        }
        std::thread::sleep(Duration::from_millis(60));
    }
    Ok(())
}

fn terminate_tree(child: &mut std::process::Child) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let _ = Command::new(
            PathBuf::from(std::env::var_os("SystemRoot").unwrap_or_else(|| "C:/Windows".into()))
                .join("System32/taskkill.exe"),
        )
        .args(["/PID", &child.id().to_string(), "/T", "/F"])
        .creation_flags(0x0800_0000)
        .output();
    }
    #[cfg(unix)]
    {
        let _ = Command::new("/bin/kill")
            .args(["-KILL", "--", &format!("-{}", child.id())])
            .status();
    }
    let _ = child.kill();
}

/// Runs a trusted local `jepa360-task-v1` provider, verifies all SHA-256 digests, and writes a
/// verified `jepa360-run-v1` bundle inside `launch.output_dir`.
pub fn run_external_provider(
    launch: &ProviderLaunch<'_>,
    stop: &AtomicBool,
    mut notify: impl FnMut(String),
) -> Result<LoadedRunBundle> {
    ensure!(
        (1..=86_400).contains(&launch.timeout_secs),
        "provider timeout must be in 1..=86400 seconds"
    );
    let exe = validate_executable(launch.executable)?;
    fs::create_dir(launch.output_dir).with_context(|| {
        format!(
            "a new output directory is required: {}",
            launch.output_dir.display()
        )
    })?;
    let root = std::path::absolute(launch.output_dir)?;

    let work = (|| -> Result<LoadedRunBundle> {
        let rgb_path = root.join("input_rgb_erp.png");
        let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
            ImageBuffer::from_raw(launch.width, launch.height, launch.rgb_erp.to_vec())
                .context("invalid RGB ERP buffer")?;
        img.save(&rgb_path)?;
        let rgb_sha = sha256_file(&rgb_path)?;

        let (features_path, features_sha) = if let Some(feat_bytes) = launch.features_bytes {
            let p = root.join("input_features.safetensors");
            fs::write(&p, feat_bytes)?;
            (
                Some("input_features.safetensors".to_string()),
                Some(sha256_bytes(feat_bytes)),
            )
        } else {
            (None, None)
        };

        let request = ProviderRequestV1 {
            protocol: TASK_PROVIDER_PROTOCOL.into(),
            version: 1,
            task: launch.task.slug().into(),
            model_id: launch.model_id.into(),
            arch: launch.arch.into(),
            width: launch.width,
            height: launch.height,
            rgb_erp_path: "input_rgb_erp.png".into(),
            rgb_sha256: rgb_sha.clone(),
            features_path: features_path.clone(),
            features_sha256: features_sha.clone(),
            output_dir: ".".into(),
        };
        let req_path = root.join("request.json");
        fs::write(&req_path, serde_json::to_vec_pretty(&request)?)?;
        let req_sha = sha256_file(&req_path)?;

        let inputs_meta = json!({
            "protocol": TASK_PROVIDER_PROTOCOL,
            "version": 1,
            "task": launch.task.slug(),
            "request_sha256": req_sha,
            "exe_sha256": sha256_file(&exe)?,
            "rgb_sha256": rgb_sha,
            "features_sha256": features_sha,
            "width": launch.width,
            "height": launch.height,
        });
        fs::write(
            root.join("inputs.json"),
            serde_json::to_vec_pretty(&inputs_meta)?,
        )?;

        execute_process(
            Command::new(&exe).arg("--jepa360-request").arg(&req_path),
            &root,
            launch.timeout_secs,
            stop,
            &mut notify,
        )?;

        ensure!(
            sha256_file(&req_path)? == req_sha,
            "provider modified request.json during execution"
        );

        let resp_path = root.join("response.json");
        let resp: ProviderResponseV1 = serde_json::from_reader(
            File::open(&resp_path).context("provider did not emit response.json")?,
        )?;
        ensure!(
            resp.protocol == TASK_PROVIDER_PROTOCOL
                && resp.version == 1
                && resp.request_sha256 == req_sha
                && resp.task == launch.task.slug(),
            "provider response identity or request_sha256 mismatch"
        );

        let jepa_rgb = if let Some(rel) = &resp.jepa_rgb_file {
            validate_rel_filename(rel)?;
            let expected = resp
                .jepa_rgb_sha256
                .as_deref()
                .context("missing jepa_rgb_sha256")?;
            let p = root.join(rel);
            ensure!(
                sha256_file(&p)?.eq_ignore_ascii_case(expected),
                "provider jepa_rgb SHA-256 mismatch"
            );
            let loaded = image::open(&p)?.to_rgb8();
            ensure!(
                loaded.width() == launch.width && loaded.height() == launch.height,
                "provider jepa_rgb dimensions mismatch"
            );
            Some(loaded.into_raw())
        } else {
            None
        };

        let overlays: OverlayArtifacts = if let Some(rel) = &resp.overlays_file {
            validate_rel_filename(rel)?;
            let expected = resp
                .overlays_sha256
                .as_deref()
                .context("missing overlays_sha256")?;
            let p = root.join(rel);
            ensure!(
                sha256_file(&p)?.eq_ignore_ascii_case(expected),
                "provider overlays SHA-256 mismatch"
            );
            serde_json::from_slice(&fs::read(&p)?)?
        } else {
            OverlayArtifacts::default()
        };

        let depth_f32 = if let Some(rel) = &resp.depth_file {
            validate_rel_filename(rel)?;
            let expected = resp
                .depth_sha256
                .as_deref()
                .context("missing depth_sha256")?;
            let p = root.join(rel);
            ensure!(
                sha256_file(&p)?.eq_ignore_ascii_case(expected),
                "provider depth SHA-256 mismatch"
            );
            let bytes = fs::read(&p)?;
            let n = launch.width as usize * launch.height as usize;
            ensure!(bytes.len() == n * 4, "provider depth byte length mismatch");
            let vals: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            ensure!(
                vals.iter().all(|v| v.is_finite()),
                "non-finite provider depth"
            );
            Some(vals)
        } else {
            None
        };

        let depth_unit = resp.depth_unit.as_deref().unwrap_or("relative");
        let head_status = format!("External Provider · {}", resp.provider_name);

        save_run_bundle(
            &root,
            &RunBundleWrite {
                task: launch.task.slug(),
                model_id: launch.model_id,
                arch: launch.arch,
                head_status: &head_status,
                source_label: Some("external-provider"),
                pts_us: None,
                width: launch.width,
                height: launch.height,
                rgb_erp: launch.rgb_erp,
                jepa_rgb: jepa_rgb.as_deref(),
                depth_f32: depth_f32.as_deref().map(|d| (d, depth_unit)),
                normal_f32: None,
                semantic_u8: None,
                features_bytes: launch.features_bytes,
                overlays: Some(&overlays),
                metrics: resp.metrics.as_ref(),
            },
        )?;
        load_run_bundle(&root)
    })();

    if let Err(err) = &work {
        let _ = fs::write(root.join("failure.txt"), format!("{err:#}"));
    }
    work
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancelled_provider_does_not_launch() {
        let stop = AtomicBool::new(true);
        let mut cmd = Command::new("nonexistent");
        let err = execute_process(&mut cmd, Path::new("."), 30, &stop, &mut |_| {}).unwrap_err();
        assert_eq!(err.to_string(), "cancelled");
    }

    #[test]
    fn rejects_path_traversal_in_provider_filenames() {
        assert!(validate_rel_filename("overlays.json").is_ok());
        assert!(validate_rel_filename("../escape.json").is_err());
        assert!(validate_rel_filename("/abs/path.png").is_err());
    }
}
