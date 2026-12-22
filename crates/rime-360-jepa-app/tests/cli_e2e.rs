//! End-to-end integration tests for `rime-360-jepa-cli` covering models catalog, stitch,
//! encode (4-layer taps), run (Tier A/B), eval (WS-PSNR/WS-SSIM & SO(3)), and hardware bench.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use anyhow::Result;
use image::{ImageBuffer, Rgb};

fn cli_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_rime-360-jepa-cli"))
}

#[test]
fn cli_models_list_and_stitch_work_headless() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("rime-cli-e2e-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;

    // 0. --version reports package version
    let ver = Command::new(cli_bin()).arg("--version").output()?;
    assert!(
        ver.status.success(),
        "--version failed: {}",
        String::from_utf8_lossy(&ver.stderr)
    );
    let ver_stdout = String::from_utf8_lossy(&ver.stdout);
    assert!(
        ver_stdout.contains(env!("CARGO_PKG_VERSION")),
        "unexpected --version output: {ver_stdout}"
    );

    // 1. models list --json
    let out = Command::new(cli_bin())
        .args(["models", "list", "--json"])
        .output()?;
    assert!(
        out.status.success(),
        "models list failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let list_json: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    let models = list_json["models"].as_array().unwrap();
    assert!(models.len() >= 5);
    assert!(
        models
            .iter()
            .any(|m| m["id"] == "360-jepa-c-distill-vits16-f16" && m["format"] == "GGUF")
    );
    assert!(
        models
            .iter()
            .any(|m| m["id"] == "360-jepa-c-distill-vits16-q8_0" && m["format"] == "GGUF")
    );

    // 2. stitch a synthetic 2:1 ERP image -> output PNG
    let src_img = dir.join("input_erp.png");
    let img = ImageBuffer::from_fn(128, 64, |x, y| {
        Rgb([(x * 2) as u8, (y * 4) as u8, ((x + y) % 255) as u8])
    });
    img.save(&src_img)?;
    let stitched = dir.join("stitched.png");
    let st_out = Command::new(cli_bin())
        .args([
            "stitch",
            src_img.to_str().unwrap(),
            "--out",
            stitched.to_str().unwrap(),
            "--width",
            "128",
            "--height",
            "64",
        ])
        .output()?;
    assert!(
        st_out.status.success(),
        "stitch failed: {}",
        String::from_utf8_lossy(&st_out.stderr)
    );
    assert!(stitched.is_file());

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[cfg(feature = "gui")]
#[test]
fn desktop_binary_reports_version_and_help_headless() -> Result<()> {
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_rime-360-jepa"));
    let ver = Command::new(&bin).arg("--version").output()?;
    assert!(
        ver.status.success(),
        "desktop --version failed: {}",
        String::from_utf8_lossy(&ver.stderr)
    );
    let ver_stdout = String::from_utf8_lossy(&ver.stdout);
    assert!(
        ver_stdout.contains(env!("CARGO_PKG_VERSION")),
        "unexpected desktop --version output: {ver_stdout}"
    );

    let help = Command::new(&bin).arg("--help").output()?;
    assert!(
        help.status.success(),
        "desktop --help failed: {}",
        String::from_utf8_lossy(&help.stderr)
    );
    Ok(())
}

#[test]
fn gpu_hardware_cli_encode_run_eval_and_bench() -> Result<()> {
    // Check if a GPU adapter is available on this runner
    let probe = Command::new(cli_bin()).args(["info", "--json"]).output()?;
    if !probe.status.success() {
        return Ok(());
    }
    let dir = std::env::temp_dir().join(format!("rime-cli-gpu-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;

    let src_img = dir.join("pano.png");
    let img = ImageBuffer::from_fn(256, 128, |x, y| {
        Rgb([
            ((x * 3) % 255) as u8,
            ((y * 2) % 255) as u8,
            (((x ^ y) * 5) % 255) as u8,
        ])
    });
    img.save(&src_img)?;

    // 1. encode with 4-layer intermediate taps
    let enc_dir = dir.join("encoded");
    let enc = Command::new(cli_bin())
        .args([
            "encode",
            src_img.to_str().unwrap(),
            "--model",
            "deterministic:vit-s",
            "--tap-layers",
            "3,6,9,12",
            "--out",
            enc_dir.to_str().unwrap(),
        ])
        .output()?;
    assert!(
        enc.status.success(),
        "encode failed: {}",
        String::from_utf8_lossy(&enc.stderr)
    );
    assert!(enc_dir.join("frame_000000.safetensors").is_file());

    // 2. run derain (exercises 4-layer tap + circular-padded restoration decoder + WS-PSNR/WS-SSIM)
    let run_dir = dir.join("run_derain");
    let run = Command::new(cli_bin())
        .args([
            "run",
            src_img.to_str().unwrap(),
            "--model",
            "deterministic:vit-s",
            "--task",
            "derain",
            "--out",
            run_dir.to_str().unwrap(),
        ])
        .output()?;
    assert!(
        run.status.success(),
        "run derain failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(run_dir.join("manifest.json").is_file());

    // 3. eval with SO(3) pitch rotation
    let eval = Command::new(cli_bin())
        .args([
            "eval",
            run_dir.to_str().unwrap(),
            "--rotate-axis",
            "pitch",
            "--rotate-deg",
            "45",
            "--model",
            "deterministic:vit-s",
            "--json",
        ])
        .output()?;
    assert!(
        eval.status.success(),
        "eval failed: {}",
        String::from_utf8_lossy(&eval.stderr)
    );
    let eval_json: serde_json::Value = serde_json::from_slice(&eval.stdout)?;
    assert_eq!(eval_json["sha256_verified"], true);
    assert!(
        eval_json["equivariance"]["overall_cosine"]
            .as_f64()
            .is_some()
    );

    // 4. bench --arch vit-s --iters 3 --warmup 1 --json
    let bench = Command::new(cli_bin())
        .args([
            "bench", "--arch", "vit-s", "--iters", "3", "--warmup", "1", "--json",
        ])
        .output()?;
    assert!(
        bench.status.success(),
        "bench failed: {}",
        String::from_utf8_lossy(&bench.stderr)
    );
    let bench_json: serde_json::Value = serde_json::from_slice(&bench.stdout)?;
    assert_eq!(bench_json["arch"], "vit-s");
    assert!(bench_json["median_ms"].as_f64().unwrap_or(0.0) > 0.0);

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
