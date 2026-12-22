//! Headless CLI (`rime-360-jepa-cli`) for Vulkan probe, model catalog downloads, Direct Stitch ERP
//! export, multi-layer feature encoding, 360RepBench downstream runs, spherical evaluation, and benchmarks.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, Subcommand};
use image::{ImageBuffer, Rgb};
use rime_360_jepa_core::{
    DownstreamTask, JepaShimEngine, ProviderLaunch, RunBundleWrite, TaskConfig, TierPreference,
    VitArch, VitWeights, compute_spherical_quality, create_jepa_gpu, default_tap_layers,
    download_catalog_model, list_available_models, list_local_heads, load_run_bundle,
    load_vit_weights, resolve_model_path, resolve_models_root, run_external_provider,
    run_native_task, save_run_bundle, serialize_features_safetensors,
};
use rime_360_jepa_pano::{MediaSource, StitchParams, stitch_erp_cpu};

#[derive(Parser)]
#[command(
    name = "rime-360-jepa-cli",
    version,
    about = "Headless 360-JEPA panoramic stitching, feature encoding, restoration, perception, and evaluation CLI"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Probe Vulkan/wgpu adapter, cooperative matrix WMMA tier, and resolved models directory.
    Info {
        #[arg(long, default_value = "auto")]
        tier: String,
        #[arg(long)]
        json: bool,
    },
    /// Inspect and download models from `models/catalog.json` or discover local finetuned/head weights.
    Models {
        #[command(subcommand)]
        action: ModelsCmd,
    },
    /// Direct-stitch an INSV/OSV/RIMV/LRP/ERP input frame into a Neutral 2:1 ERP PNG.
    Stitch {
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        pts_us: Option<i64>,
        #[arg(long)]
        calib: Option<PathBuf>,
        #[arg(long, default_value_t = 2048)]
        width: u32,
        #[arg(long, default_value_t = 1024)]
        height: u32,
        #[arg(long)]
        swap_eyes: bool,
        #[arg(long)]
        stabilize: bool,
    },
    /// Extract CLS + [16,32,D] patch features (and optional 4-layer intermediate taps) as `.safetensors`.
    Encode {
        input: PathBuf,
        /// Catalog model ID, path to `.safetensors`/`.gguf`, or `deterministic:vit-s|vit-b|vit-l`.
        #[arg(long)]
        model: String,
        #[arg(long)]
        out: PathBuf,
        /// Optional frame range `start:end:step` (e.g. `0:100:5`). Defaults to frame 0.
        #[arg(long)]
        frames: Option<String>,
        /// Optional comma-separated 1-indexed tap layers (e.g. `3,6,9,12` or `6,12,18,24`).
        #[arg(long)]
        tap_layers: Option<String>,
        #[arg(long)]
        calib: Option<PathBuf>,
        #[arg(long, default_value = "auto")]
        tier: String,
    },
    /// Execute a Tier-A/B native downstream task or Tier-C external provider and save `jepa360-run-v1`.
    Run {
        input: PathBuf,
        /// Catalog model ID, path to `.safetensors`/`.gguf`, or `deterministic:vit-s|vit-b|vit-l`.
        #[arg(long)]
        model: String,
        #[arg(long)]
        task: String,
        #[arg(long)]
        head: Option<PathBuf>,
        #[arg(long)]
        provider: Option<PathBuf>,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        calib: Option<PathBuf>,
        #[arg(long)]
        pts_us: Option<i64>,
        #[arg(long, default_value = "auto")]
        tier: String,
        /// Virtual SO(3) rotation `yaw,pitch,roll` in degrees for equivariance/polar semantic tasks.
        #[arg(long, default_value = "0,30,0")]
        rotate_deg: String,
        #[arg(long)]
        residual_x4: bool,
        #[arg(long, default_value_t = 300)]
        timeout_secs: u64,
    },
    /// Verify a `jepa360-run-v1` bundle and evaluate spherical WS-PSNR/WS-SSIM & SO(3) consistency.
    Eval {
        run_dir: PathBuf,
        /// Optional ground-truth image file or directory containing `rgb_erp.png`.
        #[arg(long)]
        gt: Option<PathBuf>,
        #[arg(long)]
        rotate_axis: Option<String>,
        #[arg(long, default_value_t = 45.0)]
        rotate_deg: f64,
        #[arg(long)]
        model: Option<String>,
        #[arg(long, default_value = "auto")]
        tier: String,
        #[arg(long)]
        json: bool,
    },
    /// Benchmark 360-JEPA ViT encoder latency and throughput using GPU `TIMESTAMP_QUERY`.
    Bench {
        #[arg(long, default_value = "vit-s")]
        arch: String,
        #[arg(long, default_value_t = 30)]
        iters: u32,
        #[arg(long, default_value_t = 5)]
        warmup: u32,
        #[arg(long)]
        weights: Option<PathBuf>,
        #[arg(long, default_value = "auto")]
        tier: String,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum ModelsCmd {
    /// List official catalog backbones, cached status, local `finetuned/`, and `heads/`.
    List {
        #[arg(long)]
        json: bool,
    },
    /// Download and SHA-256 verify a model from `models/catalog.json`.
    Download { id: String },
}

fn load_shim(model_spec: &str, tier: TierPreference) -> Result<JepaShimEngine> {
    let gpu = create_jepa_gpu(tier)?;
    if let Some(arch_slug) = model_spec.strip_prefix("deterministic:") {
        let arch = VitArch::from_slug(arch_slug)?;
        return JepaShimEngine::from_weights(
            gpu,
            model_spec.to_string(),
            VitWeights::deterministic(arch),
        );
    }
    let models_root = resolve_models_root();
    let cancel = AtomicBool::new(false);
    let mut last_pct = 101u32;
    let path = resolve_model_path(&models_root, model_spec, true, &cancel, |p| {
        let pct = (p.fraction() * 100.0).floor() as u32;
        if pct != last_pct && (pct.is_multiple_of(5) || pct == 100) {
            eprintln!(
                "Downloading {model_spec}: {pct}% ({:.1} / {:.1} MiB)",
                p.downloaded_bytes as f64 / (1024.0 * 1024.0),
                p.total_bytes as f64 / (1024.0 * 1024.0)
            );
            last_pct = pct;
        }
    })?;
    JepaShimEngine::from_file(gpu, model_spec.to_string(), &path)
}

fn parse_frame_range(spec: Option<&str>, total_items: usize) -> Result<Vec<usize>> {
    let Some(s) = spec else {
        return Ok(vec![0]);
    };
    let parts: Vec<&str> = s.split(':').collect();
    match parts.as_slice() {
        [idx] => Ok(vec![idx.parse::<usize>()?]),
        [start, end] => {
            let a = start.parse::<usize>()?;
            let b = end.parse::<usize>()?.min(total_items);
            ensure!(a < b, "empty frame range {s}");
            Ok((a..b).collect())
        }
        [start, end, step] => {
            let a = start.parse::<usize>()?;
            let b = end.parse::<usize>()?.min(total_items);
            let st = step.parse::<usize>()?;
            ensure!(st > 0 && a < b, "invalid frame slice {s}");
            Ok((a..b).step_by(st).collect())
        }
        _ => bail!("invalid --frames slice '{s}' (expected N, start:end, or start:end:step)"),
    }
}

fn parse_tap_layers(spec: Option<&str>) -> Result<Vec<usize>> {
    let Some(s) = spec else {
        return Ok(Vec::new());
    };
    s.split(',')
        .filter(|p| !p.trim().is_empty())
        .map(|p| p.trim().parse::<usize>().context("invalid tap layer index"))
        .collect()
}

fn parse_rot3(spec: &str) -> Result<[f32; 3]> {
    let vals: Vec<f32> = spec
        .split(',')
        .map(|p| p.trim().parse::<f32>())
        .collect::<std::result::Result<_, _>>()
        .context("expected yaw,pitch,roll degrees")?;
    ensure!(vals.len() == 3, "expected 3 comma-separated angles");
    Ok([vals[0], vals[1], vals[2]])
}

fn resolve_gt_rgb(gt_path: &Path, expected_w: u32, expected_h: u32) -> Result<Vec<u8>> {
    let img_path = if gt_path.is_dir() {
        let cand = gt_path.join("rgb_erp.png");
        ensure!(cand.is_file(), "no rgb_erp.png in {}", gt_path.display());
        cand
    } else {
        gt_path.to_path_buf()
    };
    let img = image::open(&img_path)?.to_rgb8();
    if img.width() == expected_w && img.height() == expected_h {
        Ok(img.into_raw())
    } else {
        let erp = rime_360_jepa_pano::ErpImage::new(img.width(), img.height(), img.into_raw())?;
        Ok(erp.resize_erp(expected_w, expected_h).rgb)
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Info { tier, json } => {
            let pref = TierPreference::from_cli_str(&tier)?;
            let gpu = create_jepa_gpu(pref)?;
            let models_root = resolve_models_root();
            if json {
                let val = serde_json::json!({
                    "adapter": gpu.adapter_info.name,
                    "backend": format!("{:?}", gpu.adapter_info.backend),
                    "driver": gpu.adapter_info.driver,
                    "driver_info": gpu.adapter_info.driver_info,
                    "tier": gpu.tier.slug(),
                    "tier_name": gpu.tier.name(),
                    "features": {
                        "f16": gpu.has_f16(),
                        "subgroup": gpu.has_subgroup(),
                        "coopmat": gpu.has_coopmat(),
                        "passthrough": gpu.has_passthrough(),
                        "timestamp_query": gpu.has_timestamp_query(),
                    },
                    "coop_matrix_configs": gpu.coop_matrix_props.len(),
                    "models_root": models_root,
                });
                println!("{}", serde_json::to_string_pretty(&val)?);
            } else {
                println!("Adapter:     {}", gpu.adapter_info.name);
                println!("Backend:     {:?}", gpu.adapter_info.backend);
                println!(
                    "Driver:      {} ({})",
                    gpu.adapter_info.driver, gpu.adapter_info.driver_info
                );
                println!("Tier:        {} ({})", gpu.tier.name(), gpu.tier.slug());
                println!(
                    "Features:    f16={} subgroup={} coopmat={} passthrough={} timestamp={}",
                    gpu.has_f16(),
                    gpu.has_subgroup(),
                    gpu.has_coopmat(),
                    gpu.has_passthrough(),
                    gpu.has_timestamp_query(),
                );
                println!("CoopMat:     {} configs", gpu.coop_matrix_props.len());
                println!("Models root: {}", models_root.display());
            }
        }
        Cmd::Models { action } => {
            let root = resolve_models_root();
            match action {
                ModelsCmd::List { json } => {
                    let models = list_available_models(&root)?;
                    let heads = list_local_heads(&root)?;
                    if json {
                        let out = serde_json::json!({
                            "models_root": root,
                            "models": models.iter().map(|m| serde_json::json!({
                                "id": m.id,
                                "name": m.name,
                                "arch": m.arch,
                                "format": m.format_tag(),
                                "filename": m.filename,
                                "cached": m.is_cached(),
                                "path": m.local_path,
                                "bytes": m.expected_bytes,
                                "sha256": m.expected_sha256,
                            })).collect::<Vec<_>>(),
                            "heads": heads.iter().map(|h| serde_json::json!({
                                "id": h.id,
                                "path": h.path,
                                "task": h.task,
                                "arch": h.arch,
                            })).collect::<Vec<_>>(),
                        });
                        println!("{}", serde_json::to_string_pretty(&out)?);
                    } else {
                        println!("Models root: {}", root.display());
                        for m in &models {
                            let status = if m.is_cached() { "CACHED" } else { "REMOTE" };
                            let mb = m
                                .expected_bytes
                                .map(|b| format!("{:.1} MiB", b as f64 / (1024.0 * 1024.0)))
                                .unwrap_or_else(|| "-".into());
                            println!(
                                "  [{status:6}] {:34} {:6} {:>10}  {}",
                                m.id, m.arch, mb, m.name
                            );
                        }
                        if !heads.is_empty() {
                            println!("Local heads:");
                            for h in &heads {
                                println!(
                                    "  [HEAD  ] {:34} task={}",
                                    h.id,
                                    h.task.as_deref().unwrap_or("unspecified")
                                );
                            }
                        }
                    }
                }
                ModelsCmd::Download { id } => {
                    let cancel = AtomicBool::new(false);
                    let mut last_pct = 101u32;
                    let saved = download_catalog_model(&root, &id, &cancel, |p| {
                        let pct = (p.fraction() * 100.0).floor() as u32;
                        if pct != last_pct && (pct.is_multiple_of(5) || pct == 100) {
                            eprintln!(
                                "Downloading {id}: {pct}% ({:.1} / {:.1} MiB)",
                                p.downloaded_bytes as f64 / (1024.0 * 1024.0),
                                p.total_bytes as f64 / (1024.0 * 1024.0)
                            );
                            last_pct = pct;
                        }
                    })?;
                    println!("Verified and cached: {}", saved.display());
                }
            }
        }
        Cmd::Stitch {
            input,
            out,
            pts_us,
            calib,
            width,
            height,
            swap_eyes,
            stabilize,
        } => {
            let src = MediaSource::open(&input, calib.as_deref(), width.max(1024) as usize)?;
            let frame = src.load_frame(0, pts_us)?;
            let stab_q = if stabilize {
                src.calibration().stabilization_quat_at(frame.pts_us)
            } else {
                None
            };
            let erp = stitch_erp_cpu(
                &frame,
                &src.calibration().direct,
                StitchParams {
                    seam_width: 0.07,
                    swap_eyes,
                    stabilization_quat: stab_q,
                    packed_side_by_side: frame.packed_side_by_side,
                },
                width,
                height,
            )?;
            if let Some(parent) = out.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
                ImageBuffer::from_raw(erp.width, erp.height, erp.rgb)
                    .context("invalid stitched ERP buffer")?;
            img.save(&out)?;
            println!(
                "Stitched [{}] -> {} ({}x{}, pts={} us)",
                src.calibration().badge(),
                out.display(),
                width,
                height,
                frame.pts_us
            );
        }
        Cmd::Encode {
            input,
            model,
            out,
            frames,
            tap_layers,
            calib,
            tier,
        } => {
            let pref = TierPreference::from_cli_str(&tier)?;
            let mut shim = load_shim(&model, pref)?;
            let src = MediaSource::open(&input, calib.as_deref(), 1024)?;
            let indices = parse_frame_range(frames.as_deref(), src.item_count())?;
            let taps_req = parse_tap_layers(tap_layers.as_deref())?;
            fs::create_dir_all(&out)?;

            let mut records = Vec::new();
            for idx in indices {
                let frame = src.load_frame(idx, None)?;
                let erp = stitch_erp_cpu(
                    &frame,
                    &src.calibration().direct,
                    StitchParams {
                        packed_side_by_side: frame.packed_side_by_side,
                        ..Default::default()
                    },
                    512,
                    256,
                )?;
                let chw = erp.to_jepa_chw_f32();
                let d = shim.arch().hidden_size();
                let (feat_bytes, ms, used_taps) = if taps_req.is_empty() {
                    let enc = shim.encode(&chw)?;
                    let bytes = serialize_features_safetensors(
                        &enc.cls_token,
                        &enc.patch_features,
                        d,
                        None,
                        shim.arch().slug(),
                    )?;
                    (bytes, enc.gpu_ms.unwrap_or(0.0), Vec::new())
                } else {
                    let tapped = shim.encode_with_taps(&chw, &taps_req)?;
                    let bytes = serialize_features_safetensors(
                        &tapped.cls_token,
                        &tapped.last_patch_hwc,
                        d,
                        Some((&tapped.tap_layers, &tapped.taps_chw)),
                        shim.arch().slug(),
                    )?;
                    (bytes, tapped.wall_ms, tapped.tap_layers)
                };
                let fname = format!("frame_{idx:06}.safetensors");
                fs::write(out.join(&fname), &feat_bytes)?;
                records.push(serde_json::json!({
                    "frame_index": idx,
                    "pts_us": frame.pts_us,
                    "file": fname,
                    "hidden_size": d,
                    "tap_layers": used_taps,
                    "ms": ms,
                }));
            }
            let index = serde_json::json!({
                "model": model,
                "arch": shim.arch().slug(),
                "tier": shim.gpu.tier.slug(),
                "source": src.calibration().badge(),
                "frames": records,
            });
            fs::write(
                out.join("encode_index.json"),
                serde_json::to_vec_pretty(&index)?,
            )?;
            println!(
                "Encoded {} frame(s) ({}, {}) -> {}",
                records.len(),
                shim.arch().slug(),
                shim.gpu.tier.slug(),
                out.display()
            );
        }
        Cmd::Run {
            input,
            model,
            task,
            head,
            provider,
            out,
            calib,
            pts_us,
            tier,
            rotate_deg,
            residual_x4,
            timeout_secs,
        } => {
            let task_kind = DownstreamTask::from_cli_str(&task)?;
            let pref = TierPreference::from_cli_str(&tier)?;
            let mut shim = load_shim(&model, pref)?;
            let src = MediaSource::open(&input, calib.as_deref(), 1024)?;
            let frame = src.load_frame(0, pts_us)?;
            let erp = stitch_erp_cpu(
                &frame,
                &src.calibration().direct,
                StitchParams {
                    packed_side_by_side: frame.packed_side_by_side,
                    ..Default::default()
                },
                512,
                256,
            )?;
            let chw = erp.to_jepa_chw_f32();

            if let Some(provider_exe) = provider {
                let taps = shim.encode_with_taps(&chw, &default_tap_layers(shim.arch()))?;
                let feat_bytes = serialize_features_safetensors(
                    &taps.cls_token,
                    &taps.last_patch_hwc,
                    shim.arch().hidden_size(),
                    Some((&taps.tap_layers, &taps.taps_chw)),
                    shim.arch().slug(),
                )?;
                let stop = AtomicBool::new(false);
                let bundle = run_external_provider(
                    &ProviderLaunch {
                        executable: &provider_exe,
                        output_dir: &out,
                        task: task_kind,
                        model_id: &model,
                        arch: shim.arch().slug(),
                        width: 512,
                        height: 256,
                        rgb_erp: &erp.rgb,
                        features_bytes: Some(&feat_bytes),
                        timeout_secs,
                    },
                    &stop,
                    |line| eprint!("{line}"),
                )?;
                println!(
                    "External run verified -> {} ({}, {} detections, {} skeletons)",
                    bundle.root.display(),
                    bundle.manifest.head_status,
                    bundle.overlays.detections.len(),
                    bundle.overlays.skeletons.len()
                );
                return Ok(());
            }

            let rot = parse_rot3(&rotate_deg)?;
            let res = run_native_task(
                &mut shim,
                &erp.rgb,
                &chw,
                &TaskConfig {
                    task: task_kind,
                    head_path: head,
                    rotation_deg: rot,
                    show_residual_x4: residual_x4,
                    ..Default::default()
                },
            )?;
            let feat_bytes = serialize_features_safetensors(
                &res.cls_token,
                &res.patch_features_hwc,
                res.hidden_size,
                None,
                shim.arch().slug(),
            )?;
            let head_label = res.head_status.label();
            let badge = src.calibration().badge();
            let manifest = save_run_bundle(
                &out,
                &RunBundleWrite {
                    task: task_kind.slug(),
                    model_id: &model,
                    arch: shim.arch().slug(),
                    head_status: &head_label,
                    source_label: Some(&badge),
                    pts_us: Some(frame.pts_us),
                    width: res.width,
                    height: res.height,
                    rgb_erp: &erp.rgb,
                    jepa_rgb: Some(&res.jepa_rgb),
                    depth_f32: res.depth_f32.as_deref().zip(res.depth_unit.as_deref()),
                    normal_f32: res.normal_f32.as_deref(),
                    semantic_u8: res
                        .semantic_u8
                        .as_deref()
                        .map(|s| (s, res.class_names.as_slice())),
                    features_bytes: Some(&feat_bytes),
                    overlays: Some(&res.overlays),
                    metrics: Some(&res.metrics_json),
                },
            )?;
            println!(
                "Saved jepa360-run-v1 -> {} [task={} | {} | {:.1} ms]",
                out.display(),
                manifest.task,
                manifest.head_status,
                res.inference_ms
            );
        }
        Cmd::Eval {
            run_dir,
            gt,
            rotate_axis,
            rotate_deg,
            model,
            tier,
            json,
        } => {
            let bundle = load_run_bundle(&run_dir)?;
            let candidate = bundle.jepa_rgb.as_deref().unwrap_or(&bundle.rgb_erp);
            let reference = match gt.as_deref() {
                Some(gt_path) => {
                    resolve_gt_rgb(gt_path, bundle.manifest.width, bundle.manifest.height)?
                }
                None => bundle.rgb_erp.clone(),
            };
            let quality = compute_spherical_quality(
                bundle.manifest.width as usize,
                bundle.manifest.height as usize,
                &reference,
                candidate,
            )?;

            let mut equivariance_eval = None;
            if let Some(axis) = rotate_axis.as_deref() {
                let rot_deg = match axis.to_ascii_lowercase().as_str() {
                    "yaw" => [rotate_deg as f32, 0.0, 0.0],
                    "pitch" => [0.0, rotate_deg as f32, 0.0],
                    "roll" => [0.0, 0.0, rotate_deg as f32],
                    other => {
                        bail!("invalid --rotate-axis '{other}' (expected yaw, pitch, or roll)")
                    }
                };
                if let Some(model_spec) = model.as_deref() {
                    let pref = TierPreference::from_cli_str(&tier)?;
                    let mut shim = load_shim(model_spec, pref)?;
                    let erp = rime_360_jepa_pano::ErpImage::new(
                        bundle.manifest.width,
                        bundle.manifest.height,
                        bundle.rgb_erp.clone(),
                    )?
                    .resize_erp(512, 256);
                    let chw = erp.to_jepa_chw_f32();
                    let eq = run_native_task(
                        &mut shim,
                        &erp.rgb,
                        &chw,
                        &TaskConfig {
                            task: DownstreamTask::Equivariance,
                            rotation_deg: rot_deg,
                            ..Default::default()
                        },
                    )?;
                    equivariance_eval = eq.equivariance;
                }
            }

            let report = serde_json::json!({
                "bundle": run_dir,
                "protocol": bundle.manifest.protocol,
                "task": bundle.manifest.task,
                "model_id": bundle.manifest.model_id,
                "head_status": bundle.manifest.head_status,
                "sha256_verified": true,
                "spherical_quality": quality,
                "equivariance": equivariance_eval,
            });
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "Verified {} [task={} | model={} | {}]",
                    run_dir.display(),
                    bundle.manifest.task,
                    bundle.manifest.model_id,
                    bundle.manifest.head_status
                );
                let fmt_psnr = |v: Option<f64>| {
                    v.map(|d| format!("{d:.2} dB"))
                        .unwrap_or_else(|| "inf dB".into())
                };
                println!(
                    "  RGB  WS-PSNR / WS-SSIM: all={} ({:.4}) | 0-30°={} | 30-60°={} | 60-90°={}",
                    fmt_psnr(quality.rgb_all.ws_psnr_db),
                    quality.rgb_all.ws_ssim,
                    fmt_psnr(quality.rgb_0_30.ws_psnr_db),
                    fmt_psnr(quality.rgb_30_60.ws_psnr_db),
                    fmt_psnr(quality.rgb_60_90.ws_psnr_db),
                );
                println!(
                    "  Luma WS-PSNR / WS-SSIM: all={} ({:.4}) | 0-30°={} | 30-60°={} | 60-90°={}",
                    fmt_psnr(quality.luma_all.ws_psnr_db),
                    quality.luma_all.ws_ssim,
                    fmt_psnr(quality.luma_0_30.ws_psnr_db),
                    fmt_psnr(quality.luma_30_60.ws_psnr_db),
                    fmt_psnr(quality.luma_60_90.ws_psnr_db),
                );
                if let Some(eq) = equivariance_eval {
                    println!(
                        "  SO(3) Equivariance ({:.1}°): cos={:.5} (0-30°={:.4}, 30-60°={:.4}, 60-90°={:.4}) | median_ang_err={:.2}°",
                        rotate_deg,
                        eq.overall_cosine,
                        eq.lat_0_30_cosine,
                        eq.lat_30_60_cosine,
                        eq.lat_60_90_cosine,
                        eq.median_angular_error_deg
                    );
                }
            }
        }
        Cmd::Bench {
            arch,
            iters,
            warmup,
            weights,
            tier,
            json,
        } => {
            let pref = TierPreference::from_cli_str(&tier)?;
            let gpu = create_jepa_gpu(pref)?;
            let (w, id) = match weights {
                Some(p) => (load_vit_weights(&p)?, p.display().to_string()),
                None => (
                    VitWeights::deterministic(VitArch::from_slug(&arch)?),
                    format!("deterministic:{arch}"),
                ),
            };
            let shim = JepaShimEngine::from_weights(gpu, id, w)?;
            let report = shim.benchmark(warmup, iters)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "bench arch={} tier={} adapter=\"{}\" iters={}",
                    report.arch, report.tier, report.adapter, report.iters
                );
                println!(
                    "  GPU TIMESTAMP_QUERY: median={:.3} ms  p95={:.3} ms  min={:.3} ms  max={:.3} ms",
                    report.median_ms, report.p95_ms, report.min_ms, report.max_ms
                );
                println!(
                    "  Throughput: {:.2} panos/s | {:.2} TFLOP/s (wall_median={:.3} ms)",
                    report.panos_per_sec, report.effective_tflops, report.wall_median_ms
                );
            }
        }
    }
    Ok(())
}
