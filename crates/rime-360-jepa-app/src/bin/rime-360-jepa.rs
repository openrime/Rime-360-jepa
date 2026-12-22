//! Desktop 360-JEPA Studio GUI binary (`rime-360-jepa`).
//!
//! Supported invocations:
//! - `rime-360-jepa`
//! - `rime-360-jepa <INPUT> [--model <ID|PATH>] [--task ...] [--head <PATH>] [--projection ...] [--calib <JSON>] [--tier auto|wmma|f16|f32]`
//! - `rime-360-jepa compare <RUN_A> <RUN_B> [--projection erp|wide]`

use std::path::PathBuf;

use anyhow::{Result, bail};
use clap::{Parser, Subcommand};
use rime_360_jepa_app::studio::{StudioApp, StudioLaunchConfig};
use rime_360_jepa_core::{DownstreamTask, TierPreference};
use rime_360_jepa_pano::ProjectionPreset;

#[derive(Parser)]
#[command(
    name = "rime-360-jepa",
    version,
    about = "360-JEPA Panoramic Restoration, Perception & Spherical Representation Studio"
)]
struct GuiCli {
    #[command(subcommand)]
    sub: Option<GuiSubcommand>,

    /// Optional input media file, image folder, or `jepa360-run-v1` bundle directory.
    input: Option<PathBuf>,

    /// Catalog model ID, path to `.safetensors`/`.gguf`, or `deterministic:vit-s|vit-b|vit-l`.
    #[arg(long)]
    model: Option<String>,

    /// Initial 360-JEPA downstream task (`pca`, `derain`, `dehaze`, `denoise`, `depth`, `normal`, `semantic`, `equivariance`, ...).
    #[arg(long, default_value = "pca")]
    task: String,

    /// Optional trained Tier-B head `.safetensors` path.
    #[arg(long)]
    head: Option<PathBuf>,

    /// Initial projection (`wide`, `ultra-wide`, `dewarp`, `little-planet`, `erp`, `avm`, `raw`).
    #[arg(long, default_value = "wide")]
    projection: String,

    /// Optional calibration sidecar JSON override.
    #[arg(long)]
    calib: Option<PathBuf>,

    /// Compute tier override (`auto`, `wmma`, `f16`, `f32`).
    #[arg(long, default_value = "auto")]
    tier: String,
}

#[derive(Subcommand)]
enum GuiSubcommand {
    /// Synchronized multi-projection Wipe comparison of two `jepa360-run-v1` bundles.
    Compare {
        run_a: PathBuf,
        run_b: PathBuf,
        #[arg(long, default_value = "erp")]
        projection: String,
    },
}

fn main() -> Result<()> {
    let cli = GuiCli::parse();
    let launch = match cli.sub {
        Some(GuiSubcommand::Compare {
            run_a,
            run_b,
            projection,
        }) => StudioLaunchConfig {
            compare_runs: Some([run_a, run_b]),
            projection: ProjectionPreset::from_cli_str(&projection)
                .ok_or_else(|| anyhow::anyhow!("unknown projection '{projection}'"))?,
            ..Default::default()
        },
        None => {
            let proj = ProjectionPreset::from_cli_str(&cli.projection)
                .ok_or_else(|| anyhow::anyhow!("unknown projection '{}'", cli.projection))?;
            StudioLaunchConfig {
                input: cli.input,
                compare_runs: None,
                model: cli.model,
                task: DownstreamTask::from_cli_str(&cli.task)?,
                head: cli.head,
                projection: proj,
                calib: cli.calib,
                tier: TierPreference::from_cli_str(&cli.tier)?,
            }
        }
    };

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("rime-360-jepa Studio")
            .with_inner_size([1440.0, 900.0])
            .with_drag_and_drop(true),
        renderer: eframe::Renderer::Wgpu,
        system_font_fallback: true,
        ..Default::default()
    };

    if let Err(err) = eframe::run_native(
        "rime-360-jepa Studio",
        options,
        Box::new(move |cc| Ok(Box::new(StudioApp::new(cc, launch)))),
    ) {
        bail!("eframe exited with error: {err}");
    }
    Ok(())
}
