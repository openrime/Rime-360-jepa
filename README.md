# `rime-360-jepa`

Standalone open-source Rust desktop workbench (**Studio**), headless CLI, and reusable compute library for **360° panoramic image restoration, panoramic perception, and spherical representation diagnostics** powered by [`jethac/jepa360-vk`](https://github.com/jethac/jepa360-vk) (`wgpu 30` / Vulkan `VK_KHR_cooperative_matrix`).

## Key Architecture Highlights

- **Strict Ecosystem Boundaries**:
  - `rime-360-jepa-core` is a **pure compute crate** with **zero** `egui`/`eframe`/FFmpeg dependencies, operating solely on canonical ERP images and tensors for reuse by projects like `openrime/RimeCut`.
  - `rime-360-jepa-pano` reuses `rimescope-core` and `rimescope-io` from [`openrime/RimeScope`](https://github.com/openrime/RimeScope) for container indexing, synchronized dual-eye decoding, GPMF/telemetry parsing, and bookmarks — without pulling in `rimescope-app` or `rerun`.
  - `jepa360-core` is consumed directly as a Cargo git dependency (no fork), extended via `JepaShimEngine` with GPU **4-layer intermediate feature taps** (`[4, D, 16, 32]`) and all **360RepBench 14 downstream tasks** + **PanoEnhance-10K restoration**.
  - **Public/private boundary**: No `LicenseRef-Proprietary` source code is included. Optional user-supplied native RIMV telemetry libraries (`media_telemetry_rimv`) are dynamically loaded solely over the public `rimecut_telemetry_extension_v1` C ABI + `RMT1` binary transport (`RIME_TELEMETRY_EXT` or `extensions/`).
- **Empty `models/` Directory & On-Demand Verified Downloads**:
  - Only `models/README.md` and `models/catalog.json` are tracked in Git.
  - Pretrained 360-JEPA weights (`vits16`, `vits16-f16` / `vits16-q8_0` GGUF v3, `vitb16`, `vitl16` from `jethac/jepa360-vk@v0.1.0`) stream into `.part` files with cancellation, mandatory byte-size & SHA-256 verification, and atomic rename.
  - Local `models/finetuned/*.{safetensors,gguf}` and `models/heads/*.safetensors` are auto-discovered.

## Workspace Layout

```text
rime-360-jepa/
├── Cargo.toml
├── models/
│   ├── README.md                  # Directory precedence & export conventions
│   └── catalog.json               # Official weights + future heads/finetuned index
├── crates/
│   ├── rime-360-jepa-core/        # Pure compute: jepa360-core shim, 4-layer taps, downloader, 360RepBench tasks, WS-PSNR/WS-SSIM, jepa360-run-v1, jepa360-task-v1
│   ├── rime-360-jepa-pano/        # Three-vendor calibration (INSV/OSV/RIMV+LRP), Direct Stitch WGSL/CPU, RimeCut UnifiedSphereCamera & multi-projection, MediaSource
│   └── rime-360-jepa-app/         # Desktop GUI (`rime-360-jepa`) + Headless CLI (`rime-360-jepa-cli`)
├── docs/
│   ├── architecture.md
│   └── protocols.md
└── scripts/
    └── check-public.ps1
```

## Quick Start

### Prerequisites
- Rust 1.98+ (`edition = "2024"`)
- Optional (video containers only, used by `rime-360-jepa-pano` via `rimescope-io`): put FFmpeg and `ffprobe` 5.1+ on `PATH` when decoding `.insv`, `.osv`, `.rimv`, `.lrp`, `.mp4`, or `.mov`. Not required for `rime-360-jepa-core`, single/folder RGB images, or `jepa360-run-v1` bundles.
- Vulkan 1.2+ (or DX12 / Metal) GPU for `jepa360-vk` acceleration (`WMMA` -> `F16Subgroup` -> `PortableF32` automatic fallback).

### Desktop Studio (`rime-360-jepa`)

Prebuilt `rime-360-jepa` Desktop Studio binaries for Windows (`x86_64-pc-windows-msvc`) — together with `SHA256SUMS-desktop.txt` — are built and published to GitHub Releases by [`.github/workflows/release-desktop.yml`](.github/workflows/release-desktop.yml) on version tags (`v*`) or manual `workflow_dispatch` (which defaults to `v<Cargo.toml version>`, or `v<version>-pre.<sha>` when `prerelease` is checked, unless `dry_run` is enabled).

```sh
# Launch empty Studio (drag-and-drop video, image/folder, or jepa360-run-v1 bundle)
cargo run --release --bin rime-360-jepa

# Open a panoramic recording or ERP image with model & task
cargo run --release --bin rime-360-jepa -- clip.insv \
  --model 360-jepa-c-distill-vits16 \
  --task pca \
  --projection wide

# Synchronized multi-projection Wipe comparison of two verified jepa360-run-v1 bundles
cargo run --release --bin rime-360-jepa -- compare run_dinov3/ run_jepa360/ --projection erp
```

**Studio Shortcuts**: `Space` Play/Pause · `←/→` Step Frame · `1~6` Projections (`Wide`, `Ultra-Wide`, `Dewarp`, `Little Planet`, `ERP`, `AVM`) · `0` Raw Dual-Eye · `Tab` Cycle Compare Mode (`RGB | JEPA | Wipe | Split | Overlay`) · `S` Toggle IMU Stabilization · `I` Run Inference Now · `Shift + Click` Ray Cosine Probe · Double-click Reset Camera.

### Headless CLI (`rime-360-jepa-cli`)

Prebuilt `rime-360-jepa-cli` binaries for Windows (`x86_64-pc-windows-msvc`) — together with `SHA256SUMS.txt` — are built and published to GitHub Releases by [`.github/workflows/release-cli.yml`](.github/workflows/release-cli.yml) on version tags (`v*`) or manual `workflow_dispatch` (which defaults to `v<Cargo.toml version>`, or `v<version>-pre.<sha>` when `prerelease` is checked, unless `dry_run` is enabled). To build the headless CLI locally without GUI dependencies, run `cargo build --release -p rime-360-jepa-app --no-default-features --bin rime-360-jepa-cli`.

```sh
# Inspect Vulkan adapter & cooperative matrix WMMA tier
cargo run --release --bin rime-360-jepa-cli -- info

# List and download official 360-JEPA weights (SafeTensors or compact GGUF v3, SHA-256 verified)
cargo run --release --bin rime-360-jepa-cli -- models list
cargo run --release --bin rime-360-jepa-cli -- models download 360-jepa-c-distill-vits16-q8_0

# Export Neutral 2:1 Direct Stitch ERP PNG
cargo run --release --bin rime-360-jepa-cli -- stitch clip.osv --out frame_erp.png --pts-us 1000000

# Extract CLS + [16,32,D] patch features + 4-layer intermediate taps
cargo run --release --bin rime-360-jepa-cli -- encode frame_erp.png \
  --model 360-jepa-c-distill-vits16 \
  --tap-layers 3,6,9,12 \
  --out encoded_features/

# Run downstream restoration / perception / equivariance and save verified jepa360-run-v1
cargo run --release --bin rime-360-jepa-cli -- run frame_erp.png \
  --model 360-jepa-c-distill-vits16 \
  --task equivariance \
  --rotate-deg 0,30,0 \
  --out run_eq/

# Evaluate a verified bundle (RGB & Luma WS-PSNR / WS-SSIM per latitude band + SO(3))
cargo run --release --bin rime-360-jepa-cli -- eval run_eq/ --rotate-axis pitch --rotate-deg 45

# Hardware TIMESTAMP_QUERY benchmark (JSON compatible with unified128-bench)
cargo run --release --bin rime-360-jepa-cli -- bench --arch vit-s --json
```

## Documentation

- [Architecture & Calibration Guide](docs/architecture.md)
- [Artifact & External Provider Protocols (`jepa360-run-v1`, `jepa360-task-v1`)](docs/protocols.md)
- [Models Directory Specification](models/README.md)
- [License (MIT)](LICENSE) · [Third-Party Notices](THIRD_PARTY_NOTICES.md)
