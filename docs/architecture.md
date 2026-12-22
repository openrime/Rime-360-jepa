# Architecture & Calibration Guide

## 1. Crate Dependency Boundaries

```text
rime-360-jepa-app  (eframe 0.38 / egui-wgpu 0.38 / clap / rfd)
   ├── rime-360-jepa-pano  (rimescope-core, rimescope-io, telemetry-parser, libloading, wgpu 30)
   │      └── rime-360-jepa-core
   └── rime-360-jepa-core  (jepa360-core, wgpu 30, safetensors, native GGUF v2/v3, ureq, sha2 — ZERO UI / ZERO FFmpeg)
```

All GPU crates unify on **`wgpu = "30"`**. The Studio GUI isolates its compute thread on a dedicated `jepa360_core::JepaGpu::new_headless()` device so Vulkan `VK_KHR_cooperative_matrix` (`WmmaCoopMat` -> `F16Subgroup` -> `PortableF32`) executes without competing with or stalling `eframe`'s 60fps render device.

## 2. Three-Vendor Format & Calibration Strategy

| Format | Decoding | Calibration & Attitude Pipeline |
|---|---|---|
| **Insta360 `.insv`** | `rimescope-io::movie` + `SyncedVideoReader` | `telemetry-parser`: `offset_v3` (`Mei`) + `offset_v6` type-113 (`OmniRadtanPro` 13-param packed as `lens_model = 6` + 12-float tail) + `secondary_to_primary_q`; fallback `insta360` 200° Equidistant preset. |
| **DJI Osmo 360 `.osv`** | `rimescope-io::movie` + `SyncedVideoReader` (slave = track 0 / primary, master = track 1 / secondary) | `telemetry-parser`: `pano_dewarp_params` (`Equidistant` + `cam_extri_q`) + DJI attitude quaternions; fallback `dji` preset. |
| **OpenRime `.rimv` / `.lrp`** | Dual-track `.rimv` or single-track side-by-side `.lrp` via `rimescope-io::movie` + `tags` + `sensors` | 1) Dynamic load via public `rimecut_telemetry_extension_v1` C ABI + `RMT1` transport (`RIME_TELEMETRY_EXT` / `extensions/`).<br>2) Idempotent RIMV MEI normalization: when `primary/secondaryWorldToCameraQ` exist and `targetBasis` is `None`, apply `secondary = Ry(180°) · q1` and `targetBasis = Rx(180°) · conj(q0) · conj(Rx(180°))` once; stabilization correction is `inv(TarQ) · CurQ`. Incomplete `DoubleSphere` (`Dsph`) raises an explicit diagnostic error rather than fabricating a preset.<br>3) Fallback `--calib <JSON>` / `<stem>.calib.json` / `profiles/rimv.json` / generic preset. |
| **RGB ERP / Video** | `image` crate / single-track FFmpeg | Auto-detect `|W/H - 2.0| < 0.1` as `Equirectangular` passthrough; override with `--calib`. |
| **JEPA360 Run** | `jepa360-run-v1` directory | Mandatory SHA-256 verification of all declared artifacts; zero-inference replay & A/B compare. |

## 3. Two-Stage GPU Rendering Pipeline

1. **Stage 1 (`DirectStitchGpu` / `stitch_erp_cpu`)**: Consumes 102-float (+ optional 12-float `OmniRadtanPro` tail) calibration buffer and stitches dual fisheye or `.lrp` side-by-side frames into a **Neutral 2:1 ERP Intermediate Tap** (high-res display texture + `256×512` ImageNet-normalized tensor for `jepa360-vk`).
2. **Stage 2 (`ProjectionRendererGpu` / `UnifiedSphereCamera`)**: Projects both the Neutral RGB ERP and the JEPA360 ERP channel along identical locked spherical rays across **Wide**, **Ultra-Wide**, **Dewarp** (`e` down to `0.0`), **Little Planet**, **ERP** (with latitude bands & ±180° seam guides), **AVM** bowl, and **Raw Dual-Eye**, with synchronized **RGB / JEPA / Wipe / Side-by-Side / Overlay** compositing.

## 4. 360RepBench 14-Track Task Matrix

- **Tier A (Zero Extra Weights)**: PCA-RGB, Interactive Ray Cosine Probe, Track 12 Dense Directional Matching & SO(3) Equivariance (`warp_erp` + inverse warp + `0–30°/30–60°/60–90°` bands + median angular error), Track 13 Heading Recovery (90° FoV circular sliding), Track 14 Room Retrieval.
- **Tier B (Lightweight `.safetensors` Heads)**: Tracks 5–7 PanoEnhance-10K Restoration (`Derain`, `Dehaze`, `Denoise` with 4-layer taps & circular-horizontal-padded Conv decoder + `|Restored - RGB|×4` residual + RGB/Luma WS-PSNR/WS-SSIM), Track 1 Depth, Track 2 Surface Normals, Tracks 3 & 11 Semantic Segmentation & Polar mIoU Preservation, Track 4 Scene Classification. Untrained preview runs are always explicitly labeled `Untrained / Feature Preview`.
- **Tier C (`jepa360-task-v1` External Protocol)**: Tracks 8–10 Periodic ViTDet / Mask R-CNN cross-seam circular bounding boxes, instance segmentation, and 2D spherical human pose skeletons, plus custom PyTorch heads.
