# Artifact & External Provider Protocols

## 1. Verified Artifact Bundle: `jepa360-run-v1`

A `jepa360-run-v1` directory contains `manifest.json` and SHA-256 verified payload files:

```text
run_dir/
├── manifest.json         # protocol="jepa360-run-v1", version=1, task, model_id, arch, head_status, files{rel->sha256}
├── rgb_erp.png           # Required neutral 2:1 ERP RGB8 frame
├── jepa_erp.png          # Optional primary visual output (restored RGB, PCA, colormap, etc.)
├── depth.f32             # Optional little-endian f32 depth map (width * height)
├── normal.f32            # Optional little-endian f32 unit normals (width * height * 3)
├── semantic.u8           # Optional uint8 class index map (width * height)
├── features.safetensors  # Optional CLS [D], patch_features [16,32,D], and tap_features [4,D,16,32]
├── overlays.json         # Optional CircularBBox detections & SphericalSkeleton poses (cross-±180° safe)
└── metrics.json          # Optional evaluation summary (WS-PSNR, WS-SSIM, equivariance, etc.)
```

Every file listed in `manifest.json::files` is checked for path-traversal safety and verified against its SHA-256 digest before loading.

## 2. External Heavy-Head Protocol: `jepa360-task-v1`

Designed for Tier-C tasks (Tracks 8–10: periodic ViTDet / Mask R-CNN circular detection, instance segmentation, 2D human pose) and custom research heads.

### Trust & Security Invariants
- Executables are **only** selected explicitly by the user via CLI `--provider <EXE>` or the Studio UI file picker — never read from any data directory or bundle.
- Host writes `input_rgb_erp.png`, optional pre-extracted `input_features.safetensors`, `request.json`, and `inputs.json` (containing `request_sha256` and `exe_sha256`) into a newly created output directory.
- Host invokes `<EXE> --jepa360-request <request.json>` with `cwd = output_dir`, `stdin = null`, streaming stdout+stderr to `run.log` with cancellation & timeout enforcement.
- On exit, host verifies `request.json` was not mutated (`request_sha256` unchanged), validates `response.json` (`protocol = "jepa360-task-v1"`, matching `request_sha256` and `task`), and verifies SHA-256 digests of every declared output file before publishing `manifest.json` (`jepa360-run-v1`).

### `response.json` Schema

```json
{
  "protocol": "jepa360-task-v1",
  "version": 1,
  "request_sha256": "<64-hex>",
  "task": "detection",
  "provider_name": "my-vitdet-360",
  "jepa_rgb_file": "vis.png",
  "jepa_rgb_sha256": "<64-hex>",
  "overlays_file": "overlays.json",
  "overlays_sha256": "<64-hex>",
  "metrics": { "num_detections": 2 }
}
```
