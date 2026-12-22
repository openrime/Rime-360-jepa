# Third-Party Notices

`rime-360-jepa` builds on the following open-source projects:

- **`jethac/jepa360-vk` (`jepa360-core`)** — Apache License 2.0  
  https://github.com/jethac/jepa360-vk  
  Standalone Vulkan/wgpu compute runtime for 360-JEPA / DINOv3 planar ViTs and spherical ERP ray warping.

- **`openrime/RimeScope` (`rimescope-core`, `rimescope-io`)** — MIT License  
  https://github.com/openrime/RimeScope  
  Lightweight video indexing, dual-eye FFmpeg pipe decoding, GPMF/telemetry parsing, and ERP metrics.

- **`openrime/RimeCut`** — MIT License  
  https://github.com/openrime/RimeCut  
  Reference algorithms for `UnifiedSphereCamera`, `PANORAMA_PRESETS`, Direct Stitch calibration packing & WGSL projection, Insta360/DJI dual-lens telemetry extraction, and the public `rimecut_telemetry_extension_v1` / `RMT1` C ABI contract.

- **`AdrianEddy/telemetry-parser`** — MIT / Apache-2.0 License  
  https://github.com/AdrianEddy/telemetry-parser

- **`wgpu`** — MIT / Apache-2.0 License  
  https://github.com/gfx-rs/wgpu

- **`egui` / `eframe` / `egui-wgpu`** — MIT / Apache-2.0 License  
  https://github.com/emilk/egui

## Proprietary Extension Boundary

`rime-360-jepa` does **not** include any `LicenseRef-Proprietary` source code or binaries. Optional user-supplied telemetry extensions (such as `media_telemetry_rimv`) are dynamically loaded at runtime solely across the public `rimecut_telemetry_extension_v1` C ABI and `RMT1` binary transport specification.
