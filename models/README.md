# Models Directory (`models/`)

This repository tracks **only** this guide, empty directory placeholders, and [`catalog.json`](catalog.json). Large weight files (`*.safetensors`, `*.gguf`, `*.onnx`, `*.pth`, `*.part`) are ignored by `.gitignore` and downloaded on demand with mandatory SHA-256 verification.

## Layout

```text
models/
├── README.md
├── catalog.json          # Pretrained backbones + future head & finetuned release index
├── pretrained/           # Auto-downloaded official 360-JEPA backbones (.safetensors & GGUF v3 .gguf)
├── heads/                # Lightweight Tier-B downstream heads (.safetensors)
└── finetuned/            # Local or released fine-tuned 360-JEPA backbones (.safetensors / .gguf)
```

## Resolution Precedence

At runtime, `rime-360-jepa` and `rime-360-jepa-cli` resolve the model root in this order:

1. `RIME_JEPA_MODELS_DIR` environment variable (if set)
2. `<repo_or_executable_dir>/models/` (when writable or already containing cached weights)
3. User configuration directory:
   - Windows: `%APPDATA%\rime-360-jepa\models`
   - Linux/macOS: `~/.config/rime-360-jepa/models`

## Downloading Pretrained Backbones

```sh
rime-360-jepa-cli models list
rime-360-jepa-cli models download 360-jepa-c-distill-vits16
# Or compact official GGUF v3 checkpoints (41.3 MiB F16 / 22.4 MiB Q8_0):
rime-360-jepa-cli models download 360-jepa-c-distill-vits16-f16
rime-360-jepa-cli models download 360-jepa-c-distill-vits16-q8_0
```

Downloads stream into `<filename>.part`, verify both byte size and SHA-256 against `catalog.json`, and atomically rename into `pretrained/` only after checksum validation passes.

## Fine-Tuned Backbone & Head Export Conventions

- **Fine-tuned backbones (`models/finetuned/*.safetensors` or `*.gguf`)**: Export DINOv3 / `pano_jepa` tensor names compatible with `jepa360-core` (`embeddings.cls_token`, `embeddings.register_tokens`, `embeddings.patch_embeddings.{weight,bias}`, `layer.{i}.*` or `model.layer.{i}.*` or `body.layer.{i}.*`, `norm.{weight,bias}`) in SafeTensors (`F32`, `F16`, `BF16`) or GGUF v2/v3 (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`). Any `.safetensors` or `.gguf` placed in `models/finetuned/` is automatically discovered in the Studio dropdown and `models list`.
- **Downstream heads (`models/heads/*.safetensors`)**:
  - Restoration heads (`derain`, `dehaze`, `denoise`): 4-layer tap decoder (`tap_proj.weight/bias`, `conv1.weight/bias`, `conv2.weight/bias`, `out_conv.weight/bias`) using circular horizontal padding (isomorphic to `repbench/restoration.py`).
  - Dense perception heads (`depth`, `normal`, `semantic`): linear or 2-layer conv projection (`head.weight`, `head.bias`, optional `head.norm.weight/bias` and metadata JSON sidecar `<stem>.head.json` declaring `task`, `arch`, `classes`, `unit`).
  - Scene classification heads (`scene`): linear classifier (`head.weight` `[num_classes, D]`, `head.bias` `[num_classes]`, optional `<stem>.head.json` with `labels`).
