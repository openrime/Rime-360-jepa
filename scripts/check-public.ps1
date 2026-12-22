$ErrorActionPreference = 'Stop'

$files = git ls-files
if ($LASTEXITCODE) { throw 'Cannot list tracked files' }

$total = 0
foreach ($path in $files) {
    if (-not (Test-Path -LiteralPath $path)) { continue }
    if ($path -match '(?i)\.(rimv|insv|osv|lrp|mp4|mov|mkv|rrd|npz|safetensors|gguf|onnx|pth|pt|ckpt|log|zip|exe|dll|so|dylib|bin|part)$') {
        throw "Forbidden binary/media/model asset tracked: $path"
    }
    $size = (Get-Item -LiteralPath $path).Length
    if ($size -gt 524288) {
        throw "File over 512 KiB: $path ($size bytes)"
    }
    $total += $size
}

if ($total -gt 8388608) {
    throw "Tracked source tree exceeds 8 MiB ($total bytes)."
}

# Verify public/private boundary: no proprietary source markers in Rust/WGSL code.
$codeFiles = $files | Where-Object { $_ -match '(?i)\.(rs|wgsl|toml)$' }
foreach ($path in $codeFiles) {
    if (-not (Test-Path -LiteralPath $path)) { continue }
    $content = Get-Content -LiteralPath $path -Raw
    if ($content -match 'LicenseRef-Proprietary') {
        throw "Proprietary license marker found in public source: $path"
    }
}

# Validate models/catalog.json parses cleanly and has required fields.
$catalog = Get-Content -LiteralPath 'models/catalog.json' -Raw | ConvertFrom-Json
if ($catalog.schema_version -ne 1) {
    throw "Unexpected models/catalog.json schema_version: $($catalog.schema_version)"
}
if ($catalog.pretrained.Count -lt 3) {
    throw "Expected at least 3 official pretrained entries in models/catalog.json"
}
foreach ($m in $catalog.pretrained) {
    if ($m.sha256 -notmatch '^[0-9a-f]{64}$') {
        throw "Invalid sha256 in catalog for $($m.id)"
    }
    if ($m.bytes -le 0) {
        throw "Invalid byte size in catalog for $($m.id)"
    }
}

Write-Output "Public repository hygiene OK. Tracked source bytes: $total"
