//! Public C ABI loader for `rimecut_telemetry_extension_v1` and `RMT1` binary transport.
//!
//! Strictly observes the public/private boundary: this crate contains **zero** proprietary
//! container parsing code. Users with a local `media_telemetry_rimv` dynamic library can supply it
//! via the `RIME_TELEMETRY_EXT` environment variable or an `extensions/` directory beside the
//! executable or working directory.

use std::ffi::c_void;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::{Deserialize, Serialize};

pub const TELEMETRY_SOURCE_ABI_VERSION: u32 = 1;
pub const TELEMETRY_EXTENSION_ABI_VERSION: u32 = 1;
pub const TELEMETRY_EXTENSION_ENTRY_SYMBOL: &[u8] = b"rimecut_telemetry_extension_v1\0";

pub const TELEMETRY_PARSE_OK: u32 = 0;
pub const TELEMETRY_PARSE_UNSUPPORTED: u32 = 1;
pub const TELEMETRY_PARSE_MALFORMED: u32 = 2;
pub const TELEMETRY_PARSE_IO_ERROR: u32 = 3;

pub const TELEMETRY_READ_OK: u32 = 0;
pub const TELEMETRY_READ_OUT_OF_BOUNDS: u32 = 1;
pub const TELEMETRY_READ_IO_ERROR: u32 = 2;

const RMT1_HEADER_LEN: usize = 40;
const RMT1_STRIDES: [usize; 5] = [56, 40, 40, 40, 32];

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ByteSlice {
    pub ptr: *const u8,
    pub len: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct OwnedBytes {
    pub ptr: *mut u8,
    pub len: usize,
    pub capacity: usize,
}

impl OwnedBytes {
    pub fn is_valid(self) -> bool {
        self.len <= self.capacity && (self.len == 0 || (!self.ptr.is_null() && self.capacity > 0))
    }
}

pub type NativePluginFreeFn = unsafe extern "C" fn(buffer: OwnedBytes);

pub type TelemetryReadAtFn = unsafe extern "C" fn(
    context: *mut c_void,
    offset: u64,
    destination: *mut u8,
    length: usize,
) -> u32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TelemetrySourceV1 {
    pub abi_version: u32,
    pub context: *mut c_void,
    pub size: u64,
    pub read_at: TelemetryReadAtFn,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TelemetryParseResultV1 {
    pub status: u32,
    pub output: OwnedBytes,
}

pub type TelemetryParseFn =
    unsafe extern "C" fn(source: TelemetrySourceV1, name: ByteSlice) -> TelemetryParseResultV1;

pub type TelemetryExtensionEntryFn = unsafe extern "C" fn() -> TelemetryExtensionV1;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TelemetryExtensionV1 {
    pub abi_version: u32,
    pub parse: TelemetryParseFn,
    pub free_buffer: NativePluginFreeFn,
}

/// Host-owned `Read + Seek` storage passed synchronously to the extension callback.
struct HostTelemetrySource<'a, R: Read + Seek + ?Sized> {
    reader: &'a mut R,
    size: u64,
}

impl<'a, R: Read + Seek + ?Sized> HostTelemetrySource<'a, R> {
    fn new(reader: &'a mut R, size: u64) -> Self {
        Self { reader, size }
    }

    fn descriptor(&mut self) -> TelemetrySourceV1 {
        TelemetrySourceV1 {
            abi_version: TELEMETRY_SOURCE_ABI_VERSION,
            context: std::ptr::from_mut(self).cast(),
            size: self.size,
            read_at: read_at::<R>,
        }
    }
}

unsafe extern "C" fn read_at<R: Read + Seek + ?Sized>(
    context: *mut c_void,
    offset: u64,
    destination: *mut u8,
    length: usize,
) -> u32 {
    if context.is_null() || (length != 0 && destination.is_null()) || length > isize::MAX as usize {
        return TELEMETRY_READ_OUT_OF_BOUNDS;
    }
    // SAFETY: synchronous invocation with exclusive immovable access to HostTelemetrySource.
    let source = unsafe { &mut *context.cast::<HostTelemetrySource<'_, R>>() };
    let Ok(length_u64) = u64::try_from(length) else {
        return TELEMETRY_READ_OUT_OF_BOUNDS;
    };
    if offset
        .checked_add(length_u64)
        .is_none_or(|end| end > source.size)
    {
        return TELEMETRY_READ_OUT_OF_BOUNDS;
    }
    if length == 0 {
        return TELEMETRY_READ_OK;
    }
    // SAFETY: destination is non-null and writable for `length` bytes for the duration of this call.
    let output = unsafe { std::slice::from_raw_parts_mut(destination, length) };
    match catch_unwind(AssertUnwindSafe(|| {
        source.reader.seek(SeekFrom::Start(offset))?;
        source.reader.read_exact(output)
    })) {
        Ok(Ok(())) => TELEMETRY_READ_OK,
        _ => TELEMETRY_READ_IO_ERROR,
    }
}

/// Public telemetry payload schema exchanged across `RMT1` transport and JSON sidecars.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ExtensionTelemetry {
    pub camera_brand: Option<String>,
    pub camera_model: Option<String>,
    #[serde(rename = "imu")]
    pub imu_samples: Vec<ImuSample>,
    pub quaternions: Vec<QuaternionSample>,
    pub stabilization_targets: Vec<QuaternionSample>,
    pub current_orientations: Vec<QuaternionSample>,
    #[serde(rename = "magnetometer")]
    pub magnetometer: Vec<MagnetometerSample>,
    pub frame_readout_time: Option<f64>,
    pub imu_orientation: Option<String>,
    pub in_camera_stabilizer: Option<String>,
    pub dual_lens_calibration: Option<crate::calibration::DualLensCalibration>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ImuSample {
    pub timestamp_us: i64,
    pub gyro: [f64; 3],
    pub accel: [f64; 3],
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct QuaternionSample {
    pub timestamp_us: i64,
    pub w: f64,
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl QuaternionSample {
    pub fn wxyz(self) -> [f64; 4] {
        [self.w, self.x, self.y, self.z]
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MagnetometerSample {
    pub timestamp_us: i64,
    pub mag: [f64; 3],
}

/// Encode `ExtensionTelemetry` into the `RMT1` v1 binary transport format (used by tests & tools).
pub fn encode_rmt1(telemetry: &ExtensionTelemetry) -> Result<Vec<u8>> {
    let counts = [
        telemetry.imu_samples.len(),
        telemetry.quaternions.len(),
        telemetry.stabilization_targets.len(),
        telemetry.current_orientations.len(),
        telemetry.magnetometer.len(),
    ];
    for count in counts {
        ensure!(
            u32::try_from(count).is_ok(),
            "telemetry track exceeds u32 sample count"
        );
    }

    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Meta<'a> {
        camera_brand: &'a Option<String>,
        camera_model: &'a Option<String>,
        frame_readout_time: Option<f64>,
        imu_orientation: &'a Option<String>,
        in_camera_stabilizer: &'a Option<String>,
        dual_lens_calibration: &'a Option<crate::calibration::DualLensCalibration>,
    }

    let mut bytes = vec![0u8; RMT1_HEADER_LEN];
    serde_json::to_writer(
        &mut bytes,
        &Meta {
            camera_brand: &telemetry.camera_brand,
            camera_model: &telemetry.camera_model,
            frame_readout_time: telemetry.frame_readout_time,
            imu_orientation: &telemetry.imu_orientation,
            in_camera_stabilizer: &telemetry.in_camera_stabilizer,
            dual_lens_calibration: &telemetry.dual_lens_calibration,
        },
    )?;

    let metadata_len = u32::try_from(bytes.len() - RMT1_HEADER_LEN)
        .map_err(|_| anyhow!("telemetry metadata exceeds u32 byte length"))?;
    let total = rmt1_total_len(metadata_len as usize, &counts)?;
    bytes.reserve_exact(total - bytes.len());
    bytes[..4].copy_from_slice(b"RMT1");
    bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
    bytes[8..16].copy_from_slice(&(total as u64).to_le_bytes());
    bytes[16..20].copy_from_slice(&metadata_len.to_le_bytes());
    for (idx, count) in counts.iter().enumerate() {
        bytes[20 + idx * 4..24 + idx * 4].copy_from_slice(&(*count as u32).to_le_bytes());
    }
    for s in &telemetry.imu_samples {
        bytes.extend_from_slice(&s.timestamp_us.to_le_bytes());
        for v in s.gyro.iter().chain(&s.accel) {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    for track in [
        &telemetry.quaternions,
        &telemetry.stabilization_targets,
        &telemetry.current_orientations,
    ] {
        for s in track {
            bytes.extend_from_slice(&s.timestamp_us.to_le_bytes());
            for v in [s.w, s.x, s.y, s.z] {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    for s in &telemetry.magnetometer {
        bytes.extend_from_slice(&s.timestamp_us.to_le_bytes());
        for v in s.mag {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    Ok(bytes)
}

/// Decode a versioned `RMT1` v1 binary transport payload emitted by a native telemetry extension.
pub fn decode_rmt1(bytes: &[u8]) -> Result<ExtensionTelemetry> {
    ensure!(
        bytes.len() >= RMT1_HEADER_LEN && &bytes[..4] == b"RMT1",
        "invalid RMT1 telemetry transport header"
    );
    ensure!(
        u32_le(bytes, 4) == 1,
        "unsupported RMT1 telemetry transport version"
    );
    let total = u64_le(bytes, 8);
    ensure!(
        usize::try_from(total).ok() == Some(bytes.len()),
        "RMT1 total length mismatch"
    );
    let metadata_len = u32_le(bytes, 16) as usize;
    let counts = std::array::from_fn(|i| u32_le(bytes, 20 + i * 4) as usize);
    ensure!(
        rmt1_total_len(metadata_len, &counts)? == bytes.len(),
        "RMT1 track byte length mismatch"
    );

    let mut cursor = RMT1_HEADER_LEN + metadata_len;
    ensure!(
        bytes[RMT1_HEADER_LEN..cursor]
            .iter()
            .find(|b| !b.is_ascii_whitespace())
            == Some(&b'{'),
        "RMT1 metadata must be a JSON object"
    );

    let mut telemetry: ExtensionTelemetry = serde_json::from_slice(&bytes[RMT1_HEADER_LEN..cursor])
        .context("invalid RMT1 metadata JSON")?;
    ensure!(
        telemetry.imu_samples.is_empty()
            && telemetry.quaternions.is_empty()
            && telemetry.stabilization_targets.is_empty()
            && telemetry.current_orientations.is_empty()
            && telemetry.magnetometer.is_empty(),
        "RMT1 metadata contains duplicate binary tracks"
    );

    telemetry.imu_samples = Vec::with_capacity(counts[0]);
    for rec in bytes[cursor..cursor + counts[0] * RMT1_STRIDES[0]]
        .as_chunks::<{ RMT1_STRIDES[0] }>()
        .0
    {
        telemetry.imu_samples.push(ImuSample {
            timestamp_us: i64_le(rec, 0),
            gyro: std::array::from_fn(|i| f64_le(rec, 8 + i * 8)),
            accel: std::array::from_fn(|i| f64_le(rec, 32 + i * 8)),
        });
    }
    cursor += counts[0] * RMT1_STRIDES[0];

    for (idx, track) in [
        &mut telemetry.quaternions,
        &mut telemetry.stabilization_targets,
        &mut telemetry.current_orientations,
    ]
    .into_iter()
    .enumerate()
    {
        let n = counts[idx + 1];
        let stride = RMT1_STRIDES[idx + 1];
        let len = n * stride;
        *track = Vec::with_capacity(n);
        for rec in bytes[cursor..cursor + len].chunks_exact(stride) {
            track.push(QuaternionSample {
                timestamp_us: i64_le(rec, 0),
                w: f64_le(rec, 8),
                x: f64_le(rec, 16),
                y: f64_le(rec, 24),
                z: f64_le(rec, 32),
            });
        }
        cursor += len;
    }

    telemetry.magnetometer = Vec::with_capacity(counts[4]);
    for rec in bytes[cursor..].as_chunks::<{ RMT1_STRIDES[4] }>().0 {
        telemetry.magnetometer.push(MagnetometerSample {
            timestamp_us: i64_le(rec, 0),
            mag: std::array::from_fn(|i| f64_le(rec, 8 + i * 8)),
        });
    }

    Ok(telemetry)
}

fn rmt1_total_len(metadata_len: usize, counts: &[usize; 5]) -> Result<usize> {
    counts.iter().zip(RMT1_STRIDES).try_fold(
        RMT1_HEADER_LEN
            .checked_add(metadata_len)
            .ok_or_else(|| anyhow!("RMT1 length overflow"))?,
        |acc, (count, stride)| {
            count
                .checked_mul(stride)
                .and_then(|n| acc.checked_add(n))
                .ok_or_else(|| anyhow!("RMT1 length overflow"))
        },
    )
}

fn u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}
fn u64_le(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
}
fn i64_le(bytes: &[u8], off: usize) -> i64 {
    i64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
}
fn f64_le(bytes: &[u8], off: usize) -> f64 {
    f64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
}

struct ResultGuard {
    bytes: OwnedBytes,
    free: NativePluginFreeFn,
}

impl Drop for ResultGuard {
    fn drop(&mut self) {
        // SAFETY: descriptor comes from the live loaded extension library and is freed once.
        unsafe { (self.free)(self.bytes) };
    }
}

/// Dynamically loaded `rimecut_telemetry_extension_v1` library.
pub struct LoadedTelemetryExtension {
    pub path: PathBuf,
    _library: libloading::Library,
    descriptor: TelemetryExtensionV1,
}

impl LoadedTelemetryExtension {
    /// Loads a native shared library exporting `rimecut_telemetry_extension_v1`.
    pub fn load(path: &Path) -> Result<Self> {
        // SAFETY: user-supplied native dynamic library implementing the versioned C ABI.
        let library = unsafe { libloading::Library::new(path) }
            .with_context(|| format!("failed to load telemetry extension {}", path.display()))?;
        let descriptor = unsafe {
            let entry: libloading::Symbol<'_, TelemetryExtensionEntryFn> = library
                .get(TELEMETRY_EXTENSION_ENTRY_SYMBOL)
                .with_context(|| {
                    format!(
                        "{} does not export rimecut_telemetry_extension_v1",
                        path.display()
                    )
                })?;
            entry()
        };
        ensure!(
            descriptor.abi_version == TELEMETRY_EXTENSION_ABI_VERSION,
            "incompatible telemetry extension ABI version {} in {}",
            descriptor.abi_version,
            path.display()
        );
        Ok(Self {
            path: path.to_path_buf(),
            _library: library,
            descriptor,
        })
    }

    /// Parses telemetry from an arbitrary `Read + Seek` stream.
    /// Returns `Ok(None)` if the extension returned `TELEMETRY_PARSE_UNSUPPORTED`.
    pub fn parse_reader<R: Read + Seek + ?Sized>(
        &self,
        reader: &mut R,
        file_size: u64,
        filepath: &str,
    ) -> Result<Option<ExtensionTelemetry>> {
        parse_with_descriptor(self.descriptor, reader, file_size, filepath)
    }

    /// Parses telemetry directly from a file on disk.
    pub fn parse_file(&self, path: &Path) -> Result<Option<ExtensionTelemetry>> {
        let mut file = File::open(path)?;
        let size = file.metadata()?.len();
        let name = path.to_string_lossy();
        self.parse_reader(&mut file, size, &name)
    }
}

/// Execute a synchronous `TelemetryExtensionV1` descriptor directly (also testable in-process).
pub fn parse_with_descriptor<R: Read + Seek + ?Sized>(
    descriptor: TelemetryExtensionV1,
    reader: &mut R,
    file_size: u64,
    filepath: &str,
) -> Result<Option<ExtensionTelemetry>> {
    ensure!(
        descriptor.abi_version == TELEMETRY_EXTENSION_ABI_VERSION,
        "incompatible telemetry extension ABI version {}",
        descriptor.abi_version
    );
    let mut source = HostTelemetrySource::new(reader, file_size);
    // SAFETY: `source` stays pinned on this stack frame until synchronous `parse` returns.
    let result = unsafe {
        (descriptor.parse)(
            source.descriptor(),
            ByteSlice {
                ptr: filepath.as_ptr(),
                len: filepath.len(),
            },
        )
    };
    ensure!(
        result.output.is_valid() && result.output.len <= isize::MAX as usize,
        "native telemetry extension returned invalid output buffer"
    );
    let guard = ResultGuard {
        bytes: result.output,
        free: descriptor.free_buffer,
    };
    let slice = if guard.bytes.len == 0 {
        &[][..]
    } else {
        // SAFETY: validated non-null slice owned until `guard` drops.
        unsafe { std::slice::from_raw_parts(guard.bytes.ptr, guard.bytes.len) }
    };
    match result.status {
        TELEMETRY_PARSE_OK => Ok(Some(decode_rmt1(slice)?)),
        TELEMETRY_PARSE_UNSUPPORTED => Ok(None),
        TELEMETRY_PARSE_MALFORMED => {
            bail!(
                "telemetry extension malformed data: {}",
                String::from_utf8_lossy(slice)
            )
        }
        TELEMETRY_PARSE_IO_ERROR => {
            bail!(
                "telemetry extension I/O error: {}",
                String::from_utf8_lossy(slice)
            )
        }
        other => bail!("unknown telemetry extension status {other}"),
    }
}

/// Discovers candidate dynamic library paths for `rimecut_telemetry_extension_v1`.
///
/// Search order:
/// 1. `RIME_TELEMETRY_EXT` environment variable (direct file path or directory)
/// 2. `<executable_dir>/extensions/`
/// 3. `<current_dir>/extensions/`
pub fn discover_extension_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut push_from = |p: PathBuf| {
        if p.is_file() {
            out.push(p);
        } else if p.is_dir()
            && let Ok(entries) = std::fs::read_dir(&p)
        {
            let mut libs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|path| path.is_file() && is_native_lib(path))
                .collect();
            libs.sort();
            out.extend(libs);
        }
    };

    if let Some(env_val) = std::env::var_os("RIME_TELEMETRY_EXT") {
        for part in std::env::split_paths(&env_val) {
            push_from(part);
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        push_from(dir.join("extensions"));
    }
    if let Ok(cwd) = std::env::current_dir() {
        push_from(cwd.join("extensions"));
    }
    out.dedup();
    out
}

/// Attempts to parse `path` using the first available discovered native telemetry extension.
pub fn try_parse_with_discovered_extensions(
    path: &Path,
) -> Result<Option<(PathBuf, ExtensionTelemetry)>> {
    for lib_path in discover_extension_paths() {
        let Ok(ext) = LoadedTelemetryExtension::load(&lib_path) else {
            continue;
        };
        if let Some(telemetry) = ext.parse_file(path)? {
            return Ok(Some((lib_path, telemetry)));
        }
    }
    Ok(None)
}

fn is_native_lib(path: &Path) -> bool {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or_default();
    #[cfg(target_os = "windows")]
    {
        ext.eq_ignore_ascii_case("dll")
    }
    #[cfg(target_os = "macos")]
    {
        ext.eq_ignore_ascii_case("dylib")
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        ext.eq_ignore_ascii_case("so")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use std::mem::ManuallyDrop;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static FREES: AtomicUsize = AtomicUsize::new(0);

    fn owned_from_vec(v: Vec<u8>) -> OwnedBytes {
        let mut v = ManuallyDrop::new(v);
        OwnedBytes {
            ptr: v.as_mut_ptr(),
            len: v.len(),
            capacity: v.capacity(),
        }
    }

    unsafe extern "C" fn mock_free(buf: OwnedBytes) {
        FREES.fetch_add(1, Ordering::SeqCst);
        if buf.is_valid() && buf.capacity > 0 {
            drop(unsafe { Vec::from_raw_parts(buf.ptr, buf.len, buf.capacity) });
        }
    }

    unsafe extern "C" fn mock_parse(
        source: TelemetrySourceV1,
        _name: ByteSlice,
    ) -> TelemetryParseResultV1 {
        let mut magic = [0u8; 4];
        let rc = unsafe { (source.read_at)(source.context, 0, magic.as_mut_ptr(), 4) };
        if rc != TELEMETRY_READ_OK {
            return TelemetryParseResultV1 {
                status: TELEMETRY_PARSE_IO_ERROR,
                output: owned_from_vec(b"short read".to_vec()),
            };
        }
        match &magic {
            b"RIMV" => {
                let telem = ExtensionTelemetry {
                    camera_brand: Some("OpenRime".into()),
                    camera_model: Some("RimeTest".into()),
                    frame_readout_time: Some(12.5),
                    current_orientations: vec![QuaternionSample {
                        timestamp_us: 1000,
                        w: 1.0,
                        x: 0.0,
                        y: 0.0,
                        z: 0.0,
                    }],
                    stabilization_targets: vec![QuaternionSample {
                        timestamp_us: 1000,
                        w: 1.0,
                        x: 0.0,
                        y: 0.0,
                        z: 0.0,
                    }],
                    ..Default::default()
                };
                TelemetryParseResultV1 {
                    status: TELEMETRY_PARSE_OK,
                    output: owned_from_vec(encode_rmt1(&telem).unwrap()),
                }
            }
            b"BAD!" => TelemetryParseResultV1 {
                status: TELEMETRY_PARSE_MALFORMED,
                output: owned_from_vec(b"corrupt container".to_vec()),
            },
            _ => TelemetryParseResultV1 {
                status: TELEMETRY_PARSE_UNSUPPORTED,
                output: OwnedBytes {
                    ptr: std::ptr::null_mut(),
                    len: 0,
                    capacity: 0,
                },
            },
        }
    }

    #[test]
    fn rmt1_roundtrip_and_c_abi_parse() {
        let desc = TelemetryExtensionV1 {
            abi_version: TELEMETRY_EXTENSION_ABI_VERSION,
            parse: mock_parse,
            free_buffer: mock_free,
        };
        let before = FREES.load(Ordering::SeqCst);

        let mut ok_cur = Cursor::new(b"RIMVpayload".to_vec());
        let parsed = parse_with_descriptor(desc, &mut ok_cur, 11, "clip.rimv")
            .unwrap()
            .expect("recognized RIMV mock");
        assert_eq!(parsed.camera_brand.as_deref(), Some("OpenRime"));
        assert_eq!(parsed.frame_readout_time, Some(12.5));
        assert_eq!(parsed.current_orientations.len(), 1);

        let mut unsup_cur = Cursor::new(b"MP4_data".to_vec());
        assert!(
            parse_with_descriptor(desc, &mut unsup_cur, 8, "clip.mp4")
                .unwrap()
                .is_none()
        );

        let mut bad_cur = Cursor::new(b"BAD!data".to_vec());
        assert!(parse_with_descriptor(desc, &mut bad_cur, 8, "bad.rimv").is_err());

        assert_eq!(FREES.load(Ordering::SeqCst) - before, 3);
    }

    #[test]
    fn rmt1_rejects_corrupt_buffers() {
        let encoded = encode_rmt1(&ExtensionTelemetry::default()).unwrap();
        assert!(decode_rmt1(&encoded).is_ok());
        assert!(decode_rmt1(&encoded[..10]).is_err());
        let mut bad = encoded.clone();
        bad[0] = b'X';
        assert!(decode_rmt1(&bad).is_err());
        let mut trailing = encoded;
        trailing.push(0);
        assert!(decode_rmt1(&trailing).is_err());
    }
}
