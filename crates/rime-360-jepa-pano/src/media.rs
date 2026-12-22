//! Unified `MediaSource` abstraction over dual/single-track panoramic video (`rimescope-io::movie`),
//! single/directory RGB images, pre-stitched ERP video, and verified `jepa360-run-v1` artifact bundles.

use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use rime_360_jepa_core::run_bundle::{self, LoadedRunBundle};
use rimescope_io::movie::{Decoder, Movie};
use rimescope_io::sensors::Sensors;
use rimescope_io::tags::Field;

use crate::calibration::{self, ResolvedCalibration, SourceKind};

/// One decoded source frame ready for Stage-1 Direct Stitch or direct ERP display.
#[derive(Clone, Debug)]
pub struct DecodedSourceFrame {
    pub pts_us: i64,
    pub label: String,
    pub primary_size: [u32; 2],
    pub primary_rgb: Vec<u8>,
    pub secondary_size: Option<[u32; 2]>,
    pub secondary_rgb: Option<Vec<u8>>,
    /// True when `primary_rgb` carries left+right eyes side-by-side in one track (e.g. `.lrp`).
    pub packed_side_by_side: bool,
    /// Optional precomputed JEPA360 RGB image (from a loaded `jepa360-run-v1` bundle).
    pub precomputed_jepa_rgb: Option<Vec<u8>>,
}

/// Configurable-resolution synchronized dual/single-eye decoder built directly on
/// `rimescope_io::movie::Decoder::start`, bypassing the 512×512 cap of `rimescope_io::movie::Pair`.
pub struct SyncedVideoReader {
    decoders: Vec<Decoder>,
    start_us: i64,
    limit_us: Option<i64>,
    last_us: Option<i64>,
    eye_size: [usize; 2],
    packed_sbs: bool,
}

impl SyncedVideoReader {
    pub fn start(
        movie: &Movie,
        start_s: f64,
        eye_w: usize,
        eye_h: usize,
        packed_sbs: bool,
    ) -> Result<Self> {
        ensure!(
            start_s.is_finite()
                && start_s >= 0.0
                && eye_w > 0
                && eye_h > 0
                && eye_w <= 4096
                && eye_h <= 4096,
            "invalid decode target {}x{} at {start_s}s",
            eye_w,
            eye_h
        );
        let seek = if movie.reordered {
            (start_s - 0.5).max(0.0)
        } else {
            start_s
        };
        let decoders = movie
            .video
            .iter()
            .map(|(stream_idx, _)| {
                Decoder::start(&movie.path, *stream_idx, seek, eye_w, eye_h, None)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            decoders,
            start_us: (start_s * 1e6).round() as i64,
            limit_us: movie.short_tail.then_some(movie.last_us),
            last_us: None,
            eye_size: [eye_w, eye_h],
            packed_sbs,
        })
    }

    pub fn read_next(&mut self) -> Result<Option<DecodedSourceFrame>> {
        loop {
            if self
                .last_us
                .zip(self.limit_us)
                .is_some_and(|(last, lim)| last >= lim)
            {
                return Ok(None);
            }
            let mut pics = Vec::with_capacity(self.decoders.len());
            for dec in &mut self.decoders {
                if let Some(p) = dec.next_picture()? {
                    pics.push(p);
                }
            }
            if pics.is_empty() {
                return Ok(None);
            }
            ensure!(
                pics.len() == self.decoders.len(),
                "video tracks ended at different frames"
            );
            if pics.len() == 2 {
                ensure!(
                    pics[0].us.abs_diff(pics[1].us) <= 5000,
                    "eyes differ by more than 5 ms: {} vs {}",
                    pics[0].us,
                    pics[1].us
                );
            }
            let pts_us = pics[0].us;
            self.last_us = Some(pts_us);
            if pts_us >= self.start_us {
                let size = [self.eye_size[0] as u32, self.eye_size[1] as u32];
                let mut iter = pics.into_iter();
                let p0 = iter.next().unwrap();
                let p1 = iter.next();
                return Ok(Some(DecodedSourceFrame {
                    pts_us,
                    label: format!("{:.3} s", pts_us as f64 / 1e6),
                    primary_size: size,
                    primary_rgb: p0.rgb,
                    secondary_size: p1.as_ref().map(|_| size),
                    secondary_rgb: p1.map(|p| p.rgb),
                    packed_side_by_side: self.packed_sbs && self.decoders.len() == 1,
                    precomputed_jepa_rgb: None,
                }));
            }
        }
    }
}

/// Unified panoramic media source (Video, Single Image, Image Directory, or JEPA360 Run Bundle).
#[allow(clippy::large_enum_variant)]
pub enum MediaSource {
    Video {
        movie: Movie,
        calibration: ResolvedCalibration,
        sensors: Option<Sensors>,
        decode_size: [usize; 2],
    },
    ImageSet {
        paths: Vec<PathBuf>,
        calibration: ResolvedCalibration,
    },
    JepaRun {
        bundle: Box<LoadedRunBundle>,
        calibration: ResolvedCalibration,
    },
}

impl MediaSource {
    /// Opens a video file, single image, directory of images, or `jepa360-run-v1` bundle directory.
    pub fn open(
        path: &Path,
        explicit_calib: Option<&Path>,
        max_decode_edge: usize,
    ) -> Result<Self> {
        ensure!(
            path.exists(),
            "input path does not exist: {}",
            path.display()
        );

        // 1. jepa360-run-v1 bundle directory
        if path.is_dir() && path.join("manifest.json").is_file() {
            let bundle = run_bundle::load_run_bundle(path)?;
            let dims = [
                bundle.manifest.width as usize,
                bundle.manifest.height as usize,
            ];
            let calibration =
                calibration::resolve_calibration(path, explicit_calib, Some(dims), 0)?;
            return Ok(Self::JepaRun {
                bundle: Box::new(bundle),
                calibration,
            });
        }

        // 2. Directory of RGB images
        if path.is_dir() {
            let mut paths = Vec::new();
            for entry in std::fs::read_dir(path)? {
                let p = entry?.path();
                if p.is_file() && is_image_ext(&p) {
                    paths.push(p);
                }
            }
            paths.sort();
            ensure!(
                !paths.is_empty(),
                "no supported images (.png/.jpg/.webp) or jepa360-run-v1 manifest in {}",
                path.display()
            );
            let dims = image::image_dimensions(&paths[0])
                .map(|(w, h)| [w as usize, h as usize])
                .ok();
            let calibration = calibration::resolve_calibration(&paths[0], explicit_calib, dims, 0)?;
            return Ok(Self::ImageSet { paths, calibration });
        }

        // 3. Single RGB image
        if is_image_ext(path) {
            let dims = image::image_dimensions(path)
                .map(|(w, h)| [w as usize, h as usize])
                .ok();
            let calibration = calibration::resolve_calibration(path, explicit_calib, dims, 0)?;
            return Ok(Self::ImageSet {
                paths: vec![path.to_path_buf()],
                calibration,
            });
        }

        // 4. Video container (.insv / .osv / .rimv / .lrp / .mp4 / .mov) via rimescope-io::movie
        let movie = rimescope_io::movie::open_indexed(path, true).with_context(|| {
            format!("failed to open video via rimescope-io: {}", path.display())
        })?;
        let dims = movie.dimensions.first().copied();
        let calibration =
            calibration::resolve_calibration(path, explicit_calib, dims, movie.video.len())?;
        let sensors = rimescope_io::sensors::load_movie(&movie).ok();
        let decode_size = choose_decode_size(
            dims,
            calibration.is_side_by_side_single_track,
            max_decode_edge,
        );

        Ok(Self::Video {
            movie,
            calibration,
            sensors,
            decode_size,
        })
    }

    pub fn calibration(&self) -> &ResolvedCalibration {
        match self {
            Self::Video { calibration, .. }
            | Self::ImageSet { calibration, .. }
            | Self::JepaRun { calibration, .. } => calibration,
        }
    }

    pub fn calibration_mut(&mut self) -> &mut ResolvedCalibration {
        match self {
            Self::Video { calibration, .. }
            | Self::ImageSet { calibration, .. }
            | Self::JepaRun { calibration, .. } => calibration,
        }
    }

    pub fn source_kind(&self) -> SourceKind {
        self.calibration().source_kind
    }

    pub fn is_video(&self) -> bool {
        matches!(self, Self::Video { .. })
    }

    pub fn item_count(&self) -> usize {
        match self {
            Self::Video { movie, .. } => movie.pts_us.len().max(1),
            Self::ImageSet { paths, .. } => paths.len(),
            Self::JepaRun { .. } => 1,
        }
    }

    pub fn duration_s(&self) -> f64 {
        match self {
            Self::Video { movie, .. } => movie.duration,
            _ => 0.0,
        }
    }

    pub fn video_movie(&self) -> Option<&Movie> {
        match self {
            Self::Video { movie, .. } => Some(movie),
            _ => None,
        }
    }

    pub fn sensors(&self) -> Option<&Sensors> {
        match self {
            Self::Video { sensors, .. } => sensors.as_ref(),
            _ => None,
        }
    }

    pub fn loaded_bundle(&self) -> Option<&LoadedRunBundle> {
        match self {
            Self::JepaRun { bundle, .. } => Some(bundle),
            _ => None,
        }
    }

    /// Reads raw GPMF packet fields at index `packet_idx` (for Studio Raw Metadata inspector).
    pub fn read_gpmf_fields(&self, packet_idx: usize) -> Result<Vec<Field>> {
        let Self::Video { movie, .. } = self else {
            return Ok(Vec::new());
        };
        let Some(pkt) = movie.packets.get(packet_idx) else {
            return Ok(Vec::new());
        };
        let mut f = File::open(&movie.path)?;
        rimescope_io::tags::read(&mut f, pkt)
    }

    /// Decodes a single frame at microsecond timestamp `pts_us` (video) or sample index `index` (images/run).
    pub fn load_frame(&self, index: usize, pts_us: Option<i64>) -> Result<DecodedSourceFrame> {
        match self {
            Self::Video {
                movie,
                calibration,
                decode_size,
                ..
            } => {
                let target_us = pts_us
                    .or_else(|| movie.pts_us.get(index).copied())
                    .unwrap_or(0)
                    .clamp(0, movie.last_us.max(0));
                let start_s = target_us as f64 / 1e6;
                let mut reader = SyncedVideoReader::start(
                    movie,
                    start_s,
                    decode_size[0],
                    decode_size[1],
                    calibration.is_side_by_side_single_track,
                )?;
                reader
                    .read_next()?
                    .with_context(|| format!("no video frame decoded at {target_us} us"))
            }
            Self::ImageSet { paths, calibration } => {
                let path = paths
                    .get(index)
                    .with_context(|| format!("image index {index} out of bounds"))?;
                let img = image::open(path)
                    .with_context(|| format!("decode image {}", path.display()))?
                    .to_rgb8();
                let (w, h) = img.dimensions();
                Ok(DecodedSourceFrame {
                    pts_us: index as i64 * 1_000_000,
                    label: path
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into_owned(),
                    primary_size: [w, h],
                    primary_rgb: img.into_raw(),
                    secondary_size: None,
                    secondary_rgb: None,
                    packed_side_by_side: calibration.is_side_by_side_single_track,
                    precomputed_jepa_rgb: None,
                })
            }
            Self::JepaRun { bundle, .. } => Ok(DecodedSourceFrame {
                pts_us: bundle.manifest.pts_us.unwrap_or(0),
                label: format!("{} ({})", bundle.manifest.task, bundle.manifest.model_id),
                primary_size: [bundle.manifest.width, bundle.manifest.height],
                primary_rgb: bundle.rgb_erp.clone(),
                secondary_size: None,
                secondary_rgb: None,
                packed_side_by_side: false,
                precomputed_jepa_rgb: bundle.jepa_rgb.clone(),
            }),
        }
    }

    /// Starts a sequential video stream reader from `start_s` for smooth playback or batch encode.
    pub fn start_video_stream(&self, start_s: f64) -> Result<SyncedVideoReader> {
        let Self::Video {
            movie,
            calibration,
            decode_size,
            ..
        } = self
        else {
            bail!("not a video media source");
        };
        SyncedVideoReader::start(
            movie,
            start_s,
            decode_size[0],
            decode_size[1],
            calibration.is_side_by_side_single_track,
        )
    }

    /// Saves a `rimescope-io` verified bookmark JSON (video sources only).
    pub fn save_bookmark(&self, out: &Path, pts_us: i64) -> Result<()> {
        let Self::Video { movie, .. } = self else {
            bail!("bookmarks apply only to video sources");
        };
        movie.bookmark(out, pts_us)
    }

    /// Restores a verified bookmark JSON timestamp (video sources only).
    pub fn restore_bookmark(&self, file: &Path) -> Result<i64> {
        let Self::Video { movie, .. } = self else {
            bail!("bookmarks apply only to video sources");
        };
        movie.restore(file)
    }
}

fn is_image_ext(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref(),
        Some("png" | "jpg" | "jpeg" | "webp")
    )
}

fn choose_decode_size(dims: Option<[usize; 2]>, packed_sbs: bool, max_edge: usize) -> [usize; 2] {
    let max_edge = max_edge.clamp(256, 4096);
    let Some([w, h]) = dims else {
        return if packed_sbs {
            [max_edge.min(2048), (max_edge / 2).min(1024)]
        } else {
            [max_edge.min(1024), max_edge.min(1024)]
        };
    };
    if w == 0 || h == 0 {
        return [1024, 1024];
    }
    let scale = (max_edge as f64 / w.max(h) as f64).min(1.0);
    let dw = (((w as f64 * scale).round() as usize) & !1).max(64);
    let dh = (((h as f64 * scale).round() as usize) & !1).max(64);
    [dw, dh]
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgb};

    #[test]
    fn opens_single_erp_image_and_directory() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("pano-media-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let img_path = dir.join("pano_000.png");
        let img = ImageBuffer::from_fn(64, 32, |x, y| Rgb([(x * 4) as u8, (y * 8) as u8, 128]));
        img.save(&img_path)?;

        let src = MediaSource::open(&img_path, None, 1024)?;
        assert_eq!(src.source_kind(), SourceKind::EquirectangularMedia);
        assert_eq!(src.calibration().badge(), "RGB-ERP");
        let frame = src.load_frame(0, None)?;
        assert_eq!(frame.primary_size, [64, 32]);
        assert_eq!(frame.primary_rgb.len(), 64 * 32 * 3);

        let dir_src = MediaSource::open(&dir, None, 1024)?;
        assert_eq!(dir_src.item_count(), 1);

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
