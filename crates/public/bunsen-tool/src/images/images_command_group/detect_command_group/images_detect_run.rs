//! `images detect run`.

use std::{
    collections::BTreeSet,
    path::{
        Path,
        PathBuf,
    },
};

use bunsen::{
    errors::{
        BunsenError,
        BunsenResult,
        sys_at,
    },
    kits::images::detection::driver::{
        Detection,
        InstanceMask,
        try_detect_files,
    },
};
use bunsen_app::{
    cache::WeightsCacheArgs,
    device::BackendArgs,
    logging::{
        LogArgs,
        LogPolicy,
    },
    precision::MinPrecisionArgs,
};
use log::LevelFilter;
use serde::Serialize;

use crate::{
    images::{
        DEFAULT_DETECTOR,
        load_detector,
    },
    support::Format,
};

/// Detects objects in image files.
#[derive(clap::Args, Debug)]
pub struct ImagesDetectRunCommand {
    #[clap(flatten)]
    logging: LogArgs,

    #[clap(flatten)]
    cache: WeightsCacheArgs,

    /// The device.
    #[clap(flatten)]
    device: BackendArgs,

    /// The narrowest float the checkpoint's weights are placed in.
    #[clap(flatten)]
    precision: MinPrecisionArgs,

    /// The checkpoint: a name `images detect list` shows.
    #[arg(long, default_value = DEFAULT_DETECTOR)]
    model: String,

    /// The detection mode: `top-k` or `suppression`.
    ///
    /// The checkpoint's default when not given: a YOLO26 detector's is
    /// `top-k` (its second tower copy), and it has `suppression` (its first);
    /// the earlier YOLO detectors have only `suppression`.
    #[arg(long)]
    mode: Option<String>,

    /// The score a detection must be above.
    ///
    /// The checkpoint's own when not given (0.25 for a YOLO detector).
    #[arg(long)]
    confidence: Option<f64>,

    /// The overlap (`IoU`) above which a box suppresses a weaker one.
    ///
    /// Under suppression; a box suppresses only boxes of its own class. The
    /// checkpoint's own when not given (0.5 for a YOLO detector).
    #[arg(long)]
    overlap: Option<f64>,

    /// The most detections per image: under top-k, the pairs selected.
    ///
    /// The checkpoint's own when not given (1000 for a YOLO detector).
    #[arg(long)]
    max_detections: Option<usize>,

    /// A segmenter's instance masks: files, or outlines printed.
    ///
    /// `pngs`: `{image}.{i}.png` in `--mask-dir`, object `i`'s mask, 0 or 255,
    /// at the image's size. `label-map`: `{image}.masks.png` in `--mask-dir`,
    /// 16-bit, 0 where no object is, `i + 1` where object `i` is (the better
    /// object where two overlap). `polygons`: each object's outlines printed
    /// with it, closed loops through pixel corners `[x, y]` (its outer
    /// boundaries clockwise on screen, its holes anticlockwise; filled by the
    /// nonzero rule, the mask). Each object's mask area, in pixels, is printed
    /// with it. Without this flag a segmenter's masks are not computed.
    #[arg(long, value_enum)]
    masks: Option<MaskOutput>,

    /// The directory the mask files go in; made if missing.
    ///
    /// Required by `--masks pngs` and `--masks label-map`.
    #[arg(long, requires = "masks", required_if_eq_any([("masks", "pngs"), ("masks", "label-map")]))]
    mask_dir: Option<PathBuf>,

    /// The results' format: YAML, or JSON on one line.
    #[arg(long, value_enum, default_value_t = Format::Yml)]
    format: Format,

    /// The image files (JPEG, PNG or GIF).
    #[arg(required = true)]
    images: Vec<PathBuf>,
}

/// How `images detect run` writes a segmenter's masks.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaskOutput {
    /// A PNG per object: its mask, 0 or 255.
    Pngs,

    /// A 16-bit PNG per image: 0 where no object is, `i + 1` where object
    /// `i` is.
    LabelMap,

    /// Each object's outline polygons, printed with it.
    Polygons,
}

/// One image's detections, as `images detect run` prints them.
#[derive(Debug, Serialize)]
pub struct ImageObjects {
    /// The image file.
    pub image: String,

    /// Its label map, under `--masks label-map`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub masks: Option<String>,

    /// The objects in it, best first.
    pub objects: Vec<DetectedObject>,
}

/// One detected object.
#[derive(Debug, Serialize)]
pub struct DetectedObject {
    /// The class's index in the head.
    pub class: usize,

    /// Its readable name, when the checkpoint has labels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,

    /// The detection's score, in `[0, 1]`.
    pub score: f32,

    /// Its box's corners `[x1, y1, x2, y2]`, in the image's pixels.
    #[serde(rename = "box")]
    pub xyxy: [f32; 4],

    /// Its mask's file, under `--masks pngs`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mask: Option<String>,

    /// Its mask's area, in the image's pixels, under `--masks`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub area: Option<usize>,

    /// Its mask's outlines, under `--masks polygons`: closed loops of pixel
    /// corners `[x, y]` ([`InstanceMask::outlines`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outline: Option<Vec<Vec<[usize; 2]>>>,
}

/// A mask's pixels as an image of `frame` (`[height, width]`), each pixel
/// `on` where set.
fn mask_pixels<P: Copy + Default>(
    mask: &InstanceMask,
    on: P,
) -> Vec<P> {
    let mut pixels = vec![P::default(); mask.frame[0] * mask.frame[1]];
    paint(&mut pixels, mask, on);
    pixels
}

/// Sets `pixels` (a row-major image of `mask`'s frame) to `value` where
/// `mask` is set.
fn paint<P: Copy>(
    pixels: &mut [P],
    mask: &InstanceMask,
    value: P,
) {
    let ([y0, x0], [h, w], width) = (mask.origin, mask.size, mask.frame[1]);
    for (row, bits) in mask.bits.chunks(w.max(1)).enumerate().take(h) {
        for (col, &bit) in bits.iter().enumerate() {
            if bit {
                pixels[(y0 + row) * width + x0 + col] = value;
            }
        }
    }
}

/// Encodes `image` as a PNG and writes it at `path`.
fn write_png(
    image: impl Into<image::DynamicImage>,
    path: &Path,
) -> BunsenResult<()> {
    let mut png = Vec::new();
    image
        .into()
        .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .map_err(|e| BunsenError::internal(format!("encoding {}: {e}", path.display())))?;
    std::fs::write(path, png).map_err(sys_at("write", path))
}

impl ImagesDetectRunCommand {
    /// Detects the images' objects and prints them.
    pub fn run(&self) -> BunsenResult<()> {
        self.logging
            .init(LogPolicy::new(LevelFilter::Warn, LevelFilter::Warn))?;
        let cache = self.cache.init()?;
        let device = self.device.open()?;
        let mut loaded = load_detector(&self.model, &cache, &device, self.precision.load_policy())?;
        let mut detection = loaded.card.detection.take().ok_or_else(|| {
            BunsenError::unsupported(format!("{}: a model with no detection decode", self.model))
        })?;
        if let Some(mode) = &self.mode {
            detection = detection.try_with_default(mode)?;
        }
        let mode = detection.default_mode_mut();
        match self.masks {
            // Without the flag, a segmenter's masks are not computed.
            None => mode.masks = None,
            Some(_) if mode.masks.is_none() => {
                return Err(BunsenError::unsupported(format!(
                    "{}'s {} mode makes no masks: a segmenter's does",
                    self.model, mode.name
                )));
            }
            Some(_) => {}
        }
        let mask_dir = self.mask_dir()?;
        let selection = &mut detection.default_mode_mut().selection;
        if let Some(confidence) = self.confidence {
            selection.confidence = confidence;
        }
        if let Some(overlap) = self.overlap {
            selection.overlap = overlap;
        }
        if let Some(max) = self.max_detections {
            selection.max_detections = max;
        }
        loaded.card.detection = Some(detection);
        let found = try_detect_files(loaded.model.as_ref(), &loaded.card, &self.images, &device)?;
        let results = self
            .images
            .iter()
            .zip(found)
            .map(|(image, detections)| self.image_objects(image, detections, mask_dir.as_deref()))
            .collect::<BunsenResult<Vec<_>>>()?;
        print!("{}", self.format.render(&results, "the detections")?);
        Ok(())
    }

    /// The mask directory, made, when masks are written; refuses images of
    /// one file stem, whose mask files would collide.
    fn mask_dir(&self) -> BunsenResult<Option<PathBuf>> {
        let Some(dir) = &self.mask_dir else {
            return Ok(None);
        };
        if self.masks == Some(MaskOutput::Polygons) {
            return Err(BunsenError::illegal(
                "--mask-dir with --masks polygons, which writes no files",
            ));
        }
        let mut stems = BTreeSet::new();
        for image in &self.images {
            let stem = mask_stem(image);
            if !stems.insert(stem.clone()) {
                return Err(BunsenError::illegal(format!(
                    "two images are named {stem:?}: their mask files in {} would collide",
                    dir.display()
                )));
            }
        }
        std::fs::create_dir_all(dir).map_err(sys_at("create", dir))?;
        Ok(Some(dir.clone()))
    }

    /// One image's printed objects, its mask files written under `--masks`.
    fn image_objects(
        &self,
        image: &Path,
        detections: Vec<Detection>,
        mask_dir: Option<&Path>,
    ) -> BunsenResult<ImageObjects> {
        let stem = mask_stem(image);
        let mut masks = None;
        let mut objects: Vec<DetectedObject> = detections
            .iter()
            .map(|d| DetectedObject {
                class: d.class,
                name: d.label.clone(),
                score: d.score,
                xyxy: d.xyxy,
                mask: None,
                area: d.mask.as_ref().map(InstanceMask::area),
                outline: None,
            })
            .collect();
        if self.masks == Some(MaskOutput::Polygons) {
            for (d, object) in detections.iter().zip(&mut objects) {
                object.outline = d.mask.as_ref().map(InstanceMask::outlines);
            }
        }
        if let (Some(output), Some(dir)) = (self.masks, mask_dir) {
            let frames: Vec<&InstanceMask> = detections
                .iter()
                .map(|d| {
                    d.mask
                        .as_ref()
                        .expect("a masking mode's detection has a mask")
                })
                .collect();
            match output {
                MaskOutput::Pngs => {
                    for (i, (mask, object)) in frames.iter().zip(&mut objects).enumerate() {
                        let path = dir.join(format!("{stem}.{i}.png"));
                        let [h, w] = mask.frame;
                        let pixels = image::GrayImage::from_raw(
                            w as u32,
                            h as u32,
                            mask_pixels(mask, 255u8),
                        )
                        .expect("a frame's pixels");
                        write_png(pixels, &path)?;
                        object.mask = Some(path.display().to_string());
                    }
                }
                MaskOutput::LabelMap => {
                    let [h, w] = image_frame(image, &frames)?;
                    let mut pixels = vec![0u16; h * w];
                    // The worst first, so the better of two overlapping wins.
                    for (i, mask) in frames.iter().enumerate().rev() {
                        paint(&mut pixels, mask, i as u16 + 1);
                    }
                    let path = dir.join(format!("{stem}.masks.png"));
                    let map = image::ImageBuffer::<image::Luma<u16>, _>::from_raw(
                        w as u32, h as u32, pixels,
                    )
                    .expect("a frame's pixels");
                    write_png(map, &path)?;
                    masks = Some(path.display().to_string());
                }
                MaskOutput::Polygons => unreachable!("polygons write no files"),
            }
        }
        Ok(ImageObjects {
            image: image.display().to_string(),
            masks,
            objects,
        })
    }
}

/// An image's name in its mask files: its file stem.
fn mask_stem(image: &Path) -> String {
    image
        .file_stem()
        .map_or_else(|| "image".to_string(), |s| s.to_string_lossy().into_owned())
}

/// The frame of an image's masks: their shared one, or (no objects) the
/// image's own size, read from its file's header.
fn image_frame(
    image: &Path,
    masks: &[&InstanceMask],
) -> BunsenResult<[usize; 2]> {
    if let Some(mask) = masks.first() {
        return Ok(mask.frame);
    }
    let (w, h) = image::image_dimensions(image)
        .map_err(|e| BunsenError::invalid_resource(format!("{}: {e}", image.display())))?;
    Ok([h as usize, w as usize])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mask of a 4x5 frame: a 2x3 span at `(1, 1)`, its pixels `bits`.
    fn mask(bits: [bool; 6]) -> InstanceMask {
        InstanceMask {
            frame: [4, 5],
            origin: [1, 1],
            size: [2, 3],
            bits: bits.to_vec(),
        }
    }

    /// A mask's pixels land at its span in its frame; painting the worst
    /// object first leaves the better on top where two overlap.
    #[test]
    fn test_mask_pixels_and_label_order() {
        let a = mask([true, true, false, false, true, true]);
        let b = mask([true, false, true, true, true, false]);
        let pixels = mask_pixels(&a, 255u8);
        assert_eq!(
            pixels,
            vec![
                0, 0, 0, 0, 0, //
                0, 255, 255, 0, 0, //
                0, 0, 255, 255, 0, //
                0, 0, 0, 0, 0,
            ]
        );
        let mut labels = vec![0u16; 20];
        for (i, m) in [&a, &b].iter().enumerate().rev() {
            paint(&mut labels, m, i as u16 + 1);
        }
        assert_eq!(
            labels,
            vec![
                0, 0, 0, 0, 0, //
                0, 1, 1, 2, 0, //
                0, 2, 1, 1, 0, //
                0, 0, 0, 0, 0,
            ]
        );
    }

    /// A written mask PNG reads back as its pixels; a 16-bit label map keeps
    /// its labels.
    #[test]
    fn test_write_png_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let gray = dir.path().join("m.png");
        let m = mask([true, false, true, false, true, false]);
        write_png(
            image::GrayImage::from_raw(5, 4, mask_pixels(&m, 255u8)).unwrap(),
            &gray,
        )
        .unwrap();
        let back = image::open(&gray).unwrap().into_luma8();
        assert_eq!(back.into_raw(), mask_pixels(&m, 255u8));

        let labels = dir.path().join("l.png");
        let values: Vec<u16> = (0..20).map(|i| i * 1000).collect();
        write_png(
            image::ImageBuffer::<image::Luma<u16>, _>::from_raw(5, 4, values.clone()).unwrap(),
            &labels,
        )
        .unwrap();
        assert_eq!(
            image::open(&labels).unwrap().into_luma16().into_raw(),
            values
        );
        assert_eq!(mask_stem(Path::new("a/bus.jpg")), "bus");
    }
}
