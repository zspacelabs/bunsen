//! # The workspace's test images
//!
//! The open images the workspace's tests read: photos of `ImageNet`-1k
//! classes, each released under CC0 1.0 by its author, found through
//! Openverse and downscaled to 512 pixels on the longer side; and a short
//! video clip ([`CALLE_MORELOS`]), released under CC0 1.0 by its author,
//! found on Wikimedia Commons, trimmed and downscaled.
//! `testdata/README.md` has each one's source, author and licence, and the
//! commands that made the clip.
//!
//! They are for basic local tests (decoding, preprocessing, a classifier's
//! top class) and may be committed and shipped. `ImageNet`'s own images,
//! which a validation compares against, are pulled at run time and never
//! committed.
//!
//! ```
//! let image = bunsen_test_images::GOLDEN_RETRIEVER;
//! assert!(image.path().exists());
//! assert_eq!(image.stem(), "golden_retriever");
//! assert_eq!(image.imagenet_index, 207);
//! ```
//!
//! The crate is a leaf: it depends on nothing in the workspace, so `bunsen`
//! itself can take it as a dev-dependency. It hands out paths, not pixels:
//! decoding is `bunsen::support::images`', and a clip's frames are a video
//! decoder's.

use std::path::{
    Path,
    PathBuf,
};

/// One committed image, under `testdata/`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageFixture {
    /// The image's file name.
    pub file: &'static str,
    /// Its width, in pixels.
    pub width: usize,
    /// Its height, in pixels.
    pub height: usize,
    /// The `ImageNet`-1k class it shows: its index in timm's class order.
    pub imagenet_index: usize,
    /// That class's `WordNet` synset.
    pub synset: &'static str,
    /// That class's lemmas, as timm names it.
    pub lemma: &'static str,
    /// The image's licence.
    pub licence: &'static str,
    /// The SHA-256 of the file.
    pub sha256: &'static str,
}

impl ImageFixture {
    /// The image's path.
    pub fn path(&self) -> PathBuf {
        testdata_dir().join(self.file)
    }

    /// The image's name: its file's stem (`golden_retriever`).
    pub fn stem(&self) -> &'static str {
        self.file.split('.').next().unwrap_or(self.file)
    }
}

/// The directory the committed images are in.
pub fn testdata_dir() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/testdata"))
}

/// Golden retriever: `ImageNet`-1k class 207 (CC0 1.0).
pub const GOLDEN_RETRIEVER: ImageFixture = ImageFixture {
    file: "golden_retriever.jpg",
    width: 512,
    height: 340,
    imagenet_index: 207,
    synset: "n02099601",
    lemma: "golden retriever",
    licence: "CC0 1.0",
    sha256: "811dae8cf7672e1f8fa91df20032d3d20e08ba3d303861b1b98f88c1a315eade",
};

/// Tabby: `ImageNet`-1k class 281 (CC0 1.0).
pub const TABBY_CAT: ImageFixture = ImageFixture {
    file: "tabby_cat.jpg",
    width: 512,
    height: 342,
    imagenet_index: 281,
    synset: "n02123045",
    lemma: "tabby, tabby cat",
    licence: "CC0 1.0",
    sha256: "6b1335c0e89d0eebdc1e445f801c184991d153fc8fe73450ad45e806e1110e91",
};

/// Goldfish: `ImageNet`-1k class 1 (CC0 1.0).
pub const GOLDFISH: ImageFixture = ImageFixture {
    file: "goldfish.jpg",
    width: 341,
    height: 512,
    imagenet_index: 1,
    synset: "n01443537",
    lemma: "goldfish, Carassius auratus",
    licence: "CC0 1.0",
    sha256: "8163d059ef09c38fa526172f7d01b2c7d5c1e57e92cb90c9e87bcc7a89806dfb",
};

/// Pizza: `ImageNet`-1k class 963 (CC0 1.0).
pub const PIZZA: ImageFixture = ImageFixture {
    file: "pizza.jpg",
    width: 512,
    height: 342,
    imagenet_index: 963,
    synset: "n07873807",
    lemma: "pizza, pizza pie",
    licence: "CC0 1.0",
    sha256: "1645581b1856c25f21814418492bdd7459c47bdd6277fb86ffe94bb360cdbefd",
};

/// School bus: `ImageNet`-1k class 779 (CC0 1.0).
pub const SCHOOL_BUS: ImageFixture = ImageFixture {
    file: "school_bus.jpg",
    width: 512,
    height: 377,
    imagenet_index: 779,
    synset: "n04146614",
    lemma: "school bus",
    licence: "CC0 1.0",
    sha256: "b673a50cb2071838ac875ffab5d6c3d7836eb65cb37d53f0f160d4f25f209aef",
};

/// Banana: `ImageNet`-1k class 954 (CC0 1.0).
pub const BANANA: ImageFixture = ImageFixture {
    file: "banana.jpg",
    width: 512,
    height: 384,
    imagenet_index: 954,
    synset: "n07753592",
    lemma: "banana",
    licence: "CC0 1.0",
    sha256: "da6fdf8cac8508aef31ddc49836ce5b9ba23eb1a5b9a89c1f583c79e9cf8ef5b",
};

/// One committed video clip, under `testdata/`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipFixture {
    /// The clip's file name.
    pub file: &'static str,
    /// Its width, in pixels.
    pub width: usize,
    /// Its height, in pixels.
    pub height: usize,
    /// Its frames.
    pub frames: usize,
    /// Its frame rate, frames per second, as a ratio: `[numerator,
    /// denominator]`.
    pub frame_rate: [usize; 2],
    /// The clip's licence.
    pub licence: &'static str,
    /// The SHA-256 of the file.
    pub sha256: &'static str,
}

impl ClipFixture {
    /// The clip's path.
    pub fn path(&self) -> PathBuf {
        testdata_dir().join(self.file)
    }

    /// The clip's name: its file's stem (`calle_morelos`).
    pub fn stem(&self) -> &'static str {
        self.file.split('.').next().unwrap_or(self.file)
    }
}

/// A walk down a street towards a parked car (CC0 1.0): 50 frames of
/// 640x360 at 355/12 (29.6) frames a second, VP9 in a `.webm` file. The camera
/// moves forward and pans; the scene runs from a car at arm's length to the far
/// end of the street.
pub const CALLE_MORELOS: ClipFixture = ClipFixture {
    file: "calle_morelos.webm",
    width: 640,
    height: 360,
    frames: 50,
    frame_rate: [355, 12],
    licence: "CC0 1.0",
    sha256: "9eaed623a8acf2188e42f55f753b7794c57fdeb869c819dd4655531e4877e008",
};

/// Every clip.
pub const CLIPS: [ClipFixture; 1] = [CALLE_MORELOS];

/// Every image, in the order above.
pub const ALL: [ImageFixture; 6] = [
    GOLDEN_RETRIEVER,
    TABBY_CAT,
    GOLDFISH,
    PIZZA,
    SCHOOL_BUS,
    BANANA,
];

#[cfg(test)]
mod tests {
    use sha2::{
        Digest,
        Sha256,
    };

    use super::*;

    /// The SHA-256 of a file, in hex.
    fn sha256_of(path: &Path) -> String {
        let bytes = std::fs::read(path).unwrap();
        Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    /// Every image is on disk with its digest.
    #[test]
    fn test_every_image_is_pinned() {
        for image in ALL {
            assert_eq!(sha256_of(&image.path()), image.sha256, "{}", image.file);
        }
    }

    /// Every clip is on disk with its digest, under 2 MB, and named by its
    /// stem.
    #[test]
    fn test_every_clip_is_pinned() {
        for clip in CLIPS {
            assert_eq!(sha256_of(&clip.path()), clip.sha256, "{}", clip.file);
            let size = std::fs::metadata(clip.path()).unwrap().len();
            assert!(size < 2 << 20, "{}: {size} bytes", clip.file);
        }
        assert_eq!(CALLE_MORELOS.stem(), "calle_morelos");
    }
}
