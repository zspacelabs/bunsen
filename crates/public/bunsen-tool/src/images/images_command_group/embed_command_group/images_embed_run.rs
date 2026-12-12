//! `images embed run`.

use std::path::PathBuf;

use bunsen::{
    errors::{
        BunsenError,
        BunsenResult,
    },
    kits::images::{
        classification::pretrained::DEFAULT_IMAGE_CLASSIFIER_MODEL,
        support::eval::try_load_eval_batch,
    },
};
use bunsen_app::run::ModelRun;

use crate::images::{
    load_image_model,
    output::{
        ImagesRunArgs,
        write_f32_safetensors,
    },
};

/// Embeds image files.
#[derive(clap::Args, Debug)]
pub struct ImagesEmbedRunCommand {
    #[clap(flatten)]
    run: ImagesRunArgs,

    /// The checkpoint: a name `images classify list` shows, or
    /// `hf:timm/<repo>`.
    #[arg(long, default_value = DEFAULT_IMAGE_CLASSIFIER_MODEL)]
    model: String,

    /// The safetensors file to write.
    ///
    /// Its `features` are `[images, d]` float32; its metadata names the image
    /// files, in order, as JSON.
    #[arg(long, short)]
    output: PathBuf,
}

impl ImagesEmbedRunCommand {
    /// Embeds the images and writes their features.
    pub fn run(&self) -> BunsenResult<()> {
        let ModelRun {
            cache,
            device,
            policy,
        } = self.run.start()?;
        let loaded = load_image_model(&self.model, &cache, &device, policy)?;
        let batch = try_load_eval_batch(&loaded.card.transform, &self.run.images, &device)?;
        let features = loaded
            .model
            .forward_pooled(batch)
            .cast(burn::tensor::DType::F32);
        let [n, d] = features.dims();
        let values = features
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .map_err(|e| BunsenError::internal(format!("the features: {e:?}")))?;
        let images: Vec<String> = self
            .run
            .images
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        write_f32_safetensors(
            &self.output,
            "features",
            vec![n, d],
            &values,
            &[
                (
                    "images",
                    serde_json::to_string(&images).expect("paths serialize"),
                ),
                ("model", self.model.clone()),
            ],
        )?;
        println!("{n} x {d} features: {}", self.output.display());
        Ok(())
    }
}
