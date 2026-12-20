//! `images embed run`.

use std::path::PathBuf;

use bunsen::{
    errors::{
        BunsenErrorCategory,
        BunsenResult,
        ForeignResultExt,
    },
    kits::images::support::eval::try_load_eval_batch,
};
use bunsen_app::{
    choose::run_model_help,
    run::ModelRun,
};

use crate::{
    images::{
        ImagesEmbedTask,
        load_image_model,
        output::{
            ImagesRun,
            ImagesRunArgs,
            write_f32_safetensors,
        },
    },
    support::ModelTask,
};

/// Embeds image files.
#[derive(clap::Args, Debug)]
#[command(after_long_help = run_model_help(<ImagesEmbedTask as ModelTask>::EXAMPLES))]
pub struct ImagesEmbedRunCommand {
    #[clap(flatten)]
    run: ImagesRunArgs<ImagesEmbedTask>,

    /// The safetensors file to write.
    ///
    /// Its `features` are `[images, d]` float32; its metadata names the image
    /// files, in order, as JSON.
    #[arg(long, short, value_name = "FILE")]
    out: PathBuf,
}

impl ImagesEmbedRunCommand {
    /// Embeds the images and writes their features.
    pub fn run(&self) -> BunsenResult<()> {
        let Some(ImagesRun {
            run:
                ModelRun {
                    cache,
                    device,
                    policy,
                },
            model,
        }) = self.run.start()?
        else {
            return Ok(());
        };
        let loaded = load_image_model(&model, &cache, &device, policy)?;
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
            .or_category(BunsenErrorCategory::Invariant, "the features")?;
        let images: Vec<String> = self
            .run
            .images
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        write_f32_safetensors(
            &self.out,
            "features",
            vec![n, d],
            &values,
            &[
                (
                    "images",
                    serde_json::to_string(&images).expect("paths serialize"),
                ),
                ("model", model.clone()),
            ],
        )?;
        println!("{n} x {d} features: {}", self.out.display());
        Ok(())
    }
}
