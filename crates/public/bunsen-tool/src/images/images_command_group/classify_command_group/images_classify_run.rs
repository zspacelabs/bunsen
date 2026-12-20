//! `images classify run`.

use bunsen::{
    errors::BunsenResult,
    kits::images::classification::driver::classify_files,
};
use bunsen_app::{
    choose::run_model_help,
    run::ModelRun,
};
use serde::Serialize;

use crate::{
    images::{
        ImagesClassifyTask,
        load_image_model,
        output::{
            ImagesRun,
            ImagesRunArgs,
        },
    },
    support::{
        Format,
        ModelTask,
    },
};

/// Classifies image files.
#[derive(clap::Args, Debug)]
#[command(after_long_help = run_model_help(<ImagesClassifyTask as ModelTask>::EXAMPLES))]
pub struct ImagesClassifyRunCommand {
    #[clap(flatten)]
    run: ImagesRunArgs<ImagesClassifyTask>,

    /// How many classes to print per image.
    #[arg(short, long, default_value_t = 5)]
    k: usize,

    /// The results' format: YAML, or JSON on one line.
    #[arg(long, value_enum, default_value_t = Format::Yml)]
    format: Format,
}

/// One image's top classes, as `images classify run` prints them.
#[derive(Debug, Serialize)]
pub struct ImageClasses {
    /// The image file.
    pub image: String,

    /// Its top classes, most probable first.
    pub classes: Vec<ClassScore>,
}

/// One class of an image's top classes.
#[derive(Debug, Serialize)]
pub struct ClassScore {
    /// The class's index in the head.
    pub index: usize,

    /// Its softmax probability.
    pub probability: f32,

    /// Its readable name, when the checkpoint has labels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,

    /// Its `WordNet` synset, when the checkpoint has labels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub synset: Option<String>,
}

impl ImagesClassifyRunCommand {
    /// Classifies the images and prints their classes.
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
        if loaded.model.n_classes() == 0 {
            return Err(bunsen::errors::BunsenError::unsupported(format!(
                "{}: a headless image tower has no classes; `bunsen-tool images embed` writes its \
                 features",
                model
            )));
        }
        let top = classify_files(
            loaded.model.as_ref(),
            &loaded.card,
            &self.run.images,
            self.k,
            &device,
        )?;
        let results: Vec<ImageClasses> = self
            .run
            .images
            .iter()
            .zip(top)
            .map(|(image, classes)| ImageClasses {
                image: image.display().to_string(),
                classes: classes
                    .into_iter()
                    .map(|c| ClassScore {
                        index: c.index,
                        probability: c.probability,
                        name: c.name,
                        synset: c.synset,
                    })
                    .collect(),
            })
            .collect();
        print!("{}", self.format.render(&results, "the classes")?);
        Ok(())
    }
}
