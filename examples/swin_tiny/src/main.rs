#![recursion_limit = "256"]
use burn::tensor::Device;
extern crate core;

use std::sync::Arc;

use bunsen::{
    blocks::{
        images::drop::drop_block::{
            DropBlock2d,
            DropBlock2dConfig,
            DropBlockOptions,
        },
        transformers::models::staged_vision_encoder::StagedVisionEncoderModel,
    },
    burner::module::ModuleInit,
    errors::{
        BunsenError,
        BunsenResult,
        ResultContext,
    },
    kits::images::classification::swin::v2::SwinV2ContractConfig,
};
use bunsen_app::device::{
    DeviceArgs,
    DevicePrefs,
};
use bunsen_firehose::{
    burn_support::{
        batcher::{
            BatcherInputAdapter,
            BatcherOutputAdapter,
            FirehoseExecutorBatcher,
        },
        path_scanning,
    },
    core::{
        FirehoseRowBatch,
        FirehoseRowReader,
        FirehoseRowWriter,
        FirehoseTableSchema,
        operations::executor::SequentialBatchExecutor,
        schema::ColumnSchema,
    },
    ops::init_default_operator_environment,
};
use bunsen_firehose_image::{
    ColorType,
    ImageShape,
    augmentation::{
        AugmentImageOperation,
        control::with_prob::WithProbStage,
        orientation::flip::HorizontalFlipStage,
    },
    burn_support::{
        ImageToTensorData,
        stack_tensor_data_column,
    },
    loader::{
        ImageLoader,
        ResizeSpec,
    },
};
use burn::{
    config::Config,
    data::{
        dataloader::{
            DataLoaderBuilder,
            Dataset,
        },
        dataset::transform::SamplerDataset,
    },
    lr_scheduler::cosine::CosineAnnealingLrSchedulerConfig,
    module::Module,
    nn::loss::CrossEntropyLossConfig,
    optim::AdamWConfig,
    prelude::{
        Int,
        Tensor,
    },
    train::{
        ClassificationOutput,
        InferenceStep,
        Learner,
        MetricEarlyStoppingStrategy,
        StoppingCondition,
        SupervisedTraining,
        TrainOutput,
        TrainStep,
        metric::{
            AccuracyMetric,
            LearningRateMetric,
            LossMetric,
            TopKAccuracyMetric,
            store::{
                Aggregate,
                Direction,
                Split,
            },
        },
    },
};
use clap::Parser;
use rand::{
    RngExt,
    rng,
};

const PATH_COLUMN: &str = "path";
const SEED_COLUMN: &str = "seed";
const CLASS_COLUMN: &str = "class";
const IMAGE_COLUMN: &str = "image";
const AUG_COLUMN: &str = "aug";
const DATA_COLUMN: &str = "data";

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
pub struct Args {
    /// Random seed for reproducibility.
    #[arg(short, long, default_value = "0")]
    seed: u64,

    /// Batch size for processing
    #[arg(short, long, default_value_t = 512)]
    batch_size: usize,

    /// Number of workers for data loading.
    #[arg(long, default_value = "0")]
    num_workers: Option<usize>,

    /// Number of epochs to train the model.
    #[arg(long, default_value = "60")]
    num_epochs: usize,

    /// Grads accumulation size for processing
    #[arg(short, long, default_value_t = 8)]
    grads_accumulation: usize,

    /// Early stopping patience
    #[arg(long, default_value = "20")]
    patience: usize,

    /// The device to train on.
    #[command(flatten)]
    device: DeviceArgs,

    /// Embedding ratio: ``ratio * channels * patch_size * patch_size``
    #[arg(long, default_value = "1.25")]
    embed_ratio: f64,

    /// Ratio of oversampling the training dataset.
    #[arg(long, default_value = "2.5")]
    oversample_ratio: f64,

    /// Drop Block Rate
    #[arg(long, default_value = "0.15")]
    drop_block_rate: f64,

    /// Learning rate for the optimizer.
    #[arg(long, default_value = "1.0e-4")]
    learning_rate: f64,

    /// Learning rate decay gamma.
    #[arg(long, default_value = "0.9995")]
    lr_gamma: f64,

    /// Directory to save the artifacts.
    #[arg(long, default_value = "/tmp/swin_tiny_cinic10")]
    artifact_dir: Option<String>,

    /// Root directory of the training dataset.
    #[arg(long)]
    training_root: String,

    /// Root directory of the validation dataset.
    #[arg(long)]
    validation_root: String,
}

/// Config for training the model.
#[derive(Config, Debug)]
pub struct TrainingConfig {
    /// The inner model config.
    pub model: ModelConfig,

    /// The optimizer config.
    pub optimizer: AdamWConfig,
}

fn main() -> BunsenResult<()> {
    let args = Args::parse();
    backend_main(&args)
}

/// Create the artifact directory for saving training artifacts.
fn create_artifact_dir(artifact_dir: &str) {
    // Remove existing artifacts before to get an accurate learner summary
    std::fs::remove_dir_all(artifact_dir).ok();
    std::fs::create_dir_all(artifact_dir).ok();
}

/// Train the model with the given configuration and devices.
pub fn backend_main(args: &Args) -> BunsenResult<()> {
    // Training records gradients: autodiff before the model and inputs.
    let device: Device = args.device.try_init(&DevicePrefs::training())?;

    // Square 32x32 images.
    let image_size: usize = 32;
    let image_channels: usize = 3;
    let num_classes: usize = 10;

    let patch_size: usize = 4;
    let window_size: usize = 4;
    let embed_dim = ((image_channels * patch_size.pow(2)) as f64 * args.embed_ratio) as usize;

    // Two stages of 8 blocks (6 and 12 heads): an 8x8 grid of patches, then
    // 4x4 after the merge, in 4x4 windows.
    let swin_config = SwinV2ContractConfig::new(
        image_size,
        embed_dim,
        vec![8, 8],
        vec![6, 12],
        window_size,
        num_classes,
    )
    .with_patch_size(patch_size)
    .with_in_channels(image_channels)
    .with_attn_drop_rate(0.2)
    .with_drop_rate(0.2)
    .with_drop_path_rate(0.1);

    device.seed(args.seed);

    let training_config = TrainingConfig::new(
        ModelConfig {
            drop_block: DropBlock2dConfig::new().with_options(
                DropBlockOptions::default()
                    .with_drop_prob(args.drop_block_rate)
                    .with_batchwise(true)
                    .with_couple_channels(true)
                    .with_partial_edge_blocks(false)
                    .with_block_size(5),
            ),
            swin: swin_config,
        },
        AdamWConfig::new(), /* .with_weight_decay(0.01)
                             * .with_grad_clipping(Some(GradientClippingConfig::BunsenNormalization(5.0))), */
    );

    let artifact_dir = args.artifact_dir.as_ref().unwrap().as_ref();
    create_artifact_dir(artifact_dir);

    training_config
        .save(format!("{artifact_dir}/config.json"))
        .expect("Config should be saved successfully");

    let firehose_env = Arc::new(init_default_operator_environment());

    let common_schema = {
        let mut schema = FirehoseTableSchema::from_columns(&[
            ColumnSchema::new::<String>(PATH_COLUMN).with_description("path to the image"),
            ColumnSchema::new::<i32>(CLASS_COLUMN).with_description("image class"),
            ColumnSchema::new::<u64>(SEED_COLUMN).with_description("instance rng seed"),
        ]);

        // Load the image from the path, resize it to 32x32 pixels, and convert
        // it to RGB8.
        ImageLoader::default()
            .with_resize(ResizeSpec::new(ImageShape {
                width: 32,
                height: 32,
            }))
            .with_recolor(ColorType::Rgb8)
            .to_plan(PATH_COLUMN, IMAGE_COLUMN)
            .apply_to_schema(&mut schema, firehose_env.as_ref())?;

        schema
    };

    let train_size: usize;
    let train_dataloader = {
        let ds = path_scanning::image_dataset_for_folder(args.training_root.clone())?;
        let num_samples = (args.oversample_ratio * (ds.len() as f64)).ceil() as usize;
        let ds = SamplerDataset::with_replacement(ds, num_samples);
        train_size = ds.len();

        let schema = Arc::new({
            let mut schema = common_schema.clone();

            AugmentImageOperation::new(vec![Arc::new(WithProbStage::new(
                0.5,
                Arc::new(HorizontalFlipStage::new()),
            ))])
            .to_plan(SEED_COLUMN, IMAGE_COLUMN, AUG_COLUMN)
            .apply_to_schema(&mut schema, firehose_env.as_ref())?;

            // Convert the image to a tensor of shape (3, 32, 32) with float32
            // dtype.
            ImageToTensorData::new()
                .to_plan(AUG_COLUMN, DATA_COLUMN)
                .apply_to_schema(&mut schema, firehose_env.as_ref())?;

            schema
        });

        let batcher = FirehoseExecutorBatcher::new(
            Arc::new(SequentialBatchExecutor::try_new(
                schema.clone(),
                firehose_env.clone(),
            )?),
            Arc::new(InputAdapter::new(schema.clone())),
            Arc::new(OutputAdapter),
        );

        let mut builder = DataLoaderBuilder::new(batcher).batch_size(args.batch_size);
        if let Some(num_workers) = args.num_workers {
            builder = builder.num_workers(num_workers);
        }
        builder.build(ds)
    };

    let validation_dataloader = {
        let ds = path_scanning::image_dataset_for_folder(args.validation_root.clone())?;
        let schema = Arc::new({
            let mut schema = common_schema.clone();

            // Convert the image to a tensor of shape (3, 32, 32) with float32
            // dtype.
            ImageToTensorData::new()
                .to_plan(IMAGE_COLUMN, DATA_COLUMN)
                .apply_to_schema(&mut schema, firehose_env.as_ref())?;

            schema
        });

        let batcher = FirehoseExecutorBatcher::new(
            Arc::new(SequentialBatchExecutor::try_new(
                schema.clone(),
                firehose_env.clone(),
            )?),
            Arc::new(InputAdapter::new(schema.clone())),
            Arc::new(OutputAdapter),
        );

        let mut builder = DataLoaderBuilder::new(batcher).batch_size(args.batch_size);
        if let Some(num_workers) = args.num_workers {
            builder = builder.num_workers(num_workers);
        }
        builder.build(ds)
    };

    /*
    let lr_scheduler = ExponentialLrSchedulerConfig::new(args.learning_rate, args.lr_gamma)
        .init()
        .map_err(|e| BunsenError::constraint(e).context("initializing the learning rate scheduler"))?;
     */

    // One cosine descent over the whole run.
    let batches_per_epoch = train_size / args.batch_size;
    let total_iters = batches_per_epoch * args.num_epochs;
    let lr_scheduler = CosineAnnealingLrSchedulerConfig::new(args.learning_rate, total_iters)
        .init()
        .map_err(|e| {
            BunsenError::constraint(e).context("initializing the learning rate scheduler")
        })?;

    let training = SupervisedTraining::new(
        artifact_dir,
        train_dataloader.clone(),
        validation_dataloader.clone(),
    )
    .metrics((
        AccuracyMetric::new(),
        TopKAccuracyMetric::new(2),
        LossMetric::new(),
        // CudaMetric::new(), ??
        LearningRateMetric::new(),
    ))
    .with_default_checkpointers()
    .early_stopping(MetricEarlyStoppingStrategy::new(
        &LossMetric::new(),
        Aggregate::Mean,
        Direction::Lowest,
        Split::Valid,
        StoppingCondition::NoImprovementSince {
            n_epochs: args.patience,
        },
    ))
    .num_epochs(args.num_epochs)
    .grads_accumulation(args.grads_accumulation)
    .summary();

    let result = training.launch(Learner::new(
        training_config.model.try_init(&device)?,
        training_config.optimizer.init(),
        lr_scheduler,
    ));
    if let Some(error) = result.error {
        return Err(BunsenError::other(error).context("training"));
    }

    result
        .model
        .save_file(format!("{artifact_dir}/model.bpk"))
        .map_err(BunsenError::other)
        .context("saving the model")?;

    Ok(())
}

#[derive(Config, Debug)]
pub struct ModelConfig {
    pub drop_block: DropBlock2dConfig,
    pub swin: SwinV2ContractConfig,
}

impl ModuleInit<Model> for ModelConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<Model> {
        Ok(Model {
            drop_block: self.drop_block.init(device),
            swin: self.swin.try_init(device)?,
        })
    }
}

#[derive(Module, Debug)]
pub struct Model {
    pub drop_block: DropBlock2d,
    pub swin: StagedVisionEncoderModel,
}

impl Model {
    pub fn forward_classification(
        &self,
        images: Tensor<4>,
        targets: Tensor<1, Int>,
    ) -> ClassificationOutput {
        let images = self.drop_block.forward(images);
        let output = self.swin.forward(images);

        let loss = CrossEntropyLossConfig::new()
            // .with_smoothing(Some(0.1))
            .init(&output.device())
            .forward(output.clone(), targets.clone());

        ClassificationOutput::new(loss, output, targets)
    }
}

impl TrainStep for Model {
    type Input = (Tensor<4>, Tensor<1, Int>);
    type Output = ClassificationOutput;

    fn step(
        &self,
        batch: Self::Input,
    ) -> TrainOutput<Self::Output> {
        let (images, targets) = batch;
        let item = self.forward_classification(images, targets);
        TrainOutput::new(self, item.loss.backward(), item)
    }
}

impl InferenceStep for Model {
    type Input = (Tensor<4>, Tensor<1, Int>);
    type Output = ClassificationOutput;

    fn step(
        &self,
        batch: Self::Input,
    ) -> Self::Output {
        let (images, targets) = batch;
        self.forward_classification(images, targets)
    }
}

fn init_batch_from_dataset_items(
    inputs: &Vec<(String, usize)>,
    batch: &mut FirehoseRowBatch,
) -> BunsenResult<()> {
    let mut local_rng = rng();
    for item in inputs {
        let (path, class) = item;
        let row = batch.new_row();
        row.expect_set_serialized(PATH_COLUMN, path.clone());
        row.expect_set_serialized(CLASS_COLUMN, *class as i32);
        row.expect_set_serialized(SEED_COLUMN, local_rng.random::<u64>());
    }

    Ok(())
}

struct InputAdapter {
    schema: Arc<FirehoseTableSchema>,
}
impl InputAdapter {
    pub fn new(schema: Arc<FirehoseTableSchema>) -> Self {
        Self { schema }
    }
}
impl BatcherInputAdapter<(String, usize)> for InputAdapter {
    fn apply(
        &self,
        inputs: Vec<(String, usize)>,
    ) -> BunsenResult<FirehoseRowBatch> {
        let mut batch = FirehoseRowBatch::new(self.schema.clone());
        init_batch_from_dataset_items(&inputs, &mut batch)?;
        Ok(batch)
    }
}

#[derive(Default)]
struct OutputAdapter;
impl BatcherOutputAdapter<(Tensor<4>, Tensor<1, Int>)> for OutputAdapter {
    fn apply(
        &self,
        batch: &FirehoseRowBatch,
        device: &Device,
    ) -> BunsenResult<(Tensor<4>, Tensor<1, Int>)> {
        let image_batch = Tensor::<4>::from_data(
            stack_tensor_data_column(batch, DATA_COLUMN)
                .expect("Failed to stack tensor data column"),
            device,
        )
        // Change from [B, H, W, C] to [B, C, H, W]
        .permute([0, 3, 1, 2])
        // Fixed normalization for Cinic-10 dataset
        .sub_scalar(0.4)
        // Fixed normalization for Cinic-10 dataset
        .div_scalar(0.2);

        let target_batch = Tensor::from_data(
            batch
                .iter()
                .map(|row| row.expect_get_parsed::<u32>(CLASS_COLUMN))
                .collect::<Vec<_>>()
                .as_slice(),
            device,
        );

        Ok((image_batch, target_batch))
    }
}
