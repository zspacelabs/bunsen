use alloc::{
    format,
    string::String,
    vec,
    vec::Vec,
};

use burn::{
    nn::{
        PaddingConfig2d,
        conv::Conv2dConfig,
        pool::MaxPool2dConfig,
    },
    prelude::Tensor,
    tensor::{
        DType,
        Device,
        Distribution,
    },
};
use googletest::prelude::{
    assert_that,
    matches_pattern,
};
use serial_test::serial;

use super::*;
use crate::{
    blocks::{
        activation::BunsenActivationConfig,
        conv::{
            ConvBlock2dConfig,
            ConvBlock2dMeta,
        },
        images::attention::{
            ChannelAttentionConfig,
            SqueezeExciteConfig,
        },
        maps::{
            MapResidual2d,
            MapResidual2dConfig,
            MapSeq2d,
            MapSeq2dConfig,
            MapSeq2dMeta,
            MapShortcut2dConfig,
            MapStep2d,
            MapStep2dConfig,
        },
    },
    burner::module::{
        CanonicalKeys,
        ModuleInit,
        ToStructureConfig,
    },
    errors::{
        BunsenResult,
        ConstraintError,
        testing::ErrorMatcher,
    },
    ops::drop::DropBlockOptions,
    support::testing::{
        assert_meta,
        cpu_device,
        expect_variant,
        performance_device,
        seeded_tensor,
    },
};

/// A `ResNet`'s policy at toy widths: a `stem`-wide `7x7` stem and its max
/// pool, then a stage per depth, the first at stride 1, each doubling the
/// width; a bottleneck's units 4x their mixer.
fn resnet_like(
    depths: &[usize],
    stem: usize,
    unit: ConvUnitKind,
) -> ConvNetContractConfig {
    let expansion = match unit {
        ConvUnitKind::Basic | ConvUnitKind::PreBasic => 1,
        ConvUnitKind::Bottleneck | ConvUnitKind::PreBottleneck => 4,
    };
    let stages = depths
        .iter()
        .enumerate()
        .map(|(idx, &depth)| {
            let mid = stem << idx;
            ConvStageContractConfig::new(depth, unit, mid * expansion, mid)
                .with_stride(if idx == 0 { 1 } else { 2 })
        })
        .collect();
    ConvNetContractConfig::new(ConvStemContractConfig::new(vec![stem]), stages, 7)
}

/// Stage `stage`'s unit `idx`.
fn unit(
    structure: &ConvNetStructureConfig,
    stage: usize,
    idx: usize,
) -> &MapResidual2dConfig {
    expect_variant!(
        let MapStep2dConfig::Residual(unit) = &structure.stages[stage].steps[idx],
        "a residual step",
    );
    unit
}

/// Each step's kind, in order; a drop is `drop:` and its wrapped step's.
fn kinds(seq: &MapSeq2dConfig) -> Vec<String> {
    seq.steps
        .iter()
        .map(|step| match step {
            MapStep2dConfig::Conv(_) => "conv".into(),
            MapStep2dConfig::PreActConv(_) => "preact".into(),
            MapStep2dConfig::NormAct(_) => "norm_act".into(),
            MapStep2dConfig::Act(_) => "act".into(),
            MapStep2dConfig::MaxPool(_) => "max".into(),
            MapStep2dConfig::AvgPool(_) => "avg".into(),
            MapStep2dConfig::Pad(_) => "pad".into(),
            MapStep2dConfig::Blur(_) => "blur".into(),
            MapStep2dConfig::Drop(drop) => format!("drop:{}", kinds(&drop.inner).join(",")),
            MapStep2dConfig::ChannelAttention(_) => "attn".into(),
            MapStep2dConfig::SpatialAttention(_) => "spatial_attn".into(),
            MapStep2dConfig::FrameAttention(_) => "frame_attn".into(),
            MapStep2dConfig::Res2(_) => "res2".into(),
            MapStep2dConfig::SplitAttn(_) => "split_attn".into(),
            MapStep2dConfig::SelectiveKernel(_) => "sk".into(),
            MapStep2dConfig::Residual(_) => "residual".into(),
            MapStep2dConfig::Aggregate(_) => "aggregate".into(),
            MapStep2dConfig::ExpAffine(_) => "exp_affine".into(),
            MapStep2dConfig::Scale(_) => "scale".into(),
        })
        .collect()
}

/// A unit's convs, the canonical `convs` list: its conv blocks,
/// pre-activation convs and mixers, in order, a drop's included.
fn convs(unit: &MapResidual2dConfig) -> Vec<&MapStep2dConfig> {
    fn walk(seq: &MapSeq2dConfig) -> Vec<&MapStep2dConfig> {
        seq.steps
            .iter()
            .flat_map(|step| match step {
                MapStep2dConfig::Drop(drop) => walk(&drop.inner),
                MapStep2dConfig::Conv(_)
                | MapStep2dConfig::PreActConv(_)
                | MapStep2dConfig::Res2(_)
                | MapStep2dConfig::SplitAttn(_)
                | MapStep2dConfig::SelectiveKernel(_) => vec![step],
                _ => vec![],
            })
            .collect()
    }
    walk(&unit.path)
}

/// A conv step's block.
fn block(step: &MapStep2dConfig) -> &ConvBlock2dConfig {
    expect_variant!(let MapStep2dConfig::Conv(block) = step, "a conv block");
    block
}

/// A conv block's `[in, out]`, kernel, stride, dilation, groups, and whether
/// it has an activation of its own.
fn conv_shape(step: &MapStep2dConfig) -> ([usize; 2], usize, usize, usize, usize, bool) {
    let block = block(step);
    (
        [block.in_channels(), block.out_channels()],
        block.kernel_size()[0],
        block.stride()[0],
        block.dilation()[0],
        block.groups(),
        block.act.is_some(),
    )
}

/// A unit's projection.
fn projection(unit: &MapResidual2dConfig) -> &MapSeq2dConfig {
    expect_variant!(
        let MapShortcut2dConfig::Projection(projection) = &unit.shortcut,
        "a projection",
    );
    projection
}

/// The basic stage: two `3x3`s, the first the mixer, strided and in its drop;
/// the last without an activation, which follows the add; a projection only
/// where the width or the size changes.
#[test]
fn test_basic_units_lower_to_resnets() {
    let structure = resnet_like(&[2, 2], 8, ConvUnitKind::Basic).to_structure();
    assert_eq!(kinds(&structure.stem), ["conv"]);
    let stem = block(&structure.stem.steps[0]);
    assert_eq!(
        (
            stem.in_channels(),
            stem.out_channels(),
            stem.kernel_size()[0]
        ),
        (3, 8, 7)
    );
    assert_eq!(structure.stem.stride(), [2, 2]);
    assert_eq!(kinds(structure.stem_pool.as_ref().unwrap()), ["max"]);

    let first = unit(&structure, 0, 0);
    assert_eq!(kinds(&first.path), ["drop:conv", "conv"]);
    assert_eq!(
        convs(first).into_iter().map(conv_shape).collect::<Vec<_>>(),
        [([8, 8], 3, 1, 1, 1, true), ([8, 8], 3, 1, 1, 1, false)]
    );
    assert_that!(
        first.shortcut,
        matches_pattern!(MapShortcut2dConfig::Identity),
        "8 -> 8 at stride 1 is the identity"
    );
    assert!(first.act.is_some());

    let down = unit(&structure, 1, 0);
    assert_eq!(
        convs(down).into_iter().map(conv_shape).collect::<Vec<_>>(),
        [([8, 16], 3, 2, 1, 1, true), ([16, 16], 3, 1, 1, 1, false)]
    );
    let shortcut = projection(down);
    assert_eq!(kinds(shortcut), ["conv"]);
    assert_eq!(conv_shape(&shortcut.steps[0]), ([8, 16], 1, 2, 1, 1, false));
    assert_that!(
        unit(&structure, 1, 1).shortcut,
        matches_pattern!(MapShortcut2dConfig::Identity)
    );
    assert_eq!((structure.d_features(), structure.num_classes()), (16, 7));
}

/// The bottleneck stage: `1x1`, a `3x3` mixer that strides and groups, and
/// a `1x1` expand; the first stage's first unit widens, so has a projection.
#[test]
fn test_bottleneck_units_lower_to_resnets() {
    let mut policy = resnet_like(&[1, 2], 8, ConvUnitKind::Bottleneck);
    policy.stages[1].groups = 2;
    let structure = policy.to_structure();

    let first = unit(&structure, 0, 0);
    assert_eq!(kinds(&first.path), ["conv", "drop:conv", "conv"]);
    assert_eq!(
        convs(first).into_iter().map(conv_shape).collect::<Vec<_>>(),
        [
            ([8, 8], 1, 1, 1, 1, true),
            ([8, 8], 3, 1, 1, 1, true),
            ([8, 32], 1, 1, 1, 1, false)
        ]
    );
    assert_eq!(
        kinds(projection(first)),
        ["conv"],
        "8 -> 32 needs a projection"
    );

    let down = unit(&structure, 1, 0);
    assert_eq!(
        convs(down).into_iter().map(conv_shape).collect::<Vec<_>>(),
        [
            ([32, 16], 1, 1, 1, 1, true),
            ([16, 16], 3, 2, 1, 2, true),
            ([16, 64], 1, 1, 1, 1, false)
        ]
    );
    assert_eq!(unit(&structure, 1, 1).path.in_channels(), Some(64));
    assert_eq!(structure.d_features(), 64);
}

/// Past the output stride a stage's stride is dilation, as timm's: at 8, the
/// third stage's units dilate by 2 (its first unit's mixer by the 1 before
/// it), the fourth's by 4 (its first by 2), and neither strides; their first
/// units still project the widened channels.
#[test]
#[serial]
fn test_output_stride_dilates() {
    let structure = resnet_like(&[2, 2, 2, 2], 8, ConvUnitKind::Basic)
        .with_output_stride(8)
        .to_structure();
    let strides: Vec<usize> = structure.stages.iter().map(|s| s.stride()[0]).collect();
    assert_eq!(strides, [1, 2, 1, 1]);
    let dilations = |stage: usize, idx: usize| -> [usize; 2] {
        let convs = convs(unit(&structure, stage, idx));
        [conv_shape(convs[0]).3, conv_shape(convs[1]).3]
    };
    assert_eq!(dilations(2, 0), [1, 2]);
    assert_eq!(dilations(2, 1), [2, 2]);
    assert_eq!(dilations(3, 0), [2, 4]);
    assert_eq!(dilations(3, 1), [4, 4]);
    // A 3x3's padding keeps the size at its dilation.
    assert_eq!(
        block(convs(unit(&structure, 3, 1))[0]).conv.padding,
        PaddingConfig2d::Explicit(4, 4, 4, 4)
    );
    assert_eq!(kinds(projection(unit(&structure, 2, 0))), ["conv"]);

    let device = cpu_device();
    let model: ConvNetModel = structure.init(&device);
    let map = model.feature_map(Tensor::<4>::zeros([1, 3, 64, 64], &device));
    assert_eq!(map.dims(), [1, 64, 8, 8]);
}

/// A policy builds the same model through its structure as through the
/// blanket `init`.
#[test]
#[serial]
fn test_policy_pathways_agree() {
    let device = cpu_device();
    let policy = resnet_like(&[1, 1], 8, ConvUnitKind::Bottleneck);
    let structure = policy.to_structure();
    assert_eq!(
        (
            structure.in_channels(),
            structure.num_stages(),
            structure.d_features()
        ),
        (3, 2, 64)
    );
    let lowered: ConvNetModel = structure.init(&device);
    let direct: ConvNetModel = policy.init(&device);
    assert_meta!([direct, lowered, structure] agree =>
        in_channels,
        num_stages,
        d_features,
        num_classes,
    );
}

/// The maps by stage are timm's: the stem's convs at stride 2, then each
/// stage; the pooled features are the head's width, the logits its classes.
#[test]
#[serial]
fn test_forward_shapes() {
    let device = cpu_device();
    let model: ConvNetModel = resnet_like(&[1, 1], 8, ConvUnitKind::Basic).init(&device);
    let images = Tensor::<4>::zeros([2, 3, 32, 32], &device);
    let maps: Vec<_> = model
        .stage_maps(images.clone())
        .iter()
        .map(|x| x.dims())
        .collect();
    assert_eq!(maps, [[2, 8, 16, 16], [2, 8, 8, 8], [2, 16, 4, 4]]);
    assert_eq!(model.feature_map(images.clone()).dims(), [2, 16, 4, 4]);
    assert_eq!(model.pooled_features(images.clone()).dims(), [2, 16]);
    assert_eq!(model.forward(images.clone()).dims(), [2, 7]);
    assert_eq!(model.with_classes(3).forward(images).dims(), [2, 3]);
}

/// A stride-2 stage takes an odd size, `ceil(n / 2)` as torch's: a
/// 40-pixel input's stages are 10, 5 and 3 wide, as the structure predicts.
#[test]
#[serial]
fn test_odd_stage_sizes() {
    let device = cpu_device();
    let structure = resnet_like(&[1, 1, 1], 8, ConvUnitKind::Basic).to_structure();
    assert_eq!(structure.try_feature_size([40, 40]).unwrap(), [3, 3]);
    let model: ConvNetModel = structure.init(&device);
    let sides: Vec<_> = model
        .stage_maps(Tensor::<4>::zeros([1, 3, 40, 40], &device))
        .iter()
        .map(|x| x.dims()[2])
        .collect();
    assert_eq!(sides, [20, 10, 5, 3]);
}

/// The stage maps' shapes, read from the structure or the model, are the
/// channels and total strides of the maps `stage_maps` returns: the stem's
/// before its pool, then each stage's.
#[test]
#[serial]
fn test_stage_map_shapes_are_the_stage_maps() {
    let device = cpu_device();
    let structure = resnet_like(&[1, 1], 8, ConvUnitKind::Basic).to_structure();
    let model: ConvNetModel = structure.init(&device);
    let maps: Vec<_> = model
        .stage_maps(Tensor::<4>::zeros([1, 3, 32, 32], &device))
        .iter()
        .map(|x| {
            let [_, channels, height, width] = x.dims();
            (channels, [32 / height, 32 / width])
        })
        .collect();
    assert_eq!(maps, [(8, [2, 2]), (8, [4, 4]), (16, [8, 8])]);
    assert_meta!([structure, model] => {
        stage_map_shapes: vec![(8, [2, 2]), (8, [4, 4]), (16, [8, 8])],
    });
}

/// A backbone is a valid net that ends at its last stage and is headless:
/// pre-pool layers or a head of any classes are `Constraint`.
#[test]
fn test_validate_as_backbone() {
    let mut structure = resnet_like(&[1, 1], 8, ConvUnitKind::Basic).to_structure();
    ErrorMatcher::constraint()
        .constraint_on("ConvNetStructureConfig", "head")
        .message_contains("headless")
        .assert_err(&structure.try_validate_as_backbone());
    structure.head.num_classes = 0;
    structure.try_validate_as_backbone().unwrap();

    let mut pre_pooled = structure.clone();
    pre_pooled.pre_pool = Some(MapSeq2dConfig::convs(vec![ConvBlock2dConfig::new(
        Conv2dConfig::new([16, 16], [1, 1]),
    )]));
    ErrorMatcher::constraint()
        .constraint_on("ConvNetStructureConfig", "pre_pool")
        .assert_err(&pre_pooled.try_validate_as_backbone());

    let mut unchained = structure;
    unchained.stages.swap(0, 1);
    ErrorMatcher::constraint()
        .message_contains("ConvNetStructureConfig.stages")
        .assert_err(&unchained.try_validate_as_backbone());
}

/// A stem with no pool strides by its convs alone.
#[test]
#[serial]
fn test_a_stem_without_a_pool() {
    let mut policy = resnet_like(&[1], 8, ConvUnitKind::Basic);
    policy.stem.pool = ConvStemPoolKind::None;
    let structure = policy.to_structure();
    assert!(structure.stem_pool.is_none());
    let device = cpu_device();
    let model: ConvNetModel = structure.init(&device);
    assert!(model.stem_pool.is_none());
    let map = model.feature_map(Tensor::<4>::zeros([1, 3, 32, 32], &device));
    assert_eq!(map.dims(), [1, 8, 16, 16]);
}

/// The stem pools are steps: max; average; max then blur; a strided conv
/// block; a zero pad then max; a SAME max.
#[test]
#[serial]
fn test_stem_pools() {
    let device = cpu_device();
    for (pool, expected) in [
        (ConvStemPoolKind::Max, vec!["max"]),
        (ConvStemPoolKind::Avg, vec!["avg"]),
        (ConvStemPoolKind::MaxBlur, vec!["max", "blur"]),
        (ConvStemPoolKind::Conv, vec!["conv"]),
        (ConvStemPoolKind::ZeroPadMax, vec!["pad", "max"]),
        (ConvStemPoolKind::SameMax, vec!["max"]),
    ] {
        let mut policy = resnet_like(&[1], 8, ConvUnitKind::Basic);
        policy.stem.pool = pool;
        let structure = policy.to_structure();
        let stem_pool = structure.stem_pool.as_ref().unwrap();
        assert_eq!(kinds(stem_pool), expected, "{pool:?}");
        assert_eq!(stem_pool.stride(), [2, 2], "{pool:?}");
        let model: ConvNetModel = structure.init(&device);
        let map = model.feature_map(Tensor::<4>::zeros([1, 3, 32, 32], &device));
        assert_eq!(map.dims(), [1, 8, 8, 8], "{pool:?}");
    }
}

/// The average-pool shortcut is timm's `downsample_avg`: no pool where the
/// unit only widens, a `2x2` ceil-mode pool of its stride where it strides,
/// and a bottom-right padded `2x2` pool of stride 1 where a dilated stage
/// would have strided. Its conv is a `1x1` at stride 1; odd sizes halve up.
#[test]
#[serial]
fn test_avg_conv_shortcuts_are_timms() {
    let mut policy = resnet_like(&[1, 1, 1], 8, ConvUnitKind::Bottleneck).with_output_stride(8);
    policy.layers.shortcut = ConvShortcutKind::AvgConv;
    let structure = policy.to_structure();
    let pools: Vec<_> = (0..3)
        .map(|stage| {
            let shortcut = projection(unit(&structure, stage, 0));
            let conv = shortcut.steps.last().unwrap();
            assert_eq!(block(conv).stride(), [1, 1]);
            match &shortcut.steps[..] {
                [_] => None,
                [MapStep2dConfig::AvgPool(p), _] => Some((
                    p.strides[0],
                    p.ceil_mode,
                    p.count_include_pad,
                    format!("{:?}", p.padding),
                )),
                other => panic!("a pool and a conv, not {other:?}"),
            }
        })
        .collect();
    assert_eq!(
        pools,
        [
            None,
            Some((2, true, false, "Valid".into())),
            Some((1, false, true, "Explicit(0, 0, 1, 1)".into())),
        ]
    );

    let device = cpu_device();
    let model: ConvNetModel = structure.init(&device);
    let maps = model.stage_maps(Tensor::<4>::ones([1, 3, 36, 36], &device));
    let sizes: Vec<_> = maps.iter().map(|m| m.dims()[2]).collect();
    // The stem's 18, its pool's 9; stage 1 halves 9 up to 5; stage 2 dilates.
    assert_eq!(sizes, [18, 9, 5, 5]);
}

/// A malformed tree is an error from `try_init`, not a panic: a head that
/// doesn't read the pooled features (a net of no stages pools its stem's),
/// an empty stage, stages that do not chain, a widening unit with an identity
/// shortcut.
#[test]
#[serial]
fn test_try_init_rejects_bad_trees() {
    let device = cpu_device();
    let structure = resnet_like(&[1, 1], 8, ConvUnitKind::Basic).to_structure();
    let illegal = || ErrorMatcher::constraint().has_cause::<ConstraintError>();
    let init = |s: ConvNetStructureConfig| -> BunsenResult<ConvNetModel> { s.try_init(&device) };

    illegal()
        .message_contains("ConvNetStructureConfig.head")
        .assert_err(&init(ConvNetStructureConfig {
            stages: vec![],
            ..structure.clone()
        }));

    // The policy reaches the same checks through the blanket `try_init`.
    let empty: BunsenResult<ConvNetModel> =
        resnet_like(&[1, 0], 8, ConvUnitKind::Basic).try_init(&device);
    illegal()
        .frame_contains("stages[1]")
        .message_contains("MapSeq2d.steps")
        .assert_err(&empty);

    let mut unchained = structure.clone();
    unchained.stages.swap(0, 1);
    illegal()
        .message_contains("ConvNetStructureConfig.stages")
        .assert_err(&init(unchained));

    let mut no_shortcut = structure.clone();
    expect_variant!(
        let MapStep2dConfig::Residual(widening) = &mut no_shortcut.stages[1].steps[0],
        "a residual step",
    );
    widening.shortcut = MapShortcut2dConfig::Identity;
    illegal()
        .message_contains("MapResidual2dConfig.shortcut")
        .assert_err(&init(no_shortcut));

    let mut wrong_head = structure;
    wrong_head.head.d_features = 9;
    illegal()
        .message_contains("ConvNetStructureConfig.head")
        .assert_err(&init(wrong_head));
}

/// timm's stochastic-depth schedule (`make_blocks` in `resnet.py`) for a
/// `[2, 2, 2, 2]` net at a rate of 0.1: unit `i` of the net's `n` gets
/// `0.1 * i / (n - 1)`, counting every unit. The values are python3's.
const TIMM_DROP_PATH_2222_AT_0_1: [f64; 8] = [
    0.0,
    0.014285714285714287,
    0.028571428571428574,
    0.042857142857142864,
    0.05714285714285715,
    0.07142857142857142,
    0.08571428571428573,
    0.1,
];

/// Each unit's drop-path probability in a model, in net order; 0 for a unit
/// without a `DropPath`.
fn module_drop_path_probs(model: &ConvNetModel) -> Vec<f64> {
    model
        .residuals()
        .map(|unit| unit.drop_path.as_ref().map_or(0.0, |d| d.drop_prob))
        .collect()
}

fn assert_rates_eq(
    actual: &[f64],
    expected: &[f64],
) {
    assert_eq!(actual.len(), expected.len(), "{actual:?} != {expected:?}");
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() < 1e-12, "{actual:?} != {expected:?}");
    }
}

/// The model's stochastic-depth schedule is timm's.
#[test]
#[serial]
fn test_drop_path_schedules_match_timm() {
    let model: ConvNetModel =
        resnet_like(&[2, 2, 2, 2], 8, ConvUnitKind::Basic).init(&cpu_device());
    assert_rates_eq(
        &module_drop_path_probs(&model.with_stochastic_path_depth(0.1)),
        &TIMM_DROP_PATH_2222_AT_0_1,
    );

    // Two units: timm gives `[0.0, 0.1]`; one unit, 0 (timm divides by
    // zero).
    let model: ConvNetModel = resnet_like(&[1, 1], 8, ConvUnitKind::Basic).init(&cpu_device());
    assert_rates_eq(
        &module_drop_path_probs(&model.with_stochastic_path_depth(0.1)),
        &[0.0, 0.1],
    );
    let model: ConvNetModel = resnet_like(&[1], 8, ConvUnitKind::Basic).init(&cpu_device());
    assert_rates_eq(
        &module_drop_path_probs(&model.with_stochastic_path_depth(0.1)),
        &[0.0],
    );
}

/// A drop-block site that is off.
fn off() -> DropBlockOptions {
    DropBlockOptions::default().with_drop_prob(0.0)
}

/// timm's `DropBlock` schedule (`drop_blocks` in `resnet.py`) for a
/// `[2, 2, 2, 2]` net at 0.1: none in the first two stages; stage 3's units
/// a block size of 5 and a gamma scale of 0.25, stage 4's 3 and 1.0.
fn timm_drop_blocks_2222_at_0_1() -> Vec<DropBlockOptions> {
    let stage3 = DropBlockOptions::default()
        .with_drop_prob(0.1)
        .with_block_size(5)
        .with_gamma_scale(0.25);
    let stage4 = DropBlockOptions::default()
        .with_drop_prob(0.1)
        .with_block_size(3)
        .with_gamma_scale(1.0);
    vec![
        off(),
        off(),
        off(),
        off(),
        stage3.clone(),
        stage3,
        stage4.clone(),
        stage4,
    ]
}

/// Each unit's drop's options, in net order.
fn module_drop_blocks(model: &ConvNetModel) -> Vec<DropBlockOptions> {
    model
        .residuals()
        .flat_map(|unit| &unit.path.steps)
        .filter_map(|step| match step {
            MapStep2d::Drop(drop) => Some(drop.drop.options.clone()),
            _ => None,
        })
        .collect()
}

/// The model's `DropBlock` schedule is timm's.
#[test]
#[serial]
fn test_drop_block_schedules_match_timm() {
    let device = cpu_device();
    let model: ConvNetModel = resnet_like(&[2, 2, 2, 2], 8, ConvUnitKind::Basic).init(&device);
    assert_eq!(module_drop_blocks(&model), vec![off(); 8]);
    let model = model.with_stochastic_drop_block(0.1);
    assert_eq!(module_drop_blocks(&model), timm_drop_blocks_2222_at_0_1());

    // A model with drop blocks still runs (in eval they are identities).
    let logits = model.forward(Tensor::<4>::zeros([1, 3, 64, 64], &device));
    assert_eq!(logits.dims(), [1, 7]);
}

/// The schedule's defaults are timm's `drop_blocks`: block sizes 5 and 3,
/// gamma scales 0.25 and 1.0; a 4-stage net drops in stages 3 and 4.
#[test]
fn test_drop_block_config_defaults_are_timms() {
    let config = ConvNetDropBlockConfig::new(0.1);
    assert_eq!(config.block_size, [5, 3]);
    assert_eq!(config.gamma_scale, [0.25, 1.0]);
    assert_eq!(
        config.try_stage_options(4).unwrap(),
        vec![
            None,
            None,
            Some(
                DropBlockOptions::default()
                    .with_drop_prob(0.1)
                    .with_block_size(5)
                    .with_gamma_scale(0.25)
            ),
            Some(
                DropBlockOptions::default()
                    .with_drop_prob(0.1)
                    .with_block_size(3)
                    .with_gamma_scale(1.0)
            ),
        ]
    );
}

/// With fewer than 2 stages there is no second-to-last stage for the
/// `DropBlock` schedule: a nonzero rate is an error; a rate of 0 turns every
/// site off.
#[test]
#[serial]
fn test_drop_block_schedules_reject_one_stage() {
    let model: ConvNetModel = resnet_like(&[2], 8, ConvUnitKind::Basic).init(&cpu_device());

    ErrorMatcher::constraint()
        .constraint_on("ConvNetDropBlockConfig", "num_stages")
        .assert_err(&model.clone().try_with_stochastic_drop_block(0.1));
    ErrorMatcher::constraint()
        .frame_contains("drop_prob")
        .assert_err(&model.clone().try_with_stochastic_drop_block(1.5));

    let model = model.try_with_stochastic_drop_block(0.0).unwrap();
    assert_eq!(module_drop_blocks(&model), vec![off(), off()]);
}

/// The panicking twin panics with a message that names the problem.
#[test]
#[serial]
#[should_panic(expected = "ConvNetDropBlockConfig.num_stages")]
fn test_drop_block_schedule_panics_on_one_stage() {
    let model: ConvNetModel = resnet_like(&[2], 8, ConvUnitKind::Basic).init(&cpu_device());
    let _ = model.with_stochastic_drop_block(0.1);
}

/// `RegNet`'s attention: a squeeze-excite after the mixer's activation,
/// before the last conv, over the mixer's channels, its reduction
/// `round(in * se_ratio)` of the unit's input and its activation the
/// layers'. One of the wrong width breaks the path's chain.
#[test]
fn test_mixer_attention_lowers_as_regnets() {
    let mut policy = ConvNetContractConfig::new(
        ConvStemContractConfig::new(vec![8])
            .with_kernel_size(3)
            .with_pool(ConvStemPoolKind::None),
        vec![ConvStageContractConfig::new(
            2,
            ConvUnitKind::Bottleneck,
            24,
            24,
        )],
        5,
    );
    policy.layers = ConvLayersConfig::new()
        .with_act(BunsenActivationConfig::Silu)
        .with_attn(Some(ConvAttentionKind::SeFromInput { se_ratio: 0.25 }))
        .with_attn_place(ConvAttentionPlace::Mixer);
    let structure = policy.to_structure();
    for (idx, rd) in [(0, 2), (1, 6)] {
        let unit = unit(&structure, 0, idx);
        assert_eq!(kinds(&unit.path), ["conv", "drop:conv", "attn", "conv"]);
        expect_variant!(
            let MapStep2dConfig::ChannelAttention(ChannelAttentionConfig::Se(se)) =
                &unit.path.steps[2],
            "a squeeze-excite",
        );
        assert_eq!((se.channels, se.rd_channels), (24, rd));
        assert_that!(se.act, matches_pattern!(BunsenActivationConfig::Silu));
    }

    let mut wrong = unit(&structure, 0, 0).clone();
    wrong.path.steps[2] = MapStep2dConfig::ChannelAttention(ChannelAttentionConfig::Se(
        SqueezeExciteConfig::new(8, 2),
    ));
    ErrorMatcher::constraint()
        .frame_contains("path")
        .message_contains("MapSeq2d.steps")
        .assert_err(&wrong.try_validate());
}

/// A pre-activation bottleneck: the unit's input normed and activated once,
/// each later conv after its own norm, a shortcut conv with no norm, no
/// activation after the add.
#[test]
#[serial]
fn test_preact_units() {
    let stages = vec![ConvStageContractConfig::new(
        2,
        ConvUnitKind::PreBottleneck,
        16,
        8,
    )];
    let policy = ConvNetContractConfig::new(
        ConvStemContractConfig::new(vec![8])
            .with_kernel_size(3)
            .with_pool(ConvStemPoolKind::None)
            .with_last_norm_act(false),
        stages,
        5,
    )
    .with_final_conv(Some(ConvFinalKind::Act));
    let structure = policy.to_structure();
    let stem = block(&structure.stem.steps[0]);
    assert!(stem.norm.is_none() && stem.act.is_none());
    let unit = unit(&structure, 0, 0);
    assert!(unit.pre.is_some());
    assert!(unit.act.is_none());
    assert_eq!(kinds(&unit.path), ["preact", "drop:preact", "preact"]);
    let norms: Vec<_> = convs(unit)
        .into_iter()
        .map(|c| match c {
            MapStep2dConfig::PreActConv(conv) => conv.norm.is_some(),
            other => panic!("a pre-activation conv, not {other:?}"),
        })
        .collect();
    assert_eq!(norms, [false, true, true]);
    assert!(block(&projection(unit).steps[0]).norm.is_none());
    assert_eq!(kinds(structure.pre_pool.as_ref().unwrap()), ["act"]);
    let device = cpu_device();
    let model: ConvNetModel = structure.init(&device);
    let images = Tensor::<4>::zeros([1, 3, 16, 16], &device);
    assert_eq!(model.forward(images).dims(), [1, 5]);
}

/// A `None` shortcut drops the residual of a unit that changes shape (its
/// path alone); the units that keep the shape keep the identity.
#[test]
fn test_unshortcut_units() {
    let mut policy = resnet_like(&[1, 1], 8, ConvUnitKind::Bottleneck);
    policy.layers.shortcut = ConvShortcutKind::None;
    let structure = policy.to_structure();
    for stage in 0..2 {
        assert_that!(
            unit(&structure, stage, 0).shortcut,
            matches_pattern!(MapShortcut2dConfig::PathOnly)
        );
    }
    let mut policy = resnet_like(&[2], 8, ConvUnitKind::Basic);
    policy.layers.shortcut = ConvShortcutKind::None;
    let structure = policy.to_structure();
    assert_that!(
        unit(&structure, 0, 1).shortcut,
        matches_pattern!(MapShortcut2dConfig::Identity)
    );
}

/// `ResNetV2`'s pieces: a pre-activation basic unit (a bare first conv, the
/// second after its norm) whose identity shortcut reads the raw input under
/// `pre_identity: false`; the zero-padded stem pool; a final norm-act; weight
/// standardization on every conv.
#[test]
#[serial]
fn test_resnetv2_pieces() {
    let mut policy = ConvNetContractConfig::new(
        ConvStemContractConfig::new(vec![8])
            .with_pool(ConvStemPoolKind::ZeroPadMax)
            .with_last_norm_act(false),
        vec![ConvStageContractConfig::new(2, ConvUnitKind::PreBasic, 8, 8).with_stride(1)],
        5,
    )
    .with_final_conv(Some(ConvFinalKind::NormAct));
    policy.layers.pre_identity = false;
    policy.layers.weight_std = Some(1e-8);
    let structure = policy.to_structure();
    assert_eq!(kinds(structure.stem_pool.as_ref().unwrap()), ["pad", "max"]);
    assert_eq!(
        block(&structure.stem.steps[0]).variant.weight_std,
        Some(1e-8)
    );
    let config = unit(&structure, 0, 0);
    assert!(config.pre.is_some());
    assert_that!(
        config.shortcut,
        matches_pattern!(MapShortcut2dConfig::RawIdentity)
    );
    assert_eq!(kinds(&config.path), ["drop:preact", "preact"]);
    expect_variant!(
        let MapStep2dConfig::PreActConv(first) = convs(config)[0],
        "a pre-activation conv",
    );
    assert!(first.norm.is_none() && first.variant.weight_std == Some(1e-8));
    let pre_pool = structure.pre_pool.as_ref().unwrap();
    assert_eq!(kinds(pre_pool), ["norm_act"]);
    assert_eq!(pre_pool.in_channels(), Some(8));

    // The identity reads the raw input: with every conv zeroed, the unit is
    // its input.
    let device = cpu_device();
    let mut zeroed: MapResidual2d = config.init(&device);
    let zero = |step: &mut MapStep2d| {
        if let MapStep2d::PreActConv(conv) = step {
            conv.conv.weight = conv.conv.weight.clone().map(|w| w.zeros_like());
            conv.variant.weight_std = None;
        }
    };
    for step in &mut zeroed.path.steps {
        match step {
            MapStep2d::Drop(drop) => drop.inner.steps.iter_mut().for_each(zero),
            step => zero(step),
        }
    }
    let x = seeded_tensor::<4>(101, [1, 8, 4, 4], Distribution::Default, &device);
    zeroed
        .forward(x.clone())
        .into_data()
        .assert_eq(&x.into_data(), true);

    let model: ConvNetModel = structure.init(&device);
    let images = Tensor::<4>::zeros([1, 3, 16, 16], &device);
    assert_eq!(model.forward(images).dims(), [1, 5]);
}

/// The hybrid `ViT`'s backbone pieces: every conv SAME-padded (unpadded
/// itself, its input padded from its own size), the SAME-padded max pool,
/// and the map's size on odd images, `ceil(side / stride)` at every stride.
#[test]
#[serial]
fn test_same_padded_net() {
    let mut policy = ConvNetContractConfig::new(
        ConvStemContractConfig::new(vec![8]).with_pool(ConvStemPoolKind::SameMax),
        vec![ConvStageContractConfig::new(
            1,
            ConvUnitKind::Bottleneck,
            16,
            8,
        )],
        0,
    );
    policy.layers.same_pad = true;
    policy.layers.weight_std = Some(1e-8);
    let structure = policy.to_structure();
    expect_variant!(
        let [MapStep2dConfig::MaxPool(pool)] = &structure.stem_pool.as_ref().unwrap().steps[..],
        "a max pool",
    );
    assert_eq!(pool.padding, PaddingConfig2d::Same);
    let unit = unit(&structure, 0, 0);
    let blocks = structure
        .stem
        .steps
        .iter()
        .chain(convs(unit))
        .chain(projection(unit).steps.iter())
        .map(block);
    for block in blocks {
        assert!(block.variant.same_pad);
        assert_that!(block.conv.padding, matches_pattern!(PaddingConfig2d::Valid));
    }
    // 19: the stem's stride-2 conv, 10; its pool, 5; the stage, 3.
    assert_eq!(structure.try_feature_size([19, 21]).unwrap(), [3, 3]);
    let device = cpu_device();
    let model: ConvNetModel = structure.init(&device);
    let images = seeded_tensor::<4>(102, [1, 3, 19, 21], Distribution::Default, &device);
    assert_eq!(model.feature_map(images).dims(), [1, 16, 3, 3]);
}

/// The SAME-padded max pool pads with `-inf`: over a negative map, the pad
/// never wins, where a zero pad would.
#[test]
#[serial]
fn test_same_max_pool_pads_with_neg_infinity() {
    let device = cpu_device();
    let pool: MapStep2d = MapStep2dConfig::MaxPool(
        MaxPool2dConfig::new([3, 3])
            .with_strides([2, 2])
            .with_padding(PaddingConfig2d::Same),
    )
    .init(&device);
    let x = Tensor::<4>::ones([1, 2, 6, 5], &device).neg();
    let y = pool.forward(x);
    assert_eq!(y.dims(), [1, 2, 3, 3]);
    y.into_data().assert_eq(
        &Tensor::<4>::ones([1, 2, 3, 3], &device).neg().into_data(),
        true,
    );
}

/// A net of no stages is its stem: the hybrid `ViT`'s smallest backbone.
#[test]
#[serial]
fn test_stem_only_net() {
    let policy = ConvNetContractConfig::new(
        ConvStemContractConfig::new(vec![8]).with_pool(ConvStemPoolKind::SameMax),
        vec![],
        0,
    )
    .with_layers(ConvLayersConfig::new().with_same_pad(true));
    let structure = policy.to_structure();
    assert_eq!(structure.d_features(), 8);
    assert_eq!(structure.try_feature_size([32, 32]).unwrap(), [8, 8]);
    let device = cpu_device();
    let model: ConvNetModel = structure.init(&device);
    assert_eq!(model.d_features(), 8);
    let images = Tensor::<4>::zeros([2, 3, 32, 32], &device);
    assert_eq!(model.feature_map(images.clone()).dims(), [2, 8, 8, 8]);
    assert_eq!(model.forward(images).dims(), [2, 8]);
}

/// `Res2Net`'s mixer: a bottleneck's `3x3` becomes the scale split, its
/// branches apart and its last chunk pooled in a unit that strides or
/// reshapes, hierarchical in the others; it is a bottleneck's alone.
#[test]
#[serial]
fn test_res2_mixer() {
    let mut policy = resnet_like(&[2, 1], 8, ConvUnitKind::Bottleneck);
    policy.stages[0].mid_width = 12;
    policy.stages[1].mid_width = 12;
    policy.layers.mixer = ConvMixerKind::Res2 { scale: 3 };
    let structure = policy.to_structure();
    let res2 = |unit: &MapResidual2dConfig| {
        assert_eq!(kinds(&unit.path), ["conv", "drop:res2", "conv"]);
        match convs(unit)[1] {
            MapStep2dConfig::Res2(res2) => res2.clone(),
            other => panic!("a scale split, not {other:?}"),
        }
    };
    let first = res2(unit(&structure, 0, 0));
    assert_eq!((first.scale, first.width(), first.convs.len()), (3, 4, 2));
    assert!(!first.hierarchical && first.pool.as_ref().is_some_and(|p| p.strides == [1, 1]));
    let second = res2(unit(&structure, 0, 1));
    assert!(second.hierarchical && second.pool.is_none());
    let strided = res2(unit(&structure, 1, 0));
    assert!(strided.pool.as_ref().is_some_and(|p| p.strides == [2, 2]));
    let device = cpu_device();
    let model: ConvNetModel = structure.init(&device);
    let images = seeded_tensor::<4>(103, [1, 3, 33, 33], Distribution::Default, &device);
    assert_eq!(model.forward(images).dims(), [1, 7]);

    let mut basic = resnet_like(&[1], 8, ConvUnitKind::Basic);
    basic.layers.mixer = ConvMixerKind::Res2 { scale: 2 };
    ErrorMatcher::unsupported()
        .message_contains("a Res2 { scale: 2 } mixer in a Basic unit")
        .assert_err(&basic.try_to_structure());
    let mut uneven = resnet_like(&[1], 8, ConvUnitKind::Bottleneck);
    uneven.layers.mixer = ConvMixerKind::Res2 { scale: 3 };
    ErrorMatcher::constraint()
        .message_contains("a scale split of 3 chunks from 8 to 8 channels")
        .assert_err(&uneven.try_to_structure());
}

/// `ResNeSt`'s mixer: a bottleneck's `3x3` becomes the split attention in
/// the stage's groups; its `avd` pool takes the stride where a unit strides
/// 2 (not the first stage's reshaping unit), after the mixer or before it.
#[test]
#[serial]
fn test_split_attn_mixer_and_avd() {
    for aa_first in [false, true] {
        let mut policy = resnet_like(&[1, 1], 8, ConvUnitKind::Bottleneck);
        policy.layers.mixer = ConvMixerKind::SplitAttn {
            radix: 2,
            rd_ratio: 0.25,
            rd_divisor: 8,
        };
        policy.layers.aa = Some(ConvAaKind::Avd);
        policy.layers.aa_first = aa_first;
        let structure = policy.to_structure();
        let first = unit(&structure, 0, 0);
        assert_eq!(
            kinds(&first.path),
            ["conv", "drop:split_attn", "conv"],
            "the first stage doesn't stride"
        );
        let strided = unit(&structure, 1, 0);
        let (aa, mixer) = match aa_first {
            false => (2, 1),
            true => (1, 2),
        };
        assert_eq!(kinds(&strided.path)[aa], "avg");
        expect_variant!(let MapStep2dConfig::AvgPool(pool) = &strided.path.steps[aa], "an avd pool");
        assert_eq!((pool.kernel_size, pool.strides), ([3, 3], [2, 2]));
        assert!(pool.count_include_pad);
        assert_eq!(kinds(&strided.path)[mixer], "drop:split_attn");
        expect_variant!(
            let MapStep2dConfig::SplitAttn(attn) = convs(strided)[1],
            "a split attention",
        );
        assert_eq!((attn.radix, attn.stride(), attn.out_channels()), (2, 1, 16));
        let device = cpu_device();
        let model: ConvNetModel = structure.init(&device);
        let images = seeded_tensor::<4>(104, [1, 3, 33, 33], Distribution::Default, &device);
        assert_eq!(model.forward(images).dims(), [1, 7]);
    }
}

/// `SKNet`'s mixer: a basic unit's first conv, a bottleneck's `3x3`, as the
/// selective kernel; its input split across the paths or not.
#[test]
#[serial]
fn test_selective_kernel_mixer() {
    let device = cpu_device();
    for (unit_kind, idx, split_input) in [
        (ConvUnitKind::Basic, 0, true),
        (ConvUnitKind::Bottleneck, 1, false),
    ] {
        let mut policy = resnet_like(&[1, 1], 16, unit_kind);
        policy.layers.mixer = ConvMixerKind::SelectiveKernel {
            kernel_size: [3, 5],
            keep_3x3: true,
            rd_ratio: 0.125,
            rd_divisor: 16,
            split_input,
        };
        let structure = policy.to_structure();
        let strided = unit(&structure, 1, 0);
        expect_variant!(
            let MapStep2dConfig::SelectiveKernel(sk) = convs(strided)[idx],
            "{unit_kind:?}: a selective kernel",
        );
        assert_eq!(
            (sk.stride(), sk.paths.len(), sk.split_input),
            (2, 2, split_input)
        );
        let model: ConvNetModel = structure.init(&device);
        let images = seeded_tensor::<4>(105, [1, 3, 33, 33], Distribution::Default, &device);
        assert_eq!(model.forward(images).dims(), [1, 7], "{unit_kind:?}");
    }
}

/// The canonical names map onto the steps that hold them: the stem's convs,
/// a stem pool's conv, each unit's convs (the mixer inside its drop), its
/// attention, its projection's conv (past an average pool), and the pre-pool
/// conv.
#[test]
#[serial]
fn test_canonical_names() {
    let mut policy = resnet_like(&[1, 1], 8, ConvUnitKind::Bottleneck)
        .with_final_conv(Some(ConvFinalKind::Conv { width: 40 }));
    policy.stem.pool = ConvStemPoolKind::Conv;
    policy.layers.shortcut = ConvShortcutKind::AvgConv;
    policy.layers.attn = Some(ConvAttentionKind::SE);
    let model: ConvNetModel = policy.init(&cpu_device());
    let rekey = model.canonical_rekey();
    for (canonical, path) in [
        ("stem.convs.0.conv.weight", "stem.steps.0.conv.weight"),
        ("stem.pool.norm.gamma", "stem_pool.steps.0.norm.gamma"),
        (
            "stages.0.units.0.convs.0.conv.weight",
            "stages.0.steps.0.path.steps.0.conv.weight",
        ),
        (
            "stages.0.units.0.convs.1.conv.weight",
            "stages.0.steps.0.path.steps.1.inner.steps.0.conv.weight",
        ),
        (
            "stages.0.units.0.convs.2.norm.beta",
            "stages.0.steps.0.path.steps.2.norm.beta",
        ),
        (
            "stages.0.units.0.attn.fc1.weight",
            "stages.0.steps.0.path.steps.3.fc1.weight",
        ),
        (
            "stages.1.units.0.shortcut.conv.weight",
            "stages.1.steps.0.shortcut.steps.1.conv.weight",
        ),
        (
            "stages.0.units.0.shortcut.norm.gamma",
            "stages.0.steps.0.shortcut.steps.0.norm.gamma",
        ),
        ("final_conv.conv.weight", "pre_pool.steps.0.conv.weight"),
        ("head.fc.weight", "head.fc.weight"),
    ] {
        assert_eq!(rekey.apply(canonical).as_deref(), Some(path), "{canonical}");
    }
}

/// The net coerces its images: an f32 batch into a net held in f16 gives
/// what an f16 batch does, at every entry point, in f16.
#[test]
#[serial]
fn test_the_net_coerces_its_images() {
    use burn::{
        module::Module,
        tensor::DType,
    };

    use crate::{
        burner::module::DTypeMapper,
        support::testing::assert_coerces_input,
    };

    let device = cpu_device();
    let model: ConvNetModel = resnet_like(&[1, 1], 8, ConvUnitKind::Basic)
        .with_final_conv(Some(ConvFinalKind::Conv { width: 16 }))
        .init(&device);
    let model = model.map(&mut DTypeMapper::new(DType::F16));
    let images: Tensor<4> = seeded_tensor(31, [2, 3, 16, 16], Distribution::Default, &device);
    assert_coerces_input(&model, images.clone(), |m, x| m.forward(x), 0.0);
    assert_coerces_input(&model, images.clone(), |m, x| m.pooled_features(x), 0.0);
    assert_coerces_input(
        &model,
        images,
        |m, x| m.stage_maps(x).pop().expect("a stage"),
        0.0,
    );
}

/// A toy `ResNet` on `device`, plain and with both regularizers on: drop
/// blocks at 0.5 in the last two stages, drop path ramping to 0.5.
fn regularized(device: &Device) -> (ConvNetModel, ConvNetModel) {
    let plain: ConvNetModel = resnet_like(&[1, 1, 1, 1], 8, ConvUnitKind::Basic).init(device);
    let regularized = plain
        .clone()
        .with_stochastic_drop_block(0.5)
        .with_stochastic_path_depth(0.5);
    (plain, regularized)
}

/// The largest absolute difference of two maps.
fn max_diff(
    a: &Tensor<2>,
    b: &Tensor<2>,
) -> f32 {
    (a.clone() - b.clone()).abs().max().into_scalar::<f32>()
}

/// Outside training, drop blocks and drop paths are inert: the regularized
/// net's logits are the plain one's.
#[test]
#[serial]
fn test_regularizers_are_inert_outside_training() {
    let device = performance_device();
    let (plain, regularized) = regularized(&device);
    let x = seeded_tensor::<4>(31, [4, 3, 64, 64], Distribution::Default, &device);
    assert_eq!(
        max_diff(&regularized.forward(x.clone()), &plain.forward(x)),
        0.0
    );
}

/// In training (an autodiff device), the regularized net's logits move off
/// the plain one's, stay finite, and train: the stem conv's weight gets a
/// finite, nonzero gradient through the drop sites.
#[test]
#[serial]
fn test_regularizers_drop_in_training() {
    let device = performance_device().autodiff();
    let (plain, regularized) = regularized(&device);
    let x = seeded_tensor::<4>(32, [4, 3, 64, 64], Distribution::Default, &device);
    device.seed(3);
    let y = regularized.forward(x.clone());
    assert!(max_diff(&y, &plain.forward(x)) > 1e-3, "nothing dropped");
    assert!(y.clone().is_finite().all().into_scalar::<bool>());

    let grads = y.square().mean().backward();
    let MapStep2d::Conv(stem) = &regularized.stem.steps[0] else {
        panic!("a conv stem");
    };
    let grad = stem
        .conv
        .weight
        .val()
        .grad(&grads)
        .expect("the stem's weight has a gradient");
    assert!(grad.clone().is_finite().all().into_scalar::<bool>());
    assert!(grad.abs().sum().into_scalar::<f32>() > 0.0);
}

/// In training in a half dtype, both regularizers keep the net's dtype and
/// finite logits.
#[test]
#[serial]
fn test_regularizers_train_in_half() {
    use burn::module::Module;

    use crate::burner::{
        dtypes::{
            DTypeUsage,
            dtype_usage,
        },
        module::DTypeMapper,
    };

    let device = performance_device().autodiff();
    for dtype in [DType::F16, DType::BF16] {
        if !dtype_usage(&device, dtype).contains(DTypeUsage::Arithmetic) {
            continue;
        }
        let (_, regularized) = regularized(&device);
        let half = regularized.map(&mut DTypeMapper::new(dtype));
        let x = seeded_tensor::<4>(33, [4, 3, 64, 64], Distribution::Default, &device).cast(dtype);
        device.seed(4);
        let y = half.forward(x);
        assert_eq!(y.dtype(), dtype);
        assert!(
            y.cast(DType::F32).is_finite().all().into_scalar::<bool>(),
            "{dtype:?}: non-finite logits"
        );
    }
}

/// A drop-path rate on a net with no residual, or a drop-block rate on stages
/// with no drop site, is refused rather than ignored.
#[test]
#[serial]
fn test_regularizers_refuse_nets_without_their_sites() {
    let device = cpu_device();
    let model: ConvNetModel = resnet_like(&[1, 1], 8, ConvUnitKind::Basic).init(&device);
    // The units unwrapped into their paths' steps, their drops removed.
    let bare = model.clone().map_stages(|stages| {
        stages
            .into_iter()
            .map(|stage| MapSeq2d {
                steps: stage
                    .steps
                    .into_iter()
                    .flat_map(|step| match step {
                        MapStep2d::Residual(unit) => unit.path.steps,
                        other => vec![other],
                    })
                    .filter(|step| !matches!(step, MapStep2d::Drop(_)))
                    .collect(),
            })
            .collect()
    });
    assert_eq!(bare.residuals().count(), 0);
    ErrorMatcher::constraint()
        .constraint_on("ConvNetModel", "drop_path_rate")
        .assert_err(&bare.clone().try_with_stochastic_path_depth(0.1));
    ErrorMatcher::constraint()
        .constraint_on("ConvNetModel", "options")
        .assert_err(&bare.clone().try_with_stochastic_drop_block(0.1));
    // A rate of 0 asks for nothing, and is fine.
    bare.clone().try_with_stochastic_path_depth(0.0).unwrap();
    bare.try_with_stochastic_drop_block(0.0).unwrap();
    // One option per stage.
    ErrorMatcher::constraint()
        .constraint_on("ConvNetModel", "options")
        .assert_err(&model.try_with_drop_block_options(vec![None]));
}
