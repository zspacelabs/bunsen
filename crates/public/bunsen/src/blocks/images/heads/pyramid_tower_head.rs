//! `PyramidTowerHead`: named sets of per-level towers over a feature pyramid.

use alloc::{
    format,
    string::String,
    vec::Vec,
};

use burn::{
    config::Config,
    module::Module,
    prelude::Tensor,
    tensor::Device,
};

use crate::{
    blocks::maps::{
        MapSeq2d,
        MapSeq2dConfig,
        MapSeq2dMeta,
    },
    burner::module::ModuleInit,
    contracts::assert_shape_contract,
    errors::{
        BunsenResult,
        ConstraintError,
        ResultContext,
        Rule,
    },
};

/// [`PyramidTowerHead`] Meta: the levels it reads and the sets it returns.
///
/// Implemented by [`PyramidTowerHeadConfig`] and [`PyramidTowerHead`].
pub trait PyramidTowerHeadMeta {
    /// The input levels' channels, finest first.
    fn in_channels(&self) -> Vec<usize>;

    /// The sets' names, in order.
    fn set_names(&self) -> Vec<&str>;

    /// Each set's output channels per level: `[set][level]`.
    fn out_channels(&self) -> Vec<Vec<usize>>;

    /// The number of levels.
    fn levels(&self) -> usize {
        self.in_channels().len()
    }

    /// The index of the set named `name`, if there is one.
    fn set_index(
        &self,
        name: &str,
    ) -> Option<usize> {
        self.set_names().iter().position(|n| *n == name)
    }
}

/// [`PyramidTowerSet`] Config: one tower per level, all predicting one thing.
#[derive(Config, Debug)]
pub struct PyramidTowerSetConfig {
    /// What the set predicts (`"boxes"`, `"classes"`): how a decoder finds
    /// it.
    pub name: String,

    /// One tower per level, finest first.
    pub towers: Vec<MapSeq2dConfig>,
}

impl ModuleInit<PyramidTowerSet> for PyramidTowerSetConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<PyramidTowerSet> {
        let towers = self
            .towers
            .iter()
            .enumerate()
            .map(|(i, t)| t.try_init(device).with_context(|| format!("towers[{i}]")))
            .collect::<BunsenResult<Vec<_>>>()?;
        Ok(PyramidTowerSet {
            name: self.name.clone(),
            towers,
        })
    }
}

/// One tower per level, all predicting one thing; no weights are shared
/// across levels.
///
/// Built by [`PyramidTowerSetConfig`].
#[derive(Module, Debug)]
pub struct PyramidTowerSet {
    /// What the set predicts.
    #[module(skip)]
    pub name: String,

    /// One tower per level, finest first.
    pub towers: Vec<MapSeq2d>,
}

/// [`PyramidTowerHead`] Config.
///
/// Implements [`PyramidTowerHeadMeta`].
#[derive(Config, Debug)]
pub struct PyramidTowerHeadConfig {
    /// The input levels' channels, finest first.
    pub in_channels: Vec<usize>,

    /// The tower sets, in order.
    pub sets: Vec<PyramidTowerSetConfig>,
}

impl PyramidTowerHeadConfig {
    /// Validates the head: at least one level and one set; set names
    /// unique; each set one tower per level, each tower valid, taking its
    /// level's channels and keeping its resolution (stride 1).
    ///
    /// # Errors
    ///
    /// [`Illegal`](crate::errors::BunsenErrorKind::Illegal), with a
    /// [`ConstraintError`] cause naming the set and tower.
    pub fn try_validate(&self) -> BunsenResult<()> {
        if self.in_channels.is_empty() {
            return Err(
                ConstraintError::zero_or_empty("PyramidTowerHeadConfig", "in_channels").into(),
            );
        }
        if self.sets.is_empty() {
            return Err(ConstraintError::zero_or_empty("PyramidTowerHeadConfig", "sets").into());
        }
        let levels = self.in_channels.len();
        for (s, set) in self.sets.iter().enumerate() {
            if self.sets[..s].iter().any(|other| other.name == set.name) {
                return Err(ConstraintError::custom(
                    "PyramidTowerHeadConfig",
                    format!("sets[{s}].name"),
                    format!("{:?} names two sets", set.name),
                )
                .into());
            }
            if set.towers.len() != levels {
                return Err(ConstraintError::new(
                    "PyramidTowerHeadConfig",
                    format!("sets[{s}].towers"),
                    Rule::Relation {
                        lhs: ("towers".into(), format!("{}", set.towers.len())),
                        op: "==",
                        rhs: ("levels".into(), format!("{levels}")),
                    },
                )
                .into());
            }
            for (level, (tower, &channels)) in set.towers.iter().zip(&self.in_channels).enumerate()
            {
                let field = || format!("sets[{s}].towers[{level}]");
                tower.try_validate()?;
                if let Some(required) = tower.in_channels()
                    && required != channels
                {
                    return Err(ConstraintError::new(
                        "PyramidTowerHeadConfig",
                        field(),
                        Rule::Relation {
                            lhs: ("level channels".into(), format!("{channels}")),
                            op: "==",
                            rhs: ("tower in_channels".into(), format!("{required}")),
                        },
                    )
                    .into());
                }
                if tower.stride() != [1, 1] {
                    return Err(ConstraintError::custom(
                        "PyramidTowerHeadConfig",
                        field(),
                        format!(
                            "stride {:?}: a tower keeps its level's resolution (stride [1, 1])",
                            tower.stride()
                        ),
                    )
                    .into());
                }
            }
        }
        Ok(())
    }
}

impl PyramidTowerHeadMeta for PyramidTowerHeadConfig {
    fn in_channels(&self) -> Vec<usize> {
        self.in_channels.clone()
    }

    fn set_names(&self) -> Vec<&str> {
        self.sets.iter().map(|s| s.name.as_str()).collect()
    }

    fn out_channels(&self) -> Vec<Vec<usize>> {
        self.sets
            .iter()
            .map(|set| {
                set.towers
                    .iter()
                    .zip(&self.in_channels)
                    .map(|(t, &c)| t.out_channels_for(c))
                    .collect()
            })
            .collect()
    }
}

impl ModuleInit<PyramidTowerHead> for PyramidTowerHeadConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<PyramidTowerHead> {
        self.try_validate()?;
        let sets = self
            .sets
            .iter()
            .enumerate()
            .map(|(i, s)| s.try_init(device).with_context(|| format!("sets[{i}]")))
            .collect::<BunsenResult<Vec<_>>>()?;
        Ok(PyramidTowerHead {
            in_channels: self.in_channels.clone(),
            sets,
        })
    }
}

/// Named sets of towers over a feature pyramid: each set runs its own tower
/// on each level, and returns one raw map per level at that level's
/// resolution. A detector's head is a box set and a class set (and an
/// objectness, mask-coefficient or keypoint set where the model has one).
///
/// Built by [`PyramidTowerHeadConfig`].
/// Implements [`PyramidTowerHeadMeta`].
#[derive(Module, Debug)]
pub struct PyramidTowerHead {
    /// The input levels' channels, finest first.
    #[module(skip)]
    pub in_channels: Vec<usize>,

    /// The tower sets, in order.
    pub sets: Vec<PyramidTowerSet>,
}

impl PyramidTowerHeadMeta for PyramidTowerHead {
    fn in_channels(&self) -> Vec<usize> {
        self.in_channels.clone()
    }

    fn set_names(&self) -> Vec<&str> {
        self.sets.iter().map(|s| s.name.as_str()).collect()
    }

    fn out_channels(&self) -> Vec<Vec<usize>> {
        self.sets
            .iter()
            .map(|set| {
                set.towers
                    .iter()
                    .zip(&self.in_channels)
                    .map(|(t, &c)| t.out_channels_for(c))
                    .collect()
            })
            .collect()
    }
}

impl PyramidTowerHead {
    /// Runs every set's towers on their levels.
    ///
    /// # Arguments
    ///
    /// - `levels`: one `[batch, in_channels[l], height_l, width_l]` map per
    ///   level, finest first.
    ///
    /// # Returns
    ///
    /// `[set][level]`: each set's raw map per level,
    /// `[batch, out_channels[set][l], height_l, width_l]`.
    pub fn forward(
        &self,
        levels: Vec<Tensor<4>>,
    ) -> Vec<Vec<Tensor<4>>> {
        assert_eq!(
            levels.len(),
            self.in_channels.len(),
            "the head takes {} levels",
            self.in_channels.len()
        );
        for (x, &channels) in levels.iter().zip(&self.in_channels) {
            assert_shape_contract!(
                ["batch", "channels", "height", "width"],
                &x.dims(),
                &[("channels", channels)]
            );
        }
        self.sets
            .iter()
            .map(|set| {
                set.towers
                    .iter()
                    .zip(&levels)
                    .map(|(tower, level)| tower.forward(level.clone()))
                    .collect()
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use alloc::{
        string::ToString,
        vec,
    };

    use burn::{
        nn::{
            BatchNormConfig,
            PaddingConfig2d,
            conv::Conv2dConfig,
        },
        tensor::{
            Distribution,
            Tolerance,
        },
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::{
            activation::BunsenActivationConfig,
            conv::ConvBlock2dConfig,
        },
        errors::testing::ErrorMatcher,
        support::testing::{
            cpu_device,
            seeded_tensor,
        },
    };

    /// A `3x3` conv block at `stride` (normed, `SiLU`), then a plain biased
    /// `1x1` conv to `out`.
    fn tower(
        r#in: usize,
        out: usize,
        stride: usize,
    ) -> MapSeq2dConfig {
        MapSeq2dConfig::convs(vec![
            ConvBlock2dConfig::new(
                Conv2dConfig::new([r#in, 5], [3, 3])
                    .with_stride([stride, stride])
                    .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                    .with_bias(false),
            )
            .with_norm(Some(BatchNormConfig::new(0).into()))
            .with_act(Some(BunsenActivationConfig::Silu))
            .match_norm_features(),
            ConvBlock2dConfig::new(Conv2dConfig::new([5, out], [1, 1])).with_act(None),
        ])
    }

    fn set(
        name: &str,
        out: usize,
    ) -> PyramidTowerSetConfig {
        PyramidTowerSetConfig::new(name.to_string(), vec![tower(4, out, 1), tower(6, out, 1)])
    }

    fn config() -> PyramidTowerHeadConfig {
        PyramidTowerHeadConfig::new(vec![4, 6], vec![set("boxes", 8), set("classes", 3)])
    }

    #[test]
    fn test_meta() {
        let config = config();
        assert_eq!(config.set_names(), vec!["boxes", "classes"]);
        assert_eq!(config.out_channels(), vec![vec![8, 8], vec![3, 3]]);
        let head: PyramidTowerHead = config.init(&cpu_device());
        assert_eq!(head.levels(), 2);
        assert_eq!(head.set_index("classes"), Some(1));
        assert_eq!(head.set_index("masks"), None);
        assert_eq!(head.out_channels(), vec![vec![8, 8], vec![3, 3]]);
    }

    /// Each set's tower runs on its own level, at the level's resolution.
    #[test]
    #[serial]
    fn test_forward_runs_each_tower_on_its_level() {
        let device = cpu_device();
        let head: PyramidTowerHead = config().init(&device);
        let levels = vec![
            seeded_tensor::<4>(1, [2, 4, 6, 8], Distribution::Default, &device),
            seeded_tensor::<4>(2, [2, 6, 3, 4], Distribution::Default, &device),
        ];
        let out = head.forward(levels.clone());
        assert_eq!(out.len(), 2);
        for (set, maps) in head.sets.iter().zip(out) {
            assert_eq!(maps.len(), 2);
            for ((tower, level), map) in set.towers.iter().zip(&levels).zip(maps) {
                let [b, _, h, w] = level.dims();
                assert_eq!(map.dims(), [b, tower.out_channels_for(0), h, w]);
                map.into_data().assert_approx_eq::<f32>(
                    &tower.forward(level.clone()).into_data(),
                    Tolerance::default(),
                );
            }
        }
    }

    /// No levels, no sets, a repeated name, a missing tower, a tower on the
    /// wrong channels and a striding tower are `Illegal`.
    #[test]
    fn test_illegal() {
        let head = |sets| PyramidTowerHeadConfig::new(vec![4, 6], sets);
        ErrorMatcher::illegal()
            .constraint("PyramidTowerHeadConfig", "in_channels")
            .assert_err(&PyramidTowerHeadConfig::new(vec![], vec![set("boxes", 8)]).try_validate());
        ErrorMatcher::illegal()
            .constraint("PyramidTowerHeadConfig", "sets")
            .assert_err(&head(vec![]).try_validate());
        ErrorMatcher::illegal()
            .constraint("PyramidTowerHeadConfig", "sets[1].name")
            .assert_err(&head(vec![set("boxes", 8), set("boxes", 3)]).try_validate());
        ErrorMatcher::illegal()
            .constraint("PyramidTowerHeadConfig", "sets[0].towers")
            .assert_err(
                &head(vec![PyramidTowerSetConfig::new(
                    "boxes".to_string(),
                    vec![tower(4, 8, 1)],
                )])
                .try_validate(),
            );
        ErrorMatcher::illegal()
            .constraint("PyramidTowerHeadConfig", "sets[0].towers[1]")
            .assert_err(
                &head(vec![PyramidTowerSetConfig::new(
                    "boxes".to_string(),
                    vec![tower(4, 8, 1), tower(5, 8, 1)],
                )])
                .try_validate(),
            );
        ErrorMatcher::illegal()
            .constraint("PyramidTowerHeadConfig", "sets[0].towers[0]")
            .assert_err(
                &head(vec![PyramidTowerSetConfig::new(
                    "boxes".to_string(),
                    vec![tower(4, 8, 2), tower(6, 8, 1)],
                )])
                .try_validate(),
            );
    }
}

/// The head held to the reference's, on the seeded toy detector
/// `validation/tools/agpl/gen_yolo_det_toy_fixtures.py` writes.
#[cfg(all(test, feature = "store"))]
mod reference_tests {
    use alloc::{
        format,
        string::{
            String,
            ToString,
        },
        vec,
    };

    use burn::nn::{
        BatchNormConfig,
        PaddingConfig2d,
        conv::Conv2dConfig,
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::{
            activation::BunsenActivationConfig,
            conv::ConvBlock2dConfig,
        },
        burner::module::{
            Rekey,
            module_param_shapes,
        },
        data::formats::read_pytorch_tensors_under,
        support::testing::{
            ToyFixture,
            assert_io_close,
            performance_device,
            testdata,
        },
    };

    /// A tower: two `3x3` conv blocks to `width` (batch norm at the `YOLOv8`
    /// detection checkpoints' `1e-3`, `SiLU`), then a plain biased `1x1`
    /// conv to `out`.
    fn tower(
        r#in: usize,
        width: usize,
        out: usize,
    ) -> MapSeq2dConfig {
        let block = |channels: [usize; 2]| {
            ConvBlock2dConfig::new(
                Conv2dConfig::new(channels, [3, 3])
                    .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                    .with_bias(false),
            )
            .with_norm(Some(BatchNormConfig::new(0).with_epsilon(1e-3).into()))
            .with_act(Some(BunsenActivationConfig::Silu))
            .match_norm_features()
        };
        MapSeq2dConfig::convs(vec![
            block([r#in, width]),
            block([width, width]),
            ConvBlock2dConfig::new(Conv2dConfig::new([width, out], [1, 1])).with_act(None),
        ])
    }

    /// The package's tower (`0` and `1` conv blocks, `2` a plain conv) onto
    /// a tower of three conv steps.
    fn tower_rekey() -> Rekey {
        let conv_block = || {
            Rekey::drop_rest()
                .rename("conv.", "conv.")
                .rename("bn.", "norm.")
        };
        Rekey::drop_rest()
            .mount("0.", "steps.0.", conv_block())
            .mount("1.", "steps.1.", conv_block())
            .rename("2.", "steps.2.conv.")
    }

    /// The toy detector's head (its layer 22: box towers 64 wide to 4 · 16
    /// bins, class towers 32 wide to 10 classes, on levels of 32, 64 and 128
    /// channels) on its fusion's levels is the reference's: its raw box and
    /// class maps per level.
    #[test]
    #[serial]
    fn test_head_is_the_references() {
        let device = performance_device();
        let fixture = ToyFixture::load(testdata!("yolo/toy_v8_det.safetensors"), &device);
        let levels = [32, 64, 128];
        let mut head: PyramidTowerHead = PyramidTowerHeadConfig::new(
            levels.to_vec(),
            vec![
                PyramidTowerSetConfig::new(
                    "boxes".to_string(),
                    levels.iter().map(|&c| tower(c, 64, 64)).collect(),
                ),
                PyramidTowerSetConfig::new(
                    "classes".to_string(),
                    levels.iter().map(|&c| tower(c, 32, 10)).collect(),
                ),
            ],
        )
        .init(&device);

        // `cv2` the box towers, `cv3` the class towers; the bin table
        // (`dfl`) and the rest of the model are dropped.
        let rekey = Rekey::drop_rest()
            .mount_indexed("model.22.cv2.", "sets.0.towers.", tower_rekey())
            .mount_indexed("model.22.cv3.", "sets.1.towers.", tower_rekey());
        let tensors = read_pytorch_tensors_under(&testdata!("yolo/toy_v8_det.pt"), "model")
            .expect("read the toy detector");
        let loaded = rekey
            .load(&mut head, tensors, None)
            .expect("load the reference's weights");
        let mut expected: Vec<String> = module_param_shapes(&head)
            .into_iter()
            .map(|p| p.path)
            .collect();
        let mut applied = loaded.applied;
        expected.sort();
        applied.sort();
        assert_eq!(applied, expected, "every head parameter loads");

        let levels = (0..3).map(|i| fixture.io(&format!("level_{i}"))).collect();
        let out = head.forward(levels);
        for (set, name) in out.into_iter().zip(["box", "class"]) {
            for (i, map) in set.into_iter().enumerate() {
                assert_io_close(
                    &format!("{name} {i}"),
                    map,
                    fixture.io::<4>(&format!("{name}_{i}")),
                );
            }
        }
    }
}
