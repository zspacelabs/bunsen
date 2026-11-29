use alloc::vec::Vec;

use crate::{
    blocks::{
        conv::ConvBlock2dMeta,
        images::models::conv_net::{
            ConvChainMeta,
            ConvNetStructureConfig,
        },
    },
    burner::module::ToStructureConfig,
    data::pretrained::Prefabs,
};

/// A conv-net architecture as timm builds it: its name, its stem's conv
/// widths, and each of its four stages' `(depth, width, mixer width)` (the
/// mixer width is the first `1x1`'s output), read from timm's modules. A kit
/// generates its table (`tools/gen_resnet_kin_prefabs.py`).
pub type ConvStageRow = (&'static str, &'static [usize], [(usize, usize, usize); 4]);

/// Every prefab of `P` is a row of `table`, and lowers to the stem and the
/// stages the row says.
///
/// # Panics
/// When the table and the prefabs differ in number, a row names no prefab,
/// a prefab does not lower, or its stem or stages are not the row's.
#[track_caller]
pub fn assert_prefab_stages<P>(table: &[ConvStageRow])
where
    P: Prefabs + ToStructureConfig<Structure = ConvNetStructureConfig>,
{
    assert_eq!(
        table.len(),
        P::prefab_names().len(),
        "the table's rows against the prefabs"
    );
    for (name, stem, stages) in table {
        let structure = P::expect_prefab(name)
            .try_to_structure()
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let ours: Vec<_> = structure
            .stem
            .convs
            .iter()
            .map(|c| c.out_channels())
            .collect();
        assert_eq!(&ours, stem, "{name}: the stem");
        let ours: Vec<_> = structure
            .stages
            .iter()
            .map(|s| {
                let unit = &s.units[0];
                (
                    s.units.len(),
                    unit.out_channels(),
                    unit.convs[0].out_channels(),
                )
            })
            .collect();
        assert_eq!(ours, stages, "{name}: the stages");
    }
}

/// `P` has `count` prefabs, every one lowers, and `also` holds of each (what
/// its name says of its config: the image size, a distillation token).
///
/// # Panics
/// When the count differs, a prefab does not lower, or `also` panics.
#[track_caller]
pub fn assert_prefabs_lower<P: Prefabs + ToStructureConfig>(
    count: usize,
    also: impl Fn(&str, &P),
) {
    for name in P::prefab_names() {
        let config = P::expect_prefab(name);
        if let Err(e) = config.try_to_structure() {
            panic!("{name}: {e}");
        }
        also(name, &config);
    }
    assert_eq!(P::prefab_names().len(), count, "the prefab count");
}
