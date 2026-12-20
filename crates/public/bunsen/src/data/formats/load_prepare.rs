//! A load's tensors read and adapted on threads, before burn's apply.
use alloc::{
    collections::BTreeMap,
    format,
    string::{
        String,
        ToString,
    },
    vec::Vec,
};
use core::sync::atomic::{
    AtomicUsize,
    Ordering,
};
use std::sync::Mutex;

use burn::{
    module::Module,
    store::{
        bridge,
        burn_pack::Tensor as PackTensor,
    },
    tensor::DType,
};

use super::BunsenPyTorchToBurnAdapter;
use crate::{
    burner::{
        module::module_param_shapes,
        tensor::{
            float_width,
            transpose_data,
        },
    },
    errors::{
        BunsenErrorCategory,
        BunsenResult,
        ForeignResultExt,
    },
};

/// The most threads a load reads and adapts its tensors on: past it, the
/// device's uploads are the bound (Qwen3-4B on CUDA: a 16-thread load is
/// a tenth faster than an 8-thread one).
pub const MAX_LOAD_THREADS: usize = 16;

/// The threads a load prepares its tensors on: the CPUs the process may
/// use, at most [`MAX_LOAD_THREADS`].
pub fn load_threads() -> usize {
    std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(MAX_LOAD_THREADS)
}

/// The module type each of `module`'s parameter paths sits in, as burn's
/// apply sees it
/// ([`ModuleContext::module_type`](burn::store::ModuleContext::module_type)),
/// read from the module's structure ([`module_param_shapes`]): no lazy
/// parameter is initialized, and nothing is read.
pub(crate) fn module_types<M: Module>(module: &M) -> BTreeMap<String, String> {
    module_param_shapes(module)
        .into_iter()
        .filter_map(|p| Some((p.path, p.module_type?)))
        .collect()
}

/// How a load casts its floating tensors: to `target`, but a tensor at a
/// path `keep_width` selects, stored wider, keeps its width.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FloatCast {
    pub target: DType,
    pub keep_width: fn(&str) -> bool,
}

/// `tensors` read and adapted as [`BunsenPyTorchToBurnAdapter`] and then
/// `cast` would adapt them inside burn's apply, on `threads` threads, each
/// taking the next tensor: their data in memory, under the names the module
/// holds them by, for an apply with no adapter. `types` is
/// [`module_types`] of the module.
///
/// # Errors
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed)
/// when a tensor cannot be read.
pub(crate) fn prepare(
    tensors: Vec<PackTensor>,
    types: &BTreeMap<String, String>,
    cast: Option<FloatCast>,
    threads: usize,
) -> BunsenResult<Vec<PackTensor>> {
    let slots: Vec<Mutex<Option<PackTensor>>> =
        tensors.into_iter().map(|t| Mutex::new(Some(t))).collect();
    let done: Vec<Mutex<Option<BunsenResult<PackTensor>>>> =
        (0..slots.len()).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let work = || {
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(slot) = slots.get(i) else {
                break;
            };
            let tensor = slot
                .lock()
                .expect("a slot's lock")
                .take()
                .expect("taken once");
            *done[i].lock().expect("a slot's lock") = Some(prepare_one(tensor, types, cast));
        }
    };
    std::thread::scope(|scope| {
        for _ in 1..threads.min(slots.len()) {
            scope.spawn(work);
        }
        work();
    });
    done.into_iter()
        .map(|slot| {
            slot.into_inner()
                .expect("a slot's lock")
                .expect("every tensor prepared")
        })
        .collect()
}

/// One tensor read and adapted: [`prepare`]'s unit.
fn prepare_one(
    tensor: PackTensor,
    types: &BTreeMap<String, String>,
    cast: Option<FloatCast>,
) -> BunsenResult<PackTensor> {
    let (transpose, name) = adapted(&tensor.name, tensor.shape.len(), tensor.dtype, types);
    let param_id = tensor.param_id;
    let source = tensor.name.clone();
    let mut data = bridge::into_data(tensor)
        .or_category_with(BunsenErrorCategory::Malformed, || {
            format!("cannot read {source}")
        })?;
    if transpose {
        data = transpose_data(data);
    }
    if let Some(FloatCast { target, keep_width }) = cast {
        let dtype = data.dtype();
        let wider = dtype.is_float()
            && target.is_float()
            && float_width(dtype.into()) > float_width(target.into());
        if dtype.is_float() && dtype != target && !(wider && keep_width(&name)) {
            data = data.convert_dtype(target);
        }
    }
    Ok(bridge::from_data(data, name, param_id))
}

/// What [`BunsenPyTorchToBurnAdapter`] makes of a tensor named `name`, of
/// `rank` and `dtype`, in a module whose [`module_types`] are `types`:
/// whether it is transposed, and the name the module holds it by (a
/// normalization's `weight` and `bias` as burn's `gamma` and `beta`).
pub(crate) fn adapted(
    name: &str,
    rank: usize,
    dtype: DType,
    types: &BTreeMap<String, String>,
) -> (bool, String) {
    let param = name.rsplit('.').next().unwrap_or("");
    let prefix = &name[..name.len() - param.len()];
    // A normalization's parameter is held under burn's name, which its
    // `PyTorch` name is read as.
    let module_type = types.get(name).or_else(|| {
        let burn_name = match param {
            "weight" => "gamma",
            "bias" => "beta",
            _ => return None,
        };
        types.get(&format!("{prefix}{burn_name}"))
    });
    let (transpose, renamed) = module_type.map_or((false, None), |module_type| {
        BunsenPyTorchToBurnAdapter::rule(module_type, param, rank, dtype)
    });
    let name = match renamed {
        Some(burn_name) => format!("{prefix}{burn_name}"),
        None => name.to_string(),
    };
    (transpose, name)
}

#[cfg(test)]
mod tests {
    use alloc::{
        boxed::Box,
        sync::Arc,
    };

    use burn::{
        module::Module,
        nn::{
            Linear,
            LinearConfig,
            RmsNorm,
            RmsNormConfig,
        },
        store::{
            ModuleAdapter,
            ModuleContext,
            ModuleSnapshot,
            StoreTensor,
        },
        tensor::Device,
    };

    use super::*;
    use crate::{
        blocks::norm::{
            BunsenLayerNormConfig,
            BunsenNormalization,
            BunsenNormalizationConfig,
        },
        burner::module::ModuleInit,
        support::testing::cpu_device,
    };

    #[derive(Module, Debug)]
    struct Inner {
        proj: Linear,
        norm: BunsenNormalization,
    }

    #[derive(Module, Debug)]
    struct Outer {
        layers: Vec<Inner>,
        head: Linear,
        final_norm: RmsNorm,
    }

    fn outer(device: &Device) -> Outer {
        Outer {
            layers: (0..2)
                .map(|_| Inner {
                    proj: LinearConfig::new(4, 4).init(device),
                    norm: BunsenNormalizationConfig::Layer(BunsenLayerNormConfig::new(4))
                        .init(device),
                })
                .collect(),
            head: LinearConfig::new(4, 3).init(device),
            final_norm: RmsNormConfig::new(4).init(device),
        }
    }

    /// The types burn's apply hands an adapter, recorded from `collect`
    /// (which initializes every parameter to do so).
    fn collected_types(module: &Outer) -> BTreeMap<String, String> {
        #[derive(Debug, Clone)]
        struct Record(Arc<Mutex<BTreeMap<String, String>>>);

        impl ModuleAdapter for Record {
            fn adapt(
                &self,
                tensor: StoreTensor,
                ctx: ModuleContext<'_>,
            ) -> StoreTensor {
                if let Some(module_type) = ctx.module_type() {
                    self.0
                        .lock()
                        .unwrap()
                        .insert(tensor.name().to_string(), module_type.to_string());
                }
                tensor
            }

            fn clone_box(&self) -> Box<dyn ModuleAdapter> {
                Box::new(self.clone())
            }
        }

        let seen = Arc::new(Mutex::new(BTreeMap::new()));
        let _ = module.collect(None, Some(Box::new(Record(seen.clone()))), true);
        seen.lock().unwrap().clone()
    }

    /// `module_types` is the types burn's apply sees, an enum's variant's
    /// inside it included, and initializes no parameter to read them.
    #[test]
    fn test_module_types_are_applys() {
        let device = cpu_device();
        let model = outer(&device);
        let types = module_types(&model);
        assert!(!model.head.weight.is_initialized());
        assert!(!model.layers[1].proj.weight.is_initialized());
        assert_eq!(types, collected_types(&model));
        assert_eq!(types.len(), 11, "{types:?}");
    }
}
