//! Loading named tensors into a module.
use alloc::collections::{
    BTreeMap,
    BTreeSet,
};

use burn::{
    store::{
        ApplyError,
        ModuleSnapshot,
        PathFilter,
        burn_pack::Tensor as PackTensor,
    },
    tensor::{
        DType,
        FloatDType,
        Shape,
        TensorData,
    },
};
use hashbrown::HashMap;

use crate::{
    burner::{
        module::{
            Rekey,
            StackPart,
            Target,
            TensorLoadRowSplit,
            module_param_shapes,
        },
        tensor::{
            concat_rows_data,
            reshape_data,
            split_rows_data,
        },
    },
    data::formats::TensorKeySetError,
    errors::{
        BunsenError,
        BunsenErrorCategory,
        BunsenResult,
        ForeignResultExt,
        Multiple,
    },
};

/// What [`apply_named_tensors`] did.
#[derive(Clone, Debug, Default)]
pub struct NamedTensorsApplied {
    /// The module paths loaded.
    pub applied: Vec<String>,

    /// The source names that matched no parameter, or that `rename` dropped.
    pub unused: Vec<String>,
}

/// Loads tensors named as a `PyTorch` state dict (`transformers`', say) into
/// `module`.
///
/// Each name is rewritten by `rename` to the module path it loads into, or
/// dropped when `rename` returns `None` (a buffer the module has no
/// parameter for). The tensors are adapted by
/// [`BunsenPyTorchToBurnAdapter`](super::BunsenPyTorchToBurnAdapter)
/// (burn's `PyTorchToBurnAdapter`'s rules): linear weights transposed,
/// normalization `weight` / `bias` read as
/// `gamma` / `beta`. Enum variants are skipped in paths.
///
/// The module's parameters are read from its structure, so a lazy one is
/// never initialized: a model built to be loaded holds only what is loaded
/// into it, and the uploads go in batches, each finished on the device
/// before the next.
///
/// # Errors
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) when
/// a tensor does not fit its parameter: burn's
/// [`ApplyError`](burn::store::ApplyError) for each, the members of a
/// [`Multiple`](crate::errors::Multiple) when there are several; or when a
/// parameter of the module was not among the tensors, with a
/// [`TensorKeySetError`] naming them.
/// [`Sys`](crate::errors::BunsenErrorCategory::Sys) when the device fails a
/// batch's uploads (out of memory, say).
pub fn apply_named_tensors<M: ModuleSnapshot>(
    module: &mut M,
    tensors: impl IntoIterator<Item = PackTensor>,
    rename: impl Fn(&str) -> Option<String>,
) -> BunsenResult<NamedTensorsApplied> {
    apply_named_tensors_as(module, tensors, rename, None)
}

/// [`apply_named_tensors`], every floating tensor cast to `float_dtype` on
/// the host as it is applied (as burn's `FloatCastAdapter` casts); `None`
/// keeps each tensor's own dtype.
///
/// burn's store loads a floating parameter in the dtype its source
/// declares, so a `bf16` checkpoint applied as it is builds a `bf16` model.
/// A backend without `bf16` (`wgpu`'s WGSL) can neither run that model nor
/// cast it afterwards; casting here never puts a `bf16` tensor on the device.
///
/// Each tensor is read, adapted and cast on the host on
/// [`load_threads`](super::load_threads) threads, then burn's apply uploads
/// it. The tensors are applied in batches of at most [`UPLOAD_BATCH_BYTES`],
/// and after each the module's devices are synchronized and their pools
/// release the pages the batch's uploads left free
/// (`Device::memory_cleanup`). A pooled allocator otherwise keeps every
/// page an upload passed through, and a load would reserve about twice the
/// model's size. The values loaded are the same either way.
///
/// # Errors
/// As [`apply_named_tensors`].
pub fn apply_named_tensors_as<M: ModuleSnapshot>(
    module: &mut M,
    tensors: impl IntoIterator<Item = PackTensor>,
    rename: impl Fn(&str) -> Option<String>,
    float_dtype: Option<DType>,
) -> BunsenResult<NamedTensorsApplied> {
    apply_named_tensors_keeping(module, tensors, rename, float_dtype, keep_no_width)
}

/// [`apply_named_tensors_as`], but a floating tensor whose record path
/// `keep_width` selects, stored wider than `float_dtype`, keeps its stored
/// dtype: a parameter a block reads in f32 (a router's choice bias) that a
/// checkpoint stores in f32 is not rounded to a half load's dtype.
///
/// # Errors
/// As [`apply_named_tensors`].
pub fn apply_named_tensors_keeping<M: ModuleSnapshot>(
    module: &mut M,
    tensors: impl IntoIterator<Item = PackTensor>,
    rename: impl Fn(&str) -> Option<String>,
    float_dtype: Option<DType>,
    keep_width: fn(&str) -> bool,
) -> BunsenResult<NamedTensorsApplied> {
    apply_in_batches(
        module,
        tensors,
        rename,
        float_dtype,
        keep_width,
        UPLOAD_BATCH_BYTES,
    )
}

/// The `keep_width` of a load that keeps no tensor's width: every floating
/// tensor takes the load's dtype.
fn keep_no_width(_path: &str) -> bool {
    false
}

/// An apply's failures as one error, raised at the caller: burn's
/// per-tensor `errors`, each kept whole as a member, or, when there are none,
/// the module's parameters no tensor loaded (`missing`).
///
/// # Errors
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) under
/// "the tensors do not fit the model", with the [`ApplyError`] as the cause
/// (a shape or dtype mismatch worded `{path}: the checkpoint's [24, 48], the
/// module's [48, 24]`): one alone, several as the members of a [`Multiple`];
/// otherwise with a [`TensorKeySetError`] naming the parameters `missing`.
#[track_caller]
pub(crate) fn try_tensors_fit<S: Into<String>>(
    errors: Vec<ApplyError>,
    missing: impl IntoIterator<Item = S>,
) -> BunsenResult<()> {
    let mut members = Vec::with_capacity(errors.len());
    for e in errors {
        // burn's text prints a shape or dtype as its `Debug`
        // (`Shape { dims: [..] }`): said here as the header check says it.
        let message = match &e {
            ApplyError::ShapeMismatch {
                path,
                expected,
                found,
            } => Some(format!(
                "{path}: the checkpoint's {:?}, the module's {:?}",
                found.as_slice(),
                expected.as_slice()
            )),
            ApplyError::DTypeMismatch {
                path,
                expected,
                found,
            } => Some(format!(
                "{path}: the checkpoint's {found:?}, the module's {expected:?}"
            )),
            _ => None,
        };
        let mut error = BunsenError::from_cause(BunsenErrorCategory::Malformed, e);
        if let Some(message) = message {
            error = error.with_message(message);
        }
        members.push((String::new(), error));
    }
    Multiple::collect("the tensors do not fit the model", members)?;
    let missing: Vec<String> = missing.into_iter().map(Into::into).collect();
    if !missing.is_empty() {
        return Err(TensorKeySetError::missing(missing).into());
    }
    Ok(())
}

/// [`apply_named_tensors_keeping`], in batches of at most `batch_bytes`.
fn apply_in_batches<M: ModuleSnapshot>(
    module: &mut M,
    tensors: impl IntoIterator<Item = PackTensor>,
    rename: impl Fn(&str) -> Option<String>,
    float_dtype: Option<DType>,
    keep_width: fn(&str) -> bool,
    batch_bytes: usize,
) -> BunsenResult<NamedTensorsApplied> {
    let mut renamed = Vec::new();
    let mut dropped = Vec::new();
    for mut tensor in tensors {
        match rename(&tensor.name) {
            Some(path) => {
                tensor.name = path;
                renamed.push(tensor);
            }
            None => dropped.push(tensor.name),
        }
    }

    // Read from the module's structure, not burn-store's `collect`, which
    // initializes every lazy parameter: a model built to be loaded would
    // first be allocated whole at its init dtype.
    let params: Vec<(String, Vec<usize>)> = module_param_shapes(module)
        .into_iter()
        .map(|p| (p.path, p.shape))
        .collect();
    let renamed = split_into_chunks(renamed, &params)?;
    let paths: Vec<String> = params.into_iter().map(|(path, _)| path).collect();
    let devices = module.devices();
    let types = super::load_prepare::module_types(module);
    let cast = float_dtype.map(|target| super::load_prepare::FloatCast { target, keep_width });
    let threads = super::load_prepare::load_threads();

    let mut applied = Vec::new();
    let mut unmatched: Option<BTreeSet<String>> = None;
    let mut errors = Vec::new();
    for batch in upload_batches(renamed, batch_bytes) {
        // Read and adapted on threads; burn's apply then only uploads.
        let batch = super::load_prepare::prepare(batch, &types, cast, threads)?;
        let result = module.apply(batch, None, None, true);
        errors.extend(result.errors);
        applied.extend(result.applied);
        // Each tensor is in one batch, which reports it unused if no
        // parameter took it.
        let unused: BTreeSet<String> = result.unused.into_iter().collect();
        unmatched = Some(match unmatched {
            None => unused,
            Some(before) => before.union(&unused).cloned().collect(),
        });
        // The pages a batch's uploads went through are free once its work
        // is done, but the pool keeps them: hand them back before the next
        // batch, so a load peaks near the model's own size rather than
        // twice it.
        // A failed upload is reported here, not at the first read of the
        // parameter it left unwritten.
        for device in &devices {
            device.sync().or_category(
                BunsenErrorCategory::Sys,
                "the device failed to upload a batch of tensors",
            )?;
            device.memory_cleanup();
        }
    }
    let loaded: BTreeSet<&str> = applied.iter().map(String::as_str).collect();
    let missing = paths.iter().filter(|p| !loaded.contains(p.as_str()));
    try_tensors_fit(errors, missing)?;
    let mut unused: Vec<String> = unmatched.unwrap_or_default().into_iter().collect();
    unused.extend(dropped);
    Ok(NamedTensorsApplied { applied, unused })
}

/// `tensors`, each one whose path is a chunked parameter's split by rows
/// into the chunks: a [`TokenTable`] chunked for its device loads from the
/// one tensor a checkpoint stores. Every other tensor passes as it is.
///
/// A path is a chunked parameter's when `params` (the module's paths and
/// shapes) has none at it, but has `{path}.0`, `{path}.1`, ... in order. The
/// tensor is read whole, on the host, and split by the chunks' rows, in its
/// own dtype (the load's cast comes after).
///
/// # Errors
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) when
/// such a tensor cannot be read, or its shape is not the chunks' rows, summed,
/// by their common trailing shape.
///
/// [`TokenTable`]: crate::blocks::transformers::embedding::TokenTable
fn split_into_chunks(
    tensors: Vec<PackTensor>,
    params: &[(String, Vec<usize>)],
) -> BunsenResult<Vec<PackTensor>> {
    let shapes: HashMap<&str, &[usize]> = params
        .iter()
        .map(|(path, shape)| (path.as_str(), shape.as_slice()))
        .collect();
    let mut out = Vec::with_capacity(tensors.len());
    for tensor in tensors {
        let shape: Vec<usize> = tensor.shape.iter().copied().collect();
        let Some(rows) = chunk_rows(&tensor.name, &shape, &shapes)? else {
            out.push(tensor);
            continue;
        };
        out.extend(repack(tensor, |name, data| {
            Ok(split_rows_data(data, &rows)
                .into_iter()
                .enumerate()
                .map(|(i, part)| (format!("{name}.{i}"), part))
                .collect())
        })?);
    }
    Ok(out)
}

/// `tensor` taken to its data, on the host, split by `split` (given the
/// tensor's name) into named parts, each packed again under its name.
///
/// # Errors
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) when
/// the tensor cannot be read; `split`'s error.
fn repack(
    tensor: PackTensor,
    split: impl FnOnce(&str, TensorData) -> BunsenResult<Vec<(String, TensorData)>>,
) -> BunsenResult<Vec<PackTensor>> {
    let name = tensor.name.clone();
    let data = burn::store::bridge::into_data(tensor)
        .or_category_with(BunsenErrorCategory::Malformed, || {
            format!("cannot read {name}")
        })?;
    Ok(split(&name, data)?
        .into_iter()
        .map(|(part, data)| burn::store::bridge::from_data(data, part, None))
        .collect())
}

/// The rows of each chunk a tensor named `name`, of `shape`, splits into:
/// `None` when `name` is no chunked parameter's path in `shapes` (the
/// module's paths and shapes), as [`split_into_chunks`] reads them.
///
/// # Errors
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) when
/// `shape` is not the chunks' rows, summed, by their common trailing shape.
fn chunk_rows(
    name: &str,
    shape: &[usize],
    shapes: &HashMap<&str, &[usize]>,
) -> BunsenResult<Option<Vec<usize>>> {
    if shapes.contains_key(name) {
        return Ok(None);
    }
    let chunks: Vec<&[usize]> = (0..)
        .map_while(|i| shapes.get(format!("{name}.{i}").as_str()).copied())
        .collect();
    if chunks.is_empty() {
        return Ok(None);
    }
    let rows: Vec<usize> = chunks
        .iter()
        .map(|c| c.first().copied().unwrap_or(0))
        .collect();
    let fits = !shape.is_empty()
        && rows.iter().sum::<usize>() == shape[0]
        && chunks
            .iter()
            .all(|c| c.len() == shape.len() && c[1..] == shape[1..]);
    if !fits {
        return Err(BunsenError::malformed(format!(
            "{name} {shape:?} does not split into its {} chunks {chunks:?}",
            chunks.len()
        )));
    }
    Ok(Some(rows))
}

/// The most bytes of source tensors one batch of a load uploads before the
/// device's pool is handed back its free pages.
///
/// Each batch ends in a device sync and a cleanup, ~0.25 s on CUDA whatever
/// the batch's size: Qwen3-4B's 8 GB in 512 MB batches spent 4 s there, in
/// 2 GB batches 0.8 s. A batch's bytes are held twice at its peak, read on
/// the host and uploaded.
pub const UPLOAD_BATCH_BYTES: usize = 2 << 30;

/// `tensors` in order, cut into batches of at most `cap` bytes (a tensor
/// larger than that is a batch of its own).
fn upload_batches(
    tensors: Vec<PackTensor>,
    cap: usize,
) -> Vec<Vec<PackTensor>> {
    let mut batches = vec![Vec::new()];
    let mut bytes = 0;
    for tensor in tensors {
        let size = tensor.shape.iter().product::<usize>() * tensor.dtype.size();
        if bytes > 0 && bytes + size > cap {
            batches.push(Vec::new());
            bytes = 0;
        }
        bytes += size;
        batches.last_mut().expect("a batch").push(tensor);
    }
    batches
}

impl Rekey {
    /// [`apply_named_tensors`] under this map: each tensor loads where the
    /// map sends it, and its data first changes as the map says
    /// ([`Rekey::transform`]), on the host, before the store's adapter.
    ///
    /// Every tensor stays as lazy as its source until it is applied: a
    /// transformed one is changed, and a stacked one joined, as its data is
    /// drawn.
    ///
    /// The map is planned over every name first, seeing the module's own paths
    /// ([`Rekey::plan_for`]), and a plan that cannot load as written is refused
    /// before any tensor is read.
    ///
    /// # Errors
    /// As [`apply_named_tensors`];
    /// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) too
    /// as [`RekeyPlan::check`](crate::burner::module::RekeyPlan::check) refuses
    /// the plan, or when a transformed tensor's bytes cannot be read.
    pub fn apply_to<M: ModuleSnapshot>(
        &self,
        module: &mut M,
        tensors: impl IntoIterator<Item = PackTensor>,
    ) -> BunsenResult<NamedTensorsApplied> {
        self.apply_as(module, tensors, None)
    }
}

/// The float dtype most of `tensors`' float elements are stored in: what a
/// checkpoint's floats are, for a hook to resolve its
/// [`LoadPolicy`](crate::data::formats::LoadPolicy) against; `None`
/// for a checkpoint with no float tensor.
pub fn stored_float_dtype(tensors: &[PackTensor]) -> Option<FloatDType> {
    let mut counts: Vec<(DType, usize)> = Vec::new();
    for tensor in tensors {
        if !tensor.dtype.is_float() {
            continue;
        }
        let n = tensor.shape.iter().product::<usize>();
        match counts.iter_mut().find(|(d, _)| *d == tensor.dtype) {
            Some((_, count)) => *count += n,
            None => counts.push((tensor.dtype, n)),
        }
    }
    counts
        .into_iter()
        .max_by_key(|(_, n)| *n)
        .map(|(dtype, _)| FloatDType::from(dtype))
}

/// A tensor of ones for each parameter of `module` that `select` picks,
/// named by its record path: the scales of norms a checkpoint stores none
/// for, because upstream's norm has no learned scale (a weightless RMS norm,
/// `F.rms_norm` without a weight). A unit scale is that norm exactly, in any
/// dtype.
///
/// `select` sees each parameter's record path and the types of the modules
/// it sits in (`Struct:Model.Enum:BunsenNormalization.…`). The tensors are
/// named by record path, so the load's map must pass those names through as
/// they are (an [`exact`](Rekey::exact) rule for each, ahead of the model's
/// canonical map).
pub fn unit_scale_tensors<M: ModuleSnapshot>(
    module: &M,
    select: fn(&str, &str) -> bool,
) -> Vec<PackTensor> {
    module
        .collect(Some(PathFilter::new().with_predicate(select)), None, true)
        .into_iter()
        .map(|t| {
            let n: usize = t.shape.iter().product();
            burn::store::bridge::from_data(
                TensorData::new(vec![1.0f32; n], t.shape.clone()),
                t.name.clone(),
                None,
            )
        })
        .collect()
}

/// `tensors` with each one a [`TensorLoadRowSplit`] takes split into its parts,
/// in place, in the checkpoint's names: the pass before a [`Rekey`] for a
/// checkpoint that fuses what a module holds apart (a packed `qkv`
/// projection, a gated MLP's two projections). The first split whose suffix
/// a name ends in takes it; every other tensor passes as it is.
///
/// # Errors
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) when
/// a tensor cannot be read, or its rows do not split as its split says.
pub fn split_rows(
    tensors: impl IntoIterator<Item = PackTensor>,
    splits: &[TensorLoadRowSplit],
) -> BunsenResult<Vec<PackTensor>> {
    let mut out = Vec::new();
    for tensor in tensors {
        let Some(split) = splits.iter().find(|s| tensor.name.ends_with(s.suffix())) else {
            out.push(tensor);
            continue;
        };
        out.extend(repack(tensor, |name, data| {
            split
                .split(name, data)
                .expect("the split's suffix matched")
                .map_err(BunsenError::malformed)
        })?);
    }
    Ok(out)
}

impl Rekey {
    /// Loads tensors under their checkpoint's names into `module`:
    /// [`Rekey::apply_as`] under this map, every floating tensor cast to
    /// `dtype` (a load policy's resolution), or, when `None`, to the dtype
    /// `module` was built in
    /// ([`module_float_dtype`](crate::burner::module::module_float_dtype),
    /// which leaves a freshly built module's lazy parameters uninitialized).
    /// What a kit's `transformers` loader is.
    ///
    /// # Errors
    /// As [`Rekey::apply_to`].
    pub fn load<M: ModuleSnapshot>(
        &self,
        module: &mut M,
        tensors: impl IntoIterator<Item = PackTensor>,
        dtype: Option<FloatDType>,
    ) -> BunsenResult<NamedTensorsApplied> {
        self.load_keeping(module, tensors, dtype, keep_no_width)
    }

    /// [`Rekey::load`], but a floating tensor whose record path
    /// `keep_width` selects, stored wider than the load's dtype, keeps its
    /// stored dtype ([`apply_named_tensors_keeping`]).
    ///
    /// # Errors
    /// As [`Rekey::apply_to`].
    pub fn load_keeping<M: ModuleSnapshot>(
        &self,
        module: &mut M,
        tensors: impl IntoIterator<Item = PackTensor>,
        dtype: Option<FloatDType>,
        keep_width: fn(&str) -> bool,
    ) -> BunsenResult<NamedTensorsApplied> {
        let dtype = dtype.or_else(|| crate::burner::module::module_float_dtype(module));
        self.apply_keeping(module, tensors, dtype.map(DType::from), keep_width)
    }
}

impl Rekey {
    /// [`Rekey::apply_to`], every floating tensor cast to `float_dtype`
    /// as [`apply_named_tensors_as`] casts it.
    ///
    /// # Errors
    /// As [`Rekey::apply_to`].
    pub fn apply_as<M: ModuleSnapshot>(
        &self,
        module: &mut M,
        tensors: impl IntoIterator<Item = PackTensor>,
        float_dtype: Option<DType>,
    ) -> BunsenResult<NamedTensorsApplied> {
        self.apply_keeping(module, tensors, float_dtype, keep_no_width)
    }

    /// [`Rekey::apply_as`], keeping the width of the tensors `keep_width`
    /// selects ([`apply_named_tensors_keeping`]).
    fn apply_keeping<M: ModuleSnapshot>(
        &self,
        module: &mut M,
        tensors: impl IntoIterator<Item = PackTensor>,
        float_dtype: Option<DType>,
        keep_width: fn(&str) -> bool,
    ) -> BunsenResult<NamedTensorsApplied> {
        let module_paths = module_param_shapes(module)
            .into_iter()
            .map(|p| p.path)
            .collect();
        let placed = self.place(&module_paths, tensors)?;
        let mut applied = apply_named_tensors_keeping(
            module,
            placed.tensors,
            |name| Some(name.to_string()),
            float_dtype,
            keep_width,
        )?;
        applied.unused.extend(placed.dropped);
        Ok(applied)
    }

    /// `tensors` where this map sends them, none of them read: each named by
    /// its module path and changed as the map says, deferred
    /// ([`TensorLoadTransform::defer`](crate::burner::module::TensorLoadTransform::defer)),
    /// a [`Rekey::stack`]'s parts joined into one deferred tensor; with the
    /// names the map drops. The map is planned over every name first, seeing
    /// the module's own paths, `module_paths`, and a plan that cannot load as
    /// written is refused.
    ///
    /// # Errors
    /// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) as
    /// [`RekeyPlan::check`](crate::burner::module::RekeyPlan::check) refuses
    /// the plan, or as a stack's parts do not join.
    fn place(
        &self,
        module_paths: &BTreeSet<String>,
        tensors: impl IntoIterator<Item = PackTensor>,
    ) -> BunsenResult<Placed> {
        let tensors: Vec<PackTensor> = tensors.into_iter().collect();
        let plan = self.plan_for(tensors.iter().map(|t| t.name.as_str()), module_paths);
        plan.check()?;
        let mut placed = Vec::new();
        let mut dropped = Vec::new();
        let mut stacked: BTreeMap<String, Vec<StackedPart>> = BTreeMap::new();
        for (mut tensor, (_, target)) in tensors.into_iter().zip(plan.targets) {
            match target {
                None => dropped.push(tensor.name),
                Some(Target {
                    path,
                    transform,
                    part: Some(part),
                    ..
                }) => {
                    let name = tensor.name.clone();
                    let tensor = match transform {
                        Some(f) => f.defer(tensor, name),
                        None => tensor,
                    };
                    stacked
                        .entry(path)
                        .or_default()
                        .push(StackedPart { part, tensor });
                }
                Some(Target {
                    path,
                    transform: Some(f),
                    ..
                }) => placed.push(f.defer(tensor, path)),
                Some(Target { path, .. }) => {
                    tensor.name = path;
                    placed.push(tensor);
                }
            }
        }
        for (path, parts) in stacked {
            placed.push(join_stacked(path, parts)?);
        }
        Ok(Placed {
            tensors: placed,
            dropped,
        })
    }
}

impl Rekey {
    /// What [`Rekey::load`] would do with tensors of these names, dtypes and
    /// shapes, none of them read: a checkpoint checked against `module` from
    /// its header alone ([`header_tensors`]), and the module's parameters
    /// left as they are (a freshly built module's lazy ones never
    /// allocated).
    ///
    /// Each tensor is placed as a load places it (the map's plan checked, its
    /// transforms' declared dtypes and shapes, a stack's parts joined), then
    /// adapted as the load's adapter would (a linear weight transposed, a
    /// norm's `weight` read as `gamma`) and split into a chunked parameter's
    /// chunks; its shape must be the parameter's. A data type is not checked:
    /// a load casts floats to the module's.
    ///
    /// # Errors
    /// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) as
    /// [`Rekey::load`] refuses the tensors: a refused plan, a tensor whose
    /// shape is not its parameter's (burn's
    /// [`ApplyError::ShapeMismatch`](burn::store::ApplyError::ShapeMismatch),
    /// as the load reports it), a parameter no tensor loads (a
    /// [`TensorKeySetError`]).
    pub fn check_load<M: burn::module::Module>(
        &self,
        module: &M,
        tensors: impl IntoIterator<Item = PackTensor>,
    ) -> BunsenResult<NamedTensorsApplied> {
        let params = module_param_shapes(module);
        let module_paths = params.iter().map(|p| p.path.clone()).collect();
        let placed = self.place(&module_paths, tensors)?;
        let shapes: HashMap<&str, &[usize]> = params
            .iter()
            .map(|p| (p.path.as_str(), p.shape.as_slice()))
            .collect();
        let types: BTreeMap<String, String> = params
            .iter()
            .filter_map(|p| Some((p.path.clone(), p.module_type.clone()?)))
            .collect();
        let mut applied = Vec::new();
        let mut unused = Vec::new();
        let mut errors = Vec::new();
        for tensor in placed.tensors {
            let shape: Vec<usize> = tensor.shape.iter().copied().collect();
            let parts: Vec<(String, Vec<usize>)> = match chunk_rows(&tensor.name, &shape, &shapes)?
            {
                Some(rows) => rows
                    .into_iter()
                    .enumerate()
                    .map(|(i, r)| {
                        let mut part = shape.clone();
                        part[0] = r;
                        (format!("{}.{i}", tensor.name), part)
                    })
                    .collect(),
                None => vec![(tensor.name.clone(), shape)],
            };
            for (name, mut shape) in parts {
                let (transpose, name) =
                    super::load_prepare::adapted(&name, shape.len(), tensor.dtype, &types);
                if transpose {
                    shape.reverse();
                }
                match shapes.get(name.as_str()) {
                    None => unused.push(name),
                    Some(want) if **want == shape[..] => applied.push(name),
                    Some(want) => errors.push(ApplyError::ShapeMismatch {
                        path: name,
                        expected: Shape::from(want.to_vec()),
                        found: Shape::from(shape),
                    }),
                }
            }
        }
        let loaded: BTreeSet<&str> = applied.iter().map(String::as_str).collect();
        let missing = params
            .iter()
            .map(|p| p.path.as_str())
            .filter(|p| !loaded.contains(p));
        try_tensors_fit(errors, missing)?;
        unused.extend(placed.dropped);
        Ok(NamedTensorsApplied { applied, unused })
    }
}

/// Tensors of these names, dtypes and shapes with no data: what
/// [`Rekey::check_load`] checks a checkpoint's header by. Drawing one's data
/// is an error.
pub fn header_tensors(
    entries: impl IntoIterator<Item = (String, DType, Vec<usize>)>
) -> Vec<PackTensor> {
    entries
        .into_iter()
        .map(|(name, dtype, shape)| {
            let what = name.clone();
            burn::store::bridge::deferred(name, dtype, Shape::from(shape), None, move || {
                Err(burn::store::burn_pack::Error::ValidationError(format!(
                    "{what}: a header's tensor has no data"
                )))
            })
        })
        .collect()
}

/// What [`Rekey::place`] makes of a checkpoint's tensors.
struct Placed {
    /// The tensors that load, named by their module paths, none read.
    tensors: Vec<PackTensor>,
    /// The names the map drops.
    dropped: Vec<String>,
}

/// One of the tensors a [`Rekey::stack`] joins, already changed as its
/// target says (deferred), with where it sits.
struct StackedPart {
    part: StackPart,
    tensor: PackTensor,
}

/// `parts`, all of the stacked `path` ([`Rekey::stack`]), as one deferred
/// tensor: entry by entry along a new first axis, each entry's parts joined
/// along their first axis in slot order. The parts are read, changed by
/// their transforms and joined only when the tensor's data is drawn.
///
/// # Errors
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) when
/// the parts differ in dtype, an entry's parts differ in their further axes,
/// or the entries differ in shape.
fn join_stacked(
    path: String,
    mut parts: Vec<StackedPart>,
) -> BunsenResult<PackTensor> {
    parts.sort_by_key(|p| p.part);
    let first = &parts[0].tensor;
    let dtype = first.dtype;
    let slots = parts[0].part.slots;
    let stacked = parts[0].part.stacked;
    let entries = parts.len() / slots;
    // The first entry's shape, `[rows, ..rest]`, every entry's.
    let entry: Vec<&PackTensor> = parts[..slots].iter().map(|p| &p.tensor).collect();
    let rest = &entry[0].shape[1..];
    let rows: usize = entry.iter().map(|t| t.shape[0]).sum();
    let refuse = |why: String| {
        Err(BunsenError::malformed(format!(
            "{path} stacks {entries} entries of {slots} parts: {why}"
        )))
    };
    for (i, p) in parts.iter().enumerate() {
        let (shape, model) = (&p.tensor.shape, &entry[i % slots].shape);
        if p.tensor.dtype != dtype {
            return refuse(format!(
                "{} is {:?}, not {dtype:?}",
                p.tensor.name, p.tensor.dtype
            ));
        }
        if shape[..] != model[..] || &shape[1..] != rest {
            return refuse(format!(
                "{} is {:?}, not {:?}",
                p.tensor.name,
                shape.as_slice(),
                model.as_slice()
            ));
        }
    }
    let mut shape = if stacked {
        vec![entries, rows]
    } else {
        vec![rows]
    };
    shape.extend_from_slice(rest);
    let declared = shape.clone();
    let parts: Vec<PackTensor> = parts.into_iter().map(|p| p.tensor).collect();
    Ok(burn::store::bridge::deferred(
        path,
        dtype,
        Shape::from(shape),
        None,
        move || {
            let mut joined = Vec::with_capacity(entries);
            for entry in parts.chunks(slots) {
                let mut datas = Vec::with_capacity(slots);
                for tensor in entry {
                    datas.push(burn::store::bridge::to_data(tensor)?);
                }
                joined.push(concat_rows_data(datas));
            }
            Ok(reshape_data(concat_rows_data(joined), declared.clone()))
        },
    ))
}

#[cfg(test)]
mod tests {
    use burn::{
        module::Module,
        nn::{
            Linear,
            LinearConfig,
        },
        prelude::*,
        store::bridge,
    };
    use googletest::matcher::Matcher;
    use serial_test::serial;

    use super::*;
    use crate::{
        errors::testing::{
            ErrorMatcher,
            predicate,
        },
        support::testing::{
            cpu_device,
            tensor_to_vec_as,
        },
    };

    #[derive(Module, Debug)]
    struct Two {
        a: Linear,
        b: Linear,
    }

    fn two(device: &Device) -> Two {
        Two {
            a: LinearConfig::new(3, 2).init(device),
            b: LinearConfig::new(2, 4).init(device),
        }
    }

    /// `[rows, cols]` of `value`, named as a `PyTorch` state dict names it.
    fn tensor(
        name: &str,
        rows: usize,
        cols: usize,
        value: f32,
    ) -> PackTensor {
        let data = TensorData::new(vec![value; rows * cols], [rows, cols]);
        bridge::from_data(data, name.to_string(), None)
    }

    fn bias(
        name: &str,
        n: usize,
        value: f32,
    ) -> PackTensor {
        bridge::from_data(TensorData::new(vec![value; n], [n]), name.to_string(), None)
    }

    /// burn's refusal of the tensor `path`, whose shape `found` is not the
    /// parameter's, `expected`.
    fn shape_mismatch(
        path: &'static str,
        expected: &'static [usize],
        found: &'static [usize],
    ) -> impl for<'a> Matcher<&'a ApplyError> {
        predicate(
            format!("{path}'s shape {found:?}, not {expected:?}"),
            move |e: &ApplyError| {
                matches!(
                    e,
                    ApplyError::ShapeMismatch { path: p, expected: want, found: got }
                        if p == path && want.as_slice() == expected && got.as_slice() == found
                )
            },
        )
    }

    /// The parameters `paths`, and no others, lacking; no tensor unexpected.
    fn missing(paths: &'static [&'static str]) -> impl for<'a> Matcher<&'a TensorKeySetError> {
        predicate(
            format!("the parameters {paths:?} missing"),
            move |e: &TensorKeySetError| e.missing == paths && e.unexpected.is_empty(),
        )
    }

    /// A load keeps burn's refusal of each tensor that does not fit as a
    /// typed cause: one alone under the load's summary, several as the
    /// members of a `Multiple`, each findable.
    #[test]
    #[serial]
    fn test_misfit_tensors_are_typed() {
        let device = cpu_device();
        let load = |tensors: Vec<PackTensor>| {
            apply_named_tensors(&mut two(&device), tensors, |n| Some(n.to_string()))
        };

        ErrorMatcher::malformed()
            .frame_contains("the tensors do not fit the model")
            .message_eq("a.weight: the checkpoint's [3, 4], the module's [3, 2]")
            .cause(shape_mismatch("a.weight", &[3, 2], &[3, 4]))
            .assert_err(&load(vec![
                tensor("a.weight", 4, 3, 1.0),
                bias("a.bias", 2, 2.0),
                tensor("b.weight", 4, 2, 3.0),
                bias("b.bias", 4, 4.0),
            ]));

        ErrorMatcher::malformed()
            .message_eq("the tensors do not fit the model")
            .any_member(ErrorMatcher::malformed().cause(shape_mismatch(
                "a.weight",
                &[3, 2],
                &[3, 4],
            )))
            .any_member(
                ErrorMatcher::malformed()
                    .message_eq("b.bias: the checkpoint's [5], the module's [4]")
                    .cause(shape_mismatch("b.bias", &[4], &[5])),
            )
            .report_contains("| error[Malformed/Resource]: b.bias: the checkpoint's [5]")
            .assert_err(&load(vec![
                tensor("a.weight", 4, 3, 1.0),
                bias("a.bias", 2, 2.0),
                tensor("b.weight", 4, 2, 3.0),
                bias("b.bias", 5, 4.0),
            ]));
    }

    /// A `[E, rows, cols]` parameter: an expert stack's, as tests load it.
    #[derive(Module, Debug)]
    struct Packed {
        w: burn::module::Param<Tensor<3>>,
    }

    /// Per-expert tensors a [`Rekey::stack`] joins load one packed
    /// parameter: entry by entry, each entry's parts in slot order, read only
    /// as they are applied. A part of another shape or dtype, or an entry
    /// missing a part, is refused.
    #[test]
    #[serial]
    fn test_stacked_load() {
        let device = cpu_device();
        let rekey = Rekey::drop_rest().stack("experts.", "w", &["gate.weight", "up.weight"]);
        let part = |e: usize, part: &str, rows: usize, cols: usize| {
            let value = (10 * e) as f32 + if part == "gate" { 0.0 } else { 1.0 };
            tensor(&format!("experts.{e}.{part}.weight"), rows, cols, value)
        };
        let parts = |up_cols: usize| -> Vec<PackTensor> {
            (0..3)
                .flat_map(|e| {
                    [
                        part(e, "up", 1, if e == 2 { up_cols } else { 3 }),
                        part(e, "gate", 2, 3),
                    ]
                })
                .collect()
        };
        let packed = || Packed {
            w: burn::module::Param::from_tensor(Tensor::zeros([3, 3, 3], &device)),
        };

        let mut module = packed();
        let applied = rekey.load(&mut module, parts(3), None).unwrap();
        assert_eq!(applied.applied, ["w"]);
        let rows: Vec<f32> = tensor_to_vec_as(&module.w.val().slice(burn::tensor::s![.., .., 0]));
        assert_eq!(rows, [0.0, 0.0, 1.0, 10.0, 10.0, 11.0, 20.0, 20.0, 21.0]);

        ErrorMatcher::malformed()
            .message_contains("experts.2.up.weight is [1, 4], not [1, 3]")
            .assert_err(&rekey.load(&mut packed(), parts(4), None));
        let mut wide = parts(3);
        let last = wide.pop().unwrap();
        let data = bridge::into_data(last).unwrap().convert::<f64>();
        wide.push(bridge::from_data(
            data,
            "experts.2.gate.weight".into(),
            None,
        ));
        ErrorMatcher::malformed()
            .message_contains("is F64")
            .assert_err(&rekey.load(&mut packed(), wide, None));
        let missing: Vec<PackTensor> = parts(3)
            .into_iter()
            .filter(|t| t.name != "experts.1.up.weight")
            .collect();
        ErrorMatcher::malformed()
            .message_contains("missing an entry or a part")
            .assert_err(&rekey.load(&mut packed(), missing, None));
    }

    /// A checkpoint's header alone, checked against a module: what a load
    /// would apply, nothing read and no parameter initialized; a transform's
    /// declared shape, a linear weight's transpose and a stack's join are
    /// the load's. A tensor of another shape, and a parameter no tensor
    /// loads, are refused as the load refuses them.
    #[test]
    #[serial]
    fn test_check_load() {
        let device = cpu_device();
        let module = two(&device);
        let header = |b_rows: usize| {
            header_tensors([
                ("a.weight".to_string(), DType::BF16, vec![2, 3]),
                ("a.bias".to_string(), DType::BF16, vec![2]),
                ("b.weight".to_string(), DType::BF16, vec![b_rows, 2]),
                ("b.bias".to_string(), DType::BF16, vec![1, 4, 1]),
                ("extra".to_string(), DType::F32, vec![1]),
            ])
        };
        let rekey = Rekey::keep_rest().transform(
            "b.bias",
            crate::burner::module::TensorLoadTransform::reshape([4]),
        );

        let mut checked = rekey.check_load(&module, header(4)).unwrap();
        checked.applied.sort();
        assert_eq!(
            checked.applied,
            ["a.bias", "a.weight", "b.bias", "b.weight"]
        );
        assert_eq!(checked.unused, ["extra"]);
        assert!(!module.a.weight.is_initialized());

        ErrorMatcher::malformed()
            .frame_contains("the tensors do not fit the model")
            .message_eq("b.weight: the checkpoint's [2, 5], the module's [2, 4]")
            .cause(shape_mismatch("b.weight", &[2, 4], &[2, 5]))
            .assert_err(&rekey.check_load(&module, header(5)));
        let without_a_bias: Vec<PackTensor> = header(4)
            .into_iter()
            .filter(|t| t.name != "a.bias")
            .collect();
        ErrorMatcher::malformed()
            .message_contains("lack 1 of the model's parameters: a.bias")
            .cause(missing(&["a.bias"]))
            .assert_err(&rekey.check_load(&module, without_a_bias));

        let stack = Rekey::drop_rest().stack("experts.", "w", &["gate.weight", "up.weight"]);
        let packed = Packed {
            w: burn::module::Param::from_tensor(Tensor::zeros([3, 3, 3], &device)),
        };
        let parts = |cols: usize| {
            header_tensors((0..3).flat_map(|e| {
                [
                    (
                        format!("experts.{e}.gate.weight"),
                        DType::F32,
                        vec![2, cols],
                    ),
                    (format!("experts.{e}.up.weight"), DType::F32, vec![1, cols]),
                ]
            }))
        };
        assert_eq!(stack.check_load(&packed, parts(3)).unwrap().applied, ["w"]);
        ErrorMatcher::malformed()
            .cause(shape_mismatch("w", &[3, 3, 3], &[3, 3, 4]))
            .assert_err(&stack.check_load(&packed, parts(4)));
    }

    /// A linear and a depthwise conv whose parts a checkpoint stores apart
    /// ([`Rekey::join`]): the parts join along their first axis in the
    /// checkpoint's layout, then the linear's weight is transposed as any
    /// `PyTorch` linear's is.
    #[derive(Module, Debug)]
    struct Fused {
        in_proj: Linear,
        conv: burn::module::Param<Tensor<3>>,
    }

    #[test]
    #[serial]
    fn test_joined_load() {
        let device = cpu_device();
        let rekey = Rekey::drop_rest()
            .join(
                "in_proj.weight",
                &["q_proj.weight", "k_proj.weight", "v_proj.weight"],
            )
            .join("conv", &["q_conv.weight", "k_conv.weight", "v_conv.weight"]);
        let ramp = |name: &str, shape: &[usize], base: f32| {
            let n: usize = shape.iter().product();
            let data: Vec<f32> = (0..n).map(|i| base + i as f32).collect();
            bridge::from_data(TensorData::new(data, shape.to_vec()), name.into(), None)
        };
        // q and k have 2 rows each, v 4: parts of unequal length.
        let tensors = vec![
            ramp("v_proj.weight", &[4, 3], 200.0),
            ramp("q_proj.weight", &[2, 3], 0.0),
            ramp("k_proj.weight", &[2, 3], 100.0),
            ramp("q_conv.weight", &[2, 1, 4], 0.0),
            ramp("k_conv.weight", &[2, 1, 4], 100.0),
            ramp("v_conv.weight", &[4, 1, 4], 200.0),
        ];
        let mut module = Fused {
            in_proj: LinearConfig::new(3, 8).with_bias(false).init(&device),
            conv: burn::module::Param::from_tensor(Tensor::zeros([8, 1, 4], &device)),
        };
        let applied = rekey.load(&mut module, tensors, None).unwrap();
        assert_eq!(applied.applied.len(), 2, "{applied:?}");

        let rows = |shape: [usize; 2], base: f32| {
            Tensor::<2>::from_floats(
                TensorData::new(
                    (0..shape[0] * shape[1])
                        .map(|i| base + i as f32)
                        .collect::<Vec<_>>(),
                    shape,
                ),
                &device,
            )
        };
        let fused = Tensor::cat(
            vec![rows([2, 3], 0.0), rows([2, 3], 100.0), rows([4, 3], 200.0)],
            0,
        );
        module
            .in_proj
            .weight
            .val()
            .into_data()
            .assert_eq(&fused.transpose().into_data(), true);
        let conv: Vec<f32> = tensor_to_vec_as(&module.conv.val().slice(burn::tensor::s![.., 0, 0]));
        assert_eq!(conv, [0.0, 4.0, 100.0, 104.0, 200.0, 204.0, 208.0, 212.0]);

        let missing = vec![
            ramp("q_proj.weight", &[2, 3], 0.0),
            ramp("v_proj.weight", &[4, 3], 200.0),
        ];
        ErrorMatcher::malformed()
            .message_contains("missing an entry or a part")
            .assert_err(
                &Rekey::drop_rest()
                    .join(
                        "in_proj.weight",
                        &["q_proj.weight", "k_proj.weight", "v_proj.weight"],
                    )
                    .load(&mut module, missing, None),
            );
    }

    /// Tensors are batched in order up to the byte budget; a tensor over the
    /// budget goes alone, and a large budget takes them all at once.
    #[test]
    fn test_upload_batches() {
        let sizes = |batches: Vec<Vec<PackTensor>>| -> Vec<usize> {
            batches.iter().map(Vec::len).collect()
        };
        let tensors = || {
            vec![
                tensor("x", 2, 2, 0.0),
                tensor("y", 2, 2, 0.0),
                tensor("z", 8, 8, 0.0),
                tensor("w", 1, 1, 0.0),
            ]
        };
        // 16, 16, 256 and 4 bytes.
        assert_eq!(sizes(upload_batches(tensors(), 32)), [2, 1, 1]);
        assert_eq!(sizes(upload_batches(tensors(), 1)), [1, 1, 1, 1]);
        assert_eq!(sizes(upload_batches(tensors(), 1 << 20)), [4]);
    }

    /// Applied in one-tensor batches, a load is the one-batch load: every
    /// parameter, the unmatched tensors once, a missing parameter refused.
    #[test]
    #[serial]
    fn test_batches_load_alike() {
        let device = cpu_device();
        let tensors = || {
            vec![
                tensor("a.weight", 2, 3, 1.0),
                bias("a.bias", 2, 2.0),
                tensor("b.weight", 4, 2, 3.0),
                bias("b.bias", 4, 4.0),
                bias("extra", 1, 5.0),
            ]
        };
        let mut whole = two(&device);
        let one = apply_in_batches(
            &mut whole,
            tensors(),
            |n| Some(n.to_string()),
            None,
            keep_no_width,
            1 << 20,
        )
        .unwrap();
        let mut batched = two(&device);
        let many = apply_in_batches(
            &mut batched,
            tensors(),
            |n| Some(n.to_string()),
            None,
            keep_no_width,
            1,
        )
        .unwrap();
        assert_eq!(one.unused, ["extra"]);
        assert_eq!(many.unused, ["extra"]);
        let sorted = |mut v: Vec<String>| {
            v.sort();
            v
        };
        assert_eq!(sorted(one.applied), sorted(many.applied.clone()));
        assert_eq!(many.applied.len(), 4);
        batched
            .b
            .weight
            .val()
            .to_data()
            .assert_eq(&whole.b.weight.val().to_data(), true);

        let partial = tensors().into_iter().filter(|t| t.name != "b.bias");
        ErrorMatcher::malformed()
            .message_contains("lack 1")
            .cause(missing(&["b.bias"]))
            .assert_err(&apply_in_batches(
                &mut two(&device),
                partial,
                |n| Some(n.to_string()),
                None,
                keep_no_width,
                1,
            ));
    }

    /// A load lists the module's parameters without initializing them: a
    /// load that fails for lack of `b`'s tensors leaves `b`, built lazily,
    /// unallocated, and `a` holds what was loaded.
    #[test]
    #[serial]
    fn test_a_load_initializes_no_lazy_parameter() {
        let device = cpu_device();
        let mut model = two(&device);
        assert!(!model.a.weight.is_initialized() && !model.b.weight.is_initialized());
        ErrorMatcher::malformed()
            .message_contains("lack 2")
            .assert_err(&apply_named_tensors(
                &mut model,
                vec![tensor("a.weight", 2, 3, 1.0), bias("a.bias", 2, 2.0)],
                |n| Some(n.to_string()),
            ));
        assert!(!model.b.weight.is_initialized());
        assert!(!model.b.bias.as_ref().unwrap().is_initialized());
        let loaded: Vec<f32> = tensor_to_vec_as(&model.a.weight.val());
        assert_eq!(loaded, vec![1.0; 6]);
    }

    /// Under a half load, a tensor `keep_width` selects and stored wider
    /// keeps its stored dtype; the rest take the load's.
    #[test]
    fn test_keep_width() {
        #[derive(Module, Debug)]
        struct Held {
            plain: burn::module::Param<Tensor<1>>,
            bias: burn::module::Param<Tensor<1>>,
        }

        let device = cpu_device();
        let half = [DType::F16, DType::BF16]
            .into_iter()
            .find(|d| device.supports_dtype(*d));
        let Some(half) = half else {
            return;
        };
        let held = || Held {
            plain: burn::module::Param::from_tensor(Tensor::zeros([3], &device)),
            bias: burn::module::Param::from_tensor(Tensor::zeros([3], &device)),
        };
        let tensors = || [bias("plain", 3, 0.5), bias("bias", 3, 0.25)];

        let mut kept = held();
        apply_named_tensors_keeping(
            &mut kept,
            tensors(),
            |name| Some(name.to_string()),
            Some(half),
            |path| path == "bias",
        )
        .unwrap();
        assert_eq!(kept.plain.val().dtype(), half);
        assert_eq!(kept.bias.val().dtype(), DType::F32, "stored f32, kept");

        let mut cast = held();
        apply_named_tensors_as(
            &mut cast,
            tensors(),
            |name| Some(name.to_string()),
            Some(half),
        )
        .unwrap();
        assert_eq!(cast.bias.val().dtype(), half);
    }

    #[derive(Module, Debug)]
    struct Qkv {
        q: Linear,
        k: Linear,
        v: Linear,
    }

    /// A fused `qkv` weight and bias, split by rows, load into three
    /// projections, each its run of rows; a tensor no split takes passes as
    /// it is.
    #[test]
    #[serial]
    fn test_split_rows_loads_the_parts() {
        let device = cpu_device();
        let fused: Vec<f32> = (0..24).map(|v| v as f32).collect();
        let tensors = vec![
            bridge::from_data(
                TensorData::new(fused.clone(), [6, 4]),
                "attn.qkv.weight".to_string(),
                None,
            ),
            bridge::from_data(
                TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [6]),
                "attn.qkv.bias".to_string(),
                None,
            ),
            bias("attn.other", 2, 9.0),
        ];
        let splits = [
            TensorLoadRowSplit::equal(".qkv.weight", [".q.weight", ".k.weight", ".v.weight"]),
            TensorLoadRowSplit::equal(".qkv.bias", [".q.bias", ".k.bias", ".v.bias"]),
        ];
        let split = split_rows(tensors, &splits).unwrap();
        let names: Vec<&str> = split.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "attn.q.weight",
                "attn.k.weight",
                "attn.v.weight",
                "attn.q.bias",
                "attn.k.bias",
                "attn.v.bias",
                "attn.other",
            ]
        );

        let mut module = Qkv {
            q: LinearConfig::new(4, 2).init(&device),
            k: LinearConfig::new(4, 2).init(&device),
            v: LinearConfig::new(4, 2).init(&device),
        };
        let applied = Rekey::keep_rest()
            .rename("attn.", "")
            .load(&mut module, split, None)
            .unwrap();
        assert_eq!(applied.unused, ["other"]);
        // The `PyTorch` layout's `[out, in]` rows, as burn's `[in, out]`.
        let rows = Tensor::<2>::from_floats(TensorData::new(fused, [6, 4]), &device);
        for (linear, (range, b)) in [&module.q, &module.k, &module.v].into_iter().zip([
            (0..2, [1.0f32, 2.0]),
            (2..4, [3.0, 4.0]),
            (4..6, [5.0, 6.0]),
        ]) {
            linear
                .weight
                .val()
                .into_data()
                .assert_eq(&rows.clone().slice(range).transpose().into_data(), true);
            linear
                .bias
                .as_ref()
                .unwrap()
                .val()
                .into_data()
                .assert_eq(&TensorData::from(b), true);
        }
    }

    /// A tensor whose rows do not split as its split says is refused, by
    /// name.
    #[test]
    fn test_split_rows_refuses_a_bad_split() {
        let splits = [TensorLoadRowSplit::equal(
            ".qkv.weight",
            [".q.weight", ".k.weight", ".v.weight"],
        )];
        ErrorMatcher::malformed()
            .message_contains("attn.qkv.weight: 4 rows")
            .assert_err(&split_rows(
                vec![tensor("attn.qkv.weight", 4, 2, 0.0)],
                &splits,
            ));
    }
    /// A tensor whose path is a chunked table's loads into its chunks, row
    /// range by row range, through the load's cast; a whole table takes the
    /// same tensor as it is.
    #[test]
    #[serial]
    fn test_a_chunked_table_loads_from_one_tensor() {
        use crate::{
            blocks::transformers::embedding::{
                TokenTable,
                TokenTableConfig,
            },
            burner::module::ModuleInit,
        };

        #[derive(Module, Debug)]
        struct Holder {
            weight: TokenTable,
        }
        let device = cpu_device();
        let values: Vec<f32> = (0..21).map(|v| v as f32).collect();
        let source = || {
            let data = TensorData::new(values.clone(), [7, 3]).convert::<burn::tensor::bf16>();
            bridge::from_data(data, "embed.weight".to_string(), None)
        };
        let rekey = |name: &str| Some(name.replace("embed.", ""));
        let holder = |rows: usize| Holder {
            weight: TokenTableConfig::new(7, 3)
                .with_chunk_rows(Some(rows))
                .init(&device),
        };

        let mut chunked = holder(3);
        let applied =
            apply_named_tensors_as(&mut chunked, [source()], rekey, Some(DType::F32)).unwrap();
        let mut applied = applied.applied;
        applied.sort();
        assert_eq!(applied, ["weight.0", "weight.1", "weight.2"]);
        let TokenTable::Chunked(chunks) = &chunked.weight else {
            panic!("a chunked table");
        };
        for (chunk, (lo, hi)) in chunks.iter().zip([(0, 3), (3, 6), (6, 7)]) {
            let rows: Vec<f32> = values[lo * 3..hi * 3].to_vec();
            chunk
                .val()
                .into_data()
                .assert_eq(&TensorData::new(rows, [hi - lo, 3]), true);
        }

        let mut whole = holder(7);
        apply_named_tensors_as(&mut whole, [source()], rekey, Some(DType::F32)).unwrap();
        assert!(matches!(whole.weight, TokenTable::Whole(_)));
        assert_eq!(whole.weight.chunk_rows(), [7]);
    }

    /// A tensor that is not its chunks' rows by their width is refused, by
    /// name.
    #[test]
    #[serial]
    fn test_a_chunked_table_refuses_another_shape() {
        use crate::{
            blocks::transformers::embedding::{
                TokenTable,
                TokenTableConfig,
            },
            burner::module::ModuleInit,
        };

        #[derive(Module, Debug)]
        struct Holder {
            weight: TokenTable,
        }
        let device = cpu_device();
        let mut holder = Holder {
            weight: TokenTableConfig::new(7, 3)
                .with_chunk_rows(Some(3))
                .init(&device),
        };
        for (rows, cols) in [(6, 3), (7, 2)] {
            ErrorMatcher::malformed()
                .message_contains("weight [")
                .message_contains("does not split into its 3 chunks")
                .assert_err(&apply_named_tensors(
                    &mut holder,
                    [tensor("weight", rows, cols, 0.0)],
                    |n| Some(n.to_string()),
                ));
        }
    }
}
