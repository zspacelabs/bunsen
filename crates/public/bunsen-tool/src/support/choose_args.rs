//! The model-choosing flags: `--model`, selection, `--ignore-fit`, `--patch`.
use std::rc::Rc;

use bunsen::{
    data::{
        builds::BuildSummary,
        catalog::{
            BunsenCatalogStack,
            CatalogErrorExt,
            CatalogName,
            builtin_stack,
            revisions::split_revision,
            select::state::SelectRun,
        },
        formats::LoadPolicy,
    },
    errors::{
        BunsenError,
        BunsenResult,
    },
};
use bunsen_app::{
    catalog::{
        SelectionFlags,
        SelectionStageArgs,
        select_help,
    },
    device::BackendArgs,
};
use burn::tensor::Device;
use serde_json::{
    Map,
    Value,
};

use crate::support::{
    IgnoreFitArgs,
    LIST_MODELS,
    ModelChoice,
    ModelFit,
    ModelMenu,
    list_is_alone,
    with_patch,
    with_presets,
};

/// The built-in catalog's stack, imported once per thread: what the
/// commands choose among. (A stack is not `Sync`, so it is not shared across
/// threads.)
///
/// # Errors
/// [`Policy`](bunsen::errors::BunsenErrorKind::Policy) if the built-in
/// catalog doesn't load, which would be a bug in the built catalog.
pub fn builtin_catalog() -> BunsenResult<Rc<BunsenCatalogStack>> {
    thread_local! {
        static STACK: Result<Rc<BunsenCatalogStack>, String> =
            builtin_stack().map(Rc::new).map_err(|e| e.problem_message());
    }
    STACK.with(|s| s.clone().map_err(BunsenError::policy))
}

/// Logs, at `INFO`, the build `run` chose and why: each stage that removed
/// builds, with the flag or default it came from.
pub fn log_choice(
    chosen: &str,
    run: &SelectRun,
) {
    let why: Vec<String> = run
        .trace
        .stages
        .iter()
        .filter(|s| s.dropped > 0)
        .map(|s| format!("`{}` ({}) dropped {}", s.op, s.origin, s.dropped))
        .collect();
    if why.is_empty() {
        log::info!("chose {chosen}");
    } else {
        log::info!("chose {chosen}: {}", why.join("; "));
    }
}

/// Logs, at `INFO`, what a command asked for, `intent` (the lookup
/// expression its flags made), and the build that answered it: the build's
/// id, its groups, and the presets its hook applied; then its license, where
/// the catalog knows it ([`catalog_license`]). Not its resolved config.
pub fn log_build(
    intent: &str,
    build: &BuildSummary,
) {
    log::info!("model {intent}: {build}");
    if let Some(license) = catalog_license(&build.id) {
        log::info!("  license: {license}");
    }
}

/// The license the built-in catalog states for the build a summary's `id`
/// names (`catalog:qwen/qwen3/qwen3-4b`, or `…@revision`); `None` for an
/// id no catalog build has (an `hf:` ref, a given set) or one that states
/// none.
pub fn catalog_license(id: &str) -> Option<String> {
    let name = id.strip_prefix("catalog:")?;
    let name = CatalogName::parse(split_revision(name).0).ok()?;
    builtin_catalog().ok()?.resolve_build(&name).ok()?.license
}

/// What [`ChooseArgs::choose`] chose.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chosen<K = ()> {
    /// The menu's choice: a build and its kind, or a ref no build describes.
    pub choice: ModelChoice<K>,

    /// The presets chosen, `--preset`s and a command's own preset flags.
    pub presets: Vec<String>,

    /// The lookup expression that loads it: the choice's name with
    /// [`presets`](Self::presets) and the `--patch`es on it.
    pub spec: String,
}

/// How a command chooses its model and patches its config, for
/// `#[command(flatten)]`.
///
/// A command calls [`answer_early`](Self::answer_early) first, which
/// answers `--select-help` and `--model list` before it reads input or opens
/// a device.
#[derive(clap::Args, Debug, Clone, Default)]
pub struct ChooseArgs {
    /// The model: a build's name, a group of builds, or `hf:org/repo`.
    ///
    /// A build by its full name, its bare name or an alias
    /// (`qwen/qwen3/qwen3-0.6b`, `qwen3-0.6b`); a group of them (`qwen`,
    /// `gemma/gemma`), which the defaults and `--select` choose within; a
    /// named selection (`default`); or `hf:org/repo`, a Hugging Face repo no
    /// build describes. Repeatable: several names are one `from`.
    ///
    /// `--model list` lists the builds this command chooses among, ranked by
    /// the defaults and any `--select`, `--unset` and preset flags.
    ///
    /// The defaults keep only the builds whose weights fit three quarters of
    /// the device's memory (the stage `fits`), and a build chosen over that,
    /// named alone or not, is refused before anything is fetched; `--model
    /// list` opens the device to hold its list to the same bound.
    /// An `hf:` ref, whose size is not known until it is resolved, is not
    /// checked.
    #[arg(long = "model", value_name = "NAME")]
    pub model: Vec<String>,

    /// `--ignore-fit`.
    #[command(flatten)]
    pub ignore: IgnoreFitArgs,

    #[command(flatten)]
    pub stages: SelectionStageArgs,

    /// A merge patch over the chosen model's config (`{beam_size: 1}`).
    ///
    /// A YAML mapping; repeatable, merged in order.
    #[arg(long = "patch", value_name = "{..}")]
    pub patch: Vec<String>,
}

impl ChooseArgs {
    /// What the chosen model must fit on `device`, loading under `policy`
    /// ([`ModelFit::for_device`]); `None` with `--ignore-fit`.
    pub fn fit(
        &self,
        device: &Device,
        policy: LoadPolicy,
    ) -> Option<ModelFit> {
        self.ignore.fit(device, policy)
    }

    /// What the chosen model must fit on the device `backend` selects,
    /// loading under `policy`, opened only to read its memory
    /// ([`ModelFit::open`]); `None` with `--ignore-fit`, which opens nothing.
    ///
    /// # Errors
    /// As [`ModelFit::open`].
    pub fn open_fit(
        &self,
        backend: &BackendArgs,
        policy: LoadPolicy,
    ) -> BunsenResult<Option<ModelFit>> {
        self.ignore.open_fit(backend, policy)
    }

    /// The selection and preset flags, with `presets` (a command's own preset
    /// flags, each with the flag as written: `("thinking", "--think")`).
    ///
    /// # Errors
    /// As [`SelectionFlags::read`] and [`builtin_catalog`].
    pub fn flags(
        &self,
        presets: &[(&str, &str)],
    ) -> BunsenResult<SelectionFlags> {
        let mut flags = SelectionFlags::read(&*builtin_catalog()?, &self.stages)?;
        for (preset, flag) in presets {
            flags = flags.with_preset(*preset, *flag);
        }
        Ok(flags)
    }

    /// Answers `--select-help` (the select language, and `menu`'s defaults
    /// and named selections) and `--model list` (`menu`'s builds, held to
    /// `fit` as a run holds them, ranked by the flags and `presets`, as
    /// [`ModelMenu::list`]), printing to stdout; `true` when it answered,
    /// and the command is done.
    ///
    /// `menu` is only made, and `fit` only asked (it opens the device:
    /// [`open_fit`](Self::open_fit)), when needed.
    ///
    /// # Errors
    /// [`Policy`](bunsen::errors::BunsenErrorKind::Policy) for `--model
    /// list` beside other names; as `menu`, `fit`, [`flags`](Self::flags)
    /// and [`ModelMenu::list`].
    pub fn answer_early<K: Copy>(
        &self,
        menu: impl FnOnce() -> BunsenResult<ModelMenu<K>>,
        fit: impl FnOnce() -> BunsenResult<Option<ModelFit>>,
        presets: &[(&str, &str)],
    ) -> BunsenResult<bool> {
        if self.stages.select_help {
            print!("{}", select_help(Some(&menu()?.context)));
            return Ok(true);
        }
        if self.model.iter().any(|m| m == LIST_MODELS) {
            if self.model.len() > 1 {
                return Err(list_is_alone());
            }
            let flags = self.flags(presets)?;
            print!("{}", menu()?.with_fit(fit()?).list(&flags)?);
            return Ok(true);
        }
        Ok(false)
    }

    /// [`answer_early`](Self::answer_early), its fit the device `backend`
    /// selects, loading under `policy`, opened only when needed
    /// ([`open_fit`](Self::open_fit)).
    ///
    /// # Errors
    /// As [`answer_early`](Self::answer_early).
    pub fn answer_early_on<K: Copy>(
        &self,
        menu: impl FnOnce() -> BunsenResult<ModelMenu<K>>,
        backend: &BackendArgs,
        policy: LoadPolicy,
        presets: &[(&str, &str)],
    ) -> BunsenResult<bool> {
        self.answer_early(menu, || self.open_fit(backend, policy), presets)
    }

    /// The model these flags choose from `menu`, held to `fit`, with
    /// `presets` among the preset flags ([`flags`](Self::flags),
    /// [`ModelMenu::choose`]); and the lookup expression that loads it, the
    /// choice's name with the chosen presets and the `--patch`es on it.
    ///
    /// # Errors
    /// As [`flags`](Self::flags), [`ModelMenu::choose`],
    /// [`patch`](Self::patch), [`with_presets`] and [`with_patch`].
    pub fn choose<K: Copy>(
        &self,
        menu: ModelMenu<K>,
        presets: &[(&str, &str)],
        fit: Option<ModelFit>,
    ) -> BunsenResult<Chosen<K>> {
        let flags = self.flags(presets)?;
        let choice = menu.with_fit(fit).choose(&self.model, &flags)?;
        let presets = flags.presets.presets;
        let mut spec = choice.spec();
        if !presets.is_empty() {
            let names: Vec<&str> = presets.iter().map(String::as_str).collect();
            spec = with_presets(&spec, &names)?;
        }
        if let Some(patch) = self.patch()? {
            spec = with_patch(&spec, &patch)?;
        }
        Ok(Chosen {
            choice,
            presets,
            spec,
        })
    }

    /// The `--patch`es merged in order; `None` without any.
    ///
    /// # Errors
    /// [`Policy`](bunsen::errors::BunsenErrorKind::Policy) for a patch that is
    /// not a YAML mapping.
    pub fn patch(&self) -> BunsenResult<Option<Value>> {
        if self.patch.is_empty() {
            return Ok(None);
        }
        let mut merged = Value::Object(Map::new());
        for text in &self.patch {
            let value: Value = serde_saphyr::from_str(text)
                .map_err(|e| BunsenError::policy(format!("`--patch {text}` is not YAML: {e}")))?;
            if !value.is_object() {
                return Err(BunsenError::policy(format!(
                    "`--patch {text}` is not a mapping"
                )));
            }
            bunsen::support::merge_patch::apply(&mut merged, &value);
        }
        Ok(Some(merged))
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;
    use serde_json::json;

    use super::*;
    use crate::support::testing::choose_args;

    /// A catalog build's license is found by its summary's id, a revision
    /// or not; an id no catalog build has has none.
    #[test]
    fn test_catalog_license() {
        assert_eq!(
            catalog_license("catalog:qwen/qwen3/qwen3-0.6b").as_deref(),
            Some("Apache-2.0")
        );
        assert_eq!(
            catalog_license("catalog:qwen/qwen3/qwen3-0.6b@main").as_deref(),
            Some("Apache-2.0")
        );
        assert_eq!(catalog_license("hf:Qwen/Qwen3-0.6B"), None);
        assert_eq!(catalog_license("catalog:no/such/build"), None);
        assert_eq!(catalog_license("model.bin"), None);
    }

    #[test]
    fn test_flags() {
        let choose = choose_args(&[
            "--model",
            "qwen",
            "--select",
            "{limit: 2}",
            "--patch",
            "{beam_size: 1, vad: {keep: true}}",
            "--patch",
            "{vad: {keep: null}}",
            "--off",
            "thinking",
        ]);
        assert_eq!(choose.model, ["qwen"]);
        assert_eq!(
            choose.patch().unwrap(),
            Some(json!({"beam_size": 1, "vad": {}}))
        );
        let flags = choose.flags(&[("thinking-extra", "--think")]).unwrap();
        assert_eq!(flags.stages.len(), 1);
        assert_eq!(flags.presets.presets, ["no-thinking", "thinking-extra"]);
        assert_eq!(ChooseArgs::default().patch().unwrap(), None);
        let bad = ChooseArgs {
            patch: vec!["[1]".to_string()],
            ..ChooseArgs::default()
        };
        assert!(bad.patch().is_err());
    }

    /// `--select-help` stands alone, past what the command requires: clap
    /// skips the required check, so a required argument the derive can leave
    /// empty (an `Option`, a `Vec`) parses.
    #[test]
    fn test_select_help_is_exclusive() {
        #[derive(clap::Parser, Debug)]
        struct Needs {
            #[arg(required = true)]
            required: Option<String>,
            #[command(flatten)]
            choose: ChooseArgs,
        }
        let needs = Needs::try_parse_from(["x", "--select-help"]).unwrap();
        assert!(needs.choose.stages.select_help);
        assert!(Needs::try_parse_from(["x", "--select-help", "--model", "qwen"]).is_err());
    }

    /// `--model list` takes no other `--model`; otherwise nothing is
    /// answered early, and neither the menu is made nor the device opened.
    #[test]
    fn test_answer_early() {
        let menu = || -> BunsenResult<ModelMenu> { panic!("not needed") };
        let fit = || -> BunsenResult<Option<ModelFit>> { panic!("not needed") };
        assert!(!ChooseArgs::default().answer_early(menu, fit, &[]).unwrap());
        let both = choose_args(&["--model", "list", "--model", "qwen"]);
        assert!(both.answer_early(menu, fit, &[]).is_err());
    }

    /// `--ignore-fit` opens no device: its fit is `None` whatever the
    /// backend.
    #[test]
    fn test_ignore_fit_opens_nothing() {
        let fit = choose_args(&["--ignore-fit"])
            .open_fit(&BackendArgs::default(), LoadPolicy::performance())
            .unwrap();
        assert_eq!(fit, None);
    }
}
