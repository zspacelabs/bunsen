//! [`ChooseArgs`]: the model-choosing flags, and what they chose.

use bunsen::{
    data::{
        catalog::{
            process::process_catalog,
            select::menu::{
                LIST_MODELS,
                ModelChoice,
                ModelFit,
                ModelMenu,
                SelectionFlags,
                list_is_alone,
            },
        },
        formats::LoadPolicy,
    },
    errors::{
        BunsenBlame,
        BunsenError,
        BunsenErrorCategory,
        BunsenResult,
        ForeignResultExt,
        ResultContext,
    },
};
use burn::tensor::Device;
use serde_json::{
    Map,
    Value,
};

use crate::{
    catalog::{
        SelectionStageArgs,
        select_help,
    },
    choose::IgnoreFitArgs,
    device::BackendArgs,
};

/// What [`ChooseArgs::choose`] chose.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chosen<K = ()> {
    /// The menu's choice: a build and its kind.
    pub choice: ModelChoice<K>,

    /// The presets chosen: the `--model` expressions', then the `--preset`s
    /// and a command's own preset flags.
    pub presets: Vec<String>,

    /// The lookup expression that loads it: the choice's name with
    /// [`presets`](Self::presets) and the patch on it ([`ModelChoice::expr`]).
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
    /// The model: a build or group, with presets, a patch or a revision.
    ///
    /// A lookup expression, `NAME@REVISION[PRESETS]{PATCH}`
    /// (`'qwen3[thinking]'`); `--help` explains each part. The name is a build
    /// by its full name, its bare name or an alias (`qwen/qwen3/qwen3-0.6b`,
    /// `qwen3-0.6b`); a group of them (`qwen`, `gemma/gemma`), which the
    /// defaults and `--select` choose within; or a named selection (`default`).
    /// A model outside the built-in catalog is a build of a catalog extension,
    /// which a probe of its repo writes. Its presets (`[thinking]`) narrow the
    /// choice to the builds that offer them and are applied to it, before the
    /// preset flags; its patch (`{beam_size: 1}`) goes before the `--patch`es.
    /// Repeatable: several names are one `from`, their presets and patches
    /// taken in order.
    ///
    /// `--model list` lists the builds this command chooses among, ranked by
    /// the defaults and any `--select`, `--unset` and preset flags.
    ///
    /// The defaults keep only the builds whose weights fit three quarters of
    /// the device's memory (the stage `fits`), and a build chosen over that,
    /// named alone or not, is refused before anything is fetched; `--model
    /// list` opens the device to hold its list to the same bound.
    #[arg(long = "model", value_name = "EXPR")]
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
    /// ([`open_model_fit`](crate::choose::open_model_fit)); `None` with `--ignore-fit`, which opens nothing.
    ///
    /// # Errors
    /// As [`open_model_fit`](crate::choose::open_model_fit).
    pub fn open_fit(
        &self,
        backend: &BackendArgs,
        policy: LoadPolicy,
    ) -> BunsenResult<Option<ModelFit>> {
        self.ignore.open_fit(backend, policy)
    }

    /// The selection and preset flags, with `presets` (a command's own preset
    /// flags, each with the flag as written: `("thinking", "--think")`), and
    /// the `--patch`es merged in order ([`patch`](Self::patch)).
    ///
    /// # Errors
    /// As [`SelectionStageArgs::flags`], [`process_catalog`] and
    /// [`patch`](Self::patch).
    pub fn flags(
        &self,
        presets: &[(&str, &str)],
    ) -> BunsenResult<SelectionFlags> {
        let mut flags = self.stages.flags(&*process_catalog()?)?;
        for (preset, flag) in presets {
            flags = flags.with_preset(*preset, *flag);
        }
        flags.presets.patch = self.patch()?;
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
    /// [`Constraint`](bunsen::errors::BunsenErrorCategory::Constraint)/[`User`](bunsen::errors::BunsenBlame::User)
    /// for `--model list` beside other names; as `menu`, `fit`, [`flags`](Self::flags)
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
    /// [`ModelMenu::choose`]); and the lookup expression that loads it
    /// ([`ModelChoice::expr`]): the choice's name with the presets and patch
    /// the `--model` expressions ask, then the flags'.
    ///
    /// # Errors
    /// As [`flags`](Self::flags) and [`ModelMenu::choose`].
    pub fn choose<K: Copy>(
        &self,
        menu: ModelMenu<K>,
        presets: &[(&str, &str)],
        fit: Option<ModelFit>,
    ) -> BunsenResult<Chosen<K>> {
        let flags = self.flags(presets)?;
        let choice = menu.with_fit(fit).choose(&self.model, &flags)?;
        Ok(Chosen {
            presets: choice.selection.presets.clone(),
            spec: choice.expr().to_string(),
            choice,
        })
    }

    /// The `--patch`es merged in order; `None` without any.
    ///
    /// # Errors
    /// [`Constraint`](bunsen::errors::BunsenErrorCategory::Constraint)/[`User`](bunsen::errors::BunsenBlame::User)
    /// for a patch that is not a YAML mapping.
    pub fn patch(&self) -> BunsenResult<Option<Value>> {
        if self.patch.is_empty() {
            return Ok(None);
        }
        let mut merged = Value::Object(Map::new());
        for text in &self.patch {
            let value: Value = serde_saphyr::from_str(text)
                .or_category_with(BunsenErrorCategory::Constraint, || {
                    format!("`--patch {text}` is not YAML")
                })
                .with_blame(BunsenBlame::User)?;
            if !value.is_object() {
                return Err(
                    BunsenError::constraint(format!("`--patch {text}` is not a mapping"))
                        .with_blame(BunsenBlame::User),
                );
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
    use crate::choose::testing::choose_args;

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
        assert_eq!(
            flags.presets.patch,
            Some(json!({"beam_size": 1, "vad": {}}))
        );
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
