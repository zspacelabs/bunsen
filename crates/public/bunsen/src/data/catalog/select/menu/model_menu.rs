//! [`ModelMenu`]: the builds a command chooses its model among.

use alloc::{
    format,
    string::{
        String,
        ToString,
    },
    vec,
    vec::Vec,
};
use core::fmt::Write as _;

use super::{
    DeviceSizeTags,
    ModelFit,
    SelectionFlags,
    choose_fitting,
};
use crate::{
    data::{
        catalog::{
            BunsenCatalogStack,
            CatalogErrorExt,
            CatalogName,
            ResolvedBuild,
            builtin::builtin_catalog,
            revisions::{
                REVISION_SEP,
                split_revision,
            },
            select::{
                choose::{
                    NamedSelection,
                    SelectRequest,
                    SelectionContext,
                },
                query::{
                    LabeledStage,
                    NameList,
                    Stage,
                    stage_line,
                },
                state::{
                    SelectEnv,
                    SelectRun,
                },
            },
        },
        resources::human_bytes,
    },
    errors::{
        BunsenError,
        BunsenResult,
    },
};

/// The `--model` that lists the menu rather than naming a model.
pub const LIST_MODELS: &str = "list";

/// The named selection every menu has for its default checkpoint, which a
/// command without `--model` stands on.
pub const DEFAULT_SELECTION: &str = "default";

/// What a command chooses its model among: the builds it can run, each with
/// its kind `K` (a chat build's family, say; `()` for a menu of one kind),
/// and the selection context (its defaults, and [`DEFAULT_SELECTION`]).
#[derive(Clone, Debug)]
pub struct ModelMenu<K = ()> {
    /// The command, for the listing's heading (`chat`, `tts`).
    pub command: String,
    /// The defaults and the named selections.
    pub context: SelectionContext,
    /// The builds it chooses among, in listing order.
    pub builds: Vec<ResolvedBuild>,
    /// Each build's kind, in the builds' order.
    pub kinds: Vec<K>,
    /// The default checkpoint's full name.
    pub default: String,
    /// What a choice must fit, when the device is known
    /// ([`with_fit`](Self::with_fit)).
    pub fit: Option<ModelFit>,
}

/// What `--model` and the selection flags chose.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelChoice<K = ()> {
    /// A build of the menu, by its full name; at one of its revisions when a
    /// `--model` named it `row@revision`; and its kind.
    Build(CatalogName, Option<String>, K),
    /// A `provider:ref` of a provider that lists nothing (`hf:org/repo`),
    /// which no build describes.
    Ref(String),
}

impl<K> ModelChoice<K> {
    /// The name a factory loads: a build's full name (`row@revision` at a
    /// revision), or the ref.
    pub fn spec(&self) -> String {
        match self {
            ModelChoice::Build(name, None, _) => name.to_string(),
            ModelChoice::Build(name, Some(revision), _) => {
                format!("{name}{REVISION_SEP}{revision}")
            }
            ModelChoice::Ref(name) => name.clone(),
        }
    }
}

impl<K: Copy> ModelMenu<K> {
    /// The menu of `command` over `builds`, each with its kind: `defaults` (a
    /// YAML list of stages) apply to every choice but a build named alone, and
    /// [`DEFAULT_SELECTION`] is `default`.
    ///
    /// # Panics
    /// When `defaults` is not a list of stages: the caller's own constant.
    pub fn new(
        command: impl Into<String>,
        defaults: &str,
        default: impl Into<String>,
        builds: Vec<(ResolvedBuild, K)>,
    ) -> Self {
        let default = default.into();
        let (builds, kinds) = builds.into_iter().unzip();
        let defaults: Vec<LabeledStage> =
            serde_saphyr::from_str(defaults).expect("a menu's defaults are stages");
        Self {
            command: command.into(),
            context: SelectionContext {
                defaults,
                named: vec![NamedSelection {
                    name: DEFAULT_SELECTION.to_string(),
                    description: format!("the default checkpoint, {default}"),
                    run: vec![Stage::From(NameList(vec![default.clone()])).into()],
                }],
            },
            builds,
            kinds,
            default,
            fit: None,
        }
    }

    /// This menu, its choices held to `fit` ([`ModelFit::stage`], labeled
    /// `fits`) unless a build is named alone; as it is with `None`, a device
    /// that reports no memory.
    pub fn with_fit(
        mut self,
        fit: Option<ModelFit>,
    ) -> Self {
        if let Some(fit) = fit {
            self.context.defaults.push(fit.stage());
            self.fit = Some(fit);
        }
        self
    }

    /// The environment the menu's queries run in: with `tags`, its builds'
    /// [`DEVICE_GIGABYTES`](super::DEVICE_GIGABYTES).
    fn env<'a>(
        &self,
        stack: &'a BunsenCatalogStack,
        tags: Option<&'a DeviceSizeTags>,
    ) -> BunsenResult<SelectEnv<'a>> {
        match tags {
            Some(tags) => SelectEnv::with_derive(stack, vec![tags])
                .map_err(|e| BunsenError::policy(e.problem_message())),
            None => Ok(SelectEnv::new(stack)),
        }
    }

    /// The builds' full names.
    pub fn universe(&self) -> Vec<CatalogName> {
        self.builds.iter().map(|b| b.name.clone()).collect()
    }

    /// The model `names` (each `--model`) and `flags` choose:
    ///
    /// - no name is [`DEFAULT_SELECTION`];
    /// - one `provider:ref` of a provider that lists nothing (`hf:org/repo`) is
    ///   that ref, and takes no stages. `catalog:` is dropped, its rows being
    ///   the builds chosen among;
    /// - anything else is chosen among the builds, the presets `flags` select
    ///   keeping only the builds that offer them; held to the menu's fit
    ///   ([`with_fit`](Self::with_fit)), the chosen build refused when it does
    ///   not fit ([`ModelFit::check`]);
    /// - one name `row@revision` chooses as `row` does, then that revision of
    ///   the build chosen, one its revision table names.
    ///
    /// # Errors
    /// [`Policy`](crate::errors::BunsenErrorKind::Policy) for stages with a
    /// ref, [`LIST_MODELS`] among the names, a revision beside other names,
    /// or one the chosen build has not; as
    /// [`choose_fitting`], whose errors name the stages that left nothing
    /// (and the device's fit, where it removed builds); as
    /// [`builtin_catalog`].
    pub fn choose(
        &self,
        names: &[String],
        flags: &SelectionFlags,
    ) -> BunsenResult<ModelChoice<K>> {
        let mut names = names.to_vec();
        if names.iter().any(|n| n == LIST_MODELS) {
            return Err(list_is_alone());
        }
        if let [only] = names.as_mut_slice()
            && let Some((provider, rest)) = only.split_once(':')
        {
            if provider != "catalog" {
                if !flags.stages.is_empty() {
                    return Err(BunsenError::policy(format!(
                        "`{only}` is a ref, not a choice: it takes no `--select` or `--unset`"
                    )));
                }
                return Ok(ModelChoice::Ref(only.clone()));
            }
            *only = rest.to_string();
        }
        let mut revision = None;
        if names.iter().any(|n| split_revision(n).1.is_some()) {
            let [only] = names.as_mut_slice() else {
                return Err(BunsenError::policy(
                    "a `--model row@revision` names one build, alone",
                ));
            };
            let (row, rev) = split_revision(only);
            revision = rev.map(str::to_string);
            *only = row.to_string();
        }
        if names.is_empty() {
            names.push(DEFAULT_SELECTION.to_string());
        }
        let universe = self.universe();
        let stack = builtin_catalog()?;
        let tags = self.fit.map(DeviceSizeTags);
        let env = self.env(&stack, tags.as_ref())?;
        let request = SelectRequest {
            names,
            stages: flags.stages.clone(),
            ..SelectRequest::default()
        };
        let (chosen, run) = choose_fitting(
            &self.context,
            &env,
            &universe,
            flags.prefix(),
            &request,
            self.fit.as_ref(),
        )?;
        let name = chosen.build.name.clone();
        log_choice(&name.to_string(), &run);
        let index = self
            .builds
            .iter()
            .position(|b| b.name == name)
            .expect("the choice is one of the menu's builds");
        let build = Some(&self.builds[index]);
        if let Some(fit) = &self.fit
            && let Some(build) = build
        {
            fit.check(build)?;
        }
        if let Some(revision) = &revision
            && !build.is_some_and(|b| b.revision_names().contains(&revision.as_str()))
        {
            return Err(BunsenError::policy(format!(
                "`{name}` has no revision `{revision}`"
            )));
        }
        Ok(ModelChoice::Build(name, revision, self.kinds[index]))
    }

    /// `--model list`: the builds `flags` keep, best first, two lines each
    /// (its name, weight when not 1, size, preset axes, aliases and license;
    /// its description);
    /// then the ones a stage left out, with why; then the defaults.
    ///
    /// With no flags, the defaults alone rank them, and what they leave out
    /// is what `--unset` can bring back.
    ///
    /// # Errors
    /// As [`SelectionContext::rank`], and [`builtin_catalog`].
    pub fn list(
        &self,
        flags: &SelectionFlags,
    ) -> BunsenResult<String> {
        let universe = self.universe();
        let stack = builtin_catalog()?;
        let tags = self.fit.map(DeviceSizeTags);
        let env = self.env(&stack, tags.as_ref())?;
        let request = SelectRequest {
            stages: flags.stages.clone(),
            ..SelectRequest::default()
        };
        let run = self
            .context
            .rank(&env, Some(&universe), flags.prefix(), &request)
            .map_err(|e| BunsenError::policy(e.problem_message()))?;
        let row = |name: &CatalogName| self.builds.iter().find(|b| &b.name == name);
        let mut out = String::new();
        let mut line = |text: String| writeln!(out, "{text}").expect("writing to a String");
        line(format!(
            "# {}: {} of {} builds, best first (the default: {})\n",
            self.command,
            run.table.rows.len(),
            self.builds.len(),
            self.default
        ));
        for kept in &run.table.rows {
            let name = &kept.entry.path;
            let mut head = vec![if *name == self.default.as_str() {
                format!("{name} (default)")
            } else {
                name.to_string()
            }];
            if (kept.weight - 1.0).abs() > f64::EPSILON {
                head.push(format!("weight {}", kept.weight));
            }
            let build = row(name);
            if let Some(build) = build {
                head.extend(build.facts().size.map(human_bytes));
                head.extend(build.presets.axes_line());
                if !build.aliases.is_empty() {
                    let aliases: Vec<&str> = build.aliases.iter().map(|a| a.leaf()).collect();
                    head.push(format!("aliases: {}", aliases.join(", ")));
                }
                head.push(format!(
                    "license: {}",
                    build.license.as_deref().unwrap_or("unknown")
                ));
            }
            line(head.join("  "));
            if let Some(build) = build {
                line(format!("    {}", build.description));
            }
        }
        if !run.trace.dropped.is_empty() {
            line(String::new());
            line(format!("# left out: {}", run.trace.dropped.len()));
            for dropped in &run.trace.dropped {
                let by = run
                    .trace
                    .stages
                    .get(dropped.stage)
                    .map(|s| format!(" (by {})", s.origin))
                    .unwrap_or_default();
                line(format!("{}: {}{by}", dropped.entry.path, dropped.why));
            }
        }
        line(String::new());
        if self.context.defaults.is_empty() {
            line("# defaults: none".to_string());
        } else {
            line("# defaults (`--unset LABEL` removes a labeled one)".to_string());
            for stage in &self.context.defaults {
                line(format!("- {}", stage_line(stage)));
            }
        }
        line(String::new());
        line(
            "`--model NAME` chooses among these; `--select-help` shows the select language."
                .to_string(),
        );
        Ok(out)
    }
}

/// The error for [`LIST_MODELS`] beside other names.
pub fn list_is_alone() -> BunsenError {
    BunsenError::policy(format!(
        "`--model {LIST_MODELS}` lists the models, and takes no other `--model`"
    ))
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
