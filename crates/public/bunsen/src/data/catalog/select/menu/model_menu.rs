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
        builds::{
            CATALOG,
            LookupExpr,
        },
        catalog::{
            BunsenCatalogStack,
            CatalogErrorExt,
            CatalogName,
            ResolvedBuild,
            presets::PresetSelection,
            process::process_catalog,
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
        BunsenBlame,
        BunsenError,
        BunsenResult,
        LookupError,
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

/// What `--model` and the selection flags chose: a build of the menu, and
/// the presets and patch asked of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelChoice<K = ()> {
    /// The build's full name.
    pub name: CatalogName,
    /// The revision a `--model row@revision` named; `None` for the build as
    /// pinned.
    pub revision: Option<String>,
    /// The build's kind.
    pub kind: K,
    /// The presets asked of it, the `--model` expressions' then the flags',
    /// and the patch, the expressions' then the `--patch`es, merged in order
    /// ([`SelectionFlags::behind_expressions`]).
    pub selection: PresetSelection,
}

impl<K> ModelChoice<K> {
    /// The build's name as a factory finds its files: the full name,
    /// `row@revision` at a revision.
    pub fn spec(&self) -> String {
        match &self.revision {
            None => self.name.to_string(),
            Some(revision) => format!("{}{REVISION_SEP}{revision}", self.name),
        }
    }

    /// The lookup expression that loads it: [`spec`](Self::spec) with the
    /// [`selection`](Self::selection) on it (`qwen/qwen3/qwen3-4b[thinking]`).
    pub fn expr(&self) -> LookupExpr {
        LookupExpr {
            name: self.spec(),
            selection: self.selection.clone(),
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
            Some(tags) => SelectEnv::with_derive(stack, vec![tags]).map_err(|e| {
                BunsenError::constraint(e.problem_message()).with_blame(BunsenBlame::User)
            }),
            None => Ok(SelectEnv::new(stack)),
        }
    }

    /// The builds' full names.
    pub fn universe(&self) -> Vec<CatalogName> {
        self.builds.iter().map(|b| b.name.clone()).collect()
    }

    /// The model `names` (each `--model`) and `flags` choose:
    ///
    /// - each name is a lookup expression, `name[presets]{patch}`
    ///   ([`LookupExpr`]): its name is chosen among the builds, and its presets
    ///   and patch go before the flags'
    ///   ([`SelectionFlags::behind_expressions`]), the presets keeping only the
    ///   builds that offer them, as `--preset`s do, and with the patch, asked
    ///   of the choice ([`ModelChoice::selection`]);
    /// - no name is [`DEFAULT_SELECTION`];
    /// - `catalog:` before a name is dropped, its rows being the builds chosen
    ///   among;
    /// - the names are chosen among the builds, the presets `flags` select
    ///   keeping only the builds that offer them; held to the menu's fit
    ///   ([`with_fit`](Self::with_fit)), the chosen build refused when it does
    ///   not fit ([`ModelFit::check`]);
    /// - one name `row@revision` chooses as `row` does, then that revision of
    ///   the build chosen, one its revision table names.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint)/[`User`](crate::errors::BunsenBlame::User)
    /// for [`LIST_MODELS`] among the names, a name that is not a lookup
    /// expression ([`LookupExpr::parse`]), or a revision beside other names;
    /// [`Absent`](crate::errors::BunsenErrorCategory::Absent), with a
    /// [`LookupError`] naming the build's revisions, for a revision the chosen
    /// build has not; as
    /// [`choose_fitting`], whose errors name the stages that left nothing
    /// (and the device's fit, where it removed builds); as
    /// [`process_catalog`].
    pub fn choose(
        &self,
        names: &[String],
        flags: &SelectionFlags,
    ) -> BunsenResult<ModelChoice<K>> {
        if names.iter().any(|n| n == LIST_MODELS) {
            return Err(list_is_alone());
        }
        let exprs = names
            .iter()
            .map(|n| LookupExpr::parse(n))
            .collect::<BunsenResult<Vec<_>>>()?;
        let flags = flags.behind_expressions(&exprs);
        let mut names: Vec<String> = exprs.into_iter().map(|e| e.name).collect();
        for name in &mut names {
            if let Some(rest) = name.strip_prefix(CATALOG).and_then(|r| r.strip_prefix(':')) {
                *name = rest.to_string();
            }
        }
        let mut revision = None;
        if names.iter().any(|n| split_revision(n).1.is_some()) {
            let [only] = names.as_mut_slice() else {
                return Err(BunsenError::constraint(
                    "a `--model row@revision` names one build, alone",
                )
                .with_blame(BunsenBlame::User));
            };
            let (row, rev) = split_revision(only);
            revision = rev.map(str::to_string);
            *only = row.to_string();
        }
        if names.is_empty() {
            names.push(DEFAULT_SELECTION.to_string());
        }
        let universe = self.universe();
        let stack = process_catalog()?;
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
            return Err(BunsenError::absent(
                LookupError::missing(format!("revision of `{name}`"), revision.as_str())
                    .with_candidates(build.map(|b| b.revision_names()).unwrap_or_default()),
            ));
        }
        Ok(ModelChoice {
            name,
            revision,
            kind: self.kinds[index],
            selection: flags.presets,
        })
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
    /// As [`SelectionContext::rank`], and [`process_catalog`].
    pub fn list(
        &self,
        flags: &SelectionFlags,
    ) -> BunsenResult<String> {
        let universe = self.universe();
        let stack = process_catalog()?;
        let tags = self.fit.map(DeviceSizeTags);
        let env = self.env(&stack, tags.as_ref())?;
        let request = SelectRequest {
            stages: flags.stages.clone(),
            ..SelectRequest::default()
        };
        let run = self
            .context
            .rank(&env, Some(&universe), flags.prefix(), &request)
            .map_err(|e| {
                BunsenError::constraint(e.problem_message()).with_blame(BunsenBlame::User)
            })?;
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
    BunsenError::constraint(format!(
        "`--model {LIST_MODELS}` lists the models, and takes no other `--model`"
    ))
    .with_blame(BunsenBlame::User)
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

#[cfg(all(test, feature = "kits"))]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::kits::language::generation::{
        olmo::pretrained::default_olmicro_factory,
        qwen3::pretrained::default_qwen3_factory,
    };

    /// A menu of Qwen3's and Olmicro's builds, with no defaults.
    fn menu() -> ModelMenu {
        let mut builds = Vec::new();
        for (_, row) in default_qwen3_factory().unwrap().list() {
            builds.push((row, ()));
        }
        for (_, row) in default_olmicro_factory().unwrap().list() {
            builds.push((row, ()));
        }
        ModelMenu::new("test", "[]", "qwen/qwen3/qwen3-0.6b", builds)
    }

    fn choose(names: &[&str]) -> BunsenResult<ModelChoice> {
        let names: Vec<String> = names.iter().map(|n| n.to_string()).collect();
        menu().choose(&names, &SelectionFlags::default())
    }

    /// Whether the menu's build `name` offers the preset `preset`.
    fn offers(
        name: &CatalogName,
        preset: &str,
    ) -> bool {
        menu()
            .builds
            .iter()
            .find(|b| &b.name == name)
            .is_some_and(|b| b.presets.presets.iter().any(|p| p.name == preset))
    }

    /// A `--model` is a lookup expression: its name is chosen, and its
    /// presets and patch are asked of the choice, which loads as
    /// [`ModelChoice::expr`].
    #[test]
    fn test_an_expression_chooses_its_name() {
        let boxed = choose(&["qwen3-4b[thinking]"]).unwrap();
        assert_eq!(boxed.name.to_string(), "qwen/qwen3/qwen3-4b");
        assert_eq!(boxed.selection, PresetSelection::of(["thinking"]));
        assert_eq!(boxed.expr().to_string(), "qwen/qwen3/qwen3-4b[thinking]");

        let patched = choose(&["qwen3-4b{generation: {sampling: {temperature: 0.6}}}"]).unwrap();
        assert_eq!(patched.spec(), "qwen/qwen3/qwen3-4b");
        assert_eq!(
            patched.selection.patch,
            Some(json!({"generation": {"sampling": {"temperature": 0.6}}}))
        );

        let both = choose(&["olmicro-275m-base@stage1-step0001000[no-thinking]{a: 1}"]).unwrap();
        assert_eq!(both.revision.as_deref(), Some("stage1-step0001000"));
        assert_eq!(
            both.expr().to_string(),
            "allenai/olmicro/olmicro-275m-base@stage1-step0001000[no-thinking]{a: 1}"
        );
        assert_eq!(
            both.spec(),
            "allenai/olmicro/olmicro-275m-base@stage1-step0001000"
        );
    }

    /// An expression's presets narrow a group to the builds that offer them,
    /// as `--preset` does: no Olmicro thinks.
    #[test]
    fn test_presets_narrow_a_group() {
        let thinking = choose(&["qwen3[thinking]"]).unwrap();
        assert!(offers(&thinking.name, "thinking"), "{}", thinking.name);
        assert!(choose(&["allenai/olmicro[no-thinking]"]).is_ok());
        assert!(choose(&["allenai/olmicro[thinking]"]).is_err());
    }

    /// Several names are one `from`: their presets and patches merge in
    /// order, and the flags' come after them.
    #[test]
    fn test_several_expressions_merge() {
        let names: Vec<String> = ["qwen3-4b[thinking]{a: 1, b: 1}", "qwen3-8b{a: 2}"]
            .iter()
            .map(|n| n.to_string())
            .collect();
        let mut flags = SelectionFlags::default();
        flags.presets.patch = Some(json!({"b": 3}));
        let choice = menu().choose(&names, &flags).unwrap();
        assert!(
            ["qwen/qwen3/qwen3-4b", "qwen/qwen3/qwen3-8b"].contains(&choice.spec().as_str()),
            "{}",
            choice.spec()
        );
        assert_eq!(choice.selection.presets, ["thinking"]);
        assert_eq!(choice.selection.patch, Some(json!({"a": 2, "b": 3})));
    }

    /// A name that is not a lookup expression is refused, and `--model list`
    /// still stands alone.
    #[test]
    fn test_refusals() {
        assert!(choose(&["qwen3-4b[thinking"]).is_err());
        assert!(choose(&["qwen3-4b{a: 1}{b: 2}"]).is_err());
        assert!(choose(&["list", "qwen3"]).is_err());
    }
}
