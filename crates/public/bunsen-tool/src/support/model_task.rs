//! [`ModelTask`]: a task over its kits' tables, and its `list` and `fetch`.

use std::{
    any::TypeId,
    fmt::Debug,
    marker::PhantomData,
    sync::Arc,
};

use bunsen::{
    data::{
        builds::{
            BuildProvider,
            KitFactory,
            kit_named,
        },
        catalog::ResolvedBuild,
        resources::{
            LoadedResourceSet,
            ResourceCache,
        },
    },
    errors::{
        BunsenError,
        BunsenResult,
        LookupError,
    },
};
use bunsen_app::{
    catalog::SelectionFlags,
    choose::{
        ModelExample,
        fetch_model_help,
    },
};
use clap::builder::{
    PossibleValue,
    StringValueParser,
    TypedValueParser,
};

use crate::support::{
    FetchArgs,
    ListArgs,
    ListSection,
    ModelChoice,
    ModelFit,
    ModelMenu,
};

/// A task with checkpoints of its own: its families, each over its kits in
/// bunsen's tables, its selection defaults and its default checkpoint. A
/// task's `list`, `fetch` and run choose through it: the menu
/// ([`menu`](Self::menu)), a choice ([`choose`](Self::choose)), a fetch
/// ([`fetch`](Self::fetch)) and a listing's sections
/// ([`sections`](Self::sections)) are written once, here.
///
/// A family is what `--family` names: a language model family, a speech
/// recognizer's, a TTS engine's, or an image kit. A task of one family (`()`)
/// takes no `--family`.
///
/// The `list` and `fetch` flags ([`ListArgs`], [`FetchArgs`]) and
/// the listing's rows stay in the tool, beside this trait: nothing else lists
/// or fetches.
pub trait ModelTask: Debug + Send + Sync + 'static {
    /// What `--family` names; `()` for a task of one family.
    type Family: Copy + Eq + Debug + Send + Sync + 'static;

    /// The command, for a menu's heading: `language chat`.
    const COMMAND: &'static str;

    /// The selection stages every choice but a build named alone goes
    /// through: a YAML list of stages.
    const DEFAULTS: &'static str;

    /// Model expressions its runs and fetches take, for their long help;
    /// each chooses from [`menu`](Self::menu).
    const EXAMPLES: &'static [ModelExample];

    /// Every family `--family` names, in listing order.
    ///
    /// # Errors
    /// When a kit's factory doesn't build.
    fn families() -> BunsenResult<Vec<Self::Family>>;

    /// The family's name, as `--family` takes it and a listing titles it.
    fn family_name(family: Self::Family) -> &'static str;

    /// The family's entries in bunsen's tables.
    ///
    /// # Errors
    /// When a kit's factory doesn't build.
    fn kits(family: Self::Family) -> BunsenResult<Vec<Box<dyn KitFactory>>>;

    /// The family's checkpoints by id: its [`kits`](Self::kits)' rows, by
    /// default.
    ///
    /// # Errors
    /// As [`kits`](Self::kits) and their rows.
    fn rows(family: Self::Family) -> BunsenResult<Vec<(String, ResolvedBuild)>> {
        let mut rows = Vec::new();
        for kit in Self::kits(family)? {
            rows.extend(kit.rows()?);
        }
        Ok(rows)
    }

    /// The checkpoint a run loads when nothing is named: `family`'s, or
    /// across families the task's.
    ///
    /// # Errors
    /// As [`kits`](Self::kits).
    fn default_model(family: Option<Self::Family>) -> BunsenResult<String>;

    /// Refuses a family the task names but does not run (`generate`'s
    /// nanochat); every family is run by default.
    ///
    /// # Errors
    /// [`Constraint`](bunsen::errors::BunsenErrorCategory::Constraint)/[`User`](bunsen::errors::BunsenBlame::User)
    /// for a family the task does not run.
    fn check_family(family: Self::Family) -> BunsenResult<()> {
        let _ = family;
        Ok(())
    }

    /// The family as `--family`'s possible value: its name, and the help a
    /// value enum gives it.
    fn family_value(family: Self::Family) -> PossibleValue {
        PossibleValue::new(Self::family_name(family))
    }

    /// The family `name` names.
    ///
    /// # Errors
    /// [`Absent`](bunsen::errors::BunsenErrorCategory::Absent), with a
    /// [`LookupError`] naming every family, when none is `name`; as
    /// [`families`](Self::families).
    fn family_named(name: &str) -> BunsenResult<Self::Family> {
        let families = Self::families()?;
        families
            .iter()
            .copied()
            .find(|&f| Self::family_name(f) == name)
            .ok_or_else(|| {
                BunsenError::absent(
                    LookupError::missing("family", name)
                        .with_candidates(families.iter().map(|&f| Self::family_name(f))),
                )
            })
    }

    /// The family `name` names, as `--family` parses it:
    /// [`family_named`](Self::family_named). A flag is parsed before the
    /// process catalog's extensions are installed, so a task whose families
    /// are read from the catalog takes the name as it is here and checks it
    /// in [`check_family`](Self::check_family).
    ///
    /// # Errors
    /// As [`family_named`](Self::family_named).
    fn parse_family(name: &str) -> BunsenResult<Self::Family> {
        Self::family_named(name)
    }

    /// The families a scope covers: `family` ([`check_family`](Self::check_family)),
    /// or every family the task runs.
    ///
    /// # Errors
    /// As [`check_family`](Self::check_family) and
    /// [`families`](Self::families).
    fn scope(family: Option<Self::Family>) -> BunsenResult<Vec<Self::Family>> {
        match family {
            Some(family) => {
                Self::check_family(family)?;
                Ok(vec![family])
            }
            None => Ok(Self::families()?
                .into_iter()
                .filter(|&f| Self::check_family(f).is_ok())
                .collect()),
        }
    }

    /// The task's menu within `family`, or across every family it runs: the
    /// builds, each with its family, [`DEFAULTS`](Self::DEFAULTS), and the
    /// [`default_model`](Self::default_model).
    ///
    /// # Errors
    /// As [`scope`](Self::scope) and [`rows`](Self::rows).
    fn menu(family: Option<Self::Family>) -> BunsenResult<ModelMenu<Self::Family>> {
        let mut builds = Vec::new();
        for f in Self::scope(family)? {
            builds.extend(Self::rows(f)?.into_iter().map(|(_, row)| (row, f)));
        }
        let command = match family {
            Some(family) if Self::families()?.len() > 1 => {
                format!("{} --family {}", Self::COMMAND, Self::family_name(family))
            }
            _ => Self::COMMAND.to_string(),
        };
        Ok(ModelMenu::new(
            command,
            Self::DEFAULTS,
            Self::default_model(family)?,
            builds,
        ))
    }

    /// The checkpoint `names` (each `--model`) and `flags` (the selection and
    /// preset flags) choose from [`menu`](Self::menu), held to `fit`
    /// ([`ModelMenu::with_fit`]), as [`ModelMenu::choose`].
    ///
    /// # Errors
    /// As [`menu`](Self::menu) and [`ModelMenu::choose`].
    fn choose(
        family: Option<Self::Family>,
        names: &[String],
        flags: &SelectionFlags,
        fit: Option<ModelFit>,
    ) -> BunsenResult<ModelChoice<Self::Family>> {
        Self::menu(family)?.with_fit(fit).choose(names, flags)
    }

    /// The files of the checkpoint `name` chooses ([`choose`](Self::choose),
    /// held to `fit`), fetched into `cache` through its family's kit that
    /// names it: the build's id, and the loaded set.
    ///
    /// # Errors
    /// As [`choose`](Self::choose), [`kits`](Self::kits) and the kit's
    /// [`fetch`](KitFactory::fetch).
    fn fetch(
        family: Option<Self::Family>,
        name: &str,
        fit: Option<ModelFit>,
        cache: &ResourceCache,
    ) -> BunsenResult<(String, LoadedResourceSet)> {
        let choice = Self::choose(family, &[name.to_string()], &Default::default(), fit)?;
        let spec = choice.spec();
        let kits = Self::kits(choice.kind)?;
        let kit = match kit_named(&kits, &spec) {
            Some(kit) => kit,
            None => kits
                .first()
                .ok_or_else(|| BunsenError::invariant("a family without a kit"))?
                .as_ref(),
        };
        kit.fetch(&spec, cache)
    }

    /// A listing's sections, a family's each: `family`'s, or every family's
    /// the task runs.
    ///
    /// # Errors
    /// As [`scope`](Self::scope), [`kits`](Self::kits),
    /// [`rows`](Self::rows) and [`default_model`](Self::default_model).
    fn sections(family: Option<Self::Family>) -> BunsenResult<Vec<ListSection>> {
        Self::scope(family)?
            .into_iter()
            .map(|f| {
                let mut providers: Vec<Arc<dyn BuildProvider>> = Vec::new();
                for kit in Self::kits(f)? {
                    for provider in kit.providers() {
                        if !providers.iter().any(|p| p.name() == provider.name()) {
                            providers.push(provider);
                        }
                    }
                }
                Ok(ListSection {
                    title: Self::family_name(f).to_string(),
                    default: Self::default_model(Some(f))?,
                    providers,
                    rows: Self::rows(f)?,
                })
            })
            .collect()
    }
}

/// `--family`'s parser for task `T`: a name to the family
/// ([`ModelTask::parse_family`]); the families' names, read when the help
/// lists them.
#[derive(Debug)]
pub struct FamilyParser<T>(PhantomData<T>);

impl<T> Clone for FamilyParser<T> {
    fn clone(&self) -> Self {
        Self::new()
    }
}

impl<T> FamilyParser<T> {
    /// The parser.
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

impl<T> Default for FamilyParser<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: ModelTask> FamilyParser<T> {
    /// `T`'s families as possible values; none when its tables don't build.
    fn values() -> Vec<PossibleValue> {
        T::families()
            .map(|families| families.into_iter().map(T::family_value).collect())
            .unwrap_or_default()
    }
}

impl<T: ModelTask> TypedValueParser for FamilyParser<T> {
    type Value = T::Family;

    fn parse_ref(
        &self,
        cmd: &clap::Command,
        arg: Option<&clap::Arg>,
        value: &std::ffi::OsStr,
    ) -> Result<Self::Value, clap::Error> {
        let name = StringValueParser::new().parse_ref(cmd, arg, value)?;
        T::parse_family(&name)
            .map_err(|e| clap::Error::raw(clap::error::ErrorKind::InvalidValue, format!("{e}\n")))
    }

    fn possible_values(&self) -> Option<Box<dyn Iterator<Item = PossibleValue> + '_>> {
        Some(Box::new(Self::values().into_iter()))
    }
}

/// Whether `T` is a task of one family (`()`), which takes no `--family`:
/// known from the type, since the command is built before the catalog is
/// read.
pub fn hides_family<T: ModelTask>() -> bool {
    TypeId::of::<T::Family>() == TypeId::of::<()>()
}

/// Lists a task's checkpoints, by family.
///
/// Each one's origin, and each of its files' path and whether it is cached.
#[derive(clap::Args, Debug)]
pub struct ModelListCommand<T: ModelTask> {
    #[clap(flatten)]
    list: ListArgs,

    /// The family whose checkpoints are listed; every family's when omitted.
    #[arg(long, value_parser = FamilyParser::<T>::new(), hide = hides_family::<T>())]
    family: Option<T::Family>,
}

impl<T: ModelTask> ModelListCommand<T> {
    /// Prints `--family`'s checkpoints, or every family's, as
    /// [`ListArgs::run`] does.
    pub fn run(&self) -> BunsenResult<()> {
        self.list.run(|| T::sections(self.family))
    }
}

/// Fetches a task's checkpoints into the weights cache.
///
/// Each name chooses as the run's `--model` does, held to the device a run
/// would load it on: a name of several builds the one that fits, a build too
/// large for it refused (`--ignore-fit` fetches it anyway).
#[derive(clap::Args, Debug)]
#[command(after_long_help = fetch_model_help(T::EXAMPLES))]
pub struct ModelFetchCommand<T: ModelTask> {
    #[clap(flatten)]
    fetch: FetchArgs,

    /// The family the names are chosen among; every family's when omitted.
    #[arg(long, value_parser = FamilyParser::<T>::new(), hide = hides_family::<T>())]
    family: Option<T::Family>,

    /// Checkpoints, each a model expression, as `--model` takes one.
    ///
    /// `list` shows the names; `--help` explains the expression.
    #[arg(required = true, value_name = "EXPR")]
    names: Vec<String>,
}

impl<T: ModelTask> ModelFetchCommand<T> {
    /// Fetches each name, chosen among `--family`'s builds or every family's
    /// ([`ModelTask::fetch`]).
    pub fn run(&self) -> BunsenResult<()> {
        self.fetch.run(&self.names, |name, fit, cache| {
            T::fetch(self.family, name, fit, cache)
        })
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;
    #[cfg(feature = "speech")]
    use crate::speech::{
        diarize::SpeechDiarizeTask,
        speak::SpeechSpeakTask,
        transcribe::SpeechTranscribeTask,
    };
    use crate::{
        images::{
            ImageTask,
            ImagesClassifyTask,
            ImagesDepthTask,
            ImagesDetectTask,
            ImagesEmbedTask,
            ImagesSegmentTask,
        },
        language::{
            LmFamily,
            chat::LanguageChatTask,
            decide::LanguageDecideTask,
            generate::LanguageGenerateTask,
        },
        support::testing::choose_args,
        video::VideoDepthTask,
    };

    /// A task's `list`, as the tool parses it.
    #[derive(clap::Parser, Debug)]
    struct ListOf<T: ModelTask> {
        #[clap(flatten)]
        list: ModelListCommand<T>,
    }

    /// `--family` takes a family's name, and refuses any other naming the
    /// possible values; a task of one family hides it.
    #[test]
    fn test_the_family_flag() {
        let list = ListOf::<LanguageChatTask>::try_parse_from(["list", "--family", "qwen3_5"])
            .unwrap()
            .list;
        assert_eq!(list.family, Some(LmFamily::Qwen3_5));
        let error = ListOf::<LanguageChatTask>::try_parse_from(["list", "--family", "phi"])
            .unwrap_err()
            .to_string();
        assert!(error.contains("qwen3_5"), "{error}");
        let images = ListOf::<ImagesClassifyTask>::try_parse_from(["list", "--family", "vit"])
            .unwrap()
            .list;
        assert_eq!(images.family, Some("vit"));
        // An image kit is checked when the listing runs: the kits are the
        // catalog's, read after the flags are parsed.
        let yolo = ListOf::<ImagesClassifyTask>::try_parse_from(["list", "--family", "yolo"])
            .unwrap()
            .list;
        let error = ImagesClassifyTask::sections(yolo.family)
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("no family \"yolo\"") && error.contains("vit"),
            "{error}"
        );
        let help = |help: String| help.contains("--family");
        assert!(help(
            ListOf::<LanguageChatTask>::command_for_help()
                .render_long_help()
                .to_string()
        ));
        #[cfg(feature = "speech")]
        assert!(!help(
            ListOf::<SpeechDiarizeTask>::command_for_help()
                .render_long_help()
                .to_string()
        ));
    }

    impl<T: ModelTask> ListOf<T> {
        fn command_for_help() -> clap::Command {
            <Self as clap::CommandFactory>::command()
        }
    }

    /// A scope is a family's, refused when the task doesn't run it, or every
    /// family's it runs; a listing has a section per family, titled by its
    /// name, with its default.
    #[test]
    fn test_scopes_and_sections() {
        let all = LanguageGenerateTask::scope(None).unwrap();
        assert!(!all.contains(&LmFamily::NanoChat));
        assert_eq!(all.len(), LmFamily::ALL.len() - 1);
        let error = LanguageGenerateTask::sections(Some(LmFamily::NanoChat))
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("do not continue text"), "{error}");
        #[cfg(feature = "speech")]
        {
            let sections = SpeechDiarizeTask::sections(None).unwrap();
            assert_eq!(sections.len(), 1);
            assert_eq!(sections[0].title, "sortformer");
            assert!(!sections[0].rows.is_empty());
        }
        let olmo = LanguageGenerateTask::sections(Some(LmFamily::Olmo)).unwrap();
        assert_eq!(
            olmo[0].default,
            LanguageGenerateTask::default_model(Some(LmFamily::Olmo)).unwrap()
        );
    }

    /// An image task's families are its kits; a kit's default is the task's
    /// when the kit lists it, else its first listed checkpoint; a kit's menu
    /// holds its builds alone, and embed's is classify's.
    #[test]
    fn test_image_kits_are_families() {
        let kits = ImagesClassifyTask::families().unwrap();
        assert!(
            kits.contains(&"resnet") && kits.contains(&"vit"),
            "{kits:?}"
        );
        assert_eq!(ImagesEmbedTask::families().unwrap(), kits);
        let task_default = ImageTask::Classify.default_model();
        assert_eq!(
            ImagesClassifyTask::default_model(Some("resnet")).unwrap(),
            task_default
        );
        let vit = ImagesClassifyTask::menu(Some("vit")).unwrap();
        let rows = ImagesClassifyTask::kits("vit").unwrap()[0].rows().unwrap();
        assert_eq!(vit.builds.len(), rows.len());
        assert_eq!(vit.default, rows[0].1.name.to_string());
        assert_eq!(vit.command, "images classify --family vit");
        let choice =
            ImagesClassifyTask::choose(Some("vit"), &[], &Default::default(), None).unwrap();
        assert_eq!(choice.kind, "vit");
        assert_eq!(ImagesEmbedTask::menu(None).unwrap().command, "images embed");
    }

    /// Every example a task's long help gives parses and chooses: a run's
    /// through [`ChooseArgs`](bunsen_app::choose::ChooseArgs) (transcribe's,
    /// which chooses from no menu, through the menu its fetch uses), and the
    /// expression it loads is one its family's kit finds.
    #[test]
    fn test_the_examples_choose() {
        fn check<T: ModelTask>(runs_choose: bool) {
            for example in T::EXAMPLES {
                let choice = if runs_choose {
                    let chosen = choose_args(&["--model", example.model])
                        .choose(T::menu(None).unwrap(), &[], None)
                        .unwrap_or_else(|e| panic!("{}: `{}`: {e}", T::COMMAND, example.model));
                    assert_eq!(chosen.spec, chosen.choice.expr().to_string());
                    chosen.choice
                } else {
                    T::choose(
                        None,
                        &[example.model.to_string()],
                        &Default::default(),
                        None,
                    )
                    .unwrap_or_else(|e| panic!("{}: `{}`: {e}", T::COMMAND, example.model))
                };
                let expr = choice.expr().to_string();
                let kits = T::kits(choice.kind).unwrap();
                let kit = kit_named(&kits, &choice.spec()).unwrap_or_else(|| kits[0].as_ref());
                kit.lookup(&expr)
                    .unwrap_or_else(|e| panic!("{}: `{expr}`: {e}", T::COMMAND));
            }
        }
        check::<LanguageChatTask>(true);
        check::<LanguageGenerateTask>(true);
        check::<LanguageDecideTask>(true);
        #[cfg(feature = "speech")]
        {
            check::<SpeechSpeakTask>(true);
            check::<SpeechDiarizeTask>(true);
            check::<SpeechTranscribeTask>(false);
        }
        check::<ImagesClassifyTask>(true);
        check::<ImagesEmbedTask>(true);
        check::<ImagesDetectTask>(true);
        check::<ImagesSegmentTask>(true);
        check::<ImagesDepthTask>(true);
        check::<VideoDepthTask>(true);
    }

    /// A fetch name is a model expression: its presets narrow the choice.
    #[test]
    fn test_a_fetch_name_is_an_expression() {
        let choice = LanguageChatTask::choose(
            Some(LmFamily::Qwen3),
            &["qwen3[no-thinking]{generation: {max_new_tokens: 8}}".to_string()],
            &Default::default(),
            None,
        )
        .unwrap();
        assert_eq!(choice.kind, LmFamily::Qwen3);
        assert_eq!(choice.selection.presets, ["no-thinking"]);
        assert!(
            LanguageGenerateTask::choose(
                None,
                &["allenai/olmicro[thinking]".to_string()],
                &Default::default(),
                None
            )
            .is_err(),
            "no Olmicro thinks"
        );
    }
}
