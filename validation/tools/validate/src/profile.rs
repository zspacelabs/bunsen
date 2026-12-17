//! Profiles, `validation/profiles/*.yml`: which models a machine validates.

use std::path::{
    Path,
    PathBuf,
};

use indexmap::IndexMap;
use serde::Deserialize;
use validation_support::segment;

use crate::schedule::{
    CrateSpec,
    Dtype,
    DtypeSelector,
    ModelSpec,
    Size,
    ValidationSchedule,
    under,
};

/// One value or a list of them.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum OneOrMany<T> {
    One(T),
    Many(Vec<T>),
}

impl<T: PartialEq> OneOrMany<T> {
    fn contains(
        &self,
        x: &T,
    ) -> bool {
        match self {
            OneOrMany::One(v) => v == x,
            OneOrMany::Many(vs) => vs.contains(x),
        }
    }

    fn into_vec(self) -> Vec<T> {
        match self {
            OneOrMany::One(v) => vec![v],
            OneOrMany::Many(vs) => vs,
        }
    }
}

/// A selector: matches a model when every key it has does.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Selector {
    #[serde(rename = "crate")]
    krate: Option<OneOrMany<String>>,
    /// The group: its family's test path's first segment (`lm_decoder`).
    group: Option<OneOrMany<String>>,
    /// The family: its family's test path's second segment (`qwen3`).
    family: Option<OneOrMany<String>>,
    model: Option<OneOrMany<String>>,
    size: Option<OneOrMany<Size>>,
    core: Option<bool>,
    /// The backend a model is pinned to (`models.yml`'s `backend`); a model
    /// with no pin matches no `backend` selector.
    backend: Option<OneOrMany<Backend>>,
}

impl Selector {
    fn matches(
        &self,
        krate: &str,
        family: &str,
        model: &str,
        spec: &ModelSpec,
    ) -> bool {
        let mut levels = family.split("::");
        let (group, family) = (
            levels.next().unwrap_or_default(),
            levels.next().unwrap_or_default(),
        );
        let is = |key: &Option<OneOrMany<String>>, value: &str| {
            key.as_ref().is_none_or(|k| k.contains(&value.to_string()))
        };
        is(&self.krate, krate)
            && is(&self.group, group)
            && is(&self.family, family)
            && is(&self.model, model)
            && self.size.as_ref().is_none_or(|s| s.contains(&spec.size))
            && self.core.is_none_or(|c| c == spec.core)
            && self
                .backend
                .as_ref()
                .is_none_or(|b| spec.backend.is_some_and(|pin| b.contains(&pin)))
    }
}

/// A selection of a run: a test path's prefix, a crate and as many levels
/// under it as it names: `generation`, `generation::lm_decoder`,
/// `generation::lm_decoder::qwen3`, or a row,
/// `generation::lm_decoder::qwen3::qwen3_0_6b` (its [`segment`], or its id).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Selection {
    /// The crate, by its name in `models.yml`.
    pub krate: String,

    /// The levels under it.
    pub path: Vec<String>,
}

impl Selection {
    /// Reads `text`, `crate[::group[::family[::row]]]`.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut parts = text.split("::").map(str::to_string);
        let krate = parts.next().unwrap_or_default();
        let path: Vec<String> = parts.collect();
        if krate.is_empty() || path.iter().any(String::is_empty) {
            return Err(format!(
                "`{text}` is not a test path's prefix, `crate::group::family::row`"
            ));
        }
        Ok(Self { krate, path })
    }

    /// Whether it chooses model `model`, of the family at test path `family`
    /// in crate `krate`: its levels are a prefix of the family's path and the
    /// model's segment.
    pub fn chooses(
        &self,
        krate: &str,
        family: &str,
        model: &str,
    ) -> bool {
        let row = segment(model);
        let levels: Vec<&str> = family.split("::").chain([row.as_str()]).collect();
        krate == self.krate
            && self.path.len() <= levels.len()
            && self
                .path
                .iter()
                .zip(&levels)
                .enumerate()
                .all(|(i, (s, l))| {
                    if i + 1 == levels.len() {
                        segment(s) == *l
                    } else {
                        s == l
                    }
                })
    }

    /// The test path's prefix it keeps in its crate: its levels over a
    /// family's path, without a row (`lm_decoder::qwen3` for a row of
    /// Qwen3's); empty for a whole crate.
    pub fn test_prefix(
        &self,
        spec: &CrateSpec,
    ) -> String {
        let depth = spec
            .families
            .keys()
            .filter(|f| {
                let levels: Vec<&str> = f.split("::").collect();
                self.path.iter().zip(&levels).all(|(s, l)| s == l)
            })
            .map(|f| f.split("::").count())
            .max()
            .unwrap_or(0);
        self.path[..self.path.len().min(depth)].join("::")
    }

    /// Refuses a selection that chooses no model of `schedule`.
    pub fn check(
        selections: &[Selection],
        schedule: &ValidationSchedule,
    ) -> Result<(), String> {
        for s in selections {
            let found = schedule.crates.get(&s.krate).is_some_and(|spec| {
                spec.models()
                    .any(|(family, model, _)| s.chooses(&s.krate, family, model))
            });
            if !found {
                return Err(format!(
                    "`{}` selects no model in models.yml: a crate of {:?}, then its families' test paths",
                    s.show(),
                    schedule.crates.keys().collect::<Vec<_>>()
                ));
            }
        }
        Ok(())
    }

    /// As written.
    pub fn show(&self) -> String {
        std::iter::once(self.krate.as_str())
            .chain(self.path.iter().map(String::as_str))
            .collect::<Vec<_>>()
            .join("::")
    }

    /// The test-path prefixes `selections` keep in crate `krate`: none for a
    /// crate a selection names whole, else each selection's
    /// [`test_prefix`](Self::test_prefix).
    pub fn prefixes(
        selections: &[Selection],
        krate: &str,
        spec: &CrateSpec,
    ) -> Vec<String> {
        let mine: Vec<String> = selections
            .iter()
            .filter(|s| s.krate == krate)
            .map(|s| s.test_prefix(spec))
            .collect();
        if mine.iter().any(String::is_empty) {
            Vec::new()
        } else {
            mine
        }
    }

    /// Whether test path `test` is kept by `prefixes` (each a family's path
    /// or a group's; none keeps every test).
    pub fn keeps_test(
        prefixes: &[String],
        test: &str,
    ) -> bool {
        prefixes.is_empty() || prefixes.iter().any(|p| under(test, p))
    }
}

/// A kind of check, by a segment of the test's path: a `driver` check is a
/// stream driver held to the same model's one-shot decode; a `load` check
/// maps the whole checkpoint onto the module in RAM, every tensor claimed,
/// no forward; a `smoke` check is a bounded forward or decode of a few
/// tokens held to a reference of the same few tokens, the full check of a
/// model too large to check whole; a `header` check maps the checkpoint
/// onto the module from its shards' headers alone, nothing loaded, for a
/// model too large for RAM. A `model` check is any other test of a model,
/// against its reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Check {
    Driver,
    Model,
    Load,
    Smoke,
    Header,
}

impl Check {
    /// The kinds a test path's segment names, every one but `model`.
    pub const SEGMENTED: [Check; 4] = [Check::Driver, Check::Load, Check::Smoke, Check::Header];

    /// The kind's name, and the segment that marks a test of it (`model`
    /// has no segment: it is a test of a model with none of the others).
    pub fn name(self) -> &'static str {
        match self {
            Check::Driver => "driver",
            Check::Model => "model",
            Check::Load => "load",
            Check::Smoke => "smoke",
            Check::Header => "header",
        }
    }

    /// The kind of a test, by its path's segments.
    pub fn of(segments: &[&str]) -> Check {
        Check::SEGMENTED
            .into_iter()
            .find(|k| segments.contains(&k.name()))
            .unwrap_or(Check::Model)
    }
}

/// The backend a run is on; `flex` is the CPU, which every build has.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    Wgpu,
    Vulkan,
    Cuda,
    Metal,
    Flex,
}

impl Backend {
    /// The backend's name, as `models.yml` and the profiles write it.
    pub fn name(self) -> &'static str {
        match self {
            Backend::Wgpu => "wgpu",
            Backend::Vulkan => "vulkan",
            Backend::Cuda => "cuda",
            Backend::Metal => "metal",
            Backend::Flex => "flex",
        }
    }

    /// The backend's feature on a validation crate; the CPU's is none.
    pub fn feature(self) -> Option<&'static str> {
        match self {
            Backend::Wgpu => Some("wgpu"),
            Backend::Vulkan => Some("vulkan"),
            Backend::Cuda => Some("cuda"),
            Backend::Metal => Some("metal"),
            Backend::Flex => None,
        }
    }
}

/// A profile file, as written.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawProfile {
    extends: Option<OneOrMany<String>>,
    #[serde(default)]
    include: Vec<Selector>,
    #[serde(default)]
    deny: Vec<Selector>,
    dtypes: Option<Vec<DtypeSelector>>,
    checks: Option<Vec<Check>>,
    backend: Option<Backend>,
}

/// A profile, its `extends` folded in.
#[derive(Debug, Default)]
pub struct Profile {
    pub include: Vec<Selector>,
    pub deny: Vec<Selector>,
    /// The dtypes it asks for, `half` among them unexpanded.
    pub dtypes: Option<Vec<DtypeSelector>>,
    pub checks: Option<Vec<Check>>,
    pub backend: Option<Backend>,
}

impl Profile {
    /// The dtypes it checks in: its own, `half` expanded
    /// ([`DtypeSelector::expand`]), or `f32`.
    pub fn dtypes(&self) -> Vec<Dtype> {
        self.dtypes
            .as_deref()
            .map_or_else(|| vec![Dtype::F32], DtypeSelector::expand)
    }

    /// The checks it runs: its own, or both kinds.
    pub fn checks(&self) -> Vec<Check> {
        self.checks
            .clone()
            .unwrap_or_else(|| vec![Check::Model, Check::Driver])
    }
}

/// Where profile `name` is: a path to a `.yml`, or a name (or a file name)
/// in `dir`.
fn profile_path(
    name: &str,
    dir: &Path,
) -> Result<PathBuf, String> {
    let path = Path::new(name);
    let found = if name.ends_with(".yml") || name.ends_with(".yaml") {
        if path.exists() {
            path.to_path_buf()
        } else {
            dir.join(path.file_name().unwrap_or_default())
        }
    } else {
        dir.join(format!("{name}.yml"))
    };
    if found.exists() {
        return Ok(found);
    }
    let mut known: Vec<String> = std::fs::read_dir(dir)
        .map(|entries| {
            entries
                .filter_map(|e| e.ok())
                .filter_map(|e| {
                    e.path()
                        .file_stem()
                        .map(|s| s.to_string_lossy().into_owned())
                })
                .collect()
        })
        .unwrap_or_default();
    known.sort();
    Err(format!(
        "no profile {name:?}: a path to a .yml, or one of {known:?}"
    ))
}

/// Reads profile `name` (a name in `dir`, or a path), folding in what it
/// extends.
pub fn load(
    name: &str,
    dir: &Path,
) -> Result<Profile, String> {
    let read = |name: &str| {
        let path = profile_path(name, dir)?;
        std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))
    };
    load_with(name, &read, &mut Vec::new())
}

/// Reads profile `name` through `read`, which gives a profile's text by its
/// name, folding in what it extends.
fn load_with(
    name: &str,
    read: &dyn Fn(&str) -> Result<String, String>,
    seen: &mut Vec<String>,
) -> Result<Profile, String> {
    if seen.iter().any(|s| s == name) {
        seen.push(name.to_string());
        return Err(format!("profiles extend in a cycle: {}", seen.join(" -> ")));
    }
    seen.push(name.to_string());
    let text = read(name)?;
    let raw: RawProfile = if text.trim().is_empty() {
        RawProfile::default()
    } else {
        serde_saphyr::from_str(&text).map_err(|e| format!("profile {name}: {e}"))?
    };
    let mut profile = Profile::default();
    for parent in raw.extends.map(OneOrMany::into_vec).unwrap_or_default() {
        let base = load_with(&parent, read, seen)?;
        profile.include.extend(base.include);
        profile.deny.extend(base.deny);
        profile.dtypes = profile.dtypes.or(base.dtypes);
        profile.checks = profile.checks.or(base.checks);
        profile.backend = profile.backend.or(base.backend);
    }
    seen.pop();
    profile.include.extend(raw.include);
    profile.deny.extend(raw.deny);
    profile.dtypes = raw.dtypes.or(profile.dtypes);
    profile.checks = raw.checks.or(profile.checks);
    profile.backend = raw.backend.or(profile.backend);
    Ok(profile)
}

/// Per crate (those `selections` choose from, or every one when it is
/// empty), each model's choice: what an `include` selector matches, less
/// what a `deny` matches, and what a selection chooses, and only a model
/// checked in one of `dtypes` (the 8B, checked in bf16 alone, is not chosen
/// by an f32 run; an Ultralytics row, checked in f32 and f16, is not chosen
/// by a bf16 run).
pub fn choose(
    schedule: &ValidationSchedule,
    profile: &Profile,
    selections: &[Selection],
    dtypes: &[Dtype],
) -> IndexMap<String, IndexMap<String, bool>> {
    let checks = profile.checks();
    schedule
        .crates
        .iter()
        .filter(|(name, _)| selections.is_empty() || selections.iter().any(|s| &s.krate == *name))
        .map(|(name, spec)| {
            let models = spec
                .models()
                .map(|(family, model, m)| {
                    let keep = profile
                        .include
                        .iter()
                        .any(|s| s.matches(name, family, model, m))
                        && !profile
                            .deny
                            .iter()
                            .any(|s| s.matches(name, family, model, m))
                        && (selections.is_empty()
                            || selections.iter().any(|s| s.chooses(name, family, model)))
                        && m.dtypes.iter().any(|d| dtypes.contains(d))
                        && m.checks().iter().any(|c| checks.contains(c));
                    (model.to_string(), keep)
                })
                .collect();
            (name.clone(), models)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn schedule() -> ValidationSchedule {
        ValidationSchedule::load(&crate::validation_dir().join("models.yml")).unwrap()
    }

    fn profiles() -> PathBuf {
        crate::validation_dir().join("profiles")
    }

    /// What profile `name` chooses of the family at test path `family` in
    /// crate `krate`.
    fn chosen(
        name: &str,
        krate: &str,
        family: &str,
    ) -> Vec<String> {
        let profile = load(name, &profiles()).unwrap();
        let schedule = schedule();
        choose(&schedule, &profile, &[], &profile.dtypes())[krate]
            .iter()
            .filter(|(m, keep)| **keep && schedule.crates[krate].model(m).unwrap().0 == family)
            .map(|(m, _)| m.clone())
            .collect()
    }

    /// Every family of the schedule, as `(crate, family)`.
    fn families() -> Vec<(String, String)> {
        schedule()
            .crates
            .iter()
            .flat_map(|(k, spec)| spec.families.keys().map(move |f| (k.clone(), f.clone())))
            .collect()
    }

    /// The shipped profiles are cumulative, and `-core` is part of `-all`.
    #[test]
    fn test_shipped_profiles() {
        let qwen3 = ("generation", "lm_decoder::qwen3");
        assert_eq!(chosen("medium-core", qwen3.0, qwen3.1), ["qwen3-0.6b"]);
        assert_eq!(chosen("small-core", qwen3.0, qwen3.1), Vec::<String>::new());
        assert_eq!(chosen("medium-all", qwen3.0, qwen3.1).len(), 4);
        for (core, all) in [
            ("small-core", "small-all"),
            ("medium-core", "medium-all"),
            ("large-core", "large-all"),
        ] {
            for (krate, family) in families() {
                let all = chosen(all, &krate, &family);
                for model in chosen(core, &krate, &family) {
                    assert!(all.contains(&model), "{core} ⊄ {krate} {model}");
                }
            }
        }
        // `incremental` is medium-core less its costly rows, and every kit
        // keeps a row.
        for (krate, family) in families() {
            let medium = chosen("medium-core", &krate, &family);
            let incremental = chosen("incremental", &krate, &family);
            for model in &incremental {
                assert!(
                    medium.contains(model),
                    "incremental ⊄ medium-core: {krate} {model}"
                );
            }
            assert_eq!(
                incremental.is_empty(),
                medium.is_empty(),
                "incremental drops every row of {krate} {family}"
            );
        }
        assert_eq!(
            chosen("incremental", "generation", "lm_decoder::gemma"),
            ["gemma-3-270m", "gemma-3-1b-it"]
        );
        let large = load("cpu-large", &profiles()).unwrap();
        assert_eq!(large.checks(), [Check::Load, Check::Smoke]);
        assert_eq!(large.backend, Some(Backend::Flex));
        let ci = load("ci", &profiles()).unwrap();
        assert_eq!(ci.checks(), [Check::Driver]);
        assert_eq!(ci.backend, Some(Backend::Flex));
        assert_eq!(chosen("ci", "asr", "whisper::whisper"), ["openai/tiny"]);
        let header = load("header-all", &profiles()).unwrap();
        assert_eq!(header.checks(), [Check::Header]);
        assert_eq!(header.backend, Some(Backend::Flex));
        for (krate, family) in families() {
            for model in chosen("header-all", &krate, &family) {
                let schedule = schedule();
                let spec = schedule.crates[&krate].model(&model).unwrap().1;
                assert!(spec.checks().contains(&Check::Header), "{krate} {model}");
            }
        }
    }

    /// A test's kind is the first kind a segment of its path names.
    #[test]
    fn test_check_of() {
        assert_eq!(Check::of(&["header", "qwen3_235b_a22b"]), Check::Header);
        assert_eq!(Check::of(&["smoke", "qwen3_30b_a3b"]), Check::Smoke);
        assert_eq!(Check::of(&["greedy", "qwen3_0_6b"]), Check::Model);
    }

    /// A deny removes from what an extended profile chose; selectors take one
    /// value or a list; an unknown key, a cycle and an unknown profile are
    /// refused.
    #[test]
    fn test_selectors_and_deny() {
        let files = [
            ("base", "include:\n  - {size: [small, medium]}\n"),
            (
                "mine",
                "extends: base\ndeny:\n  - {crate: generation, model: qwen3-4b}\ndtypes: [f32, bf16]\n",
            ),
            ("bad", "include:\n  - {colour: red}\n"),
            ("loop", "extends: loop\n"),
            ("empty", ""),
            ("large", "include:\n  - {size: large}\n"),
            ("halves", "extends: base\ndtypes: [f32, half]\n"),
        ];
        let read = |name: &str| {
            files
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, text)| text.to_string())
                .ok_or_else(|| format!("no profile {name:?}"))
        };
        let load = |name: &str| load_with(name, &read, &mut Vec::new());
        let profile = load("mine").unwrap();
        let picked = &choose(&schedule(), &profile, &[], &profile.dtypes())["generation"];
        assert!(picked["qwen3-1.7b"] && !picked["qwen3-4b"]);
        // The 8B is checked in bf16 alone: an f32 run does not choose it.
        let large = load("large").unwrap();
        assert!(choose(&schedule(), &large, &[], &[Dtype::Bf16])["generation"]["qwen3-8b"]);
        assert!(!choose(&schedule(), &large, &[], &[Dtype::F32])["generation"]["qwen3-8b"]);
        // The 30B's checks are `load` and `smoke`: a profile of the default
        // kinds does not choose it, one of its kinds does.
        assert!(!choose(&schedule(), &large, &[], &[Dtype::F32])["generation"]["qwen3-30b-a3b"]);
        let cpu_large = super::load("cpu-large", &profiles()).unwrap();
        assert!(choose(&schedule(), &cpu_large, &[], &[Dtype::F32])["generation"]["qwen3-30b-a3b"]);
        assert_eq!(profile.dtypes(), [Dtype::F32, Dtype::Bf16]);
        assert_eq!(profile.checks(), [Check::Model, Check::Driver]);
        // `half` is both half precisions; a row's own dtypes narrow it: a
        // bf16 run chooses the LM rows, an f16 run the Ultralytics rows.
        assert_eq!(
            load("halves").unwrap().dtypes(),
            [Dtype::F32, Dtype::Bf16, Dtype::F16]
        );
        let yolo = "ultralytics/yolo26n";
        let base = load("base").unwrap();
        assert!(choose(&schedule(), &base, &[], &[Dtype::F16])["detection"][yolo]);
        // `group` and `family` match a model's test path's levels.
        let by_family: Selector =
            serde_saphyr::from_str("{group: lm_decoder, family: qwen3}").unwrap();
        let sched = schedule();
        let generation = &sched.crates["generation"];
        let (family, spec) = generation.model("qwen3-4b").unwrap();
        assert!(by_family.matches("generation", family, "qwen3-4b", spec));
        let (family, spec) = generation.model("gemma-3-270m").unwrap();
        assert!(!by_family.matches("generation", family, "gemma-3-270m", spec));
        assert!(!choose(&schedule(), &base, &[], &[Dtype::Bf16])["detection"][yolo]);
        assert!(!choose(&schedule(), &base, &[], &[Dtype::F16])["generation"]["qwen3-0.6b"]);
        assert!(load("bad").is_err());
        assert!(load("loop").unwrap_err().contains("cycle"));
        assert!(load("nowhere").is_err());
        assert!(load("empty").unwrap().include.is_empty());
    }

    /// A selection is a test path's prefix at any level: a crate, a group, a
    /// family (or a family's suite), a row by its segment or its id; it keeps
    /// the tests under the families it names, and an unknown one is refused.
    #[test]
    fn test_selections() {
        let schedule = schedule();
        let chosen = |s: &str| {
            let s = Selection::parse(s).unwrap();
            let profile = load("large-all", &profiles()).unwrap();
            choose(&schedule, &profile, &[s], &[Dtype::F32, Dtype::Bf16])
                .into_iter()
                .flat_map(|(_, models)| models.into_iter().filter(|(_, k)| *k).map(|(m, _)| m))
                .collect::<Vec<_>>()
        };
        let generation = chosen("generation");
        let lm = chosen("generation::lm_decoder");
        let qwen3 = chosen("generation::lm_decoder::qwen3");
        let row = chosen("generation::lm_decoder::qwen3::qwen3_0_6b");
        assert!(generation.contains(&"nanochat-d20-rl".to_string()) || generation.len() > lm.len());
        assert!(lm.len() < generation.len() && qwen3.len() < lm.len());
        assert!(qwen3.iter().all(|m| lm.contains(m)) && lm.iter().all(|m| generation.contains(m)));
        assert_eq!(row, ["qwen3-0.6b"]);
        assert_eq!(
            chosen("generation::lm_decoder::qwen3::qwen3-0.6b"),
            ["qwen3-0.6b"]
        );
        assert!(!chosen("generation::lm_decoder::olmo::olmoe").is_empty());
        assert!(
            chosen("generation::lm_decoder::olmo").len()
                > chosen("generation::lm_decoder::olmo::olmicro").len()
        );
        let spec = &schedule.crates["generation"];
        let prefix = |s: &str| Selection::parse(s).unwrap().test_prefix(spec);
        assert_eq!(prefix("generation"), "");
        assert_eq!(prefix("generation::lm_decoder"), "lm_decoder");
        assert_eq!(prefix("generation::lm_decoder::qwen3"), "lm_decoder::qwen3");
        assert_eq!(
            prefix("generation::lm_decoder::qwen3::qwen3_0_6b"),
            "lm_decoder::qwen3"
        );
        assert_eq!(
            prefix("generation::lm_decoder::olmo::olmoe"),
            "lm_decoder::olmo::olmoe"
        );
        assert!(Selection::keeps_test(
            &["lm_decoder::qwen3".to_string()],
            "lm_decoder::qwen3::greedy::qwen3_0_6b"
        ));
        assert!(!Selection::keeps_test(
            &["lm_decoder::qwen3".to_string()],
            "lm_decoder::qwen3_5::greedy::qwen3_5_0_8b"
        ));
        for bad in [
            "qwen3",
            "generation::lm_decoder::qwen",
            "generation::lm_decoder::qwen3::qwen3_9b",
        ] {
            let s = Selection::parse(bad).unwrap();
            assert!(Selection::check(&[s], &schedule).is_err(), "{bad}");
        }
        assert!(Selection::parse("generation::").is_err());
    }
}
