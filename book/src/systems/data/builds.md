# Loading builds

A kit loads a model by name through
[`bunsen::data::builds`]: providers answer names with builds, a factory
dispatches a spec to them, and the kit's hook builds from the files the
cache brings local.

## Geometries, builds and resources

Three things are kept apart, because they vary independently:

- A **geometry** is a model's shape, with no weights. A build states it
  (Whisper's), inherits it from a template class (a timm architecture
  class), states its own keys over its class's (a YOLO build's scale over
  its kit's), or binds a file it is read from (an LM's `config.json`), so a name
  means a shape before the weights are fetched. No table in code names
  shapes: [`build_geometry`](bunsen::data::catalog::build_geometry) reads a
  build's stated one.
- A **build**, a [`ResolvedBuild`](bunsen::data::catalog::ResolvedBuild), is
  what the catalog says one model is: its name and aliases, its tags and
  presets, the geometry it states, and the resources its contract's slots are
  bound to.
- A **resource**, a [`Resource`](bunsen::data::resources::Resource), is one
  file ([Resources and the cache](./resources.md)).

A checkpoint is checked against its build's geometry before its weights
load (Whisper's scan, the LM kits' `config.json`). One file can serve many
builds: Whisper's two vocabulary files serve its twelve checkpoints, each a
resource the builds bind. Builds and resources know nothing about how a
model is built: that is the kit's business ([builds and
resources](bunsen::data::builds#builds-and-resources)).

## Providers

A [`BuildProvider`](bunsen::data::builds::BuildProvider) is a namespace of
builds: the `provider` in `provider:ref`. The one in use is `catalog:`, a
[`CatalogBuildProvider`](bunsen::data::builds::CatalogBuildProvider), which
holds the builds of the kit's contract in the built-in catalog, and in any
extension layer imported over it. A model outside the built-in catalog is a
build of such an extension, which a probe of its repo writes
(`bunsen-tool language | speech | images probe`).

A factory holds a kit's providers in search order. A spec whose prefix names
a registered provider goes to that provider, and nowhere else. Any other
spec is offered whole to each provider, in order, and the first build wins.
The two kinds of "no" are kept distinct. A provider that doesn't have the
build says so (`Ok(None)`), and the search moves on. A provider that fails
returns an error, and the error aborts the lookup, because a listing that
cannot be read is not the same as a provider that has no such build ([dispatch](bunsen::data::builds::BuildFactory#dispatch)).

A spec is a lookup expression: `[provider:]name`, then an optional box of
presets and an optional YAML patch over the resolved config, as in
`'openai/small[translate]{beam_size: 1}'`. Quote it on a shell command line,
since `[` and `]` glob. Only the name is dispatched. The box and the patch
are checked against the build found before anything is fetched, and a kit
that takes no presets refuses them rather than ignore them
([lookup expressions](bunsen::data::builds::BuildFactory#lookup-expressions)).
Catalog names compare ignoring case, so `Qwen/Qwen3-0.6B` finds
`qwen/qwen3/qwen3-0.6b`. A catalog row with `$revisions` (a checkpoint
suite's training checkpoints) is had at one as `row@revision`: the row with
its repo's files at that commit, pinned from the Hub's listing there, and
everything else the row's
([revisions](bunsen::data::catalog::revisions)).

There is no process-wide registry. Each kit ships a
`default_{kit}_factory()`, and a caller that wants another provider adds it
to that factory ([no registry](bunsen::data::builds::BuildFactory#no-registry)).

## Deferred models and the kit's hook

What a name resolves to is a [`DeferredBuild`](bunsen::data::builds::DeferredBuild)
model: a [`BuildRef`](bunsen::data::builds::BuildRef) (the build, or a given
resource set), plus the kit's
[`ConstructInit`](bunsen::data::builds::ConstructInit) hook. The hook is
chosen for the resource set by
[`for_resource_set`](bunsen::data::builds::ConstructInit::for_resource_set),
from the resources' `format`s, because builds from different providers can
need different readers: an OpenAI `.pt` checkpoint and a Hugging Face
safetensors repo are both Whisper, read two ways.

Loading runs three steps. The hook's
[`plan`](bunsen::data::builds::ConstructInit::plan) completes the resource
set and checks what the build promises, such as its stated geometry, before
any bytes are fetched. The cache then brings the files local. Finally the
hook's [`try_init`](bunsen::data::builds::ConstructInit::try_init) builds the
model from them. Before loading, a caller can lay its own resources over the
build's with [`try_with_overlay`](bunsen::data::builds::DeferredBuild::try_with_overlay),
where the caller's resource wins by slot. `bunsen-tool speech transcribe --family whisper`'s
`--vocab` flag works this way.
