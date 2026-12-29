# The catalog format

A catalog document, and how a stack of them is imported. [`usage`](usage) is the guide
to the API and the select language.

## The document

A catalog document is the namespace tree. **Every key the catalog language defines starts
with `$`, and a bare key is a name.** Abridged from the example catalogs' `qwen3.yml`:

```yaml
$description: "Qwen3 chat models."
qwen:
  $kind: namespace
  $merge: update
  $facet: publisher
  qwen3:
    $kind: namespace
    $facet: family
    $description: "Qwen3."
    hybrid:
      $kind: template_class
      $description: "Qwen3 hybrid-thinking chat."
      $contract: qwen3-lm                # named in the base catalog's `$contracts`
      instruct: true                     # a tag
      $presets:
        $common: { generation: { max_new_tokens: 2048 } }
        $axes:
          thinking: { $offers: [thinking, no-thinking], $default: thinking }
        thinking: { $patch: { generation: { temperature: 0.6 } } }
    qwen3-0.6b:
      $kind: build
      $description: "Qwen3-0.6B."
      $template_class: hybrid
      parameters: 600000000              # a tag
      $resources: { checkpoint: checkpoint }   # the contract's slots, bound
      checkpoint: { $kind: resource, $file: model.safetensors, $format: safetensors, $sources: [] }
```

The base catalog, the first a stack imports, holds the contracts, in a `$contracts` section of
their own:

```yaml
$contracts:
  qwen3-asr:
    $kind: contract
    $abstract: true                      # no build names it; its variants share its slots
    $description: "Qwen3-ASR, from a Phonon archive or transformers safetensors."
    $resources:
      checkpoint: { $format: [phonon-archive, safetensors], $description: "The weights." }
      vocabulary: { $format: [tokenizer.json] }
    geometry:                            # a type, beside the contract that uses it
      $kind: type
      $description: "The dims a loader can't read from an archive."
      $type: { $record: { n_mels: { $type: $count }, layers: { $type: $count } } }
    probed:                              # a variant: it adds slots
      $kind: contract
      $description: "Its geometry read from config.json."
      $resources: { config: { $format: [json] } }
    stated:
      $kind: contract
      $description: "Its geometry stated."
      $args: { geometry: { $type: geometry } }
  timm-classifier:
    $kind: contract
    $abstract: true
    $description: "What every timm image classifier's loader reads."
    $resources:
      config: { $format: [json], $optional: true }
  beit-classifier:
    $kind: contract
    $base: timm-classifier               # it extends the abstract contract, under its own name
    $description: "A BEiT image classifier."
    $resources:
      checkpoint: { $format: [safetensors, pytorch] }
```

It also declares the resource formats, in a `$formats` section: each format's description and the
file names it takes (`*` matches any run). Every resource's `$format`, and every contract slot's, is
one of them; a probe binds a slot to the file whose name one of its formats takes.

```yaml
$formats:
  safetensors: { $description: "A safetensors file.", $files: ["*.safetensors"] }
  tokenizer.json: { $description: "A tokenizers tokenizer.", $files: [tokenizer.json] }
```

Only the base catalog declares `$contracts` and `$formats`, and it declares both (either may be
empty).

- **An entry** is a map with `$kind`, under its segment. Its name is its path of keys: nesting
  is the only placement.
- **Bare keys** under a namespace or contract are children; under a template class, tags; under
  a build, a child when the value is a map with `$kind`, and a tag otherwise. Other kinds
  have none.
- **`$contracts`** is the base catalog's alone, and it must have one, empty or not: a contract
  is an interface bunsen's loaders implement, and a later catalog can't add one. It holds
  contracts and their types. Its names are `$contracts/...`, apart from the namespace.
- **A contract** is a signature. `$resources` are slots a build binds to resources (a slot's
  `$format` lists what it takes), and `$args` are slots a build binds to values (a slot's
  `$type` says what they are); either may be `$optional`. A child contract is a variant: it
  adds slots to its parent's. A top-level contract may extend an `$abstract` one, its
  `$base`: it has the base's slots, and adds its own, as a variant does, under its own name;
  so kits whose loaders read the same slots share them, and each kit's contract keeps its
  name. An `$abstract` contract can't be named by a build.
- **A build** names its contract with `$contract` (or inherits its template class's, the
  nearest in the chain), binds the resource slots in `$resources` and the argument slots in
  `$args`. Template classes bind slots too, root first: a lower class's or the build's
  resource binding replaces the one above it, and its argument merges over the one above it,
  a map key by key and anything else (a list, a scalar, `null`) whole. So a class states the
  `geometry` keys its builds share, and each build the ones it alone has.
  A class's resource binding is a reference, which resolves where the class is written (so
  every build of the class shares that resource), or `$own`: each build's own resource of the
  slot's name, its child (`$resources: { checkpoint: $own }`). So a family's class states the
  slots its builds bind to their own files, and a build binds only the ones it alone has. A
  build with no resource of that name leaves an optional slot unbound (it doesn't ship that
  file), and is refused for a required one.
- **`$license` and `$origin`** say whose terms a build's checkpoint is under and where it comes
  from, for a person. A build states them, or takes the nearest class's in its chain.
- **`$presets`** holds `$common` (a patch every selection keeps), `$axes` (axis uses, keyed by
  the axis), `$default`, and the presets, keyed by name.
- **Foreign documents are data:** a preset's `$patch` and `$common` keep the model's own keys.
- **Refused:** a `$` word the kind doesn't define, a child without `$kind`, a bare key where
  the kind has none, and a repeated key. So one catalog states a name once.

The set of kinds is closed:

| kind | what it is |
|---|---|
| `namespace` | A plain group: a naming scope, and a membership. |
| `contract` | A loader's signature, in `$contracts`: `$resources` and `$args` slots, variants nested in it, `$abstract`, and a `$base` it extends. Every build names one, and carries a `contract` tag naming it. |
| `release` | A group whose members are releases of one sequence. A build joins it as `{$group, $released}`, and `latest` orders the members by time. It holds no children. |
| `build` | Something we can build. It names a `$template_class` and a `$contract`, and has tags, presets, and the slots it binds. It can hold its own resources, tags and axes, and a table of its other `$revisions`. |
| `template_class` | A preamble that builds inherit along a chain of `$base` classes, ending at `template_class_root`: memberships, tags, presets, probes, a contract and its bound slots (a shared resource, or each build's `$own`), a `$license` and an `$origin`. It may sit in a namespace, but its placement confers no membership. |
| `tag` | A declared tag, with a `$type`. No tag is undeclared. |
| `type` | A named type: a `$description` and a `$type` expression. It sits in a namespace or in `$contracts`. |
| `axis` | A registered preset axis. A `bool` axis `X` has the members `X` and `no-X`, with a negation between them; a `categorical` axis has declared `$members` and no negation. An axis is also its own tag's declaration. |
| `facet` | A declared, exclusive set of groups (`publisher`, `family`). A build is in at most one group of each facet. A facet becomes required through a template class's `$required_facets`. |
| `resource` | One artifact: a `$file` (a relative path), its `$format`, an optional `$sha256`, `$size` and `$dtype`, its `$sources`, and, when sharded, its `$shards`; or a numbered set of files, templated (`$index_width`, `$count`, `$unpinned`). |
| `alias` | Another name for one entry: `$ref: {$path, $kind}`, a reference and the kind its target must have (never `alias`). It sits wherever a namespace can hold it, apart from what it names, and a lookup for its target's kind resolves through it. |

**Resources** are had from their `$sources`, in order. A `$url` names one file. A place serves
any file by its path: `$hub: {$repo, $revision}` (a Hugging Face repo at a revision, a
dataset's with `$dataset: true`, had from each of the catalog's Hub mirrors in order: the
builds of the `hf-mirror` contract, each stating its `origin`),
`$base_url` (a URL the file's `$file` is appended to), and `$local_dir: {$name, $default}`
(a directory another tool keeps its files in, which a caller can override by `$name`, else
the first of `$default`'s path templates that resolves). A sharded resource is one artifact:
its `$file` is the index, and `$shards` lists each shard's `$file`, `$sha256` and `$size`,
with sources of its own tried before the resource's places. Every file needs a source, so a
resource whose only sources are `$url`s gives each shard its own. A **templated** resource is
a numbered set of files with no index, a dataset's shards: its `$file` is their name's template
(`shard_{index}.parquet`), `$index_width` the zero-padded width of the index and `$count` how
many there are. `cargo catalog` pins it, listing each file in `$shards` in index order from its
`$hub`'s listing; `$unpinned: true` leaves it unpinned, its files had from its places. A
templated resource's slot is a slot per file to a loader, numbered by the index
(`shards.00000`). An update matches every field but `$sources`, and adds its new ones first.

**Revisions** are the other commits a build can be had at, a checkpoint suite's training
checkpoints say: `$revisions: {$repo, $at}` on the build, `$at` mapping each revision's name
(ASCII letters, digits, `-`, `_`, `.`; not `main`) to a commit. `row@revision` asks for one. The
build at a revision is the row with every resource that has a `$hub` source in `$repo` moved to
the commit, its other sources dropped (they serve the row's bytes), and its files pinned from
the Hub's listing at the commit when it is fetched; a resource from another repo stays as it is.
**A revision differs from its row only in its files:** its presets, tags, contract, `$args` and
license are the row's. A resource the listing doesn't pin (a small file) is cached under a name of
its own, `<resource>@<revision>`. The table is the build's own: an extending occurrence can't
bring one, and a template class has none.

**Types** are expressions. The primitives are `$` words: `$bool`, `$count`, `$number`,
`$text`, `$languages` (BCP 47 tags, with `*`) and `$object` (any object, unchecked). The forms
are `$` maps: `{$list: T}`, `{$map: T}`, `{$one_of: [..]}` and
`{$record: {field: {$type, $description, $optional}}}`. Any other string names a `type`
entry, resolved from where it is written; an expression may be written in place, or named. A
value is checked weakly: its base, and each declared record field present and of its type;
fields a record doesn't declare pass.

**Names** are `/`-separated paths. Each segment is a plain, unquoted YAML key, and only
ASCII is allowed. Collisions are kind-flat: a scope holds one entry per name, whatever
the kind, and a second occurrence of a name in its scope meets the first by its `$merge`. A
name may repeat in other scopes, above, below or beside, and a lookup by a shorter name takes
the spelling only one entry matches. Lookups ignore ASCII case, so a name is written in one case
throughout: a catalog that writes a name in another case than the stack, or than itself, is
refused.

**References** resolve from the entry they are written in. A relative reference written in
`a/b/c` names the first of `a/b/c/ref`, `a/b/ref`, `a/ref` and `ref` that is declared. A
leading `/` resolves from the root only. References resolve against the state, and a catalog
may not change what an earlier catalog's reference resolves to: a name nearer to it than what
it names would capture it, and is refused. Only a `replace` changes an entry. A template
class's references resolve where the class is written, not where its builds are.

**Memberships** are declared only by the member, through its naming scope and `$join`. A
member of a group by naming is in its naming scope's groups too, and in what each of them joins.
A `$join` puts the member in the joined group and in what that group joins, but not in the joined
group's naming scope: a build that joins the family `qwen/qwen3` is not, by that, in the
publisher `qwen`. A template class's `$join` applies to every build of the class.

**Presets** fold down the chain, root first. A preset with an inherited preset's name meets
it by its `$merge`: `update` (the default) merges its patch over the inherited one, `replace`
takes its place, and `deny` refuses it. A use of an axis
(`{$offers, $default}`, under `$axes`) may only narrow what the use above it offered. When it narrows,
the presets of the dropped members are pruned. An offer of one member is a fixed mode. The
tags implied by the axes used (`thinking: always | switch | never`) and by the facets
(`family: qwen/qwen3`) are computed, never written.

**Probes** read a build's files for its presets' values: `$probes` on a template class is a
list of `{$probe, $resource, $into, $token?}`, each a probe by name, the slot of the file it reads,
and where its findings go (`$common`, or presets by name). A build's probes are the nearest in its
chain that states any; each reads a slot of the build's contract. The catalog's builder runs them
as it builds a layer, skipping one whose slot the build binds nothing to, and a tool runs a class's
over a build it probes. A source build may state its own `$probes`, which the builder runs and
strips.

## The stack

`BunsenCatalogStack` imports catalogs one after another into one materialized state.
Importing a catalog applies its occurrences, in order, to the state, then validates the state
as a whole, and keeps the import only if it is clean. The state before was valid, so any
problem is the importing catalog's, and it is refused whole: the import is undone, and the
state is as it was. Queries read the state. The imported catalogs are kept as provenance: each
entry records the catalogs that declared, updated and replaced it.

An occurrence's `$merge` says how it meets an existing entry of its name:

- `deny`, the default, declares the name; an existing entry is a conflict.
- `update` updates it, as its kind defines:
  - a `namespace` adds its children, each of which meets any existing child by its own
    `$merge`, and may assert the `$facet` it expects;
  - a `build` carries only its `$kind` and children: it is a scope, through which its own
    entries (a resource it declares) are reached and updated;
  - a `resource` must match every field but `$sources`, and its new sources are tried first;
  - an `alias` takes the occurrence's `$ref` (and `$description`, when it has one): it is
    retargeted;
  - every other kind refuses it. A contract is the interface its loader is built against.
- `replace` substitutes the occurrence's own fields for the entry's, for every reference to
  it. The kind stays the same, and children are entries of their own.

A build can bind any resource in the state to a resource slot.
