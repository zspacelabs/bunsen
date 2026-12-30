# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

`bunsen-tool` continues `bunsen-asr`, whose speech to text is `bunsen-tool asr`; `bunsen-asr`'s history, to its last
release (0.41.0), is in [its changelog](https://github.com/zspacelabs/bunsen/blob/bunsen-asr-v0.41.0/crates/public/bunsen-asr/CHANGELOG.md).

## [Unreleased]

## [0.49.0](https://github.com/zspacelabs/bunsen/compare/bunsen-tool-v0.48.0...bunsen-tool-v0.49.0) - 2026-12-30

### Added

- *(bunsen, bunsen-tool)* [**breaking**] Caramel-2's community fine-tunes as rows, `pratos/caramel/caramel-2-hindi-marathi` and `ekremcet/caramel/caramel-2-tr`, each validated against its own caramel.py run ([#1605](https://github.com/zspacelabs/bunsen/pull/1605))
- *(bunsen, bunsen-tool)* [**breaking**] Caramel-2's best-of-N in `VoxCpmEngine`: batched candidates, the runaway cap, `CaramelBestOfScorer`; `--best-of` ([#1604](https://github.com/zspacelabs/bunsen/pull/1604))
- *(bunsen, bunsen-tool)* `OpusRoundTrip`, Caramel-2's release master's Opus step, under `ffmpeg`; skipped with a note without it ([#1603](https://github.com/zspacelabs/bunsen/pull/1603))
- *(bunsen-tool)* [**breaking**] Caramel-2 is `speech speak`'s default model ([#1601](https://github.com/zspacelabs/bunsen/pull/1601))
- *(bunsen, bunsen-tool)* [**breaking**] `TtsAudioStage`, the TTS driver's per-take master; Caramel-2's release master less Opus; `speech speak run --master release|none` ([#1600](https://github.com/zspacelabs/bunsen/pull/1600))
- *(bunsen-tool)* `--family caramel`: Caramel-2 through `speech speak`; `TtsFlowArgs` (`--tone`, `--flow-steps`, `--guidance-schedule`); `speech speak voices` lists Caramel's voices ([#1595](https://github.com/zspacelabs/bunsen/pull/1595))
- *(bunsen,bunsen-catalog)* `VoxCpmConstruct`, the `caramel` loader and the `cloudy/caramel/caramel-2` row ([#1586](https://github.com/zspacelabs/bunsen/pull/1586))

### Fixed

- *(bunsen-tool)* the default master's notes are info, not warnings ([#1615](https://github.com/zspacelabs/bunsen/pull/1615))

### Other

- *(bunsen-tool)* Caramel-2's best-of cost and its fast settings, as measured ([#1619](https://github.com/zspacelabs/bunsen/pull/1619))
- *(bunsen-tool)* the toy chats run at a 1024-token context ([#1618](https://github.com/zspacelabs/bunsen/pull/1618))
- the READMEs link the built Bunsen Modelopedia, not its book chapter ([#1614](https://github.com/zspacelabs/bunsen/pull/1614))
- *(bunsen, bunsen-tool)* [**breaking**] one catalog import per process, shared by every thread ([#1611](https://github.com/zspacelabs/bunsen/pull/1611))

## [0.48.0](https://github.com/zspacelabs/bunsen/compare/bunsen-tool-v0.47.0...bunsen-tool-v0.48.0) - 2026-12-21

### Added

- *(bunsen-tool)* [**breaking**] one `video` feature for video files and the live camera, and the README's builds as a table ([#1571](https://github.com/zspacelabs/bunsen/pull/1571))
- *(bunsen-tool)* [**breaking**] `--family mllama`: Llama 3.2 Vision chats and continues text, text only ([#1569](https://github.com/zspacelabs/bunsen/pull/1569))
- *(mllama)* [**breaking**] Mllama is a `DynCachedLm` and an entry of the LM kit table ([#1568](https://github.com/zspacelabs/bunsen/pull/1568))
- *(attention_lm)* `AttentionLmContractConfig`, the softmax-attention line's one contract ([#1556](https://github.com/zspacelabs/bunsen/pull/1556))
- *(bunsen, bunsen-tool)* [**breaking**] language model families as a table (`LmFamilySpec`); Llama 3.2 Vision rows to `meta/mllama` ([#1554](https://github.com/zspacelabs/bunsen/pull/1554))
- *(bunsen-tool)* [**breaking**] `video depth live` paced: a sampler, a processor and the display, each map shown one steady delay after its capture ([#1537](https://github.com/zspacelabs/bunsen/pull/1537))
- *(bunsen-tool)* live pacing parts for `video depth live`: the window time D, the paced sampler, the timed block frame source, the presentation clock ([#1535](https://github.com/zspacelabs/bunsen/pull/1535))
- *(bunsen-tool)* [**breaking**] `video depth live --view` defaults to `depth`; drop validation's unused `semver` dependency ([#1534](https://github.com/zspacelabs/bunsen/pull/1534))
- *(bunsen-tool)* [**breaking**] `video depth live`, a camera's depth in a preview window as it captures, the newest frame at a time ([#1533](https://github.com/zspacelabs/bunsen/pull/1533))
- *(bunsen-tool)* [**breaking**] `video depth run clip.mp4`, through bunsen's `ffmpeg` frame source: a video file's or a camera's frames from an `ffmpeg` binary over a pipe ([#1532](https://github.com/zspacelabs/bunsen/pull/1532))
- *(bunsen-tool)* [**breaking**] `video depth run`, a video's frames to a depth map per frame with Video Depth Anything, windowed or streaming ([#1531](https://github.com/zspacelabs/bunsen/pull/1531))
- *(bunsen)* [**breaking**] Video Depth Anything's six rows, relative and metric, validated against upstream over a committed CC0 clip ([#1529](https://github.com/zspacelabs/bunsen/pull/1529))
- *(bunsen)* [**breaking**] Depth Anything V2's metric heads and their six rows, validated against transformers ([#1524](https://github.com/zspacelabs/bunsen/pull/1524))
- *(catalog)* Depth Anything V2's relative rows and their validation family against transformers ([#1523](https://github.com/zspacelabs/bunsen/pull/1523))
- *(bunsen)* [**breaking**] a depth card's kind and map-to-source resize; DPT's fit-to-multiple transform and the unaliased cubic ([#1521](https://github.com/zspacelabs/bunsen/pull/1521))
- *(bunsen)* the accelerator features turn on `cube-kernels`; fusion through bunsen's `fusion` ([#1509](https://github.com/zspacelabs/bunsen/pull/1509))
- *(errors)* [**breaking**] the brief report, advice as help, and the binaries' exit codes ([#1472](https://github.com/zspacelabs/bunsen/pull/1472))
- *(images)* the renderings over `SourceMap<T>`: depth ramp, class palette, overlay, instance masks ([#1460](https://github.com/zspacelabs/bunsen/pull/1460))
- *(catalog)* a namespace's bare name is the entry of its name it declares ([#1430](https://github.com/zspacelabs/bunsen/pull/1430))
- [**breaking**] every `--model` and fetch name is a lookup expression; `--help` orients to it ([#1429](https://github.com/zspacelabs/bunsen/pull/1429))
- *(bunsen-tool)* [**breaking**] the flag fixes: diarize chooses, generate decodes as chat, `devices --audio`, `--out` / `--format` ([#1427](https://github.com/zspacelabs/bunsen/pull/1427))
- *(bunsen-tool)* `images probe`: a catalog extension for a timm repo's classifier ([#1418](https://github.com/zspacelabs/bunsen/pull/1418))
- *(bunsen-tool)* `speech probe`: a catalog extension for a Hub repo's speech model ([#1415](https://github.com/zspacelabs/bunsen/pull/1415))
- *(bunsen-tool)* probe binds slots by the declared formats; `--file`, `--arg` ([#1413](https://github.com/zspacelabs/bunsen/pull/1413))
- *(bunsen-tool)* `language probe`: a catalog extension for a Hub repo's language model ([#1411](https://github.com/zspacelabs/bunsen/pull/1411))
- *(catalog)* [**breaking**] the process catalog, and `--catalog-ext-path` / `--catalog-ext-yaml` ([#1405](https://github.com/zspacelabs/bunsen/pull/1405))
- *(bunsen-tool)* [**breaking**] the top level by kit area: `images`, `language`, `speech` ([#1403](https://github.com/zspacelabs/bunsen/pull/1403))
- *(bunsen-tool)* [**breaking**] the `images *` runs choose their model like every run ([#1400](https://github.com/zspacelabs/bunsen/pull/1400))
- *(images)* dense prediction kit tables; one image `list` and `fetch` ([#1393](https://github.com/zspacelabs/bunsen/pull/1393))
- *(builds)* `KitFactory`, a kit's pretrained pathway type-erased ([#1391](https://github.com/zspacelabs/bunsen/pull/1391))
- *(bunsen-tool)* [**breaking**] one `list`: the shared row, ASR's file lines, the providers' own notes ([#1387](https://github.com/zspacelabs/bunsen/pull/1387))
- *(bunsen-tool)* [**breaking**] one `fetch`: `--verify`, provenance and the fit hold on every task ([#1386](https://github.com/zspacelabs/bunsen/pull/1386))
- *(bunsen-app)* [**breaking**] one `PresetArgs`; `--preset a,b` and `--on`/`--off` everywhere ([#1384](https://github.com/zspacelabs/bunsen/pull/1384))
- *(bunsen-app)* `ModelRunArgs`, a model run's four flag groups as one ([#1382](https://github.com/zspacelabs/bunsen/pull/1382))
- *(builds)* `BuildFactory::rows` and `::fetch`; the tool's copies go ([#1381](https://github.com/zspacelabs/bunsen/pull/1381))
- *(bunsen-tool)* `images depth`, a depth per pixel ([#1365](https://github.com/zspacelabs/bunsen/pull/1365))
- *(bunsen-tool)* `images segment`, a class per pixel ([#1356](https://github.com/zspacelabs/bunsen/pull/1356))
- *(images)* mask outlines; `images detect run --masks polygons` ([#1348](https://github.com/zspacelabs/bunsen/pull/1348))
- *(bunsen-tool)* `images detect run --masks`, a segmenter's masks as PNGs or a label map ([#1347](https://github.com/zspacelabs/bunsen/pull/1347))
- *(yolo)* the five `YOLO26` segmenter rows ([#1345](https://github.com/zspacelabs/bunsen/pull/1345))
- *(bunsen-tool)* `images detect run --mode`, a detector's way to read its maps ([#1336](https://github.com/zspacelabs/bunsen/pull/1336))
- *(yolo)* the five `YOLO26` detector rows ([#1334](https://github.com/zspacelabs/bunsen/pull/1334))
- *(yolo)* `YOLO26`'s detection table, with two tower copies; a detection card's named modes ([#1333](https://github.com/zspacelabs/bunsen/pull/1333))
- *(yolo)* the five `YOLO11` detector rows ([#1327](https://github.com/zspacelabs/bunsen/pull/1327))
- *(bunsen-tool)* [**breaking**] `images`, one command per image task: `images classify`, `images embed`, `images detect` ([#1325](https://github.com/zspacelabs/bunsen/pull/1325))
- *(bunsen-tool)* `detect`, objects in images with a YOLO detector ([#1323](https://github.com/zspacelabs/bunsen/pull/1323))
- *(yolo)* the five `YOLO26` classifier rows, on `YOLO11`'s graph ([#1308](https://github.com/zspacelabs/bunsen/pull/1308))
- *(yolo)* the five `YOLO11` classifier rows, through narrow pairs, nested aggregations and an attention aggregation ([#1307](https://github.com/zspacelabs/bunsen/pull/1307))
- *(yolo)* the five `YOLOv8` classifier rows, and the kit's pretrained pathway ([#1297](https://github.com/zspacelabs/bunsen/pull/1297))

### Fixed

- *(bunsen, bunsen-app)* `video depth live` on macOS: builds, and opens an `avfoundation` camera at a rate it offers ([#1542](https://github.com/zspacelabs/bunsen/pull/1542))
- *(bunsen-tool)* `generate`'s family before its presets; `tts list` ids ([#1368](https://github.com/zspacelabs/bunsen/pull/1368))
- *(bunsen-tool)* `summary --kind` takes every listed kind ([#1367](https://github.com/zspacelabs/bunsen/pull/1367))

### Other

- *(mllama)* Llama 3.2 Vision decodes through the driver's path, and chats text against transformers ([#1570](https://github.com/zspacelabs/bunsen/pull/1570))
- *(attention_lm, hybrid_lm)* describe the two architecture kits as they are ([#1567](https://github.com/zspacelabs/bunsen/pull/1567))
- *(hybrid_lm)* [**breaking**] the Qwen3.5 and Olmicro loaders move into the `hybrid_lm` kit ([#1566](https://github.com/zspacelabs/bunsen/pull/1566))
- *(attention_lm)* [**breaking**] the Llama, Qwen3 and OLMoE loaders move into the `attention_lm` kit ([#1561](https://github.com/zspacelabs/bunsen/pull/1561))
- *(qwen3)* [**breaking**] the Qwen3 layout reads into `AttentionLmContractConfig`; `Qwen3ContractConfig` removed ([#1558](https://github.com/zspacelabs/bunsen/pull/1558))
- [**breaking**] fallible constructors named try_new/try_with_*; infallible default factories; DynTensor bounds its rank at wrap time ([#1494](https://github.com/zspacelabs/bunsen/pull/1494))
- [**breaking**] Result-returning lookups and checks named try_/check_; panicking test helpers assert_* ([#1493](https://github.com/zspacelabs/bunsen/pull/1493))
- *(errors)* [**breaking**] fallible functions under panicking names become `try_x` ([#1478](https://github.com/zspacelabs/bunsen/pull/1478))
- *(errors)* [**breaking**] `data`'s `try_validate`s, `tokenizers` errors as causes, `WeightsCacheArgs::try_init` ([#1477](https://github.com/zspacelabs/bunsen/pull/1477))
- *(errors)* [**breaking**] `with_message`, `with_help`, and `ForeignResultExt` for foreign errors ([#1469](https://github.com/zspacelabs/bunsen/pull/1469))
- *(errors)* [**breaking**] the written rules, and the sites they move ([#1466](https://github.com/zspacelabs/bunsen/pull/1466))
- *(errors)* [**breaking**] `BunsenErrorCategory` and `BunsenBlame`: what happened, and who must change ([#1464](https://github.com/zspacelabs/bunsen/pull/1464))
- *(images)* [**breaking**] `SourceMap<T>`, under `DepthMap`, `ClassMap` and the instance masks ([#1459](https://github.com/zspacelabs/bunsen/pull/1459))
- *(images)* [**breaking**] `ImageModelCard::tasks`; the dense drivers' shared steps ([#1457](https://github.com/zspacelabs/bunsen/pull/1457))
- *(kits)* [**breaking**] kit tags in snake case: `swin_v1`, `swin_v2`, `qwen3_5`, `yolo_cls`, `yolo_det`, `yolo_sem`, `yolo_depth` ([#1448](https://github.com/zspacelabs/bunsen/pull/1448))
- *(catalog)* [**breaking**] `qwen3.5` and `sortformer-v2` name what they cover ([#1431](https://github.com/zspacelabs/bunsen/pull/1431))
- *(tts)* [**breaking**] how a TTS model speaks is its policy; the behaviour flags go ([#1428](https://github.com/zspacelabs/bunsen/pull/1428))
- *(bunsen-tool)* [**breaking**] the module tree is the command tree; command types are named by their paths ([#1425](https://github.com/zspacelabs/bunsen/pull/1425))
- *(bunsen-tool)* [**breaking**] one `ModelTask` over every task's list, fetch and choice; images scope by `--family`; `images embed list | fetch` ([#1423](https://github.com/zspacelabs/bunsen/pull/1423))
- [**breaking**] `hf:` refs go; a model outside the catalog loads from a probed extension ([#1422](https://github.com/zspacelabs/bunsen/pull/1422))
- [**breaking**] the remaining prefab tables go; a model's geometry is its catalog entry's ([#1421](https://github.com/zspacelabs/bunsen/pull/1421))
- *(catalog)* [**breaking**] a `language` list names what a model handles well; `"*"` goes; probes take the card's ([#1420](https://github.com/zspacelabs/bunsen/pull/1420))
- *(bunsen-tool)* [**breaking**] Whisper's flags are the only ASR family flags ([#1404](https://github.com/zspacelabs/bunsen/pull/1404))
- *(bunsen)* [**breaking**] model selection's clap-free half in core, its flags in `bunsen-app` ([#1402](https://github.com/zspacelabs/bunsen/pull/1402))
- *(bunsen-tool)* `summary` reads the kit tables ([#1399](https://github.com/zspacelabs/bunsen/pull/1399))
- *(speech)* the speech kits' tables; `TtsFamily` and `AsrKit` read them ([#1398](https://github.com/zspacelabs/bunsen/pull/1398))
- *(bunsen-tool)* a model menu carries each build's family ([#1397](https://github.com/zspacelabs/bunsen/pull/1397))
- *(bunsen-tool)* [**breaking**] one `LmFamily` over the LM table; a repo's family from its config ([#1396](https://github.com/zspacelabs/bunsen/pull/1396))
- *(chat)* [**breaking**] `DynCachedLm`, one chat over any kit's model ([#1394](https://github.com/zspacelabs/bunsen/pull/1394))
- *(bunsen-tool)* `images::output`, the image runs' shared flags and files ([#1389](https://github.com/zspacelabs/bunsen/pull/1389))
- *(bunsen)* [**breaking**] one rendering of a build's presets, facts and dtypes ([#1388](https://github.com/zspacelabs/bunsen/pull/1388))
- *(bunsen-tool)* `SamplingArgs`, chat's and generate's decoding flags once ([#1385](https://github.com/zspacelabs/bunsen/pull/1385))
- *(bunsen-tool)* one choose pipeline, one `--ignore-fit` ([#1383](https://github.com/zspacelabs/bunsen/pull/1383))
- stale indexes and docs, tool and kits ([#1372](https://github.com/zspacelabs/bunsen/pull/1372))

## [0.47.0](https://github.com/zspacelabs/bunsen/compare/bunsen-tool-v0.46.0...bunsen-tool-v0.47.0) - 2026-12-03

### Added

- *(bunsen-tool)* every model listing shows the license, and a load logs it ([#1278](https://github.com/zspacelabs/bunsen/pull/1278))
- *(bunsen-tool)* an `asr` preset's model is held to the device ([#1265](https://github.com/zspacelabs/bunsen/pull/1265))
- *(bunsen-tool)* `chat`, `tts` and `decide fetch` choose as their runs do, held to the device ([#1264](https://github.com/zspacelabs/bunsen/pull/1264))
- *(bunsen-tool)* `--model list` and `tts voices` hold to the device as a run does ([#1263](https://github.com/zspacelabs/bunsen/pull/1263))
- *(bunsen-tool)* `chat family olmo`, the OLMoE chat models under their Tulu templates ([#1257](https://github.com/zspacelabs/bunsen/pull/1257))
- *(olmo)* the six OLMoE rows, `olmoe-lm`, and their branches as revisions ([#1255](https://github.com/zspacelabs/bunsen/pull/1255))
- *(qwen)* Qwen3-235B-A22B, Qwen3-Coder-480B-A35B, Qwen3.5-122B-A10B and -397B-A17B rows, header-checked ([#1247](https://github.com/zspacelabs/bunsen/pull/1247))
- *(bunsen-tool)* `generate`, a text continued by a base model; `--model row@revision` ([#1243](https://github.com/zspacelabs/bunsen/pull/1243))
- *(chat)* `strftime_now` in chat templates, as `transformers` provides it ([#1210](https://github.com/zspacelabs/bunsen/pull/1210))
- *(chat)* a message's content as typed parts, for a template that reads them (Llama Guard 3 1B's) ([#1209](https://github.com/zspacelabs/bunsen/pull/1209))
- *(llama)* the pretrained Llama checkpoints, Llama 2 to 3.2 and Llama Guard 3, and `chat family llama` ([#1208](https://github.com/zspacelabs/bunsen/pull/1208))
- *(qwen3_5)* the Qwen3.5-35B-A3B rows, checked by their first four layers on a card ([#1199](https://github.com/zspacelabs/bunsen/pull/1199))
- *(bunsen-tool)* refuse a model too large for the device, named or not, before fetching it ([#1198](https://github.com/zspacelabs/bunsen/pull/1198))
- *(qwen3)* the Qwen3-30B-A3B rows, checked on the CPU by `load` and `smoke` ([#1196](https://github.com/zspacelabs/bunsen/pull/1196))
- *(bunsen-tool)* a model a command chooses, not names, fits three quarters of its device ([#1195](https://github.com/zspacelabs/bunsen/pull/1195))
- *(xcit)* 42 timm hub rows, in the image kits' table, with three validation rows ([#1184](https://github.com/zspacelabs/bunsen/pull/1184))
- *(cait)* 10 timm hub rows, in the image kits' table, with three validation rows ([#1176](https://github.com/zspacelabs/bunsen/pull/1176))
- *(beit)* 13 timm hub rows, in the image kits' table, with three validation rows ([#1166](https://github.com/zspacelabs/bunsen/pull/1166))

### Fixed

- *(bunsen-tool)* an empty choice names the `fits` stage, its budget and `--ignore-fit` ([#1277](https://github.com/zspacelabs/bunsen/pull/1277))
- *(bunsen-app)* a backend feature turns on bunsen's, so a GPU reports its memory and a chosen model is held to it ([#1262](https://github.com/zspacelabs/bunsen/pull/1262))
- *(bunsen-tool)* the speech-only build compiles; CI checks each of bunsen-tool's features alone ([#1261](https://github.com/zspacelabs/bunsen/pull/1261))

### Other

- The Bunsen Modelopedia, by its full name, and linked from the READMEs' Models blocks ([#1272](https://github.com/zspacelabs/bunsen/pull/1272))
- *(bunsen-tool)* the README describes `catalog` and its two queries, and the cache's operations, `gc` most ([#1271](https://github.com/zspacelabs/bunsen/pull/1271))
- *(olmo)* the kit's Olmicro-only items named `Olmicro…` ([#1250](https://github.com/zspacelabs/bunsen/pull/1250))

## [0.46.0](https://github.com/zspacelabs/bunsen/compare/bunsen-tool-v0.45.0...bunsen-tool-v0.46.0) - 2026-11-29

### Added

- *(cache)* `cache gc`, removing what no load needs ([#1094](https://github.com/zspacelabs/bunsen/pull/1094))
- *(cache)* [**breaking**] `ConvertedWeights`, a policy for converted copies, in place of the bool ([#1090](https://github.com/zspacelabs/bunsen/pull/1090))
- *(sknet)* the SKNet kit, timm's Selective Kernel Networks on the generic conv net ([#1053](https://github.com/zspacelabs/bunsen/pull/1053))
- *(resnest)* the ResNeSt kit, timm's ResNeSt on the generic conv net ([#1051](https://github.com/zspacelabs/bunsen/pull/1051))
- *(res2net)* the Res2Net kit, timm's Res2Net and Res2NeXt on the generic conv net ([#1049](https://github.com/zspacelabs/bunsen/pull/1049))
- *(vit)* the 11 hybrid ViT rows, three validated against timm ([#1046](https://github.com/zspacelabs/bunsen/pull/1046))
- *(bunsen-tool)* `classify` and `embed` load the ResNetV2 and BiT checkpoints ([#1040](https://github.com/zspacelabs/bunsen/pull/1040))
- *(regnet)* RegNetV and RegNetZ, with pre-activation units, units with no residual and a final conv ([#1035](https://github.com/zspacelabs/bunsen/pull/1035))
- *(bunsen-tool)* `classify` and `embed` load the RegNet checkpoints ([#1034](https://github.com/zspacelabs/bunsen/pull/1034))
- *(vit)* BEiT3's sub-LN norms, and its rows ([#1029](https://github.com/zspacelabs/bunsen/pull/1029))
- *(vit)* gated MLPs, RMS norms and the bias-free projections; AIMv2 and the giant DINOv2 ([#1028](https://github.com/zspacelabs/bunsen/pull/1028))
- *(vit)* the attention pool (`map`), and the SigLIP and SigLIP 2 towers ([#1027](https://github.com/zspacelabs/bunsen/pull/1027))
- *(vit)* 143 timm rows on the generated prefabs, and eight validation rows ([#1026](https://github.com/zspacelabs/bunsen/pull/1026))
- *(bunsen-tool)* `classify` and `embed` load the Swin V1 and V2 checkpoints ([#1017](https://github.com/zspacelabs/bunsen/pull/1017))
- *(deit)* the `deit` kit: `DeiT` and `DeiT` III, distilled and plain ([#999](https://github.com/zspacelabs/bunsen/pull/999))
- *(bunsen-tool)* `classify` and `embed` load the ViTs too ([#998](https://github.com/zspacelabs/bunsen/pull/998))
- *(catalog)* ImageNet's 12k and 21k label sets; timm rows bind their head's labels ([#992](https://github.com/zspacelabs/bunsen/pull/992))
- *(resnet)* [**breaking**] ResNet-RS, the strided conv stem pool ([#989](https://github.com/zspacelabs/bunsen/pull/989))
- *(resnet)* [**breaking**] anti-aliased downsampling, blur and average pools (the AA- and Blur-ResNets) ([#988](https://github.com/zspacelabs/bunsen/pull/988))
- *(resnet)* [**breaking**] channel attention, squeeze-excite and ECA (the SE- and ECA-ResNets) ([#987](https://github.com/zspacelabs/bunsen/pull/987))
- *(resnet)* [**breaking**] deep and tiered stems, and average-pool shortcuts (the C, D, S and T variants) ([#986](https://github.com/zspacelabs/bunsen/pull/986))
- *(resnet)* [**breaking**] grouped and widened bottlenecks: `ResNeXt` and wide `ResNet` ([#985](https://github.com/zspacelabs/bunsen/pull/985))
- *(resnet)* [**breaking**] timm's `in_chans` and `channels`, and the group norm (`resnet50_gn`) ([#984](https://github.com/zspacelabs/bunsen/pull/984))
- *(catalog-builder)* `cargo catalog timm-rows`: a kit's timm hub rows, from the Hub ([#983](https://github.com/zspacelabs/bunsen/pull/983))
- *(bunsen-tool)* `classify` and `embed`: images with timm and torchvision checkpoints ([#978](https://github.com/zspacelabs/bunsen/pull/978))

### Fixed

- *(language)* [**breaking**] foreign errors are causes; `try_init`, `try_stack`, `SearchConfig::try_validate` ([#1077](https://github.com/zspacelabs/bunsen/pull/1077))

### Other

- *(tool)* [**breaking**] catalog selection as `--select` expressions; `--model list` and `--select-help` ([#1145](https://github.com/zspacelabs/bunsen/pull/1145))
- *(language)* [**breaking**] the LM kits on the image template: `contract.rs`, prefabs in `pretrained` ([#1120](https://github.com/zspacelabs/bunsen/pull/1120))
- *(language)* [**breaking**] Qwen3, Gemma and Qwen3.5 load to `LmDecoderModel` itself ([#1119](https://github.com/zspacelabs/bunsen/pull/1119))
- *(language)* [**breaking**] an LM kit's policy over the generic decoder is `{Family}ContractConfig` ([#1118](https://github.com/zspacelabs/bunsen/pull/1118))
- no code in the other crates' `mod.rs` files ([#1115](https://github.com/zspacelabs/bunsen/pull/1115))
- *(config)* literal defaults are written as literals ([#1112](https://github.com/zspacelabs/bunsen/pull/1112))
- *(tts)* [**breaking**] one `TtsStop`; the take plumbing both engines repeated, once in `tts::driver` ([#1105](https://github.com/zspacelabs/bunsen/pull/1105))
- *(speech)* [**breaking**] one speech kit layout: engines in `driver`, front ends in `blocks` ([#1103](https://github.com/zspacelabs/bunsen/pull/1103))
- *(whisper)* [**breaking**] Whisper's driver files laid out as the other kits' ([#1100](https://github.com/zspacelabs/bunsen/pull/1100))
- *(whisper)* [**breaking**] Whisper's engine is built engine-first, as every ASR engine is ([#1099](https://github.com/zspacelabs/bunsen/pull/1099))
- *(speech)* [**breaking**] one ASR engine shell: `construct`, no zero window, a shared speaker cut ([#1098](https://github.com/zspacelabs/bunsen/pull/1098))
- *(images)* [**breaking**] one type-erased image-kit table; `bunsen-tool` and the timm validation drive from it ([#1088](https://github.com/zspacelabs/bunsen/pull/1088))
- *(assertions)* `expect_variant!`, `assert_config_eq`, `assert_rekeys` ([#1064](https://github.com/zspacelabs/bunsen/pull/1064))
- *(assertions)* `assert_scalar_close`, integer and boolean readbacks; hand-written checks use them ([#1063](https://github.com/zspacelabs/bunsen/pull/1063))
- *(matching)* the matcher core in `support::testing::matching`; a shorthand per error kind; `constraint` ([#1062](https://github.com/zspacelabs/bunsen/pull/1062))

## [0.45.0](https://github.com/zspacelabs/bunsen/compare/bunsen-tool-v0.44.0...bunsen-tool-v0.45.0) - 2026-11-24

### Added

- *(bunsen-tool)* `tts run --stream`, played as it is spoken ([#960](https://github.com/zspacelabs/bunsen/pull/960))
- *(cache)* converted weights, kept by the cache and loaded instead of the checkpoint ([#947](https://github.com/zspacelabs/bunsen/pull/947))
- *(app)* --cpus pins an accelerator's process under one L3 cache ([#942](https://github.com/zspacelabs/bunsen/pull/942))

### Other

- *(tts)* speech as a stream, in the book, the speech kits and the tool ([#962](https://github.com/zspacelabs/bunsen/pull/962))
- *(bunsen-tool)* how to clone a voice for tts ([#949](https://github.com/zspacelabs/bunsen/pull/949))

## [0.44.0](https://github.com/zspacelabs/bunsen/compare/bunsen-tool-v0.43.0...bunsen-tool-v0.44.0) - 2026-11-23

### Added

- *(bunsen-tool)* `tts collect-voice --record`, a clip from the microphone ([#899](https://github.com/zspacelabs/bunsen/pull/899))
- *(bunsen-tool)* [**breaking**] `tts collect-voice`, `tts build-voice` and `tts clone` ([#896](https://github.com/zspacelabs/bunsen/pull/896))
- *(zonos3)* stock voices speak by reference codes or by embedding ([#892](https://github.com/zspacelabs/bunsen/pull/892))

### Other

- *(signal)* [**breaking**] `StreamingResampler` in `ops::signal::resample`, on the shared kernels; `support::audio` is file I/O ([#903](https://github.com/zspacelabs/bunsen/pull/903))

## [0.43.0](https://github.com/zspacelabs/bunsen/compare/bunsen-tool-v0.42.0...bunsen-tool-v0.43.0) - 2026-11-22

### Added

- *(qwen3_asr)* [**breaking**] the front end is read from the model's feature-extractor file ([#846](https://github.com/zspacelabs/bunsen/pull/846))
- *(bunsen-tool)* [**breaking**] `tts run`'s normalizer specs and each family's own flags ([#780](https://github.com/zspacelabs/bunsen/pull/780))
- *(bunsen-tool)* [**breaking**] `tts` across every TTS family ([#779](https://github.com/zspacelabs/bunsen/pull/779))
- *(tts)* long text spoken as several takes ([#777](https://github.com/zspacelabs/bunsen/pull/777))
- *(tts)* [**breaking**] the TTS driver core, with ZONOS3 as its first engine ([#776](https://github.com/zspacelabs/bunsen/pull/776))
- *(bunsen-tool)* `text normalize` and `text normalizers` ([#754](https://github.com/zspacelabs/bunsen/pull/754))
- *(text)* Zyphra's normalizer behind `TextNormalizer`; ZONOS3 normalizes through it ([#752](https://github.com/zspacelabs/bunsen/pull/752))
- *(bunsen-tool)* `--min-precision` on every command that loads a model ([#732](https://github.com/zspacelabs/bunsen/pull/732))
- *(bunsen-tool)* `tts voices`, the stock voices without the model ([#727](https://github.com/zspacelabs/bunsen/pull/727))

### Other

- *(deps)* drop unused workspace dependencies ([#885](https://github.com/zspacelabs/bunsen/pull/885))
- the READMEs and the book introduce bunsen's development pipeline ([#884](https://github.com/zspacelabs/bunsen/pull/884))
- *(kits)* [**breaking**] the decoder-only language models are `language::generation` ([#852](https://github.com/zspacelabs/bunsen/pull/852))
- *(kits)* [**breaking**] the decision models are `language::decision` ([#851](https://github.com/zspacelabs/bunsen/pull/851))
- *(zonos3)* [**breaking**] ZONOS3's files move to `zonos3::interop::zonos` ([#806](https://github.com/zspacelabs/bunsen/pull/806))
- *(qwen3_tts)* [**breaking**] Qwen3-TTS's files move to `qwen3_tts::interop::qwen_tts`, the interop pilot ([#798](https://github.com/zspacelabs/bunsen/pull/798))
- crutcher/tts voice info ([#729](https://github.com/zspacelabs/bunsen/pull/729))
- crutcher/tts play ([#726](https://github.com/zspacelabs/bunsen/pull/726))
- crutcher/tts tool ([#725](https://github.com/zspacelabs/bunsen/pull/725))
- [**breaking**] the windowed-sinc `Resampler` moves to bunsen's `support::audio` ([#723](https://github.com/zspacelabs/bunsen/pull/723))

## [0.42.0](https://github.com/zspacelabs/bunsen/compare/bunsen-tool-v0.41.0...bunsen-tool-v0.42.0) - 2026-11-13

### Added

- *(bunsen-tool)* [**breaking**] `summary` replaces `card` ([#695](https://github.com/zspacelabs/bunsen/pull/695))
- *(builds)* BuildSummary — log which build a load ran, without its config ([#693](https://github.com/zspacelabs/bunsen/pull/693))
- *(resources)* provider descriptions, Hub mirrors, digest-filed downloads, and the cards rebuilt ([#686](https://github.com/zspacelabs/bunsen/pull/686))
- *(bunsen-tool)* [**breaking**] chat, decide and ASR choose on the catalog pipeline ([#679](https://github.com/zspacelabs/bunsen/pull/679))
- *(pretrained)* [**breaking**] the kits load from the built-in catalog ([#678](https://github.com/zspacelabs/bunsen/pull/678))
- *(catalog)* the built-in catalog crate, and ryl YAML across the tree ([#677](https://github.com/zspacelabs/bunsen/pull/677))
- *(catalog)* the build catalog and its document format ([#676](https://github.com/zspacelabs/bunsen/pull/676))
- *(bunsen-tool)* [**breaking**] the ASR presets choose their models by selection; the table's points, fallback and defaults go ([#666](https://github.com/zspacelabs/bunsen/pull/666))
- *(bunsen-tool)* [**breaking**] decide chooses its checkpoint by selection; the README documents `--select` ([#663](https://github.com/zspacelabs/bunsen/pull/663))
- *(bunsen-tool)* [**breaking**] chat chooses its checkpoint by selection: `--select` (`--model`, an alias) and `--patch` ([#662](https://github.com/zspacelabs/bunsen/pull/662))
- *(bunsen-tool)* `select`, choosing a model by its tags: `--select`, selection expressions, defaults and named selections ([#660](https://github.com/zspacelabs/bunsen/pull/660))
- *(tokens)* [**breaking**] every chat tokenizer is bunsen's `BunsenTokenizer`; bunsen-tool's command trees named by command path ([#656](https://github.com/zspacelabs/bunsen/pull/656))
- *(bunsen)* [**breaking**] one `store` feature reads every checkpoint format ([#647](https://github.com/zspacelabs/bunsen/pull/647))
- *(bunsen-tool)* [**breaking**] `asr` is the `speech` feature, on by default; bunsen-tool and bunsen-app no longer take bunsen's defaults ([#646](https://github.com/zspacelabs/bunsen/pull/646))
- *(tool)* [**breaking**] turn-boundary snapshots, so a hybrid model's chat prefills from the last user turn ([#632](https://github.com/zspacelabs/bunsen/pull/632))
- *(tool)* [**breaking**] Qwen3.5 chat, `bunsen-tool chat family qwen3.5`; a hybrid decode cache rewinds by resetting ([#631](https://github.com/zspacelabs/bunsen/pull/631))
- *(tool)* `HfTokenizer` adds a `tokenizer_config.json`'s added tokens, as `transformers` does ([#618](https://github.com/zspacelabs/bunsen/pull/618))
- *(tool)* `bunsen-tool decide`, typed questions answered by a Laya decision model ([#603](https://github.com/zspacelabs/bunsen/pull/603))
- *(tokens)* [**breaking**] `kits::support::tokens::Tokenizer`, the encoding seam beside `Detokenizer` ([#599](https://github.com/zspacelabs/bunsen/pull/599))
- [**breaking**] the chat template is a preset field; Gemma's family states one for the rows without ([#559](https://github.com/zspacelabs/bunsen/pull/559))
- *(gemma)* the turn's end is probed into Gemma's stop tokens; probes accumulate ([#557](https://github.com/zspacelabs/bunsen/pull/557))
- *(bunsen-tool)* chat with Gemma: `ChatTokenizer`, `HfTokenizer`, and one chat backend for stacked language models ([#555](https://github.com/zspacelabs/bunsen/pull/555))
- [**breaking**] `DecoderCache` and `StackedLm`, the generic cached decode; Qwen3 on them ([#537](https://github.com/zspacelabs/bunsen/pull/537))
- *(bunsen-tool)* [**breaking**] `chat` drops `--precision`, `--float-dtype` and `--int-dtype`; the load policy picks the precision ([#524](https://github.com/zspacelabs/bunsen/pull/524))
- *(bunsen-tool)* `chat --stats` names the model: its lookup expression, on a line of its own ([#523](https://github.com/zspacelabs/bunsen/pull/523))
- [**breaking**] `LoadPolicy`: a load's dtype policy, named by intent at the call site; Qwen3's hook resolves it ([#520](https://github.com/zspacelabs/bunsen/pull/520))
- what a device does with each float dtype: `burner::dtypes` and `bunsen-tool devices` ([#515](https://github.com/zspacelabs/bunsen/pull/515))
- *(bunsen-tool)* a profile command's `--model` runs in the family that lists it ([#507](https://github.com/zspacelabs/bunsen/pull/507))
- *(bunsen-tool)* the listings and the card show each model's presets ([#502](https://github.com/zspacelabs/bunsen/pull/502))
- *(bunsen-tool)* "did you mean?" on a name no table has ([#501](https://github.com/zspacelabs/bunsen/pull/501))
- *(bunsen-tool)* [**breaking**] the policy flags and `--opt` are gone: a model's settings are its expression's ([#500](https://github.com/zspacelabs/bunsen/pull/500))
- *(bunsen-tool)* [**breaking**] the VAD is a slot: `--vad <expr>`, an error where no VAD runs; `VAD_MODEL` gone ([#499](https://github.com/zspacelabs/bunsen/pull/499))
- *(bunsen-tool)* [**breaking**] `--preset` everywhere: a model's presets on every command, and `asr presets` for the profiles ([#497](https://github.com/zspacelabs/bunsen/pull/497))
- *(bunsen-tool)* [**breaking**] `bunsen-tool chat chat` is `chat repl` ([#493](https://github.com/zspacelabs/bunsen/pull/493))
- *(qwen3)* [**breaking**] Qwen3's generation is presets: probed from `generation_config.json`, a `thinking-mode` axis, held to the chat template ([#492](https://github.com/zspacelabs/bunsen/pull/492))
- *(speech)* [**breaking**] Parakeet's, Qwen3-ASR's and Voxtral's stream policies are what their presets resolve ([#490](https://github.com/zspacelabs/bunsen/pull/490))
- *(whisper)* [**breaking**] Whisper's decode policy is presets: a `task` axis on the multilingual checkpoints ([#489](https://github.com/zspacelabs/bunsen/pull/489))
- *(sortformer)* [**breaking**] Sortformer's latencies and post-processing are family presets ([#488](https://github.com/zspacelabs/bunsen/pull/488))
- *(silero)* [**breaking**] Silero's VAD policy is presets: `silero/vad-16k[silero]` and `[faster-whisper]` ([#486](https://github.com/zspacelabs/bunsen/pull/486))
- *(pretrained)* [**breaking**] sizes and dtypes are fields, not prose: the card and listings render them ([#479](https://github.com/zspacelabs/bunsen/pull/479))
- *(qwen3)* `qwen/qwen3-4b-saferl` and `qwen/qwen3guard-gen-{0.6b,4b,8b}` by name ([#463](https://github.com/zspacelabs/bunsen/pull/463))
- *(qwen3)* `qwen/qwen3-8b` and `qwen/qwen3-8b-base` by name, the `qwen3-8b` prefab; held to `transformers` in bf16 on CUDA ([#462](https://github.com/zspacelabs/bunsen/pull/462))
- *(bunsen-tool)* `bunsen-tool card`, the build, its cache and the models it knows, as YAML or JSON; the READMEs carry its models card ([#456](https://github.com/zspacelabs/bunsen/pull/456))
- *(validation)* [**breaking**] Qwen3-ASR by profile; the cache records when a file was last used, and `cache clear --age` ([#453](https://github.com/zspacelabs/bunsen/pull/453))
- *(bunsen-tool)* [**breaking**] `bunsen-tool chat`; bunsen-chat's library is `bunsen_tool::chat` ([#447](https://github.com/zspacelabs/bunsen/pull/447))
- *(bunsen-tool)* [**breaking**] `bunsen-tool`, bunsen's models on the command line; `bunsen-asr` is `bunsen-tool asr`, and its cache `bunsen-tool cache` ([#446](https://github.com/zspacelabs/bunsen/pull/446))

### Fixed

- *(bunsen-tool)* "did you mean" matches a bare name without its group, as the table answers it ([#530](https://github.com/zspacelabs/bunsen/pull/530))
- *(bunsen-tool)* `card --policies` lists a preset set's presets under `modes` ([#512](https://github.com/zspacelabs/bunsen/pull/512))
- *(bunsen-tool)* `card --policies` writes a preset's name before its description ([#511](https://github.com/zspacelabs/bunsen/pull/511))
- *(pretrained)* a lookup expression writes its patch as YAML: `{beam_size: 5, language: de}` ([#506](https://github.com/zspacelabs/bunsen/pull/506))
- *(bunsen-tool)* the card strips nulls and empties from its data ([#505](https://github.com/zspacelabs/bunsen/pull/505))

### Other

- rework names and containment ([#692](https://github.com/zspacelabs/bunsen/pull/692))
- Asr engine cleanup (#655, rebased onto main) ([#689](https://github.com/zspacelabs/bunsen/pull/689))
- mod.rs is namespace only; per-variant dispatch lives on the enum ([#691](https://github.com/zspacelabs/bunsen/pull/691))
- *(kits)* [**breaking**] the tag vocabulary goes; prefabs are config constructors ([#683](https://github.com/zspacelabs/bunsen/pull/683))
- *(builds)* [**breaking**] providers answer the catalog's `ResolvedBuild` ([#682](https://github.com/zspacelabs/bunsen/pull/682))
- *(data)* [**breaking**] the catalog, resource and build names ([#681](https://github.com/zspacelabs/bunsen/pull/681))
- *(data)* [**breaking**] the `data` tree: resources, catalog, formats, builds, datasets ([#680](https://github.com/zspacelabs/bunsen/pull/680))
- *(bunsen-tool)* [**breaking**] one chat backend for every LM kit; nanochat's construct an LmConstruct ([#671](https://github.com/zspacelabs/bunsen/pull/671))
- *(bunsen)* [**breaking**] one pretrained hook for the transformers LM kits; CachedLm, decoding by token ids ([#669](https://github.com/zspacelabs/bunsen/pull/669))
- *(bunsen)* [**breaking**] models::language_decoder; the call API by layer; nanochat holds an LmDecoderModel ([#668](https://github.com/zspacelabs/bunsen/pull/668))
- *(bunsen)* [**breaking**] LmDecoderModel, the generic decoder-only language model; Qwen3.5, Gemma and Qwen3 onto it ([#667](https://github.com/zspacelabs/bunsen/pull/667))
- *(bunsen)* [**breaking**] the error core without `std`; maps on `hashbrown` ([#651](https://github.com/zspacelabs/bunsen/pull/651))
- *(bunsen-tool)* the library is the whole tool, one module per command, each with its `cli` ([#644](https://github.com/zspacelabs/bunsen/pull/644))
- *(tool)* [**breaking**] Qwen3's chat tokenizes through `HfTokenizer`; `Qwen3Tokenizer` is gone ([#619](https://github.com/zspacelabs/bunsen/pull/619))
- [**breaking**] `kits::speech` is grouped by task: `asr`, `diarization`, `vad` ([#581](https://github.com/zspacelabs/bunsen/pull/581))
- [**breaking**] `kits::gpts` is `kits::language`, and `driver_support` is `language::driver` ([#580](https://github.com/zspacelabs/bunsen/pull/580))
- *(blocks)* [**breaking**] family-named blocks: `Transformer*` feed-forwards, `DecoderStack*` parts, `EncoderSubsampling`, owner-named orders, `BoundaryPermutes` ([#571](https://github.com/zspacelabs/bunsen/pull/571))
- *(bunsen-tool)* cpal 0.18 ([#528](https://github.com/zspacelabs/bunsen/pull/528))
- *(bunsen-tool)* an unset axis's default is the construct's data ([#513](https://github.com/zspacelabs/bunsen/pull/513))
- *(bunsen-tool)* what a family's engine takes from the command line is the construct's data ([#510](https://github.com/zspacelabs/bunsen/pull/510))
- *(bunsen-tool)* `--language`'s implication is the construct's data ([#509](https://github.com/zspacelabs/bunsen/pull/509))
- *(bunsen-tool)* [**breaking**] the ASR construct's names: `AsrConstructConfig`, `AsrPreset`, `AsrPoint`, `AsrRecipe`, `AsrConstruct` ([#508](https://github.com/zspacelabs/bunsen/pull/508))
- *(bunsen-tool)* the ASR construct's table is data: `asr_construct.yml`, its engines lookup expressions ([#498](https://github.com/zspacelabs/bunsen/pull/498))
- [**breaking**] the emission policy is not a preset: `--emission <offline|conservative|drafting>`, `EmissionMode` ([#495](https://github.com/zspacelabs/bunsen/pull/495))
- *(kits)* [**breaking**] Whisper's pretrained table is its embedded catalog ([#477](https://github.com/zspacelabs/bunsen/pull/477))
- [**breaking**] each kit's in-memory assemblage is its construct: `XBundle` is `XConstruct` ([#469](https://github.com/zspacelabs/bunsen/pull/469))
- [**breaking**] each kit's construct config is its hook: `ConstructInit`, built by `{Kit}ConstructConfig` ([#468](https://github.com/zspacelabs/bunsen/pull/468))
- [**breaking**] the construct side of the pretrained pathway moves to `kits::support::construct` ([#467](https://github.com/zspacelabs/bunsen/pull/467))
- *(kits)* [**breaking**] `kits::support` holds what kits of more than one family share: `tokens` and `decoding` move under it ([#466](https://github.com/zspacelabs/bunsen/pull/466))
- *(pretrained)* [**breaking**] `ResourceMap` is `ResourceBundle`, and what speaks of it is named for it ([#465](https://github.com/zspacelabs/bunsen/pull/465))
