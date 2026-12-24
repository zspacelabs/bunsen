# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.49.0](https://github.com/zspacelabs/bunsen/compare/bunsen-catalog-v0.48.0...bunsen-catalog-v0.49.0) - 2026-12-24

### Added

- *(bunsen, bunsen-tool)* [**breaking**] Caramel-2's community fine-tunes as rows, `pratos/caramel/caramel-2-hindi-marathi` and `ekremcet/caramel/caramel-2-tr`, each validated against its own caramel.py run ([#1605](https://github.com/zspacelabs/bunsen/pull/1605))
- *(bunsen,bunsen-catalog)* `VoxCpmConstruct`, the `caramel` loader and the `cloudy/caramel/caramel-2` row ([#1586](https://github.com/zspacelabs/bunsen/pull/1586))

## [0.48.0](https://github.com/zspacelabs/bunsen/compare/bunsen-catalog-v0.47.0...bunsen-catalog-v0.48.0) - 2026-12-21

### Added

- *(bunsen, bunsen-tool)* [**breaking**] language model families as a table (`LmFamilySpec`); Llama 3.2 Vision rows to `meta/mllama` ([#1554](https://github.com/zspacelabs/bunsen/pull/1554))
- *(bunsen)* [**breaking**] Video Depth Anything's six rows, relative and metric, validated against upstream over a committed CC0 clip ([#1529](https://github.com/zspacelabs/bunsen/pull/1529))
- *(bunsen)* [**breaking**] Depth Anything V2's metric heads and their six rows, validated against transformers ([#1524](https://github.com/zspacelabs/bunsen/pull/1524))
- *(catalog)* Depth Anything V2's relative rows and their validation family against transformers ([#1523](https://github.com/zspacelabs/bunsen/pull/1523))
- *(bunsen)* the depth_anything kit (preview): Depth Anything V2 from transformers' checkpoints on the dense model; the ViT and ResNetV2 policies lifted to kits::images::support ([#1522](https://github.com/zspacelabs/bunsen/pull/1522))
- *(xcit)* [**breaking**] `XCiTContractConfig::{norm, act}`, timm's `norm_layer` and `act_layer` ([#1455](https://github.com/zspacelabs/bunsen/pull/1455))
- *(bunsen-tool)* `images probe`: a catalog extension for a timm repo's classifier ([#1418](https://github.com/zspacelabs/bunsen/pull/1418))
- *(catalog)* each timm architecture is a template class, its geometry stated ([#1416](https://github.com/zspacelabs/bunsen/pull/1416))
- *(catalog)* [**breaking**] the base catalog declares the resource formats, `$formats` ([#1412](https://github.com/zspacelabs/bunsen/pull/1412))
- *(yolo)* the five `YOLO26` depth estimator rows ([#1363](https://github.com/zspacelabs/bunsen/pull/1363))
- *(yolo)* the five `YOLO26` semantic segmenter rows ([#1354](https://github.com/zspacelabs/bunsen/pull/1354))
- *(yolo)* the five `YOLO26` segmenter rows ([#1345](https://github.com/zspacelabs/bunsen/pull/1345))
- *(yolo)* the five `YOLO26` detector rows ([#1334](https://github.com/zspacelabs/bunsen/pull/1334))
- *(yolo)* the five `YOLO11` detector rows ([#1327](https://github.com/zspacelabs/bunsen/pull/1327))
- *(yolo)* the five `YOLOv8` detector rows; class names read from the release files ([#1321](https://github.com/zspacelabs/bunsen/pull/1321))
- *(yolo)* the five `YOLO26` classifier rows, on `YOLO11`'s graph ([#1308](https://github.com/zspacelabs/bunsen/pull/1308))
- *(yolo)* the five `YOLO11` classifier rows, through narrow pairs, nested aggregations and an attention aggregation ([#1307](https://github.com/zspacelabs/bunsen/pull/1307))
- *(yolo)* the five `YOLOv8` classifier rows, and the kit's pretrained pathway ([#1297](https://github.com/zspacelabs/bunsen/pull/1297))

### Other

- *(hybrid_lm)* [**breaking**] the Qwen3.5 and Olmicro loaders move into the `hybrid_lm` kit ([#1566](https://github.com/zspacelabs/bunsen/pull/1566))
- *(attention_lm)* [**breaking**] the Llama, Qwen3 and OLMoE loaders move into the `attention_lm` kit ([#1561](https://github.com/zspacelabs/bunsen/pull/1561))
- *(qwen3)* [**breaking**] the Qwen3 layout reads into `AttentionLmContractConfig`; `Qwen3ContractConfig` removed ([#1558](https://github.com/zspacelabs/bunsen/pull/1558))
- *(catalog)* [**breaking**] a class binds each build's own resource (`$own`); the LM classes state their slots ([#1492](https://github.com/zspacelabs/bunsen/pull/1492))
- *(catalog)* [**breaking**] contracts extend an abstract `$base`; `timm-classifier` and `yolo-dense` ([#1491](https://github.com/zspacelabs/bunsen/pull/1491))
- *(catalog)* [**breaking**] YOLO template classes; class `$license`/`$origin` and merged `$args`; one kit's publisher in its own layer ([#1490](https://github.com/zspacelabs/bunsen/pull/1490))
- *(transformers)* [**breaking**] one `LmSparseMoeConfig` and `HybridMixerKind`; `SparseMoeConfig::top_k` and `PatternedStackConfig::try_hybrid` ([#1486](https://github.com/zspacelabs/bunsen/pull/1486))
- *(timm)* [**breaking**] `BEiT*`, `CaiT*`, `XCiT*`: the papers' casing for the three families' types ([#1454](https://github.com/zspacelabs/bunsen/pull/1454))
- *(catalog)* [**breaking**] `qwen3.5` and `sortformer-v2` name what they cover ([#1431](https://github.com/zspacelabs/bunsen/pull/1431))
- *(catalog)* [**breaking**] a `language` list names what a model handles well; `"*"` goes; probes take the card's ([#1420](https://github.com/zspacelabs/bunsen/pull/1420))
- *(catalog)* [**breaking**] one `pytorch` format; a checkpoint's dtype is its `$dtype` ([#1419](https://github.com/zspacelabs/bunsen/pull/1419))
- *(catalog)* the language families' probes live on their classes ([#1409](https://github.com/zspacelabs/bunsen/pull/1409))

## [0.47.0](https://github.com/zspacelabs/bunsen/compare/bunsen-catalog-v0.46.0...bunsen-catalog-v0.47.0) - 2026-12-03

### Added

- *(olmo)* the six OLMoE rows, `olmoe-lm`, and their branches as revisions ([#1255](https://github.com/zspacelabs/bunsen/pull/1255))
- *(qwen)* Qwen3-235B-A22B, Qwen3-Coder-480B-A35B, Qwen3.5-122B-A10B and -397B-A17B rows, header-checked ([#1247](https://github.com/zspacelabs/bunsen/pull/1247))
- *(olmo)* the five Olmicro rows, their 1707 training checkpoints as revisions ([#1241](https://github.com/zspacelabs/bunsen/pull/1241))
- *(mllama)* Llama 3.2 11B Vision and Vision Instruct by name ([#1225](https://github.com/zspacelabs/bunsen/pull/1225))
- *(chat)* a message's content as typed parts, for a template that reads them (Llama Guard 3 1B's) ([#1209](https://github.com/zspacelabs/bunsen/pull/1209))
- *(llama)* the pretrained Llama checkpoints, Llama 2 to 3.2 and Llama Guard 3, and `chat family llama` ([#1208](https://github.com/zspacelabs/bunsen/pull/1208))
- *(qwen3)* read a rotary scaling, so the model cards' `YaRN` runs ([#1206](https://github.com/zspacelabs/bunsen/pull/1206))
- *(qwen3_5)* the Qwen3.5-35B-A3B rows, checked by their first four layers on a card ([#1199](https://github.com/zspacelabs/bunsen/pull/1199))
- *(qwen3)* the Qwen3-30B-A3B rows, checked on the CPU by `load` and `smoke` ([#1196](https://github.com/zspacelabs/bunsen/pull/1196))
- *(qwen3)* the Qwen3 kit reads, builds and loads `qwen3_moe` checkpoints ([#1194](https://github.com/zspacelabs/bunsen/pull/1194))
- *(xcit)* 42 timm hub rows, in the image kits' table, with three validation rows ([#1184](https://github.com/zspacelabs/bunsen/pull/1184))
- *(xcit)* the `xcit` kit: `XCiT` as the generic vision encoder ([#1183](https://github.com/zspacelabs/bunsen/pull/1183))
- *(cait)* 10 timm hub rows, in the image kits' table, with three validation rows ([#1176](https://github.com/zspacelabs/bunsen/pull/1176))
- *(cait)* the `cait` kit: `CaiT` as the generic vision encoder ([#1175](https://github.com/zspacelabs/bunsen/pull/1175))
- *(beit)* 13 timm hub rows, in the image kits' table, with three validation rows ([#1166](https://github.com/zspacelabs/bunsen/pull/1166))
- *(beit)* the `beit` kit: `BEiT` and `BEiT` v2 as the generic vision encoder ([#1165](https://github.com/zspacelabs/bunsen/pull/1165))

## [0.46.0](https://github.com/zspacelabs/bunsen/compare/bunsen-catalog-v0.45.0...bunsen-catalog-v0.46.0) - 2026-11-29

### Added

- *(sknet)* the SKNet kit, timm's Selective Kernel Networks on the generic conv net ([#1053](https://github.com/zspacelabs/bunsen/pull/1053))
- *(resnest)* the ResNeSt kit, timm's ResNeSt on the generic conv net ([#1051](https://github.com/zspacelabs/bunsen/pull/1051))
- *(res2net)* the Res2Net kit, timm's Res2Net and Res2NeXt on the generic conv net ([#1049](https://github.com/zspacelabs/bunsen/pull/1049))
- *(vit)* the 11 hybrid ViT rows, three validated against timm ([#1046](https://github.com/zspacelabs/bunsen/pull/1046))
- *(resnetv2)* the ResNetV2 kit, the pre-activation ResNet and BiT on the generic conv net, with timm's checkpoints ([#1038](https://github.com/zspacelabs/bunsen/pull/1038))
- *(regnet)* RegNetV and RegNetZ, with pre-activation units, units with no residual and a final conv ([#1035](https://github.com/zspacelabs/bunsen/pull/1035))
- *(regnet)* the RegNet kit, RegNetX and RegNetY on the generic conv net, with timm's checkpoints ([#1032](https://github.com/zspacelabs/bunsen/pull/1032))
- *(vit)* BEiT3's sub-LN norms, and its rows ([#1029](https://github.com/zspacelabs/bunsen/pull/1029))
- *(vit)* gated MLPs, RMS norms and the bias-free projections; AIMv2 and the giant DINOv2 ([#1028](https://github.com/zspacelabs/bunsen/pull/1028))
- *(vit)* the attention pool (`map`), and the SigLIP and SigLIP 2 towers ([#1027](https://github.com/zspacelabs/bunsen/pull/1027))
- *(vit)* 143 timm rows on the generated prefabs, and eight validation rows ([#1026](https://github.com/zspacelabs/bunsen/pull/1026))
- *(swin)* the Swin V1 kit, and the Swin-S3 geometries, with timm's checkpoints ([#1016](https://github.com/zspacelabs/bunsen/pull/1016))
- *(swin)* [**breaking**] the Swin V2 kit on the generic staged vision encoder, with timm's checkpoints ([#1015](https://github.com/zspacelabs/bunsen/pull/1015))
- *(deit)* the `deit` kit: `DeiT` and `DeiT` III, distilled and plain ([#999](https://github.com/zspacelabs/bunsen/pull/999))
- *(vit)* `OpenAI` CLIP's own checkpoint layout, and its three timm rows ([#997](https://github.com/zspacelabs/bunsen/pull/997))
- *(vit)* 96 timm hub rows, and six of them validated against timm ([#996](https://github.com/zspacelabs/bunsen/pull/996))
- *(vit)* the `vit` kit: timm's `ViT`s as `VisionEncoderModel`s ([#995](https://github.com/zspacelabs/bunsen/pull/995))
- *(catalog)* ImageNet's 12k and 21k label sets; timm rows bind their head's labels ([#992](https://github.com/zspacelabs/bunsen/pull/992))
- *(resnet)* [**breaking**] the head's select-adaptive pools and dropout ([#990](https://github.com/zspacelabs/bunsen/pull/990))
- *(resnet)* [**breaking**] ResNet-RS, the strided conv stem pool ([#989](https://github.com/zspacelabs/bunsen/pull/989))
- *(resnet)* [**breaking**] anti-aliased downsampling, blur and average pools (the AA- and Blur-ResNets) ([#988](https://github.com/zspacelabs/bunsen/pull/988))
- *(resnet)* [**breaking**] channel attention, squeeze-excite and ECA (the SE- and ECA-ResNets) ([#987](https://github.com/zspacelabs/bunsen/pull/987))
- *(resnet)* [**breaking**] deep and tiered stems, and average-pool shortcuts (the C, D, S and T variants) ([#986](https://github.com/zspacelabs/bunsen/pull/986))
- *(resnet)* [**breaking**] grouped and widened bottlenecks: `ResNeXt` and wide `ResNet` ([#985](https://github.com/zspacelabs/bunsen/pull/985))
- *(resnet)* [**breaking**] timm's `in_chans` and `channels`, and the group norm (`resnet50_gn`) ([#984](https://github.com/zspacelabs/bunsen/pull/984))
- *(catalog-builder)* `cargo catalog timm-rows`: a kit's timm hub rows, from the Hub ([#983](https://github.com/zspacelabs/bunsen/pull/983))
- *(datasets)* webdataset shards, and ImageNet's validation set pulled from its gated mirror ([#975](https://github.com/zspacelabs/bunsen/pull/975))
- *(resnet)* [**breaking**] timm's ResNets from their hub repos: 42 rows, the old names aliases ([#971](https://github.com/zspacelabs/bunsen/pull/971))
- *(images)* timm's config.json, and a ResNet from a timm hub repo ([#970](https://github.com/zspacelabs/bunsen/pull/970))
- *(images)* [**breaking**] the image encoder and classifier seam; a ResNet load comes with its card ([#969](https://github.com/zspacelabs/bunsen/pull/969))
- *(images)* ImageNet's label sets, in the catalog and parsed ([#968](https://github.com/zspacelabs/bunsen/pull/968))

### Other

- [**breaking**] norm and activation choices are the wrappers, in fields named `norm` and `act` ([#1124](https://github.com/zspacelabs/bunsen/pull/1124))

## [0.44.0](https://github.com/zspacelabs/bunsen/compare/bunsen-catalog-v0.43.0...bunsen-catalog-v0.44.0) - 2026-11-23

### Added

- *(zonos3)* the construct loads the speaker encoder; validated on the release ([#891](https://github.com/zspacelabs/bunsen/pull/891))

### Other

- *(voxtral)* [**breaking**] the caches' pre-sizes are config fields ([#928](https://github.com/zspacelabs/bunsen/pull/928))

## [0.43.0](https://github.com/zspacelabs/bunsen/compare/bunsen-catalog-v0.42.0...bunsen-catalog-v0.43.0) - 2026-11-22

### Added

- *(qwen3_asr)* [**breaking**] the audio encoder's stem, biases, norm and positions are config fields ([#848](https://github.com/zspacelabs/bunsen/pull/848))
- *(qwen3_asr)* [**breaking**] the base models read their geometry from config.json; no silent fallback ([#847](https://github.com/zspacelabs/bunsen/pull/847))
- *(qwen3_asr)* [**breaking**] the front end is read from the model's feature-extractor file ([#846](https://github.com/zspacelabs/bunsen/pull/846))
- *(qwen3)* [**breaking**] Qwen3's attention conventions and cache pre-size are config fields ([#842](https://github.com/zspacelabs/bunsen/pull/842))
- *(qwen3_tts)* the Qwen3-TTS catalog rows and their loader ([#769](https://github.com/zspacelabs/bunsen/pull/769))
- *(zonos3)* the `zyphra/zonos3/zonos3-mini` catalog row and its loader ([#709](https://github.com/zspacelabs/bunsen/pull/709))

### Other

- [**breaking**] the rotary base is an `f64` ([#792](https://github.com/zspacelabs/bunsen/pull/792))
- crutcher/tts voice info ([#729](https://github.com/zspacelabs/bunsen/pull/729))
- [**breaking**] the attention softmax widens through `Widening`, as `softmax_widening` ([#715](https://github.com/zspacelabs/bunsen/pull/715))

## [0.42.0](https://github.com/zspacelabs/bunsen/compare/bunsen-catalog-v0.41.0...bunsen-catalog-v0.42.0) - 2026-11-13

### Added

- *(resources)* provider descriptions, Hub mirrors, digest-filed downloads, and the cards rebuilt ([#686](https://github.com/zspacelabs/bunsen/pull/686))
- *(datasets)* [**breaking**] datasets are catalog builds ([#684](https://github.com/zspacelabs/bunsen/pull/684))
- *(pretrained)* [**breaking**] the kits load from the built-in catalog ([#678](https://github.com/zspacelabs/bunsen/pull/678))
- *(catalog)* the built-in catalog crate, and ryl YAML across the tree ([#677](https://github.com/zspacelabs/bunsen/pull/677))

### Other

- *(data)* [**breaking**] the catalog, resource and build names ([#681](https://github.com/zspacelabs/bunsen/pull/681))
- *(data)* [**breaking**] the `data` tree: resources, catalog, formats, builds, datasets ([#680](https://github.com/zspacelabs/bunsen/pull/680))
