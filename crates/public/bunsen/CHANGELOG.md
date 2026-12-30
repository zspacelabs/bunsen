# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.49.0](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.48.0...bunsen-v0.49.0) - 2026-12-30

### Added

- *(bunsen, bunsen-tool)* [**breaking**] Caramel-2's community fine-tunes as rows, `pratos/caramel/caramel-2-hindi-marathi` and `ekremcet/caramel/caramel-2-tr`, each validated against its own caramel.py run ([#1605](https://github.com/zspacelabs/bunsen/pull/1605))
- *(bunsen, bunsen-tool)* [**breaking**] Caramel-2's best-of-N in `VoxCpmEngine`: batched candidates, the runaway cap, `CaramelBestOfScorer`; `--best-of` ([#1604](https://github.com/zspacelabs/bunsen/pull/1604))
- *(bunsen, bunsen-tool)* `OpusRoundTrip`, Caramel-2's release master's Opus step, under `ffmpeg`; skipped with a note without it ([#1603](https://github.com/zspacelabs/bunsen/pull/1603))
- *(bunsen, bunsen-tool)* [**breaking**] `TtsAudioStage`, the TTS driver's per-take master; Caramel-2's release master less Opus; `speech speak run --master release|none` ([#1600](https://github.com/zspacelabs/bunsen/pull/1600))
- *(bunsen)* `ops::signal::loudness`: BS.1770 integrated loudness as pyloudnorm, a smooth peak limiter, loudness normalization under it ([#1598](https://github.com/zspacelabs/bunsen/pull/1598))
- *(bunsen)* `ops::signal::iir`: Butterworth designs to SOS, `sosfilt`, a biquad `lfilter`, the RBJ peaking EQ, as scipy ([#1597](https://github.com/zspacelabs/bunsen/pull/1597))
- *(bunsen)* `VoxCpmTimedState`, Caramel-2 on the timing surface; `cargo timing` times `voxcpm` ([#1596](https://github.com/zspacelabs/bunsen/pull/1596))
- *(bunsen-tool)* `--family caramel`: Caramel-2 through `speech speak`; `TtsFlowArgs` (`--tone`, `--flow-steps`, `--guidance-schedule`); `speech speak voices` lists Caramel's voices ([#1595](https://github.com/zspacelabs/bunsen/pull/1595))
- *(bunsen)* `VoxCpmEngine::start_stream`, a take streamed a patch a step; `CARAMEL_STREAM_CHUNKS`; `stream_synthesis_gap`; a `stream` driver check ([#1594](https://github.com/zspacelabs/bunsen/pull/1594))
- *(bunsen)* `VoxCpmEngine`, Caramel-2 through the TTS driver; `SeededNormalNoise`; a Whisper round-trip `driver` check ([#1592](https://github.com/zspacelabs/bunsen/pull/1592))
- *(bunsen)* [**breaking**] inline-markup passthrough: `InlineMarkup`, `MarkupPassthrough`, `TtsCapabilities.markup`; takes never split a declared tag ([#1591](https://github.com/zspacelabs/bunsen/pull/1591))
- *(bunsen,bunsen-catalog)* `VoxCpmConstruct`, the `caramel` loader and the `cloudy/caramel/caramel-2` row ([#1586](https://github.com/zspacelabs/bunsen/pull/1586))
- *(bunsen)* `interop::caramel` reads Caramel-2's release whole: `CaramelConfigMirror`, `VoxCpmVocoderConfig`, the vocoder's MLX layouts, `VoxCpmVoice` ([#1585](https://github.com/zspacelabs/bunsen/pull/1585))
- *(bunsen)* `VoxCpmModel`, `VoxCpmPromptConfig` and `VoxCpmTake`, VoxCPM's prompt and its take loop over B rows ([#1584](https://github.com/zspacelabs/bunsen/pull/1584))
- *(bunsen)* `VoxCpmBackbone`, VoxCPM's base and residual language models, with the prefill over a voice and one AR step ([#1583](https://github.com/zspacelabs/bunsen/pull/1583))
- *(bunsen)* `kits::speech::tts::voxcpm`, VoxCPM's local encoder and local DiT, with Caramel-2's names ([#1582](https://github.com/zspacelabs/bunsen/pull/1582))
- *(bunsen)* `ops::flow`, the Euler flow-matching solve with its time schedule and guidance as policy ([#1581](https://github.com/zspacelabs/bunsen/pull/1581))
- *(bunsen)* [**breaking**] `DacDecoder` options for VoxCPM's vocoder: Snake kind, depthwise residuals, a separable input, a per-block affine, an output `tanh` ([#1580](https://github.com/zspacelabs/bunsen/pull/1580))
- *(bunsen)* `ScalarQuantizationBottleneck`, the FSQ bottleneck: a tanh latent rounded to fixed levels and projected back ([#1579](https://github.com/zspacelabs/bunsen/pull/1579))
- *(bunsen)* [**breaking**] `TimestepEmbeddingConfig`, the sinusoidal timestep embedding with its order, divisor and input scale as options ([#1578](https://github.com/zspacelabs/bunsen/pull/1578))
- *(bunsen)* [**breaking**] `RopeScaling::LongRope`, a factor per frequency from a short or long list, and the `longrope` reader ([#1576](https://github.com/zspacelabs/bunsen/pull/1576))

### Other

- the READMEs link the built Bunsen Modelopedia, not its book chapter ([#1614](https://github.com/zspacelabs/bunsen/pull/1614))
- *(bunsen)* the catalog stack answers `children` from a scope index per state ([#1613](https://github.com/zspacelabs/bunsen/pull/1613))
- *(bunsen, bunsen-app)* a wgpu listing does not start the runtime to ask memory it cannot report ([#1612](https://github.com/zspacelabs/bunsen/pull/1612))
- *(bunsen, bunsen-tool)* [**breaking**] one catalog import per process, shared by every thread ([#1611](https://github.com/zspacelabs/bunsen/pull/1611))
- *(bunsen)* the catalog stack imports in place and undoes a refused import ([#1610](https://github.com/zspacelabs/bunsen/pull/1610))
- *(bunsen)* the catalog stack memoizes `hub_origins` and an alias index per state ([#1608](https://github.com/zspacelabs/bunsen/pull/1608))
- *(bunsen)* a namespace `$merge: update` resolves only the builds its catalog declares ([#1606](https://github.com/zspacelabs/bunsen/pull/1606))
- *(bunsen)* Caramel-2's local stacks take rotary tables built once per take ([#1602](https://github.com/zspacelabs/bunsen/pull/1602))
- *(bunsen)* VoxCPM in the modelopedia, `f-voxcpm`; citations for VoxCPM, CFG-Zero*, sway sampling and LongRoPE; Caramel-2's NOTICE credit ([#1589](https://github.com/zspacelabs/bunsen/pull/1589))
- *(voxcpm)* the Caramel-2 reference runtime and the voxcpm toy fixtures ([#1575](https://github.com/zspacelabs/bunsen/pull/1575))

## [0.48.0](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.47.0...bunsen-v0.48.0) - 2026-12-21

### Added

- *(bunsen-tool)* [**breaking**] `--family mllama`: Llama 3.2 Vision chats and continues text, text only ([#1569](https://github.com/zspacelabs/bunsen/pull/1569))
- *(mllama)* [**breaking**] Mllama is a `DynCachedLm` and an entry of the LM kit table ([#1568](https://github.com/zspacelabs/bunsen/pull/1568))
- *(hybrid_lm)* `HybridLmContractConfig`, the hybrid linear/full-attention line's one contract ([#1562](https://github.com/zspacelabs/bunsen/pull/1562))
- *(attention_lm)* `AttentionLmContractConfig`, the softmax-attention line's one contract ([#1556](https://github.com/zspacelabs/bunsen/pull/1556))
- *(bunsen, bunsen-tool)* [**breaking**] language model families as a table (`LmFamilySpec`); Llama 3.2 Vision rows to `meta/mllama` ([#1554](https://github.com/zspacelabs/bunsen/pull/1554))
- *(modelopedia)* "Depth Anything", `f-depth-anything`: DPT on DINOv2, V1's pseudo-labels, V2's synthetic teacher and metric heads, Video Depth Anything, one policy of size, output and frames ([#1552](https://github.com/zspacelabs/bunsen/pull/1552))
- *(modelopedia)* "YOLO", `f-yolo`: v8, 11 and 26 as generations of one policy, the scale rule, four tasks over one body ([#1551](https://github.com/zspacelabs/bunsen/pull/1551))
- *(modelopedia)* "Frame Attention", `d-frames`: self-attention across a clip's frames at each position, clips and windows, re-fed keyframes, the streaming frame cache ([#1550](https://github.com/zspacelabs/bunsen/pull/1550))
- *(modelopedia)* "Depth Outputs", `d-depth`: relative inverse and metric depth, least-squares scale and shift, exp, sigmoid and ReLU tails, a clip in windows ([#1549](https://github.com/zspacelabs/bunsen/pull/1549))
- *(modelopedia)* "Mask Prototypes", `d-masks`, and "Class Maps", `d-classmaps`: prototypes and coefficients cut to boxes; per-pixel logits to a class per source pixel ([#1548](https://github.com/zspacelabs/bunsen/pull/1548))
- *(modelopedia)* "Dense Heads", `d-heads`: towers, map heads, fused heads; decode, distributions, suppression and one-to-one heads ([#1547](https://github.com/zspacelabs/bunsen/pull/1547))
- *(modelopedia)* "Pyramid Fusion", `d-pyramid`: levels, passes, merges, resamples; FPN, PAN, YOLO and DPT as pass lists ([#1546](https://github.com/zspacelabs/bunsen/pull/1546))
- *(modelopedia)* "The Map Algebra", `d-maps`: steps, sequences, residuals, cross-stage aggregations ([#1545](https://github.com/zspacelabs/bunsen/pull/1545))
- *(modelopedia)* part V, "Dense prediction", and its opening page, `dense-algebra` ([#1544](https://github.com/zspacelabs/bunsen/pull/1544))
- *(source-checks)* architecture fragments' figures: standalone SVGs, embedded in rustdoc and inlined in the book ([#1541](https://github.com/zspacelabs/bunsen/pull/1541))
- *(source-checks)* architecture fragments: `architecture_doc!` includes, and `doc-links` follows them ([#1538](https://github.com/zspacelabs/bunsen/pull/1538))
- *(bunsen-tool)* [**breaking**] `video depth live`, a camera's depth in a preview window as it captures, the newest frame at a time ([#1533](https://github.com/zspacelabs/bunsen/pull/1533))
- *(bunsen-tool)* [**breaking**] `video depth run clip.mp4`, through bunsen's `ffmpeg` frame source: a video file's or a camera's frames from an `ffmpeg` binary over a pipe ([#1532](https://github.com/zspacelabs/bunsen/pull/1532))
- *(bunsen-tool)* [**breaking**] `video depth run`, a video's frames to a depth map per frame with Video Depth Anything, windowed or streaming ([#1531](https://github.com/zspacelabs/bunsen/pull/1531))
- *(bunsen)* Video Depth Anything's streaming mode, a frame at a time over cached frame-attention inputs, checked against upstream's infer_video_depth_one ([#1530](https://github.com/zspacelabs/bunsen/pull/1530))
- *(bunsen)* [**breaking**] Video Depth Anything's six rows, relative and metric, validated against upstream over a committed CC0 clip ([#1529](https://github.com/zspacelabs/bunsen/pull/1529))
- *(bunsen)* kits::images::depth::driver::video, Video Depth Anything's windowed inference over a clip, a depth map per frame as each becomes final ([#1528](https://github.com/zspacelabs/bunsen/pull/1528))
- *(bunsen)* [**breaking**] Video Depth Anything on the depth_anything kit: the temporal policy, upstream's `.pth` interop, frame-chunked forward ([#1527](https://github.com/zspacelabs/bunsen/pull/1527))
- *(bunsen)* [**breaking**] `FrameSelfAttention`, self-attention over a clip's frames, a map step kind ([#1526](https://github.com/zspacelabs/bunsen/pull/1526))
- *(bunsen)* kits::images::support::frames, a video's frames one at a time: image files from a list or a directory, an in-memory pixel tensor, each through the eval transform ([#1525](https://github.com/zspacelabs/bunsen/pull/1525))
- *(bunsen)* [**breaking**] Depth Anything V2's metric heads and their six rows, validated against transformers ([#1524](https://github.com/zspacelabs/bunsen/pull/1524))
- *(catalog)* Depth Anything V2's relative rows and their validation family against transformers ([#1523](https://github.com/zspacelabs/bunsen/pull/1523))
- *(bunsen)* the depth_anything kit (preview): Depth Anything V2 from transformers' checkpoints on the dense model; the ViT and ResNetV2 policies lifted to kits::images::support ([#1522](https://github.com/zspacelabs/bunsen/pull/1522))
- *(bunsen)* [**breaking**] a depth card's kind and map-to-source resize; DPT's fit-to-multiple transform and the unaliased cubic ([#1521](https://github.com/zspacelabs/bunsen/pull/1521))
- *(bunsen)* [**breaking**] the vision encoder at any multiple of its patch, its position table resampled bicubic by either rule ([#1520](https://github.com/zspacelabs/bunsen/pull/1520))
- *(bunsen)* [**breaking**] the map head as ordered (resample, steps) stages, one may resize to the input's size ([#1519](https://github.com/zspacelabs/bunsen/pull/1519))
- *(bunsen)* [**breaking**] DPT's fusion on the pyramid: a step's `carry` steps, residual conv units in laterals and fuses ([#1518](https://github.com/zspacelabs/bunsen/pull/1518))
- *(bunsen)* [**breaking**] `PyramidReassemble`, a per-tap reassemble between a dense model's taps and its fusion ([#1517](https://github.com/zspacelabs/bunsen/pull/1517))
- *(bunsen)* [**breaking**] exact rational dense strides, the backbone's input multiple, size-matched resizes ([#1515](https://github.com/zspacelabs/bunsen/pull/1515))
- *(bunsen)* [**breaking**] `DenseBackboneConfig::VisionEncoder`, a vision encoder as a dense backbone ([#1514](https://github.com/zspacelabs/bunsen/pull/1514))
- *(bunsen)* the FFT kernels run on CUDA ([#1512](https://github.com/zspacelabs/bunsen/pull/1512))
- *(bunsen)* [**breaking**] `SpectrumImpl::Auto` and `InverseSpectrumImpl::Auto`, the spectrum default; an explicit `Fft` is strict ([#1511](https://github.com/zspacelabs/bunsen/pull/1511))
- *(bunsen)* the accelerator features turn on `cube-kernels`; fusion through bunsen's `fusion` ([#1509](https://github.com/zspacelabs/bunsen/pull/1509))
- *(validation)* [**breaking**] the tolerance ledger, validation/tolerances.yml, kept by cargo validate ([#1502](https://github.com/zspacelabs/bunsen/pull/1502))
- *(errors)* [**breaking**] the brief report, advice as help, and the binaries' exit codes ([#1472](https://github.com/zspacelabs/bunsen/pull/1472))
- *(images)* the renderings over `SourceMap<T>`: depth ramp, class palette, overlay, instance masks ([#1460](https://github.com/zspacelabs/bunsen/pull/1460))
- *(xcit)* [**breaking**] `XCiTContractConfig::{norm, act}`, timm's `norm_layer` and `act_layer` ([#1455](https://github.com/zspacelabs/bunsen/pull/1455))
- *(signal)* [**breaking**] `SpectrumImpl::Fft` for `SlidingStft`, and `InverseStft` over the FFT op ([#1446](https://github.com/zspacelabs/bunsen/pull/1446))
- *(ops)* mixed-radix CubeCL kernels for `ops::signal::fft` ([#1445](https://github.com/zspacelabs/bunsen/pull/1445))
- *(ops)* `ops::signal::fft`, real FFTs of any length as a backend extension ([#1444](https://github.com/zspacelabs/bunsen/pull/1444))
- *(catalog)* an ambiguous name's error spells each match ([#1432](https://github.com/zspacelabs/bunsen/pull/1432))
- *(catalog)* a namespace's bare name is the entry of its name it declares ([#1430](https://github.com/zspacelabs/bunsen/pull/1430))
- [**breaking**] every `--model` and fetch name is a lookup expression; `--help` orients to it ([#1429](https://github.com/zspacelabs/bunsen/pull/1429))
- *(bunsen-tool)* `images probe`: a catalog extension for a timm repo's classifier ([#1418](https://github.com/zspacelabs/bunsen/pull/1418))
- *(catalog)* each timm architecture is a template class, its geometry stated ([#1416](https://github.com/zspacelabs/bunsen/pull/1416))
- *(bunsen-tool)* `speech probe`: a catalog extension for a Hub repo's speech model ([#1415](https://github.com/zspacelabs/bunsen/pull/1415))
- *(bunsen-tool)* probe binds slots by the declared formats; `--file`, `--arg` ([#1413](https://github.com/zspacelabs/bunsen/pull/1413))
- *(catalog)* [**breaking**] the base catalog declares the resource formats, `$formats` ([#1412](https://github.com/zspacelabs/bunsen/pull/1412))
- *(bunsen-tool)* `language probe`: a catalog extension for a Hub repo's language model ([#1411](https://github.com/zspacelabs/bunsen/pull/1411))
- *(catalog)* a `$join` doesn't climb the joined group's naming scope ([#1410](https://github.com/zspacelabs/bunsen/pull/1410))
- *(catalog)* a template class states its builds' probes ([#1408](https://github.com/zspacelabs/bunsen/pull/1408))
- *(catalog)* `catalog-build`: a catalog layer built from its source, in bunsen ([#1407](https://github.com/zspacelabs/bunsen/pull/1407))
- *(catalog)* [**breaking**] the process catalog, and `--catalog-ext-path` / `--catalog-ext-yaml` ([#1405](https://github.com/zspacelabs/bunsen/pull/1405))
- *(bunsen-tool)* [**breaking**] the top level by kit area: `images`, `language`, `speech` ([#1403](https://github.com/zspacelabs/bunsen/pull/1403))
- *(language)* `LmKitFactory`, the language model kits' table ([#1395](https://github.com/zspacelabs/bunsen/pull/1395))
- *(images)* dense prediction kit tables; one image `list` and `fetch` ([#1393](https://github.com/zspacelabs/bunsen/pull/1393))
- *(builds)* `KitFactory`, a kit's pretrained pathway type-erased ([#1391](https://github.com/zspacelabs/bunsen/pull/1391))
- *(bunsen-tool)* [**breaking**] one `list`: the shared row, ASR's file lines, the providers' own notes ([#1387](https://github.com/zspacelabs/bunsen/pull/1387))
- *(builds)* `BuildFactory::rows` and `::fetch`; the tool's copies go ([#1381](https://github.com/zspacelabs/bunsen/pull/1381))
- *(modelopedia)* the concept registry, held to the code by `cargo doc` ([#1377](https://github.com/zspacelabs/bunsen/pull/1377))
- *(bunsen-tool)* `images depth`, a depth per pixel ([#1365](https://github.com/zspacelabs/bunsen/pull/1365))
- *(yolo)* the five `YOLO26` depth estimator rows ([#1363](https://github.com/zspacelabs/bunsen/pull/1363))
- *(yolo)* `YOLO26` depth estimators: the `yolo-depth` kit ([#1362](https://github.com/zspacelabs/bunsen/pull/1362))
- *(images)* [**breaking**] the depth-estimation driver ([#1361](https://github.com/zspacelabs/bunsen/pull/1361))
- *(ops)* `maps_to_source`, a dense model's maps back on the source image ([#1360](https://github.com/zspacelabs/bunsen/pull/1360))
- *(heads)* [**breaking**] a map head's own fusion, and an exponentiated affine step ([#1359](https://github.com/zspacelabs/bunsen/pull/1359))
- *(pyramid)* [**breaking**] fusion laterals, an adding merge, and an interpolate resample ([#1358](https://github.com/zspacelabs/bunsen/pull/1358))
- *(bunsen-tool)* `images segment`, a class per pixel ([#1356](https://github.com/zspacelabs/bunsen/pull/1356))
- *(yolo)* the five `YOLO26` semantic segmenter rows ([#1354](https://github.com/zspacelabs/bunsen/pull/1354))
- *(yolo)* `YOLO26` semantic segmenters: the `yolo-sem` kit ([#1353](https://github.com/zspacelabs/bunsen/pull/1353))
- *(images)* [**breaking**] the semantic-segmentation driver ([#1351](https://github.com/zspacelabs/bunsen/pull/1351))
- *(ops)* class maps from a semantic segmenter's logits ([#1350](https://github.com/zspacelabs/bunsen/pull/1350))
- *(images)* mask outlines; `images detect run --masks polygons` ([#1348](https://github.com/zspacelabs/bunsen/pull/1348))
- *(bunsen-tool)* `images detect run --masks`, a segmenter's masks as PNGs or a label map ([#1347](https://github.com/zspacelabs/bunsen/pull/1347))
- *(yolo)* the five `YOLO26` segmenter rows ([#1345](https://github.com/zspacelabs/bunsen/pull/1345))
- *(yolo)* `YOLO26` segmenters: mask-coefficient towers and the prototype head ([#1344](https://github.com/zspacelabs/bunsen/pull/1344))
- *(images)* instance masks in the detection driver ([#1343](https://github.com/zspacelabs/bunsen/pull/1343))
- *(ops)* instance masks from coefficients and prototypes; a selected box's point ([#1342](https://github.com/zspacelabs/bunsen/pull/1342))
- *(images)* a pyramid map head, and a transposed-conv resample ([#1341](https://github.com/zspacelabs/bunsen/pull/1341))
- *(images)* [**breaking**] a dense model's heads, each set with its own strides ([#1340](https://github.com/zspacelabs/bunsen/pull/1340))
- *(yolo)* the five `YOLO26` detector rows ([#1334](https://github.com/zspacelabs/bunsen/pull/1334))
- *(yolo)* `YOLO26`'s detection table, with two tower copies; a detection card's named modes ([#1333](https://github.com/zspacelabs/bunsen/pull/1333))
- *(ops)* direct box distances, and top-k selection on the device ([#1338](https://github.com/zspacelabs/bunsen/pull/1338))
- *(conv)* the conv block's f32 island is a construction mode; norms placed in f32 at load ([#1330](https://github.com/zspacelabs/bunsen/pull/1330))
- *(yolo)* the five `YOLO11` detector rows ([#1327](https://github.com/zspacelabs/bunsen/pull/1327))
- *(yolo)* `YOLO11`'s detection table, held to the reference on two toys ([#1326](https://github.com/zspacelabs/bunsen/pull/1326))
- *(bunsen-tool)* [**breaking**] `images`, one command per image task: `images classify`, `images embed`, `images detect` ([#1325](https://github.com/zspacelabs/bunsen/pull/1325))
- *(bunsen-tool)* `detect`, objects in images with a YOLO detector ([#1323](https://github.com/zspacelabs/bunsen/pull/1323))
- *(yolo)* the five `YOLOv8` detector rows; class names read from the release files ([#1321](https://github.com/zspacelabs/bunsen/pull/1321))
- *(detection)* the object-detection driver; a card's detection decode ([#1319](https://github.com/zspacelabs/bunsen/pull/1319))
- *(images)* [**breaking**] split `ImageEncoder`; `ImageDensePredictor`, the dense-prediction seam ([#1318](https://github.com/zspacelabs/bunsen/pull/1318))
- *(images)* a letterbox eval transform, an unaliased bilinear resize, and the input's geometry ([#1317](https://github.com/zspacelabs/bunsen/pull/1317))
- *(ops)* `ops::images::boxes`, dense box decoding and device-side selection ([#1316](https://github.com/zspacelabs/bunsen/pull/1316))
- *(models)* `DensePredictionModel`, a backbone, a pyramid fusion and a tower head ([#1313](https://github.com/zspacelabs/bunsen/pull/1313))
- *(heads)* `PyramidTowerHead`, named sets of per-level towers over a feature pyramid ([#1312](https://github.com/zspacelabs/bunsen/pull/1312))
- *(pyramid)* `PyramidFusion`, passes over a feature pyramid's levels ([#1311](https://github.com/zspacelabs/bunsen/pull/1311))
- *(yolo)* the five `YOLO26` classifier rows, on `YOLO11`'s graph ([#1308](https://github.com/zspacelabs/bunsen/pull/1308))
- *(yolo)* the five `YOLO11` classifier rows, through narrow pairs, nested aggregations and an attention aggregation ([#1307](https://github.com/zspacelabs/bunsen/pull/1307))
- *(attention)* `SpatialSelfAttention`, multi-head attention over a map's positions, as a map step kind ([#1306](https://github.com/zspacelabs/bunsen/pull/1306))
- *(yolo)* the five `YOLOv8` classifier rows, and the kit's pretrained pathway ([#1297](https://github.com/zspacelabs/bunsen/pull/1297))
- *(yolo)* the `yolo` classification kit (preview), `YOLOv8`'s classifiers as the conv net ([#1296](https://github.com/zspacelabs/bunsen/pull/1296))
- *(ultralytics)* read a release file's pickled module, and its layer names ([#1295](https://github.com/zspacelabs/bunsen/pull/1295))
- *(maps)* `MapAggregate2d`, an aggregation over a chain of steps ([#1294](https://github.com/zspacelabs/bunsen/pull/1294))
- *(maps)* `MapResidual2d`, and channel attention, mixer and residual steps ([#1289](https://github.com/zspacelabs/bunsen/pull/1289))
- *(maps)* [**breaking**] pools with SAME padding and ceil mode; norm, activation, pad, blur and drop-block steps ([#1288](https://github.com/zspacelabs/bunsen/pull/1288))
- *(norm)* channel-axis layer and RMS norms; conv blocks refuse last-axis norms ([#1287](https://github.com/zspacelabs/bunsen/pull/1287))

### Fixed

- *(olmo)* Olmicro's embedding norm at `embed_norm_eps` (`embedding_norm_eps`), not `rms_eps` ([#1553](https://github.com/zspacelabs/bunsen/pull/1553))
- *(bunsen, bunsen-app)* `video depth live` on macOS: builds, and opens an `avfoundation` camera at a rate it offers ([#1542](https://github.com/zspacelabs/bunsen/pull/1542))
- *(burner)* a metal-only build compiles (irrefutable cube `if let` in device_memory_bytes) ([#1508](https://github.com/zspacelabs/bunsen/pull/1508))
- *(errors)* keep parse sources, catalog errors and placed frames ([#1467](https://github.com/zspacelabs/bunsen/pull/1467))
- *(signal)* `irfft_rows` builds in release ([#1462](https://github.com/zspacelabs/bunsen/pull/1462))
- *(dyn-tensor)* `DynTensor::from_data` keeps the data's dtype ([#1451](https://github.com/zspacelabs/bunsen/pull/1451))
- *(maps)* `MapExpAffine2d` meets its input in the input's dtype ([#1370](https://github.com/zspacelabs/bunsen/pull/1370))
- *(bunsen)* `try_` paths that panicked, and two configs that could not build ([#1369](https://github.com/zspacelabs/bunsen/pull/1369))
- *(conv)* a half-precision conv block's norm and activation compute in f32, rounding once each ([#1329](https://github.com/zspacelabs/bunsen/pull/1329))
- *(conv)* a half-precision grouped conv on a cubecl device computes in f32 ([#1328](https://github.com/zspacelabs/bunsen/pull/1328))
- *(maps)* [**breaking**] stochastic depth reaches nested residuals; drop sites and rates are refused where nothing can drop ([#1304](https://github.com/zspacelabs/bunsen/pull/1304))
- *(conv)* half-precision convs on the cubecl backends sum in f32, as one matmul over unfolded windows ([#1301](https://github.com/zspacelabs/bunsen/pull/1301))
- *(conv-net)* the conv net takes its images in its own dtype ([#1298](https://github.com/zspacelabs/bunsen/pull/1298))

### Other

- *(bunsen)* Silero VAD frees its extended chunk; contract unpacks without a `Vec` ([#1572](https://github.com/zspacelabs/bunsen/pull/1572))
- *(mllama)* Llama 3.2 Vision decodes through the driver's path, and chats text against transformers ([#1570](https://github.com/zspacelabs/bunsen/pull/1570))
- *(attention_lm, hybrid_lm)* describe the two architecture kits as they are ([#1567](https://github.com/zspacelabs/bunsen/pull/1567))
- *(hybrid_lm)* [**breaking**] the Qwen3.5 and Olmicro loaders move into the `hybrid_lm` kit ([#1566](https://github.com/zspacelabs/bunsen/pull/1566))
- *(hybrid_lm)* [**breaking**] the Qwen3.5 and Olmicro `transformers` readers and rekeys move to `hybrid_lm::interop::transformers` ([#1565](https://github.com/zspacelabs/bunsen/pull/1565))
- *(olmo)* [**breaking**] the Olmicro layout reads into `HybridLmContractConfig`; `OlmicroContractConfig` removed ([#1564](https://github.com/zspacelabs/bunsen/pull/1564))
- *(qwen3_5)* [**breaking**] the Qwen3.5 layout reads into `HybridLmContractConfig`; `Qwen3_5ContractConfig` removed ([#1563](https://github.com/zspacelabs/bunsen/pull/1563))
- *(attention_lm)* [**breaking**] the Llama, Qwen3 and OLMoE loaders move into the `attention_lm` kit ([#1561](https://github.com/zspacelabs/bunsen/pull/1561))
- *(attention_lm)* [**breaking**] the Llama, Qwen3 and OLMoE `transformers` readers move to `attention_lm::interop::transformers` ([#1560](https://github.com/zspacelabs/bunsen/pull/1560))
- *(olmo)* [**breaking**] the OLMoE layout reads into `AttentionLmContractConfig`; `OlmoeContractConfig` removed ([#1559](https://github.com/zspacelabs/bunsen/pull/1559))
- *(qwen3)* [**breaking**] the Qwen3 layout reads into `AttentionLmContractConfig`; `Qwen3ContractConfig` removed ([#1558](https://github.com/zspacelabs/bunsen/pull/1558))
- *(llama)* [**breaking**] the Llama layout reads into `AttentionLmContractConfig`; `LlamaContractConfig` removed ([#1557](https://github.com/zspacelabs/bunsen/pull/1557))
- *(bunsen)* the FFT kernels' recorded speed, in `ops::signal::fft`'s `## Performance` ([#1513](https://github.com/zspacelabs/bunsen/pull/1513))
- *(validation)* [**breaking**] the validation crates by problem, group and family ([#1507](https://github.com/zspacelabs/bunsen/pull/1507))
- [**breaking**] fallible constructors named try_new/try_with_*; infallible default factories; DynTensor bounds its rank at wrap time ([#1494](https://github.com/zspacelabs/bunsen/pull/1494))
- [**breaking**] Result-returning lookups and checks named try_/check_; panicking test helpers assert_* ([#1493](https://github.com/zspacelabs/bunsen/pull/1493))
- *(catalog)* [**breaking**] a class binds each build's own resource (`$own`); the LM classes state their slots ([#1492](https://github.com/zspacelabs/bunsen/pull/1492))
- *(catalog)* [**breaking**] contracts extend an abstract `$base`; `timm-classifier` and `yolo-dense` ([#1491](https://github.com/zspacelabs/bunsen/pull/1491))
- *(catalog)* [**breaking**] YOLO template classes; class `$license`/`$origin` and merged `$args`; one kit's publisher in its own layer ([#1490](https://github.com/zspacelabs/bunsen/pull/1490))
- *(mllama)* [**breaking**] processor geometry on `MllamaImageProcessorConfig`; one decode entry through `CachedLm` ([#1489](https://github.com/zspacelabs/bunsen/pull/1489))
- *(transformers)* `LmToy::load::<K>` and `check_lm_toys::<K>`; `BF16_MOE_TOY_FRACTION` with its measurement ([#1488](https://github.com/zspacelabs/bunsen/pull/1488))
- *(transformers)* [**breaking**] fixed LM knobs as config fields; `ExpertStackConfig::chunk_rows` ([#1487](https://github.com/zspacelabs/bunsen/pull/1487))
- *(transformers)* [**breaking**] one `LmSparseMoeConfig` and `HybridMixerKind`; `SparseMoeConfig::top_k` and `PatternedStackConfig::try_hybrid` ([#1486](https://github.com/zspacelabs/bunsen/pull/1486))
- *(transformers)* [**breaking**] `LmContractMeta` for every LM contract config; `try_` names for `layer` and `text_structure` ([#1485](https://github.com/zspacelabs/bunsen/pull/1485))
- *(transformers)* [**breaking**] an LM kit's catalog contract and default row on the trait; one generic providers and factory ([#1484](https://github.com/zspacelabs/bunsen/pull/1484))
- *(errors)* load mismatches carry typed causes ([#1483](https://github.com/zspacelabs/bunsen/pull/1483))
- *(transformers)* [**breaking**] the rekey is the LM kit's rung; one generic load and header check ([#1482](https://github.com/zspacelabs/bunsen/pull/1482))
- *(transformers)* [**breaking**] one rotary reader; Llama, Mllama, OLMoE and Olmicro read through the decoder section ([#1481](https://github.com/zspacelabs/bunsen/pull/1481))
- *(transformers)* [**breaking**] one text stem and one Llama-line rekey; layer rekeys named `{kit}_layer_rekey` ([#1480](https://github.com/zspacelabs/bunsen/pull/1480))
- *(errors)* [**breaking**] fallible functions under panicking names become `try_x` ([#1478](https://github.com/zspacelabs/bunsen/pull/1478))
- *(errors)* [**breaking**] `data`'s `try_validate`s, `tokenizers` errors as causes, `WeightsCacheArgs::try_init` ([#1477](https://github.com/zspacelabs/bunsen/pull/1477))
- *(fetch)* [**breaking**] `bunsen-fetch` returns `BunsenError`; `FetchFailure` is a `BunsenCause` ([#1475](https://github.com/zspacelabs/bunsen/pull/1475))
- *(errors)* `bunsen-errors`, the error model as a burn-free crate ([#1474](https://github.com/zspacelabs/bunsen/pull/1474))
- *(contracts)* [**breaking**] the shape contracts' `try_` forms return `BunsenResult` ([#1471](https://github.com/zspacelabs/bunsen/pull/1471))
- *(errors)* [**breaking**] `Violations` and `Multiple::collect`, one collapse rule, `Multiple` reported as a tree ([#1470](https://github.com/zspacelabs/bunsen/pull/1470))
- *(errors)* [**breaking**] `with_message`, `with_help`, and `ForeignResultExt` for foreign errors ([#1469](https://github.com/zspacelabs/bunsen/pull/1469))
- *(errors)* [**breaking**] `BunsenCause`, one trait for causes that know their error ([#1468](https://github.com/zspacelabs/bunsen/pull/1468))
- *(errors)* [**breaking**] the written rules, and the sites they move ([#1466](https://github.com/zspacelabs/bunsen/pull/1466))
- *(errors)* [**breaking**] `BunsenErrorCategory` and `BunsenBlame`: what happened, and who must change ([#1464](https://github.com/zspacelabs/bunsen/pull/1464))
- *(testing)* [**breaking**] googletest under `ErrorMatcher`, `TensorMatcher` and the speech matchers; bunsen's own matcher core goes ([#1463](https://github.com/zspacelabs/bunsen/pull/1463))
- *(images)* imports for the image kits' inline paths ([#1461](https://github.com/zspacelabs/bunsen/pull/1461))
- *(images)* [**breaking**] `SourceMap<T>`, under `DepthMap`, `ClassMap` and the instance masks ([#1459](https://github.com/zspacelabs/bunsen/pull/1459))
- *(images)* one dense toy harness; `toy_conv`, `toy_dense_structure`; `Leftover` pattern sets ([#1458](https://github.com/zspacelabs/bunsen/pull/1458))
- *(images)* [**breaking**] `ImageModelCard::tasks`; the dense drivers' shared steps ([#1457](https://github.com/zspacelabs/bunsen/pull/1457))
- *(timm)* ViT and DeiT through `load_checkpoint_placed` ([#1456](https://github.com/zspacelabs/bunsen/pull/1456))
- *(timm)* [**breaking**] `BEiT*`, `CaiT*`, `XCiT*`: the papers' casing for the three families' types ([#1454](https://github.com/zspacelabs/bunsen/pull/1454))
- *(timm)* BEiT, CaiT and XCiT through `load_checkpoint_placed`; `load_vit_kin_tensors`; one `vit_block_rekey` ([#1453](https://github.com/zspacelabs/bunsen/pull/1453))
- *(ultralytics)* [**breaking**] `UltralyticsYoloContract` and its generic loader, providers and row audit; YOLO structure in `support::yolo` ([#1452](https://github.com/zspacelabs/bunsen/pull/1452))
- *(ultralytics)* `YoloScaleConfig::try_validate_for`, the one scale check ([#1449](https://github.com/zspacelabs/bunsen/pull/1449))
- *(kits)* [**breaking**] kit tags in snake case: `swin_v1`, `swin_v2`, `qwen3_5`, `yolo_cls`, `yolo_det`, `yolo_sem`, `yolo_depth` ([#1448](https://github.com/zspacelabs/bunsen/pull/1448))
- [**breaking**] `burner::device::{BackendStack, DeviceRuntime, BackendSet, BackendMap}`; one merge of shard headers; every pickle through `uast-pickle` ([#1443](https://github.com/zspacelabs/bunsen/pull/1443))
- *(blocks)* [**breaking**] zero-caller items go; `RevisionTable::check`; `ConvNetDropBlockConfig` ([#1442](https://github.com/zspacelabs/bunsen/pull/1442))
- *(ops)* [**breaking**] `try_` names in `ops::images`; `SourceFrame`; one `read_scored`; class-map chunks from `max_buffer_bytes` ([#1441](https://github.com/zspacelabs/bunsen/pull/1441))
- *(blocks)* [**breaking**] per-head fusion as `DenseHeadConfig::Fused`; `PyramidMapHead`'s `merge` is `collapse` ([#1440](https://github.com/zspacelabs/bunsen/pull/1440))
- *(blocks)* [**breaking**] `DensePredictionStructureConfig`; conv-net backbone methods; `PyramidResampleConfig::nearest` ([#1439](https://github.com/zspacelabs/bunsen/pull/1439))
- *(blocks)* `ConvBlock2dConfig::padded`; pool arithmetic in `ops::conv`; burn's SAME pools ([#1437](https://github.com/zspacelabs/bunsen/pull/1437))
- *(blocks)* `assert_pyramid_levels`; per-level channel checks run in debug and test builds ([#1436](https://github.com/zspacelabs/bunsen/pull/1436))
- *(blocks)* Meta bodies written once, on the step kinds and over accessors ([#1435](https://github.com/zspacelabs/bunsen/pull/1435))
- *(blocks)* one check that a sequence fits its channels; `MapSeq1d` and `MapSeq2d` share their chain ([#1434](https://github.com/zspacelabs/bunsen/pull/1434))
- *(catalog)* [**breaking**] `qwen3.5` and `sortformer-v2` name what they cover ([#1431](https://github.com/zspacelabs/bunsen/pull/1431))
- *(tts)* [**breaking**] how a TTS model speaks is its policy; the behaviour flags go ([#1428](https://github.com/zspacelabs/bunsen/pull/1428))
- the timm prefab generators go; each kit names its generator in history ([#1426](https://github.com/zspacelabs/bunsen/pull/1426))
- *(bunsen-tool)* [**breaking**] the module tree is the command tree; command types are named by their paths ([#1425](https://github.com/zspacelabs/bunsen/pull/1425))
- [**breaking**] `hf:` refs go; a model outside the catalog loads from a probed extension ([#1422](https://github.com/zspacelabs/bunsen/pull/1422))
- [**breaking**] the remaining prefab tables go; a model's geometry is its catalog entry's ([#1421](https://github.com/zspacelabs/bunsen/pull/1421))
- *(catalog)* [**breaking**] a `language` list names what a model handles well; `"*"` goes; probes take the card's ([#1420](https://github.com/zspacelabs/bunsen/pull/1420))
- *(catalog)* [**breaking**] one `pytorch` format; a checkpoint's dtype is its `$dtype` ([#1419](https://github.com/zspacelabs/bunsen/pull/1419))
- *(images)* [**breaking**] the timm kits' prefab tables go; their architectures are the catalog's ([#1417](https://github.com/zspacelabs/bunsen/pull/1417))
- *(catalog)* the language families' probes live on their classes ([#1409](https://github.com/zspacelabs/bunsen/pull/1409))
- *(catalog)* `OrderedNode` reads and edits a catalog tree in place ([#1406](https://github.com/zspacelabs/bunsen/pull/1406))
- *(bunsen)* [**breaking**] model selection's clap-free half in core, its flags in `bunsen-app` ([#1402](https://github.com/zspacelabs/bunsen/pull/1402))
- *(bunsen-tool)* `summary` reads the kit tables ([#1399](https://github.com/zspacelabs/bunsen/pull/1399))
- *(speech)* the speech kits' tables; `TtsFamily` and `AsrKit` read them ([#1398](https://github.com/zspacelabs/bunsen/pull/1398))
- *(chat)* [**breaking**] `DynCachedLm`, one chat over any kit's model ([#1394](https://github.com/zspacelabs/bunsen/pull/1394))
- *(images)* [**breaking**] `ImageKitContract` and `ImageConstructConfig`, neutral names ([#1392](https://github.com/zspacelabs/bunsen/pull/1392))
- *(bunsen)* [**breaking**] one rendering of a build's presets, facts and dtypes ([#1388](https://github.com/zspacelabs/bunsen/pull/1388))
- *(bunsen)* paper links cite the modelopedia's bibliography ([#1379](https://github.com/zspacelabs/bunsen/pull/1379))
- the new tests onto `support::testing` ([#1374](https://github.com/zspacelabs/bunsen/pull/1374))
- *(blocks)* ecosystem and model names under `## Discussion` ([#1373](https://github.com/zspacelabs/bunsen/pull/1373))
- stale indexes and docs, tool and kits ([#1372](https://github.com/zspacelabs/bunsen/pull/1372))
- *(yolo)* the YOLO dense body's lowering and layer table, shared ([#1352](https://github.com/zspacelabs/bunsen/pull/1352))
- *(yolo)* validate the five `YOLO11` detector rows against the ultralytics package ([#1331](https://github.com/zspacelabs/bunsen/pull/1331))
- *(yolo)* the YOLO size rule and layer-table blocks move to the shared Ultralytics tier ([#1320](https://github.com/zspacelabs/bunsen/pull/1320))
- *(maps)* YOLOv8's pooling aggregation held to the reference; the probe records detection facts ([#1310](https://github.com/zspacelabs/bunsen/pull/1310))
- *(maps)* [**breaking**] a drop wraps the step it regularizes (`MapDrop2d`) ([#1292](https://github.com/zspacelabs/bunsen/pull/1292))
- *(conv-net)* [**breaking**] the conv net is `blocks::maps` sequences; its units are `MapResidual2d`s ([#1290](https://github.com/zspacelabs/bunsen/pull/1290))
- *(blocks)* [**breaking**] `MapSeq1d` replaces `ConvSeq1d` ([#1286](https://github.com/zspacelabs/bunsen/pull/1286))
- *(blocks)* [**breaking**] `blocks::maps`' feature-map sequence replaces `ConvSeq2d` ([#1285](https://github.com/zspacelabs/bunsen/pull/1285))
- *(validation)* every fixture generator lives in `validation/tools/` ([#1284](https://github.com/zspacelabs/bunsen/pull/1284))

## [0.47.0](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.46.0...bunsen-v0.47.0) - 2026-12-03

### Added

- *(bunsen-tool)* `chat family olmo`, the OLMoE chat models under their Tulu templates ([#1257](https://github.com/zspacelabs/bunsen/pull/1257))
- *(olmoe-validation)* OLMoE against `transformers`, the whole model in bf16 on a card and in f32 on the CPU ([#1256](https://github.com/zspacelabs/bunsen/pull/1256))
- *(olmo)* the six OLMoE rows, `olmoe-lm`, and their branches as revisions ([#1255](https://github.com/zspacelabs/bunsen/pull/1255))
- *(catalog)* a revision's shards unpinned when it is looked up without the Hub's listing ([#1254](https://github.com/zspacelabs/bunsen/pull/1254))
- *(olmo)* the `olmoe` reader, `OlmoeForCausalLM` checkpoints into `OlmoeContractConfig` ([#1253](https://github.com/zspacelabs/bunsen/pull/1253))
- *(olmo)* `OlmoeContractConfig`, an OLMoE's geometry beside Olmicro's ([#1251](https://github.com/zspacelabs/bunsen/pull/1251))
- *(attention)* `QkNormPlacement::Projection`, a QK-norm over the whole projection ([#1249](https://github.com/zspacelabs/bunsen/pull/1249))
- *(qwen)* Qwen3-235B-A22B, Qwen3-Coder-480B-A35B, Qwen3.5-122B-A10B and -397B-A17B rows, header-checked ([#1247](https://github.com/zspacelabs/bunsen/pull/1247))
- *(transformers-lm)* `check_header`, a checkpoint checked from its shards' headers ([#1245](https://github.com/zspacelabs/bunsen/pull/1245))
- *(rekey)* `Rekey::check_load`, a checkpoint checked against a module from its header alone ([#1244](https://github.com/zspacelabs/bunsen/pull/1244))
- *(bunsen-tool)* `generate`, a text continued by a base model; `--model row@revision` ([#1243](https://github.com/zspacelabs/bunsen/pull/1243))
- *(olmicro-validation)* Olmicro against its remote code, five sizes and ten training checkpoints ([#1242](https://github.com/zspacelabs/bunsen/pull/1242))
- *(olmo)* the five Olmicro rows, their 1707 training checkpoints as revisions ([#1241](https://github.com/zspacelabs/bunsen/pull/1241))
- *(olmo)* the OLMo kit, Olmicro's hybrid decoder from its `transformers` checkpoints ([#1240](https://github.com/zspacelabs/bunsen/pull/1240))
- *(embedding)* `EmbeddingScaleOrder`, a token embedding's scale before or after its norm ([#1239](https://github.com/zspacelabs/bunsen/pull/1239))
- *(attention)* `AttentionOutputGate::ElementwiseProjected`, per-channel gates from their own projection ([#1238](https://github.com/zspacelabs/bunsen/pull/1238))
- *(delta-net)* `beta_scale`, the write strength's sigmoid scaled (negative eigenvalues) ([#1237](https://github.com/zspacelabs/bunsen/pull/1237))
- *(rekey)* `Rekey::join`, a checkpoint's separate parts into one parameter ([#1236](https://github.com/zspacelabs/bunsen/pull/1236))
- *(builds)* `row@revision` lookups, pinned from the Hub's listing at the commit ([#1232](https://github.com/zspacelabs/bunsen/pull/1232))
- *(catalog)* `$revisions`, the other commits a build can be had at ([#1231](https://github.com/zspacelabs/bunsen/pull/1231))
- *(mllama)* cached decoding with images, `MllamaDecodeState` ([#1230](https://github.com/zspacelabs/bunsen/pull/1230))
- *(conv)* patch convolutions as one matmul; Mllama's through `PatchEmbed` ([#1227](https://github.com/zspacelabs/bunsen/pull/1227))
- *(attention)* run sdpa's queries in row blocks past a score budget ([#1226](https://github.com/zspacelabs/bunsen/pull/1226))
- *(mllama)* Llama 3.2 11B Vision and Vision Instruct by name ([#1225](https://github.com/zspacelabs/bunsen/pull/1225))
- *(mllama)* Mllama's image processor and cross-attention mask ([#1224](https://github.com/zspacelabs/bunsen/pull/1224))
- *(mllama)* the whole Mllama model, against `transformers` ([#1223](https://github.com/zspacelabs/bunsen/pull/1223))
- *(mllama)* the Mllama kit's vision encoder, against `transformers` ([#1222](https://github.com/zspacelabs/bunsen/pull/1222))
- *(attention)* a per-item `[B, T, T]` attention mask for encoder stacks ([#1221](https://github.com/zspacelabs/bunsen/pull/1221))
- *(blocks)* cross attention as a token mixer, `TokenMixer::Cross` ([#1220](https://github.com/zspacelabs/bunsen/pull/1220))
- *(attention)* a per-query item mask in `scaled_dot_product_attention` ([#1219](https://github.com/zspacelabs/bunsen/pull/1219))
- *(blocks)* a `tanh` gate on `ResidualSublayer`, Flamingo's gated residual ([#1218](https://github.com/zspacelabs/bunsen/pull/1218))
- *(llama)* `llama-model-validation`, Llama 3.2 and Llama Guard 3 1B against `transformers` ([#1211](https://github.com/zspacelabs/bunsen/pull/1211))
- *(chat)* a message's content as typed parts, for a template that reads them (Llama Guard 3 1B's) ([#1209](https://github.com/zspacelabs/bunsen/pull/1209))
- *(llama)* the pretrained Llama checkpoints, Llama 2 to 3.2 and Llama Guard 3, and `chat family llama` ([#1208](https://github.com/zspacelabs/bunsen/pull/1208))
- *(qwen3)* read a rotary scaling, so the model cards' `YaRN` runs ([#1206](https://github.com/zspacelabs/bunsen/pull/1206))
- *(llama)* the Llama kit, the decoder of Llama 2 to 3.2 and its `transformers` interop ([#1203](https://github.com/zspacelabs/bunsen/pull/1203))
- *(transformers)* read a `config.json`'s rotary scaling once, `llama3` and `yarn` among them ([#1202](https://github.com/zspacelabs/bunsen/pull/1202))
- *(transformers)* `YaRN` rotary scaling, and its attention factor ([#1205](https://github.com/zspacelabs/bunsen/pull/1205))
- *(transformers)* NTK-by-parts rotary scaling, Llama 3.1's ([#1201](https://github.com/zspacelabs/bunsen/pull/1201))
- *(qwen3_5)* the Qwen3.5-35B-A3B rows, checked by their first four layers on a card ([#1199](https://github.com/zspacelabs/bunsen/pull/1199))
- *(qwen3_5)* the Qwen3.5 kit reads, builds and loads `qwen3_5_moe` checkpoints ([#1197](https://github.com/zspacelabs/bunsen/pull/1197))
- *(qwen3)* the Qwen3-30B-A3B rows, checked on the CPU by `load` and `smoke` ([#1196](https://github.com/zspacelabs/bunsen/pull/1196))
- *(bunsen-tool)* a model a command chooses, not names, fits three quarters of its device ([#1195](https://github.com/zspacelabs/bunsen/pull/1195))
- *(qwen3)* the Qwen3 kit reads, builds and loads `qwen3_moe` checkpoints ([#1194](https://github.com/zspacelabs/bunsen/pull/1194))
- *(blocks)* an expert stack larger than a buffer runs in groups of experts, for wgpu ([#1192](https://github.com/zspacelabs/bunsen/pull/1192))
- *(burner)* `Rekey::stack` loads per-expert tensors into a packed parameter ([#1189](https://github.com/zspacelabs/bunsen/pull/1189))
- *(blocks)* `SparseMoe` builds its shared expert, gated or not ([#1188](https://github.com/zspacelabs/bunsen/pull/1188))
- *(xcit)* 42 timm hub rows, in the image kits' table, with three validation rows ([#1184](https://github.com/zspacelabs/bunsen/pull/1184))
- *(xcit)* the `xcit` kit: `XCiT` as the generic vision encoder ([#1183](https://github.com/zspacelabs/bunsen/pull/1183))
- *(images)* a Fourier position encoding on the prefix tokens, for XCiT ([#1182](https://github.com/zspacelabs/bunsen/pull/1182))
- *(images)* a conv-stem patch embedding on the vision encoder, for XCiT ([#1181](https://github.com/zspacelabs/bunsen/pull/1181))
- *(transformers)* the vision encoder's stack is a decoder or a cross-covariance stack ([#1180](https://github.com/zspacelabs/bunsen/pull/1180))
- *(transformers)* the cross-covariance stack, XCiT's layers ([#1179](https://github.com/zspacelabs/bunsen/pull/1179))
- *(transformers)* cross-covariance attention, for XCiT ([#1178](https://github.com/zspacelabs/bunsen/pull/1178))
- *(cait)* 10 timm hub rows, in the image kits' table, with three validation rows ([#1176](https://github.com/zspacelabs/bunsen/pull/1176))
- *(cait)* the `cait` kit: `CaiT` as the generic vision encoder ([#1175](https://github.com/zspacelabs/bunsen/pull/1175))
- *(transformers)* a class-attention tail on the generic vision encoder, for CaiT and XCiT ([#1174](https://github.com/zspacelabs/bunsen/pull/1174))
- *(transformers)* talking-heads attention in the shared attention, for CaiT ([#1173](https://github.com/zspacelabs/bunsen/pull/1173))
- *(validation)* CUDA float32 values for every check CUDA's TF32 fails ([#1171](https://github.com/zspacelabs/bunsen/pull/1171))
- *(testing)* [**breaking**] a record's match takes a named tolerance, resolved on the tensor's backend ([#1169](https://github.com/zspacelabs/bunsen/pull/1169))
- *(beit)* 13 timm hub rows, in the image kits' table, with three validation rows ([#1166](https://github.com/zspacelabs/bunsen/pull/1166))
- *(beit)* the `beit` kit: `BEiT` and `BEiT` v2 as the generic vision encoder ([#1165](https://github.com/zspacelabs/bunsen/pull/1165))
- *(transformers)* [**breaking**] a per-head relative position bias over a grid, in the shared attention ([#1164](https://github.com/zspacelabs/bunsen/pull/1164))
- *(builds)* a converted copy's key spells the device's largest buffer ([#1160](https://github.com/zspacelabs/bunsen/pull/1160))
- *(transformers)* [**breaking**] a head's own projection is an `LmProjection` on a `TokenTable` ([#1159](https://github.com/zspacelabs/bunsen/pull/1159))
- *(formats)* a chunked token table loads from the one tensor a checkpoint stores ([#1158](https://github.com/zspacelabs/bunsen/pull/1158))
- *(transformers)* [**breaking**] `TokenTable`, a token table whole or in row chunks ([#1157](https://github.com/zspacelabs/bunsen/pull/1157))
- *(burner)* `max_buffer_bytes`, the largest buffer a device's backend allocates ([#1156](https://github.com/zspacelabs/bunsen/pull/1156))

### Fixed

- *(bunsen-tool)* an empty choice names the `fits` stage, its budget and `--ignore-fit` ([#1277](https://github.com/zspacelabs/bunsen/pull/1277))
- *(load)* a load lists its module's parameters lazily, and reports a failed upload ([#1259](https://github.com/zspacelabs/bunsen/pull/1259))
- *(kits)* each pretrained's `probed` keeps its doc, `check_tensors` its own ([#1252](https://github.com/zspacelabs/bunsen/pull/1252))
- *(tokens)* a `LlamaTokenizer`'s pipeline as `transformers` 5 builds it ([#1215](https://github.com/zspacelabs/bunsen/pull/1215))
- *(transformers)* the window and grid biases' constant tensors move with the module ([#1186](https://github.com/zspacelabs/bunsen/pull/1186))

### Other

- eleven tests that could not fail now check what their names say ([#1280](https://github.com/zspacelabs/bunsen/pull/1280))
- The Bunsen Modelopedia, by its full name, and linked from the READMEs' Models blocks ([#1272](https://github.com/zspacelabs/bunsen/pull/1272))
- *(olmo)* the kit's Olmicro-only items named `Olmicro…` ([#1250](https://github.com/zspacelabs/bunsen/pull/1250))
- *(llama)* Llama 3.2 11B Vision Instruct against `transformers`, bf16 on cuda ([#1228](https://github.com/zspacelabs/bunsen/pull/1228))
- *(burner)* `RowChunkedParam`, a parameter whole or in row chunks, for any rank ([#1191](https://github.com/zspacelabs/bunsen/pull/1191))
- *(fixtures)* Qwen3 MoE and Qwen3.5 MoE toys, for the MoE kits ([#1187](https://github.com/zspacelabs/bunsen/pull/1187))

## [0.46.0](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.45.0...bunsen-v0.46.0) - 2026-11-29

### Added

- *(cache)* `ResourceCache::gc_plan`, what `cache gc` removes, ranked ([#1093](https://github.com/zspacelabs/bunsen/pull/1093))
- *(cache)* `KeepAndDropDownloads` removes the downloads a saved copy stands for ([#1092](https://github.com/zspacelabs/bunsen/pull/1092))
- *(cache)* a manifest beside each converted copy, naming what it shadows ([#1091](https://github.com/zspacelabs/bunsen/pull/1091))
- *(cache)* [**breaking**] `ConvertedWeights`, a policy for converted copies, in place of the bool ([#1090](https://github.com/zspacelabs/bunsen/pull/1090))
- *(sknet)* the SKNet kit, timm's Selective Kernel Networks on the generic conv net ([#1053](https://github.com/zspacelabs/bunsen/pull/1053))
- *(conv-net)* SKNet's selective kernel ([#1052](https://github.com/zspacelabs/bunsen/pull/1052))
- *(resnest)* the ResNeSt kit, timm's ResNeSt on the generic conv net ([#1051](https://github.com/zspacelabs/bunsen/pull/1051))
- *(conv-net)* ResNeSt's split attention and its avd pool ([#1050](https://github.com/zspacelabs/bunsen/pull/1050))
- *(res2net)* the Res2Net kit, timm's Res2Net and Res2NeXt on the generic conv net ([#1049](https://github.com/zspacelabs/bunsen/pull/1049))
- *(conv-net)* the spatial-mixer seam and Res2Net's scale split ([#1048](https://github.com/zspacelabs/bunsen/pull/1048))
- *(vit)* the 11 hybrid ViT rows, three validated against timm ([#1046](https://github.com/zspacelabs/bunsen/pull/1046))
- *(vit)* the hybrid ViTs, a ResNetV2 backbone before the patch embed ([#1045](https://github.com/zspacelabs/bunsen/pull/1045))
- *(vision-encoder)* an optional conv backbone before the patch embedding ([#1044](https://github.com/zspacelabs/bunsen/pull/1044))
- *(resnetv2)* the non-preact ResNetV2, the hybrid ViT's backbone ([#1043](https://github.com/zspacelabs/bunsen/pull/1043))
- *(conv-net)* SAME padding, the SAME max pool, and stem-only nets ([#1042](https://github.com/zspacelabs/bunsen/pull/1042))
- *(bunsen-tool)* `classify` and `embed` load the ResNetV2 and BiT checkpoints ([#1040](https://github.com/zspacelabs/bunsen/pull/1040))
- *(resnetv2)* the ResNetV2 kit, the pre-activation ResNet and BiT on the generic conv net, with timm's checkpoints ([#1038](https://github.com/zspacelabs/bunsen/pull/1038))
- *(conv-net)* weight standardization, EvoNorm-S0, and ResNetV2's pre-activation pieces ([#1037](https://github.com/zspacelabs/bunsen/pull/1037))
- *(regnet)* RegNetV and RegNetZ, with pre-activation units, units with no residual and a final conv ([#1035](https://github.com/zspacelabs/bunsen/pull/1035))
- *(bunsen-tool)* `classify` and `embed` load the RegNet checkpoints ([#1034](https://github.com/zspacelabs/bunsen/pull/1034))
- *(regnet)* the RegNet kit, RegNetX and RegNetY on the generic conv net, with timm's checkpoints ([#1032](https://github.com/zspacelabs/bunsen/pull/1032))
- *(conv-net)* a unit's channel attention after its mixer, and RegNet's squeeze-excite ([#1031](https://github.com/zspacelabs/bunsen/pull/1031))
- *(vit)* BEiT3's sub-LN norms, and its rows ([#1029](https://github.com/zspacelabs/bunsen/pull/1029))
- *(vit)* gated MLPs, RMS norms and the bias-free projections; AIMv2 and the giant DINOv2 ([#1028](https://github.com/zspacelabs/bunsen/pull/1028))
- *(vit)* the attention pool (`map`), and the SigLIP and SigLIP 2 towers ([#1027](https://github.com/zspacelabs/bunsen/pull/1027))
- *(vit)* 143 timm rows on the generated prefabs, and eight validation rows ([#1026](https://github.com/zspacelabs/bunsen/pull/1026))
- *(vit)* the prefabs generated from timm, 101 of them, with res-post blocks, no final norm and patch remainders ([#1025](https://github.com/zspacelabs/bunsen/pull/1025))
- *(bunsen-tool)* `classify` and `embed` load the Swin V1 and V2 checkpoints ([#1017](https://github.com/zspacelabs/bunsen/pull/1017))
- *(swin)* the Swin V1 kit, and the Swin-S3 geometries, with timm's checkpoints ([#1016](https://github.com/zspacelabs/bunsen/pull/1016))
- *(swin)* [**breaking**] the Swin V2 kit on the generic staged vision encoder, with timm's checkpoints ([#1015](https://github.com/zspacelabs/bunsen/pull/1015))
- *(blocks)* stochastic depth on a residual sublayer, attention dropout in a window ([#1014](https://github.com/zspacelabs/bunsen/pull/1014))
- *(blocks)* `StagedVisionEncoderModel`, the generic hierarchical vision transformer ([#1013](https://github.com/zspacelabs/bunsen/pull/1013))
- *(blocks)* `WindowAttention`, Swin's shifted-window attention, as a token mixer ([#1012](https://github.com/zspacelabs/bunsen/pull/1012))
- *(ops)* window ops for the windowed vision transformers, against timm's ([#1011](https://github.com/zspacelabs/bunsen/pull/1011))
- *(deit)* the `deit` kit: `DeiT` and `DeiT` III, distilled and plain ([#999](https://github.com/zspacelabs/bunsen/pull/999))
- *(bunsen-tool)* `classify` and `embed` load the ViTs too ([#998](https://github.com/zspacelabs/bunsen/pull/998))
- *(vit)* `OpenAI` CLIP's own checkpoint layout, and its three timm rows ([#997](https://github.com/zspacelabs/bunsen/pull/997))
- *(vit)* 96 timm hub rows, and six of them validated against timm ([#996](https://github.com/zspacelabs/bunsen/pull/996))
- *(vit)* the `vit` kit: timm's `ViT`s as `VisionEncoderModel`s ([#995](https://github.com/zspacelabs/bunsen/pull/995))
- *(blocks)* `VisionEncoderModel`, the generic vision transformer ([#994](https://github.com/zspacelabs/bunsen/pull/994))
- *(blocks)* a ViT's embedding pieces: prefix tokens, QuickGELU, a bias-free patch embed ([#993](https://github.com/zspacelabs/bunsen/pull/993))
- *(catalog)* ImageNet's 12k and 21k label sets; timm rows bind their head's labels ([#992](https://github.com/zspacelabs/bunsen/pull/992))
- *(resnet)* [**breaking**] the head's select-adaptive pools and dropout ([#990](https://github.com/zspacelabs/bunsen/pull/990))
- *(resnet)* [**breaking**] ResNet-RS, the strided conv stem pool ([#989](https://github.com/zspacelabs/bunsen/pull/989))
- *(resnet)* [**breaking**] anti-aliased downsampling, blur and average pools (the AA- and Blur-ResNets) ([#988](https://github.com/zspacelabs/bunsen/pull/988))
- *(resnet)* [**breaking**] channel attention, squeeze-excite and ECA (the SE- and ECA-ResNets) ([#987](https://github.com/zspacelabs/bunsen/pull/987))
- *(resnet)* [**breaking**] deep and tiered stems, and average-pool shortcuts (the C, D, S and T variants) ([#986](https://github.com/zspacelabs/bunsen/pull/986))
- *(resnet)* [**breaking**] grouped and widened bottlenecks: `ResNeXt` and wide `ResNet` ([#985](https://github.com/zspacelabs/bunsen/pull/985))
- *(resnet)* [**breaking**] timm's `in_chans` and `channels`, and the group norm (`resnet50_gn`) ([#984](https://github.com/zspacelabs/bunsen/pull/984))
- *(catalog-builder)* `cargo catalog timm-rows`: a kit's timm hub rows, from the Hub ([#983](https://github.com/zspacelabs/bunsen/pull/983))
- *(resnet)* [**breaking**] a `ResNet` is a `ConvNetModel` ([#981](https://github.com/zspacelabs/bunsen/pull/981))
- *(blocks)* `ConvNetModel`, the generic residual conv net ([#980](https://github.com/zspacelabs/bunsen/pull/980))
- *(bunsen-tool)* `classify` and `embed`: images with timm and torchvision checkpoints ([#978](https://github.com/zspacelabs/bunsen/pull/978))
- *(datasets)* webdataset shards, and ImageNet's validation set pulled from its gated mirror ([#975](https://github.com/zspacelabs/bunsen/pull/975))
- *(fetch)* a Hub request carries the user's token, so gated repos load ([#974](https://github.com/zspacelabs/bunsen/pull/974))
- *(resnet)* [**breaking**] timm's ResNets from their hub repos: 42 rows, the old names aliases ([#971](https://github.com/zspacelabs/bunsen/pull/971))
- *(images)* timm's config.json, and a ResNet from a timm hub repo ([#970](https://github.com/zspacelabs/bunsen/pull/970))
- *(images)* [**breaking**] the image encoder and classifier seam; a ResNet load comes with its card ([#969](https://github.com/zspacelabs/bunsen/pull/969))
- *(images)* ImageNet's label sets, in the catalog and parsed ([#968](https://github.com/zspacelabs/bunsen/pull/968))
- *(images)* image files in `support::images`, and the eval transform from a file ([#967](https://github.com/zspacelabs/bunsen/pull/967))
- *(images)* center crops, normalisation and timm's eval-transform settings ([#966](https://github.com/zspacelabs/bunsen/pull/966))

### Fixed

- *(diarization, vad)* [**breaking**] argument rules are `ConstraintError`s; Silero's `try_validate` ([#1080](https://github.com/zspacelabs/bunsen/pull/1080))
- *(tts)* [**breaking**] config rules are `ConstraintError`s; the samplers' `try_init`; tests use matchers ([#1079](https://github.com/zspacelabs/bunsen/pull/1079))
- *(asr)* [**breaking**] `try_validate`; config rules are `ConstraintError`s; the driver's search checks are the search's ([#1078](https://github.com/zspacelabs/bunsen/pull/1078))
- *(language)* [**breaking**] foreign errors are causes; `try_init`, `try_stack`, `SearchConfig::try_validate` ([#1077](https://github.com/zspacelabs/bunsen/pull/1077))
- *(images)* [**breaking**] lowering rules are `ConstraintError`s; foreign errors are causes; `try_top_k` ([#1076](https://github.com/zspacelabs/bunsen/pull/1076))
- *(ops)* [**breaking**] config and argument rules are `ConstraintError`s; `try_validate`; `try_layer_mut` ([#1075](https://github.com/zspacelabs/bunsen/pull/1075))
- *(blocks)* [**breaking**] config rules are `ConstraintError`s; `try_init` bodies call `try_init` ([#1074](https://github.com/zspacelabs/bunsen/pull/1074))
- *(mixers)* the selective kernel refuses an input of the wrong width ([#1059](https://github.com/zspacelabs/bunsen/pull/1059))
- *(attention)* `CausalSelfAttentionConfig::try_validate`, so `try_init` returns refusals ([#1057](https://github.com/zspacelabs/bunsen/pull/1057))
- *(resnet)* a malformed stated geometry is an error, not replaced by `config.json` ([#1056](https://github.com/zspacelabs/bunsen/pull/1056))
- *(whisper)* `#[config(default = ..)]` on two head-width fields, the constant named for what it is ([#1055](https://github.com/zspacelabs/bunsen/pull/1055))
- *(contracts)* shape contracts on the signal ops and the leaf blocks ([#1023](https://github.com/zspacelabs/bunsen/pull/1023))
- *(contracts)* shape contracts on the transformer, reduction and table ops ([#1022](https://github.com/zspacelabs/bunsen/pull/1022))
- *(contracts)* shape contracts on the transformer blocks ([#1021](https://github.com/zspacelabs/bunsen/pull/1021))
- *(contracts)* shape contracts on the image ops and blocks ([#1020](https://github.com/zspacelabs/bunsen/pull/1020))
- *(resnet)* a stride-2 stage takes an odd size, as torch's does ([#976](https://github.com/zspacelabs/bunsen/pull/976))

### Other

- *(tool)* [**breaking**] catalog selection as `--select` expressions; `--model list` and `--select-help` ([#1145](https://github.com/zspacelabs/bunsen/pull/1145))
- CUDA values for `REORDER` and `TOY`, measured ([#1152](https://github.com/zspacelabs/bunsen/pull/1152))
- *(testing)* the test vocabulary is public ([#1151](https://github.com/zspacelabs/bunsen/pull/1151))
- tolerances tightened to what each comparison measures ([#1150](https://github.com/zspacelabs/bunsen/pull/1150))
- every test says what it pins ([#1149](https://github.com/zspacelabs/bunsen/pull/1149))
- test preambles import their vocabulary; test modules are `tests` ([#1148](https://github.com/zspacelabs/bunsen/pull/1148))
- a refusal test says what was refused ([#1146](https://github.com/zspacelabs/bunsen/pull/1146))
- the toy-fixture readers, and transcript, audio and turn matchers ([#1144](https://github.com/zspacelabs/bunsen/pull/1144))
- one idiom for "the config and the module answer the meta alike" ([#1143](https://github.com/zspacelabs/bunsen/pull/1143))
- one piece schedule for every streamed-in-pieces test ([#1142](https://github.com/zspacelabs/bunsen/pull/1142))
- *(asr)* one engine conformance check; the tiny Whisper built one way ([#1141](https://github.com/zspacelabs/bunsen/pull/1141))
- *(tts)* one toy loader per TTS kit, one stream check, one noisy tone ([#1140](https://github.com/zspacelabs/bunsen/pull/1140))
- one LM toy, one mixed-dtype check, the talker on `check_decoder_toy`, one toy tokenizer ([#1139](https://github.com/zspacelabs/bunsen/pull/1139))
- *(images)* one toy harness and one prefab check for the ten image kits ([#1138](https://github.com/zspacelabs/bunsen/pull/1138))
- every device test is guarded and `#[serial]`, and so is every device-RNG test ([#1136](https://github.com/zspacelabs/bunsen/pull/1136))
- a test's random input is a `seeded_tensor`; rate checks derive their band ([#1135](https://github.com/zspacelabs/bunsen/pull/1135))
- the `blocks` and `ops` maps and the kit indexes match the tree; the last rules ([#1134](https://github.com/zspacelabs/bunsen/pull/1134))
- *(blocks)* a block names no kit or model family outside its `## Discussion` ([#1133](https://github.com/zspacelabs/bunsen/pull/1133))
- *(signal)* [**breaking**] `SlidingStft` takes any FFT length; the log-mel converter runs on it ([#1132](https://github.com/zspacelabs/bunsen/pull/1132))
- [**breaking**] one stream vocabulary in `ops` and `blocks`, the module doing the work ([#1131](https://github.com/zspacelabs/bunsen/pull/1131))
- [**breaking**] the conv shape pairs follow `try_x` / `x`; `transcribe_long` is gone ([#1130](https://github.com/zspacelabs/bunsen/pull/1130))
- *(speech)* [**breaking**] Whisper's and Parakeet's names are qualified; `qwen3_asr` is the kit's tag ([#1129](https://github.com/zspacelabs/bunsen/pull/1129))
- *(images)* [**breaking**] RegNet's width quantum and Swin's norm are config fields ([#1128](https://github.com/zspacelabs/bunsen/pull/1128))
- *(blocks)* [**breaking**] a token pool is a kind for policies and a config that builds it ([#1127](https://github.com/zspacelabs/bunsen/pull/1127))
- *(blocks)* [**breaking**] timm's conv variant is one value, `Conv2dVariantOptions` ([#1126](https://github.com/zspacelabs/bunsen/pull/1126))
- *(blocks)* [**breaking**] a block's fixed norm or activation is a wrapper slot ([#1125](https://github.com/zspacelabs/bunsen/pull/1125))
- [**breaking**] norm and activation choices are the wrappers, in fields named `norm` and `act` ([#1124](https://github.com/zspacelabs/bunsen/pull/1124))
- *(images)* [**breaking**] `try_to_conv_net` in every conv-net kit; knob enums are `*Kind` ([#1122](https://github.com/zspacelabs/bunsen/pull/1122))
- *(blocks)* [**breaking**] the model width is `d_model`, the heads `n_heads` / `n_kv_heads` ([#1121](https://github.com/zspacelabs/bunsen/pull/1121))
- *(language)* [**breaking**] the LM kits on the image template: `contract.rs`, prefabs in `pretrained` ([#1120](https://github.com/zspacelabs/bunsen/pull/1120))
- *(language)* [**breaking**] Qwen3, Gemma and Qwen3.5 load to `LmDecoderModel` itself ([#1119](https://github.com/zspacelabs/bunsen/pull/1119))
- *(language)* [**breaking**] an LM kit's policy over the generic decoder is `{Family}ContractConfig` ([#1118](https://github.com/zspacelabs/bunsen/pull/1118))
- *(kits)* [**breaking**] a shared interop tier is ecosystem first, then its use ([#1117](https://github.com/zspacelabs/bunsen/pull/1117))
- no code in the other crates' `mod.rs` files ([#1115](https://github.com/zspacelabs/bunsen/pull/1115))
- no code in any of `bunsen`'s `mod.rs` files ([#1114](https://github.com/zspacelabs/bunsen/pull/1114))
- *(kits)* an interop module's code is in its files, not its `mod.rs` ([#1113](https://github.com/zspacelabs/bunsen/pull/1113))
- *(config)* literal defaults are written as literals ([#1112](https://github.com/zspacelabs/bunsen/pull/1112))
- *(contracts)* every sampled shape check is debug/test only, gated one way ([#1111](https://github.com/zspacelabs/bunsen/pull/1111))
- *(speech)* tensor-owning stream state derives `Module` ([#1109](https://github.com/zspacelabs/bunsen/pull/1109))
- *(tts)* the TTS kits' forwards checked by shape contracts ([#1108](https://github.com/zspacelabs/bunsen/pull/1108))
- *(tts)* [**breaking**] the TTS kits' take types and engines where the speech layout puts them ([#1107](https://github.com/zspacelabs/bunsen/pull/1107))
- *(tts)* `CodeSampler`, the filter chain both TTS samplers ran ([#1106](https://github.com/zspacelabs/bunsen/pull/1106))
- *(tts)* [**breaking**] one `TtsStop`; the take plumbing both engines repeated, once in `tts::driver` ([#1105](https://github.com/zspacelabs/bunsen/pull/1105))
- *(speech)* [**breaking**] ASR decoders are their configs; one Voxtral decode state; Parakeet's contracts ([#1104](https://github.com/zspacelabs/bunsen/pull/1104))
- *(speech)* [**breaking**] one speech kit layout: engines in `driver`, front ends in `blocks` ([#1103](https://github.com/zspacelabs/bunsen/pull/1103))
- *(whisper)* [**breaking**] Whisper's interop on the ladder of names ([#1102](https://github.com/zspacelabs/bunsen/pull/1102))
- *(whisper)* Whisper's decoders checked by shape contracts ([#1101](https://github.com/zspacelabs/bunsen/pull/1101))
- *(whisper)* [**breaking**] Whisper's driver files laid out as the other kits' ([#1100](https://github.com/zspacelabs/bunsen/pull/1100))
- *(whisper)* [**breaking**] Whisper's engine is built engine-first, as every ASR engine is ([#1099](https://github.com/zspacelabs/bunsen/pull/1099))
- *(speech)* [**breaking**] one ASR engine shell: `construct`, no zero window, a shared speaker cut ([#1098](https://github.com/zspacelabs/bunsen/pull/1098))
- *(speech)* [**breaking**] the voice-activity seam and gate in `speech::vad` ([#1097](https://github.com/zspacelabs/bunsen/pull/1097))
- *(speech)* [**breaking**] the log-mel front end and the feature seams in `speech::support` ([#1096](https://github.com/zspacelabs/bunsen/pull/1096))
- *(images)* [**breaking**] one type-erased image-kit table; `bunsen-tool` and the timm validation drive from it ([#1088](https://github.com/zspacelabs/bunsen/pull/1088))
- *(pretrained)* one row audit and one provider check per kit family ([#1087](https://github.com/zspacelabs/bunsen/pull/1087))
- *(pretrained)* `ResourceSet::try_get_checkpoint`; one wording for an unread kind ([#1086](https://github.com/zspacelabs/bunsen/pull/1086))
- *(images)* [**breaking**] one timm construct hook, one `config.json` lookup, one provider list; headless conv nets ([#1085](https://github.com/zspacelabs/bunsen/pull/1085))
- *(interop)* `load_checkpoint_placed` and `load_checkpoint_as`; the image kits read sharded checkpoints ([#1084](https://github.com/zspacelabs/bunsen/pull/1084))
- *(pretrained)* one home per resource constant; the LM provider list; language prefabs need no features ([#1083](https://github.com/zspacelabs/bunsen/pull/1083))
- *(rules)* config rules are `ConstraintError`s; `try_` bodies call `try_`; knobs are config fields ([#1081](https://github.com/zspacelabs/bunsen/pull/1081))
- *(encoders)* `encoders::testing::rope_stack`; the transfer test support re-exported under `testing` ([#1072](https://github.com/zspacelabs/bunsen/pull/1072))
- *(pretrained)* the factory's toy providers and `contract_lines` are public, under `testing` ([#1071](https://github.com/zspacelabs/bunsen/pull/1071))
- *(matching)* `TensorMatcher` is public, under `testing` ([#1070](https://github.com/zspacelabs/bunsen/pull/1070))
- *(deps)* `hamcrest`, `nearly`, `assert_float_eq` go; `pretty_assertions` for the long list compares ([#1068](https://github.com/zspacelabs/bunsen/pull/1068))
- *(matching)* `TensorMatcher`, crate-internal ([#1067](https://github.com/zspacelabs/bunsen/pull/1067))
- *(tolerances)* named tolerances, resolved per backend ([#1066](https://github.com/zspacelabs/bunsen/pull/1066))
- *(fixtures)* `testdata!`, `ToyFixture::assert_io`, `load_prefixed`, `int` ([#1065](https://github.com/zspacelabs/bunsen/pull/1065))
- *(assertions)* `expect_variant!`, `assert_config_eq`, `assert_rekeys` ([#1064](https://github.com/zspacelabs/bunsen/pull/1064))
- *(assertions)* `assert_scalar_close`, integer and boolean readbacks; hand-written checks use them ([#1063](https://github.com/zspacelabs/bunsen/pull/1063))
- *(matching)* the matcher core in `support::testing::matching`; a shorthand per error kind; `constraint` ([#1062](https://github.com/zspacelabs/bunsen/pull/1062))
- *(speech)* the Whisper hub check moves to the validation crate; an empty Silero test goes ([#1060](https://github.com/zspacelabs/bunsen/pull/1060))
- *(drop)* drop-block rate checks that fail when nothing drops ([#1058](https://github.com/zspacelabs/bunsen/pull/1058))
- shape contracts are expected in all tensor code, and why ([#1019](https://github.com/zspacelabs/bunsen/pull/1019))
- *(blocks)* [**breaking**] one `ClassifierHead` for the conv net and the vision encoder ([#1008](https://github.com/zspacelabs/bunsen/pull/1008))
- *(blocks)* [**breaking**] `DecoderStack` taps its one layer loop for per-layer outputs ([#1007](https://github.com/zspacelabs/bunsen/pull/1007))
- *(blocks)* [**breaking**] `PatchEmbed` on the norm seam, its geometry checked, not asserted ([#1006](https://github.com/zspacelabs/bunsen/pull/1006))
- *(blocks)* [**breaking**] one regularisation API on the conv net, one drop-path ramp ([#1005](https://github.com/zspacelabs/bunsen/pull/1005))
- *(blocks)* [**breaking**] the conv net's shortcut is one struct, an optional pool before a conv block ([#1004](https://github.com/zspacelabs/bunsen/pull/1004))
- *(blocks)* [**breaking**] one chain meta and one chain check for the conv net ([#1003](https://github.com/zspacelabs/bunsen/pull/1003))
- *(blocks)* [**breaking**] the parameter-free pools' configs build through `ModuleInit` ([#1002](https://github.com/zspacelabs/bunsen/pull/1002))
- *(blocks)* [**breaking**] dead code: `AbstractConvBlock2dConfig`, `DropPathRateDepthTable::total_depth` ([#1001](https://github.com/zspacelabs/bunsen/pull/1001))
- *(images)* open test images: six CC0 photos of ImageNet-1k classes ([#973](https://github.com/zspacelabs/bunsen/pull/973))
- *(resnet)* toy ResNets against timm's own, stage by stage; no fetched checkpoints ([#972](https://github.com/zspacelabs/bunsen/pull/972))

## [0.45.0](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.44.0...bunsen-v0.45.0) - 2026-11-24

### Added

- *(zonos3)* a take streams, row by row, its audio the render's ([#959](https://github.com/zspacelabs/bunsen/pull/959))
- *(qwen3-tts)* a take streams, frame by frame, its audio the render's ([#958](https://github.com/zspacelabs/bunsen/pull/958))
- *(tts)* speech as a stream of events, pulled; each take a stream of its engine's ([#957](https://github.com/zspacelabs/bunsen/pull/957))
- *(zonos3)* the codec decoder runs as a stream, its audio the whole decode's ([#956](https://github.com/zspacelabs/bunsen/pull/956))
- *(signal)* the inverse STFT and the sinc resample run as streams ([#955](https://github.com/zspacelabs/bunsen/pull/955))
- *(qwen3-tts)* the codec decoder runs as a stream, exact or as the render decodes ([#954](https://github.com/zspacelabs/bunsen/pull/954))
- *(blocks)* rotary tables over a range of positions, for streams of any length ([#953](https://github.com/zspacelabs/bunsen/pull/953))
- *(blocks)* DAC's decoder runs as a stream, and has a forward of its own ([#952](https://github.com/zspacelabs/bunsen/pull/952))
- *(blocks)* [**breaking**] a causal transposed convolution runs as a stream; it takes channel groups ([#951](https://github.com/zspacelabs/bunsen/pull/951))
- *(blocks)* a causal convolution runs as a stream, its outputs the whole forward's ([#950](https://github.com/zspacelabs/bunsen/pull/950))
- *(cache)* converted weights, kept by the cache and loaded instead of the checkpoint ([#947](https://github.com/zspacelabs/bunsen/pull/947))
- *(timing)* beam reorders, sized states, pool cleanups, pinning; windows close on the read bytes ([#941](https://github.com/zspacelabs/bunsen/pull/941))
- *(qwen3-tts)* Qwen3-TTS on the timing surface ([#936](https://github.com/zspacelabs/bunsen/pull/936))
- *(zonos3)* ZONOS3's language model on the timing surface ([#935](https://github.com/zspacelabs/bunsen/pull/935))
- *(voxtral)* Voxtral Realtime on the timing surface ([#934](https://github.com/zspacelabs/bunsen/pull/934))
- *(whisper)* Whisper on the timing surface; `timed_encode` for an encoder's pass ([#933](https://github.com/zspacelabs/bunsen/pull/933))
- *(kits)* `TimedDecode`, one surface for timing every architecture's decode ([#930](https://github.com/zspacelabs/bunsen/pull/930))

### Other

- *(tts)* speech as a stream, in the book, the speech kits and the tool ([#962](https://github.com/zspacelabs/bunsen/pull/962))
- *(formats)* a load reads and adapts its tensors on threads, in 2 GB batches ([#946](https://github.com/zspacelabs/bunsen/pull/946))
- *(formats)* a blocked transpose for loading PyTorch linear weights ([#945](https://github.com/zspacelabs/bunsen/pull/945))
- *(decoding)* decode loops release the device pool's free memory every 64 steps ([#943](https://github.com/zspacelabs/bunsen/pull/943))
- *(attention)* grouped-query attention groups the queries; keys and values are never repeated ([#940](https://github.com/zspacelabs/bunsen/pull/940))
- *(kv)* a reorder permutes only the written positions ([#939](https://github.com/zspacelabs/bunsen/pull/939))
- *(decoding)* chunked row reductions for the decode's vocabulary reads ([#938](https://github.com/zspacelabs/bunsen/pull/938))

## [0.44.0](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.43.0...bunsen-v0.44.0) - 2026-11-23

### Added

- *(blocks)* an encoder's knobs on the decoder block: block-window masks, no-rotary rotaries, post-norm placement ([#921](https://github.com/zspacelabs/bunsen/pull/921))
- *(blocks)* [**breaking**] Attention Residuals as a `DecoderStack` topology; `AttnResStack` folds into it ([#913](https://github.com/zspacelabs/bunsen/pull/913))
- *(blocks)* [**breaking**] `LmStackDecoder`, the language decoder without its token embedding; `LmDecoderModel` wraps it ([#912](https://github.com/zspacelabs/bunsen/pull/912))
- *(blocks)* [**breaking**] DAC's decoder in `blocks::signals`, from Qwen3-TTS's codec vocoder ([#911](https://github.com/zspacelabs/bunsen/pull/911))
- *(blocks)* [**breaking**] `ProjectedDecoderStack`, ZONOS3's codec stages and Qwen3-TTS's codec transformer as one block ([#908](https://github.com/zspacelabs/bunsen/pull/908))
- *(signal)* the sinc kernels built on a device, and `torchaudio`'s resample as a strided convolution ([#905](https://github.com/zspacelabs/bunsen/pull/905))
- *(signal)* `WindowTaper`, each window family as a function on [-1, 1] ([#901](https://github.com/zspacelabs/bunsen/pull/901))
- *(zonos3)* clone a voice from a reference, and speak in it ([#895](https://github.com/zspacelabs/bunsen/pull/895))
- *(tts)* a voice reference's directory, collected from clips and read back ([#894](https://github.com/zspacelabs/bunsen/pull/894))
- *(tts)* voice references, voice files and the cloning seam ([#893](https://github.com/zspacelabs/bunsen/pull/893))
- *(zonos3)* stock voices speak by reference codes or by embedding ([#892](https://github.com/zspacelabs/bunsen/pull/892))
- *(zonos3)* the construct loads the speaker encoder; validated on the release ([#891](https://github.com/zspacelabs/bunsen/pull/891))
- *(zonos3)* the MECT-B2 speaker encoder ([#890](https://github.com/zspacelabs/bunsen/pull/890))
- *(blocks)* attentive statistics pooling ([#889](https://github.com/zspacelabs/bunsen/pull/889))
- *(audio)* torchaudio's Hann-windowed sinc resample ([#888](https://github.com/zspacelabs/bunsen/pull/888))
- *(signal)* Kaldi-compatible filterbank features ([#887](https://github.com/zspacelabs/bunsen/pull/887))

### Other

- *(voxtral)* [**breaking**] the caches' pre-sizes are config fields ([#928](https://github.com/zspacelabs/bunsen/pull/928))
- *(gemma)* [**breaking**] the KV cache's pre-size is `GemmaConfig::kv_cache_pre_size` ([#927](https://github.com/zspacelabs/bunsen/pull/927))
- *(blocks)* [**breaking**] one way to run a sublayer: closures over `residual_update_with` ([#926](https://github.com/zspacelabs/bunsen/pull/926))
- *(blocks)* [**breaking**] one encoder layer: `ResidualEncoderAttentionBlock` and its stack go ([#925](https://github.com/zspacelabs/bunsen/pull/925))
- *(whisper, qwen3-asr)* [**breaking**] the Whisper-family audio encoders are encoder `DecoderStack`s ([#924](https://github.com/zspacelabs/bunsen/pull/924))
- *(sortformer)* [**breaking**] the v2 transformer is a post-norm encoder `DecoderStack` ([#923](https://github.com/zspacelabs/bunsen/pull/923))
- *(laya)* [**breaking**] the head's layers are an encoder `DecoderStack` ([#922](https://github.com/zspacelabs/bunsen/pull/922))
- *(blocks)* [**breaking**] single-use wrappers: `TransformerMlpConfig` is `BunsenMlpConfig::expansion`; `Pow` is an activation ([#920](https://github.com/zspacelabs/bunsen/pull/920))
- *(blocks)* [**breaking**] the decoder block's side inputs nest the attention's; one conditioned forward ([#919](https://github.com/zspacelabs/bunsen/pull/919))
- *(blocks)* [**breaking**] dead blocks swept: `AvgPool2dSame`, `AbstractConvBlock1dConfig`, `CausalAttnSublayer`, `residual_update_with_ctx` ([#918](https://github.com/zspacelabs/bunsen/pull/918))
- *(blocks)* [**breaking**] `LmDecoderStructureConfig` nests its decoder's config ([#917](https://github.com/zspacelabs/bunsen/pull/917))
- *(blocks)* [**breaking**] one decode state: the language decoder's kind parameter goes ([#916](https://github.com/zspacelabs/bunsen/pull/916))
- *(zonos3)* [**breaking**] ZONOS3's language model on `LmStackDecoder` ([#914](https://github.com/zspacelabs/bunsen/pull/914))
- *(laya)* [**breaking**] Laya's heads on `BunsenMlp` and `ResidualEncoderTransformer` ([#910](https://github.com/zspacelabs/bunsen/pull/910))
- *(zonos3)* [**breaking**] the codec's resampler is the core's `torchaudio` table, built, not loaded ([#909](https://github.com/zspacelabs/bunsen/pull/909))
- *(qwen3_tts)* [**breaking**] Qwen3-TTS's Modules in `qwen3_tts::blocks` ([#907](https://github.com/zspacelabs/bunsen/pull/907))
- *(zonos3)* [**breaking**] ZONOS3-Mini's Modules in `zonos3::blocks` ([#906](https://github.com/zspacelabs/bunsen/pull/906))
- *(signal)* [**breaking**] mel scales and filterbanks in `kernels::mel`; `MelScale::Kaldi` ([#904](https://github.com/zspacelabs/bunsen/pull/904))
- *(signal)* [**breaking**] `StreamingResampler` in `ops::signal::resample`, on the shared kernels; `support::audio` is file I/O ([#903](https://github.com/zspacelabs/bunsen/pull/903))
- *(signal)* [**breaking**] windowed-sinc kernels in `kernels::sinc`; `HannSincResampler` in `ops::signal::resample` ([#902](https://github.com/zspacelabs/bunsen/pull/902))
- *(signal)* [**breaking**] the analysis windows move to `ops::signal::kernels::window` ([#900](https://github.com/zspacelabs/bunsen/pull/900))

## [0.43.0](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.42.0...bunsen-v0.43.0) - 2026-11-22

### Added

- *(cache)* a fetch retries three times by default ([#855](https://github.com/zspacelabs/bunsen/pull/855))
- *(qwen3_asr)* [**breaking**] the audio encoder's stem, biases, norm and positions are config fields ([#848](https://github.com/zspacelabs/bunsen/pull/848))
- *(qwen3_asr)* [**breaking**] the base models read their geometry from config.json; no silent fallback ([#847](https://github.com/zspacelabs/bunsen/pull/847))
- *(qwen3_asr)* [**breaking**] the front end is read from the model's feature-extractor file ([#846](https://github.com/zspacelabs/bunsen/pull/846))
- *(qwen3_asr)* [**breaking**] the prompt and end tokens are read from the vocabulary; replies are tagged ([#845](https://github.com/zspacelabs/bunsen/pull/845))
- *(qwen3_5)* [**breaking**] a Qwen3.5 config.json's class and delta-rule state dtype are checked ([#844](https://github.com/zspacelabs/bunsen/pull/844))
- *(qwen3_5)* [**breaking**] Qwen3.5's attention conventions, interval and norm gains are config fields ([#843](https://github.com/zspacelabs/bunsen/pull/843))
- *(qwen3)* [**breaking**] Qwen3's attention conventions and cache pre-size are config fields ([#842](https://github.com/zspacelabs/bunsen/pull/842))
- *(qwen3_tts)* [**breaking**] the talker's text projection is its config's ([#841](https://github.com/zspacelabs/bunsen/pull/841))
- *(qwen3_tts)* [**breaking**] the codec's chunked decode takes a `Qwen3TtsDecodeConfig` ([#840](https://github.com/zspacelabs/bunsen/pull/840))
- *(qwen3_tts)* [**breaking**] the codec's kernels, clamp and transformer conventions are fields ([#839](https://github.com/zspacelabs/bunsen/pull/839))
- *(qwen3_tts)* [**breaking**] the take's control rows are derived from the two vocabularies ([#837](https://github.com/zspacelabs/bunsen/pull/837))
- *(qwen3_tts)* [**breaking**] the prompt's chat-wrap is the config's, checked against its ids ([#836](https://github.com/zspacelabs/bunsen/pull/836))
- *(qwen3_tts)* [**breaking**] the codec's semantic codebooks are a field; its stated rate is checked ([#835](https://github.com/zspacelabs/bunsen/pull/835))
- *(blocks)* `blocks::mlp::BunsenMlp`, a position-wise MLP over any rank ([#825](https://github.com/zspacelabs/bunsen/pull/825))
- *(kits)* [**breaking**] Meta traits for the Qwen3-TTS model and talker, ZONOS3's LM, codec and codec stage, and Laya ([#786](https://github.com/zspacelabs/bunsen/pull/786))
- *(bunsen-tool)* [**breaking**] `tts run`'s normalizer specs and each family's own flags ([#780](https://github.com/zspacelabs/bunsen/pull/780))
- *(bunsen-tool)* [**breaking**] `tts` across every TTS family ([#779](https://github.com/zspacelabs/bunsen/pull/779))
- *(tts)* long text spoken as several takes ([#777](https://github.com/zspacelabs/bunsen/pull/777))
- *(tts)* [**breaking**] the TTS driver core, with ZONOS3 as its first engine ([#776](https://github.com/zspacelabs/bunsen/pull/776))
- *(qwen3_tts)* the Qwen3-TTS catalog rows and their loader ([#769](https://github.com/zspacelabs/bunsen/pull/769))
- *(tokens)* `BunsenTokenizer::from_qwen2_files`, a tokenizer from slow files ([#768](https://github.com/zspacelabs/bunsen/pull/768))
- *(qwen3_tts)* the take loop, `Qwen3TtsModel::generate_codes` ([#767](https://github.com/zspacelabs/bunsen/pull/767))
- *(qwen3_tts)* the prompt, held to `qwen_tts` on a toy ([#766](https://github.com/zspacelabs/bunsen/pull/766))
- *(qwen3_tts)* the code predictor, held to `qwen_tts` on a toy ([#765](https://github.com/zspacelabs/bunsen/pull/765))
- *(blocks)* `DepthDecoder`, a frame's codebooks after the first ([#764](https://github.com/zspacelabs/bunsen/pull/764))
- *(qwen3_tts)* the talker, held to `qwen_tts` on a toy ([#763](https://github.com/zspacelabs/bunsen/pull/763))
- *(qwen3_tts)* the 12 Hz codec decoder, held to `qwen_tts` on a toy ([#761](https://github.com/zspacelabs/bunsen/pull/761))
- *(blocks)* `blocks::quantization`, a residual vector quantizer's decode ([#760](https://github.com/zspacelabs/bunsen/pull/760))
- *(blocks)* a layer scale on `CausalConvNext1d` ([#759](https://github.com/zspacelabs/bunsen/pull/759))
- *(blocks)* `CausalConv1d` and `CausalConvTranspose1d` ([#758](https://github.com/zspacelabs/bunsen/pull/758))
- *(blocks)* `SnakeActivation`, Snake and SnakeBeta per channel ([#757](https://github.com/zspacelabs/bunsen/pull/757))
- *(bunsen-tool)* `text normalize` and `text normalizers` ([#754](https://github.com/zspacelabs/bunsen/pull/754))
- *(text)* a `tokenizers` normalizer, run on its own ([#753](https://github.com/zspacelabs/bunsen/pull/753))
- *(text)* Zyphra's normalizer behind `TextNormalizer`; ZONOS3 normalizes through it ([#752](https://github.com/zspacelabs/bunsen/pull/752))
- *(text)* `kits::support::text`, the `TextNormalizer` seam, and `BunsenLanguageTag` ([#751](https://github.com/zspacelabs/bunsen/pull/751))
- *(zonos3)* text normalization, a mode of the driver ([#722](https://github.com/zspacelabs/bunsen/pull/722))
- *(decoding)* `RepetitionPenalty`, CTRL's penalty on recently generated ids ([#719](https://github.com/zspacelabs/bunsen/pull/719))
- *(zonos3)* the `zyphra/zonos3/zonos3-mini` catalog row and its loader ([#709](https://github.com/zspacelabs/bunsen/pull/709))
- *(zonos3)* the ZONOS3-Mini prompt layout and stock voices ([#708](https://github.com/zspacelabs/bunsen/pull/708))
- *(zonos3)* the ZONOS3-Mini codec decoder, held to the -hf port on a toy ([#707](https://github.com/zspacelabs/bunsen/pull/707))
- *(ops)* `InverseStft` — inverse STFT synthesis at any FFT size ([#706](https://github.com/zspacelabs/bunsen/pull/706))
- *(blocks)* [**breaking**] a per-channel layer scale on residual sublayers ([#705](https://github.com/zspacelabs/bunsen/pull/705))
- *(blocks)* `CausalConvNext1d` — a causal 1-d ConvNeXt block ([#704](https://github.com/zspacelabs/bunsen/pull/704))
- *(blocks)* [**breaking**] the top-k router and `SparseMoe`, a feed-forward variant ([#702](https://github.com/zspacelabs/bunsen/pull/702))
- *(ops)* the mixture-of-experts dispatch seam, and `ExpertStack` ([#701](https://github.com/zspacelabs/bunsen/pull/701))
- *(blocks)* `AttnResStack` — Full Attention Residuals over a decoder stack's layers ([#700](https://github.com/zspacelabs/bunsen/pull/700))
- *(blocks)* [**breaking**] `AttentionOutputGate` — elementwise or headwise output gates ([#699](https://github.com/zspacelabs/bunsen/pull/699))
- *(blocks)* [**breaking**] a per-head query gain on `CausalSelfAttention` ([#698](https://github.com/zspacelabs/bunsen/pull/698))

### Fixed

- *(language_decoder)* refuse an `LmDecoderStructureConfig` whose parts disagree ([#774](https://github.com/zspacelabs/bunsen/pull/774))
- a router's choice bias, stored f32, loads f32 under a half policy ([#749](https://github.com/zspacelabs/bunsen/pull/749))

### Other

- *(deps)* drop unused workspace dependencies ([#885](https://github.com/zspacelabs/bunsen/pull/885))
- the READMEs and the book introduce bunsen's development pipeline ([#884](https://github.com/zspacelabs/bunsen/pull/884))
- *(kits)* [**breaking**] the image classifiers are `images::classification`; the layout rules ([#853](https://github.com/zspacelabs/bunsen/pull/853))
- *(kits)* [**breaking**] the decoder-only language models are `language::generation` ([#852](https://github.com/zspacelabs/bunsen/pull/852))
- *(kits)* [**breaking**] the decision models are `language::decision` ([#851](https://github.com/zspacelabs/bunsen/pull/851))
- *(kits)* [**breaking**] the text encoders are `language::encoders`; `kits::text` is gone ([#850](https://github.com/zspacelabs/bunsen/pull/850))
- *(speech)* [**breaking**] what more than one speech task shares lives in `speech::support` ([#849](https://github.com/zspacelabs/bunsen/pull/849))
- *(qwen3_tts)* [**breaking**] the codec's vocoder is an unrolled tree of part configs ([#838](https://github.com/zspacelabs/bunsen/pull/838))
- the MLP rule, and the book's shared-block example ([#833](https://github.com/zspacelabs/bunsen/pull/833))
- *(swin)* [**breaking**] Swin's two MLPs are `BunsenMlp`s; `BunsenMlpConfig::down_bias` ([#832](https://github.com/zspacelabs/bunsen/pull/832))
- *(blocks)* [**breaking**] `AdaptiveScale` holds a `BunsenMlp` ([#831](https://github.com/zspacelabs/bunsen/pull/831))
- *(blocks)* [**breaking**] Conformer's feed-forward is a `BunsenMlp` ([#830](https://github.com/zspacelabs/bunsen/pull/830))
- *(qwen3_asr)* [**breaking**] the projector is a `BunsenMlp` ([#829](https://github.com/zspacelabs/bunsen/pull/829))
- *(qwen3_tts)* [**breaking**] the talker's text projection is a `BunsenMlp` ([#828](https://github.com/zspacelabs/bunsen/pull/828))
- *(blocks)* [**breaking**] `TransformerMlp` re-based: `TransformerMlpConfig` is a policy over `BunsenMlpConfig` ([#827](https://github.com/zspacelabs/bunsen/pull/827))
- *(blocks)* [**breaking**] `BunsenGatedMlp`, the gated MLP, moves to `blocks::mlp` ([#826](https://github.com/zspacelabs/bunsen/pull/826))
- [**breaking**] the interop rules, established: every kit on the layout, the allowlist gone ([#823](https://github.com/zspacelabs/bunsen/pull/823))
- *(kits)* [**breaking**] the catalog's probes split: their files' mirrors in interop, the probes in `support::pretrained` ([#822](https://github.com/zspacelabs/bunsen/pull/822))
- *(resnet)* [**breaking**] ResNet's torchvision names: `resnet::interop::torchvision` ([#821](https://github.com/zspacelabs/bunsen/pull/821))
- *(laya)* [**breaking**] Laya's files: `laya::interop::laya` ([#820](https://github.com/zspacelabs/bunsen/pull/820))
- *(modernbert)* [**breaking**] ModernBERT's `transformers` binding moves to `modernbert::interop::transformers` ([#819](https://github.com/zspacelabs/bunsen/pull/819))
- the language kits' ecosystems in "Interop by ecosystem" ([#816](https://github.com/zspacelabs/bunsen/pull/816))
- *(nanochat)* [**breaking**] nanochat's checkpoints: `nanochat::interop::nanochat` ([#815](https://github.com/zspacelabs/bunsen/pull/815))
- *(gemma)* [**breaking**] Gemma's `transformers` binding moves to `gemma::interop::transformers` ([#814](https://github.com/zspacelabs/bunsen/pull/814))
- *(qwen3_5)* [**breaking**] Qwen3.5's `transformers` binding moves to `qwen3_5::interop::transformers` ([#813](https://github.com/zspacelabs/bunsen/pull/813))
- *(kits)* [**breaking**] `kits::support::pretrained`, the shared pretrained tier; `TransformersLmKit`'s reads move to interop ([#812](https://github.com/zspacelabs/bunsen/pull/812))
- *(voxtral)* [**breaking**] Voxtral's two sources: `voxtral::interop::{transformers, mistral_common}` ([#811](https://github.com/zspacelabs/bunsen/pull/811))
- *(kits)* [**breaking**] `kits::support::interop::mistral_common`, tekken's shared home ([#810](https://github.com/zspacelabs/bunsen/pull/810))
- the speech kits' ecosystems in "Interop by ecosystem" ([#808](https://github.com/zspacelabs/bunsen/pull/808))
- *(whisper)* [**breaking**] Whisper's two sources: `whisper::interop::{openai_whisper, transformers}` ([#807](https://github.com/zspacelabs/bunsen/pull/807))
- *(zonos3)* [**breaking**] ZONOS3's files move to `zonos3::interop::zonos` ([#806](https://github.com/zspacelabs/bunsen/pull/806))
- *(silero_vad)* [**breaking**] Silero VAD's two sources: `silero_vad::interop::{silero_vad, burn_onnx}` ([#805](https://github.com/zspacelabs/bunsen/pull/805))
- *(parakeet)* [**breaking**] Parakeet's two sources: `parakeet::interop::{transformers, phonon}` ([#804](https://github.com/zspacelabs/bunsen/pull/804))
- the interop design rules, and the crate root's "Interop by ecosystem" ([#802](https://github.com/zspacelabs/bunsen/pull/802))
- [**breaking**] the last ecosystem key sets leave `blocks`: `support::interop::{transformers, torch}` ([#801](https://github.com/zspacelabs/bunsen/pull/801))
- *(sortformer)* [**breaking**] Sortformer's two sources: `sortformer::interop::{transformers, nemo}` ([#800](https://github.com/zspacelabs/bunsen/pull/800))
- *(qwen3_asr)* [**breaking**] Qwen3-ASR's two sources: `qwen3_asr::interop::{transformers, phonon}` ([#799](https://github.com/zspacelabs/bunsen/pull/799))
- *(qwen3_tts)* [**breaking**] Qwen3-TTS's files move to `qwen3_tts::interop::qwen_tts`, the interop pilot ([#798](https://github.com/zspacelabs/bunsen/pull/798))
- *(qwen3)* [**breaking**] Qwen3's `transformers` binding moves to `qwen3::interop::transformers` ([#797](https://github.com/zspacelabs/bunsen/pull/797))
- *(kits)* [**breaking**] NeMo's shared files split: `support::interop::nemo`, and the `.nemo` container in `data::formats::nemo` ([#796](https://github.com/zspacelabs/bunsen/pull/796))
- [**breaking**] the Llama layer key set leaves `blocks`: `support::interop::transformers::llama_layer_keys` ([#795](https://github.com/zspacelabs/bunsen/pull/795))
- *(kits)* [**breaking**] `kits::support::interop::transformers`, the `transformers` schema's shared home ([#794](https://github.com/zspacelabs/bunsen/pull/794))
- [**breaking**] the rotary base is an `f64` ([#792](https://github.com/zspacelabs/bunsen/pull/792))
- *(ops)* [**breaking**] `KVCache` lives on a device: `ModuleInit`, `Auto` resolved at init, writes from another device refused ([#790](https://github.com/zspacelabs/bunsen/pull/790))
- `# Design Rules` for `burner::module`, the crate root, `blocks`, `ops` and `kits` ([#789](https://github.com/zspacelabs/bunsen/pull/789))
- *(testing)* [**breaking**] the decoder toy checks move to `ops::transformers::attention::testing` ([#788](https://github.com/zspacelabs/bunsen/pull/788))
- [**breaking**] `*Config` builds, `*Options` is handed to an op: `ops` value objects and `ModernBertContractConfig` ([#787](https://github.com/zspacelabs/bunsen/pull/787))
- [**breaking**] parameter-free and device-only configs build through `ModuleInit`; `BunsenLayerNormConfig` ([#785](https://github.com/zspacelabs/bunsen/pull/785))
- *(blocks)* [**breaking**] the activation and norm seams build through `ModuleInit` ([#784](https://github.com/zspacelabs/bunsen/pull/784))
- timeless test docs, the Conformer feed-forward's real reason, STYLE.md's naming contrasts ([#783](https://github.com/zspacelabs/bunsen/pull/783))
- *(tts)* the round trip through any TTS driver; Qwen3-TTS heard by Whisper ([#781](https://github.com/zspacelabs/bunsen/pull/781))
- crutcher/tts qwen3 tts engine ([#778](https://github.com/zspacelabs/bunsen/pull/778))
- crutcher/q3tts kit configs ([#773](https://github.com/zspacelabs/bunsen/pull/773))
- crutcher/q3tts module init ([#772](https://github.com/zspacelabs/bunsen/pull/772))
- *(qwen3_tts)* Qwen3-TTS in the kit index, the anatomy table and the book ([#771](https://github.com/zspacelabs/bunsen/pull/771))
- *(tools)* the Qwen3-TTS toy fixtures ([#756](https://github.com/zspacelabs/bunsen/pull/756))
- *(decoding)* `SuppressTokens` builds its mask once, not every step ([#748](https://github.com/zspacelabs/bunsen/pull/748))
- *(blocks)* a decoder stack's rotary tables are built in the dtype they rotate in ([#747](https://github.com/zspacelabs/bunsen/pull/747))
- *(ops)* attention builds and adds no bias when it has none to apply ([#746](https://github.com/zspacelabs/bunsen/pull/746))
- crutcher/precision flags examples ([#733](https://github.com/zspacelabs/bunsen/pull/733))
- [**breaking**] `LoadPolicy::at_least` is `LoadPolicy::min_precision` ([#730](https://github.com/zspacelabs/bunsen/pull/730))
- crutcher/tts voice info ([#729](https://github.com/zspacelabs/bunsen/pull/729))
- crutcher/tts tool ([#725](https://github.com/zspacelabs/bunsen/pull/725))
- crutcher/tts wer roundtrip ([#724](https://github.com/zspacelabs/bunsen/pull/724))
- [**breaking**] the windowed-sinc `Resampler` moves to bunsen's `support::audio` ([#723](https://github.com/zspacelabs/bunsen/pull/723))
- crutcher/tts driver ([#721](https://github.com/zspacelabs/bunsen/pull/721))
- crutcher/tts sampler ([#720](https://github.com/zspacelabs/bunsen/pull/720))
- [**breaking**] the attention softmax widens through `Widening`, as `softmax_widening` ([#715](https://github.com/zspacelabs/bunsen/pull/715))
- *(ops)* DropBlock builds its normalized mask through `Widening` ([#714](https://github.com/zspacelabs/bunsen/pull/714))
- *(ops)* the MoE router, dispatch and attention-residual route widen through `Widening` ([#713](https://github.com/zspacelabs/bunsen/pull/713))
- *(zonos3)* ZONOS3-Mini in the kit index, the anatomy table and the book ([#712](https://github.com/zspacelabs/bunsen/pull/712))
- crutcher/zonos3 lm ([#703](https://github.com/zspacelabs/bunsen/pull/703))
- crutcher/zonos3 rope pairs ([#697](https://github.com/zspacelabs/bunsen/pull/697))
- *(tools)* the ZONOS3-Mini toy fixtures ([#696](https://github.com/zspacelabs/bunsen/pull/696))

## [0.42.0](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.41.0...bunsen-v0.42.0) - 2026-11-13

### Added

- *(bunsen-tool)* [**breaking**] `summary` replaces `card` ([#695](https://github.com/zspacelabs/bunsen/pull/695))
- *(builds)* BuildSummary — log which build a load ran, without its config ([#693](https://github.com/zspacelabs/bunsen/pull/693))
- *(resources)* provider descriptions, Hub mirrors, digest-filed downloads, and the cards rebuilt ([#686](https://github.com/zspacelabs/bunsen/pull/686))
- *(datasets)* [**breaking**] datasets are catalog builds ([#684](https://github.com/zspacelabs/bunsen/pull/684))
- *(bunsen-tool)* [**breaking**] chat, decide and ASR choose on the catalog pipeline ([#679](https://github.com/zspacelabs/bunsen/pull/679))
- *(pretrained)* [**breaking**] the kits load from the built-in catalog ([#678](https://github.com/zspacelabs/bunsen/pull/678))
- *(catalog)* the built-in catalog crate, and ryl YAML across the tree ([#677](https://github.com/zspacelabs/bunsen/pull/677))
- *(catalog)* the build catalog and its document format ([#676](https://github.com/zspacelabs/bunsen/pull/676))
- *(kits)* published English word error rates as `scores: {wer.en}`; nanochat's `dtype` ([#664](https://github.com/zspacelabs/bunsen/pull/664))
- *(kits)* tag the chat, speech and Laya rows, and say which tags each kit's rows carry ([#661](https://github.com/zspacelabs/bunsen/pull/661))
- *(pretrained)* `data::pretrained::selection`, weighted selection over tagged rows: derive, select, order, take ([#659](https://github.com/zspacelabs/bunsen/pull/659))
- *(pretrained)* [**breaking**] the tag vocabulary as data; `cargo validate catalog` holds every row to it and writes its `dtype` ([#658](https://github.com/zspacelabs/bunsen/pull/658))
- *(pretrained)* [**breaking**] `Tags` on pretrained rows: typeless facts, laid over the group's and family's, with the row's kit ([#657](https://github.com/zspacelabs/bunsen/pull/657))
- *(tokens)* [**breaking**] every chat tokenizer is bunsen's `BunsenTokenizer`; bunsen-tool's command trees named by command path ([#656](https://github.com/zspacelabs/bunsen/pull/656))
- *(bunsen)* [**breaking**] without `std`, bunsen is `no_std` ([#652](https://github.com/zspacelabs/bunsen/pull/652))
- *(bunsen)* [**breaking**] one `store` feature reads every checkpoint format ([#647](https://github.com/zspacelabs/bunsen/pull/647))
- *(bunsen)* `nemo` and `fermion` are default features ([#645](https://github.com/zspacelabs/bunsen/pull/645))
- *(bunsen)* [**breaking**] the speech kits are the `speech` feature, on by default ([#643](https://github.com/zspacelabs/bunsen/pull/643))
- *(bunsen)* [**breaking**] `kits` and `sims` are features, on by default ([#642](https://github.com/zspacelabs/bunsen/pull/642))
- *(blocks)* [**breaking**] `GatedNorm`, a seam norm gated through an activation seam ([#636](https://github.com/zspacelabs/bunsen/pull/636))
- *(burner)* `Forward1Module` … `Forward4Module`, and the `Gate` view ([#635](https://github.com/zspacelabs/bunsen/pull/635))
- *(burner)* `Widening` and `WideningScope`, a computation's widened dtype as a value ([#634](https://github.com/zspacelabs/bunsen/pull/634))
- *(tool)* [**breaking**] turn-boundary snapshots, so a hybrid model's chat prefills from the last user turn ([#632](https://github.com/zspacelabs/bunsen/pull/632))
- *(tool)* [**breaking**] Qwen3.5 chat, `bunsen-tool chat family qwen3.5`; a hybrid decode cache rewinds by resetting ([#631](https://github.com/zspacelabs/bunsen/pull/631))
- *(kits)* the dense Qwen3.5 rows and prefabs, `kits::language::qwen3_5::pretrained` ([#629](https://github.com/zspacelabs/bunsen/pull/629))
- *(kits)* `kits::language::qwen3_5`, the dense Qwen3.5 decoder ([#628](https://github.com/zspacelabs/bunsen/pull/628))
- *(blocks)* [**breaking**] `TokenMixer`, a decoder layer's attention or gated DeltaNet; hybrid stacks ([#627](https://github.com/zspacelabs/bunsen/pull/627))
- *(ops)* `GatedDeltaRule::chunked`, the delta rule a chunk at a time ([#626](https://github.com/zspacelabs/bunsen/pull/626))
- *(ops)* `ops::transformers::linear_attention`, the gated DeltaNet's convolution, delta rule and state ([#625](https://github.com/zspacelabs/bunsen/pull/625))
- *(blocks)* `GatedRmsNorm`, a root-mean-square norm gated by a second input ([#624](https://github.com/zspacelabs/bunsen/pull/624))
- *(blocks)* partial rotary, `RotaryEmbeddingConfig::rotary_dim` ([#623](https://github.com/zspacelabs/bunsen/pull/623))
- *(blocks)* [**breaking**] the attention's output gate, `CausalSelfAttentionConfig::output_gate` ([#622](https://github.com/zspacelabs/bunsen/pull/622))
- *(blocks)* named sublayer calls, one extension trait per mode ([#616](https://github.com/zspacelabs/bunsen/pull/616))
- *(blocks)* `SublayerBranch`, a branch's call modes, and `residual_update(x, ctx)` ([#615](https://github.com/zspacelabs/bunsen/pull/615))
- *(blocks)* [**breaking**] `BranchOutput`, a sublayer branch's output, and the closure forms of the residual update ([#614](https://github.com/zspacelabs/bunsen/pull/614))
- *(blocks)* `ResidualSublayer`, a residual sublayer module owning its branch and its norms ([#611](https://github.com/zspacelabs/bunsen/pull/611))
- *(load)* [**breaking**] `CanonicalKeys`, a module's canonical weight names, and kits load in two stages ([#609](https://github.com/zspacelabs/bunsen/pull/609))
- *(load)* `Rekey::then`, a key map in stages ([#608](https://github.com/zspacelabs/bunsen/pull/608))
- *(tool)* `bunsen-tool decide`, typed questions answered by a Laya decision model ([#603](https://github.com/zspacelabs/bunsen/pull/603))
- *(kits)* Laya's pretrained rows, `LayaConstruct`, and `default_laya_factory` ([#601](https://github.com/zspacelabs/bunsen/pull/601))
- *(kits)* Laya's typed questions, prompts and answers, and `LayaModel::decide` ([#600](https://github.com/zspacelabs/bunsen/pull/600))
- *(tokens)* [**breaking**] `kits::support::tokens::Tokenizer`, the encoding seam beside `Detokenizer` ([#599](https://github.com/zspacelabs/bunsen/pull/599))
- *(kits)* `kits::decision::laya`, the Laya decision model over a ModernBERT encoder ([#598](https://github.com/zspacelabs/bunsen/pull/598))
- *(kits)* `kits::text::encoders::modernbert`, Answer.AI's ModernBERT encoder ([#597](https://github.com/zspacelabs/bunsen/pull/597))
- *(blocks)* [**breaking**] a `TokenEmbedding` can norm its rows with a norm that has parameters ([#595](https://github.com/zspacelabs/bunsen/pull/595))
- *(blocks)* [**breaking**] a `CausalDecoderBlock`'s attention norm is optional ([#594](https://github.com/zspacelabs/bunsen/pull/594))
- *(load)* `TensorLoadRowSplit` splits a fused checkpoint tensor into a module's parts by rows ([#593](https://github.com/zspacelabs/bunsen/pull/593))
- *(attention)* a bidirectional attention takes a two-sided sliding window ([#591](https://github.com/zspacelabs/bunsen/pull/591))
- *(blocks)* [**breaking**] the activation seam has every weightless, elementwise kind of burn's `ActivationConfig` ([#590](https://github.com/zspacelabs/bunsen/pull/590))
- *(ops)* [**breaking**] `RmsNormOptions::norm` is the one RMS norm, the dtypes it widens to the caller's ([#576](https://github.com/zspacelabs/bunsen/pull/576))
- *(blocks)* [**breaking**] `blocks::math::PowOpModule`, `x^p` as a module, held by the activation seam ([#569](https://github.com/zspacelabs/bunsen/pull/569))
- [**breaking**] the chat template is a preset field; Gemma's family states one for the rows without ([#559](https://github.com/zspacelabs/bunsen/pull/559))
- *(gemma)* the turn's end is probed into Gemma's stop tokens; probes accumulate ([#557](https://github.com/zspacelabs/bunsen/pull/557))
- *(bunsen-tool)* chat with Gemma: `ChatTokenizer`, `HfTokenizer`, and one chat backend for stacked language models ([#555](https://github.com/zspacelabs/bunsen/pull/555))
- *(gemma)* Gemma's pretrained rows, on the `unsloth/` mirrors; `LmConstruct`, a language model's construct ([#554](https://github.com/zspacelabs/bunsen/pull/554))
- *(gemma)* the Gemma kit, generations 1 to 3 ([#553](https://github.com/zspacelabs/bunsen/pull/553))
- *(ops)* [**breaking**] a sliding-window layer's KV cache keeps only its window ([#552](https://github.com/zspacelabs/bunsen/pull/552))
- *(blocks)* [**breaking**] bidirectional attention; Nemotron-3-Diarization's encoder on the `DecoderStack` ([#551](https://github.com/zspacelabs/bunsen/pull/551))
- *(burner)* [**breaking**] named load adapters: `Adapter`, `Select` and `Rekey::adapt` ([#550](https://github.com/zspacelabs/bunsen/pull/550))
- *(blocks)* [**breaking**] the attention's score scale and soft-cap; nanochat's query/key gain folded into it ([#549](https://github.com/zspacelabs/bunsen/pull/549))
- *(blocks)* [**breaking**] per-layer rotary tables (`RotarySet`) and linear rope scaling ([#548](https://github.com/zspacelabs/bunsen/pull/548))
- *(blocks)* [**breaking**] `LmHead`, the shared language-model head; Qwen3's, Voxtral's and nanochat's onto it ([#547](https://github.com/zspacelabs/bunsen/pull/547))
- *(blocks)* [**breaking**] `TokenEmbedding`, a token table with an optional norm and scale; nanochat's normed embedding onto it ([#546](https://github.com/zspacelabs/bunsen/pull/546))
- *(blocks)* [**breaking**] the activation seam: `blocks::activation::{ActivationConfig, Activation}` ([#545](https://github.com/zspacelabs/bunsen/pull/545))
- *(blocks)* post-norms on `CausalDecoderBlock`, Gemma 2's and 3's sandwich ([#544](https://github.com/zspacelabs/bunsen/pull/544))
- *(voxtral)* [**breaking**] Voxtral's text model and audio encoder on the `DecoderStack` ([#540](https://github.com/zspacelabs/bunsen/pull/540))
- *(nanochat)* [**breaking**] nanochat on the `DecoderStack` ([#539](https://github.com/zspacelabs/bunsen/pull/539))
- *(blocks)* `DecoderStack::forward_with`: per-layer side inputs and a residual mix ([#538](https://github.com/zspacelabs/bunsen/pull/538))
- [**breaking**] `DecoderCache` and `StackedLm`, the generic cached decode; Qwen3 on them ([#537](https://github.com/zspacelabs/bunsen/pull/537))
- *(blocks)* [**breaking**] `DecoderStack`, the shared decoder stack; Qwen3 on it ([#536](https://github.com/zspacelabs/bunsen/pull/536))
- `CausalDecoderBlock::hf_layer_rekey` and `load_hf`; the Qwen3, Voxtral and Qwen3-ASR loaders onto them ([#535](https://github.com/zspacelabs/bunsen/pull/535))
- *(kits)* `HfDecoderSection`, one reader of a `transformers` decoder config section; Qwen3's and Voxtral's onto it ([#534](https://github.com/zspacelabs/bunsen/pull/534))
- the drivers build their inputs in the dtypes their stages compute in ([#522](https://github.com/zspacelabs/bunsen/pull/522))
- [**breaking**] every kit's hook places its weights by the `LoadPolicy`; mixed-dtype toy tests, and the casts they found ([#521](https://github.com/zspacelabs/bunsen/pull/521))
- [**breaking**] `LoadPolicy`: a load's dtype policy, named by intent at the call site; Qwen3's hook resolves it ([#520](https://github.com/zspacelabs/bunsen/pull/520))
- [**breaking**] the f32 islands: an f32 softmax, f32 rope tables, f32 logits; and the seams' dtype contracts ([#519](https://github.com/zspacelabs/bunsen/pull/519))
- *(blocks)* [**breaking**] the norm seam: `blocks::norm::{NormConfig, Norm}` in place of burn's `NormalizationConfig` ([#518](https://github.com/zspacelabs/bunsen/pull/518))
- *(burner)* a block's float dtypes: `InputDTypes`, `CoercesInput`, `ResultDType`, `DTypeWrapped`; Whisper onto them ([#516](https://github.com/zspacelabs/bunsen/pull/516))
- what a device does with each float dtype: `burner::dtypes` and `bunsen-tool devices` ([#515](https://github.com/zspacelabs/bunsen/pull/515))
- *(bunsen-tool)* the listings and the card show each model's presets ([#502](https://github.com/zspacelabs/bunsen/pull/502))
- *(qwen3)* [**breaking**] Qwen3's generation is presets: probed from `generation_config.json`, a `thinking-mode` axis, held to the chat template ([#492](https://github.com/zspacelabs/bunsen/pull/492))
- *(pretrained)* probes: the catalog tool reads a row's files into its presets; a set's `base` patch; `GenerationPolicy` ([#491](https://github.com/zspacelabs/bunsen/pull/491))
- *(speech)* [**breaking**] Parakeet's, Qwen3-ASR's and Voxtral's stream policies are what their presets resolve ([#490](https://github.com/zspacelabs/bunsen/pull/490))
- *(whisper)* [**breaking**] Whisper's decode policy is presets: a `task` axis on the multilingual checkpoints ([#489](https://github.com/zspacelabs/bunsen/pull/489))
- *(sortformer)* [**breaking**] Sortformer's latencies and post-processing are family presets ([#488](https://github.com/zspacelabs/bunsen/pull/488))
- *(pretrained)* family presets: a catalog's `families`, inherited by its rows and given to `hf:` repos ([#487](https://github.com/zspacelabs/bunsen/pull/487))
- *(silero)* [**breaking**] Silero's VAD policy is presets: `silero/vad-16k[silero]` and `[faster-whisper]` ([#486](https://github.com/zspacelabs/bunsen/pull/486))
- *(pretrained)* [**breaking**] lookup expressions, `name[preset, …]{patch}`, and well-known names that ignore case ([#485](https://github.com/zspacelabs/bunsen/pull/485))
- *(pretrained)* [**breaking**] catalog rows carry presets: a `PresetSet` on `CatalogRow` and `Pretrained` ([#484](https://github.com/zspacelabs/bunsen/pull/484))
- *(pretrained)* presets, named and described merge patches over a config, and their resolution ([#483](https://github.com/zspacelabs/bunsen/pull/483))
- *(support)* `merge_patch`, JSON merge patches (RFC 7386) with path checks and conflicts ([#481](https://github.com/zspacelabs/bunsen/pull/481))
- *(pretrained)* [**breaking**] sizes and dtypes are fields, not prose: the card and listings render them ([#479](https://github.com/zspacelabs/bunsen/pull/479))
- *(pretrained)* [**breaking**] `PretrainedCatalog`, a kit's pretrained table as data, and resources' sizes and dtypes ([#471](https://github.com/zspacelabs/bunsen/pull/471))
- *(qwen3)* `qwen/qwen3-4b-saferl` and `qwen/qwen3guard-gen-{0.6b,4b,8b}` by name ([#463](https://github.com/zspacelabs/bunsen/pull/463))
- *(qwen3)* `qwen/qwen3-8b` and `qwen/qwen3-8b-base` by name, the `qwen3-8b` prefab; held to `transformers` in bf16 on CUDA ([#462](https://github.com/zspacelabs/bunsen/pull/462))
- *(qwen3)* an output head of its own, as `tie_word_embeddings: false` says (Qwen3-8B); held to `transformers` on an untied toy ([#461](https://github.com/zspacelabs/bunsen/pull/461))
- *(validation)* [**breaking**] Whisper and Silero by profile; bundling only for verification, under `reference`; `weights` and `download` are gone ([#458](https://github.com/zspacelabs/bunsen/pull/458))
- *(bunsen-tool)* `bunsen-tool card`, the build, its cache and the models it knows, as YAML or JSON; the READMEs carry its models card ([#456](https://github.com/zspacelabs/bunsen/pull/456))
- *(validation)* [**breaking**] Qwen3-ASR by profile; the cache records when a file was last used, and `cache clear --age` ([#453](https://github.com/zspacelabs/bunsen/pull/453))
- *(bunsen-tool)* [**breaking**] `bunsen-tool chat`; bunsen-chat's library is `bunsen_tool::chat` ([#447](https://github.com/zspacelabs/bunsen/pull/447))
- *(bunsen-tool)* [**breaking**] `bunsen-tool`, bunsen's models on the command line; `bunsen-asr` is `bunsen-tool asr`, and its cache `bunsen-tool cache` ([#446](https://github.com/zspacelabs/bunsen/pull/446))
- *(bunsen-chat)* `bunsen-chat family <qwen3|nanochat>`: one family's `list`, `fetch`, `run` and `chat`, its own default, and only its own flags ([#445](https://github.com/zspacelabs/bunsen/pull/445))
- *(bunsen-chat)* chat with nanochat: `NanoChatChat`, and `bunsen-chat` loads a nanochat checkpoint by its name; sessions held to upstream's chats ([#443](https://github.com/zspacelabs/bunsen/pull/443))
- *(nanochat)* pretrained `nanochat-students/rl-d20` by name, and four more community checkpoints, through `default_nanochat_factory`; cached decoding ([#438](https://github.com/zspacelabs/bunsen/pull/438))
- *(nanochat)* load upstream nanochat's own checkpoints, `model_<step>.pt` and `meta_<step>.json`, held to upstream on a toy of each generation ([#437](https://github.com/zspacelabs/bunsen/pull/437))
- *(nanochat)* [**breaking**] upstream nanochat's 2025 model by default, and its 2026 model's options: smear, residual lambdas, value embeddings, backout, QK gain, window pattern ([#436](https://github.com/zspacelabs/bunsen/pull/436))
- *(bunsen-asr)* `family voxtral`, Mistral's Voxtral Realtime: transcribe, live, fetch and list ([#428](https://github.com/zspacelabs/bunsen/pull/428))
- *(voxtral)* Voxtral Realtime streams through the asr_driver core, a segment per timed word ([#427](https://github.com/zspacelabs/bunsen/pull/427))
- *(voxtral)* pretrained `mistralai/voxtral-mini-4b-realtime-2602` by name, and `hf:` repos, through `default_voxtral_factory` ([#425](https://github.com/zspacelabs/bunsen/pull/425))
- *(voxtral)* the front end, the stream layout, greedy decoding and `VoxtralBundle::transcribe` ([#424](https://github.com/zspacelabs/bunsen/pull/424))
- *(voxtral)* the Voxtral Realtime model on the shared blocks, held to transformers on a toy ([#423](https://github.com/zspacelabs/bunsen/pull/423))
- *(tokens)* `TekkenVocabulary`, Mistral's `tekken.json` as an id-to-bytes table ([#422](https://github.com/zspacelabs/bunsen/pull/422))
- *(blocks)* `AdaptiveScale`, a scale learned from a conditioning vector, on `CausalDecoderBlock`'s feed-forward input; `timestep_embedding` ([#421](https://github.com/zspacelabs/bunsen/pull/421))
- *(attention)* [**breaking**] `CausalSelfAttention` takes projection biases, QK-norm off, and a sliding window; `GatedMlp` a down-projection bias ([#420](https://github.com/zspacelabs/bunsen/pull/420))
- *(bunsen-chat)* the `bunsen-chat` binary: `list`, `fetch`, `run` and `chat` over a Qwen3 checkpoint, streaming each reply ([#411](https://github.com/zspacelabs/bunsen/pull/411))
- *(decoding)* sampling truncations (top-k, top-p, min-p) in `SearchConfig`, and `decode_cached_observed`, which shows a caller each step and lets it stop ([#409](https://github.com/zspacelabs/bunsen/pull/409))
- *(gpts)* `driver_support`, the model-generic parts of a streaming generation driver: text deltas, stop strings, and a KV cache's token history with its prefix rewind ([#407](https://github.com/zspacelabs/bunsen/pull/407))
- *(attention)* `KVCache::truncate`, back to an earlier position without reallocating, under every storage ([#406](https://github.com/zspacelabs/bunsen/pull/406))
- *(decoding)* [**breaking**] stop sets, candidates that record their stop token, and `decode_cached`, the shared cached decode loop; Qwen3 is a `CachedStep`, and Qwen3-ASR decodes through it ([#405](https://github.com/zspacelabs/bunsen/pull/405))
- *(bunsen-bundled-qwen3)* fetch the Qwen3 checkpoints and generate a reference model from an ONNX export of Qwen3-0.6B ([#401](https://github.com/zspacelabs/bunsen/pull/401))
- *(qwen3)* pretrained Qwen3 checkpoints up to 4B by name, through `default_qwen3_factory` ([#399](https://github.com/zspacelabs/bunsen/pull/399))
- *(qwen3)* [**breaking**] load `transformers`' `Qwen3ForCausalLM` checkpoints and read their `config.json` ([#398](https://github.com/zspacelabs/bunsen/pull/398))

### Fixed

- *(bunsen)* `store`, `store_pytorch`, `nemo` and `fermion` build alone; CI checks each feature alone ([#637](https://github.com/zspacelabs/bunsen/pull/637))
- *(attention)* a query that padding leaves no key attends to nothing, not NaN ([#596](https://github.com/zspacelabs/bunsen/pull/596))
- *(nanochat)* [**breaking**] the checkpoint loads at the dtype the load policy resolves, not the device's default ([#584](https://github.com/zspacelabs/bunsen/pull/584))
- *(blocks)* rotary tables wanted in bf16 are kept in f32 on a device without bf16 (wgpu) ([#532](https://github.com/zspacelabs/bunsen/pull/532))
- *(pretrained)* a lookup expression writes its patch as YAML: `{beam_size: 5, language: de}` ([#506](https://github.com/zspacelabs/bunsen/pull/506))
- *(decoding)* sampling draws its Gumbel noise in f32, so bf16 logits sample from their softmax ([#448](https://github.com/zspacelabs/bunsen/pull/448))
- *(qwen3)* the loaders read the model's dtype without initializing its lazy parameters ([#412](https://github.com/zspacelabs/bunsen/pull/412))
- *(pretrained)* a load applies its tensors in batches and hands the device pool back its free pages between them, so it peaks near the model's size, not twice it ([#402](https://github.com/zspacelabs/bunsen/pull/402))

### Other

- rework names and containment ([#692](https://github.com/zspacelabs/bunsen/pull/692))
- Asr engine cleanup (#655, rebased onto main) ([#689](https://github.com/zspacelabs/bunsen/pull/689))
- mod.rs is namespace only; per-variant dispatch lives on the enum ([#691](https://github.com/zspacelabs/bunsen/pull/691))
- *(data)* narrower visibility, and the book's data section ([#685](https://github.com/zspacelabs/bunsen/pull/685))
- *(kits)* [**breaking**] the tag vocabulary goes; prefabs are config constructors ([#683](https://github.com/zspacelabs/bunsen/pull/683))
- *(builds)* [**breaking**] providers answer the catalog's `ResolvedBuild` ([#682](https://github.com/zspacelabs/bunsen/pull/682))
- *(data)* [**breaking**] the catalog, resource and build names ([#681](https://github.com/zspacelabs/bunsen/pull/681))
- *(data)* [**breaking**] the `data` tree: resources, catalog, formats, builds, datasets ([#680](https://github.com/zspacelabs/bunsen/pull/680))
- *(bunsen-tool)* [**breaking**] one chat backend for every LM kit; nanochat's construct an LmConstruct ([#671](https://github.com/zspacelabs/bunsen/pull/671))
- *(bunsen)* [**breaking**] kit configs lower by ToStructureConfig; LmDecoderHolder; Voxtral's text model holds an LmDecoderModel ([#670](https://github.com/zspacelabs/bunsen/pull/670))
- *(bunsen)* [**breaking**] one pretrained hook for the transformers LM kits; CachedLm, decoding by token ids ([#669](https://github.com/zspacelabs/bunsen/pull/669))
- *(bunsen)* [**breaking**] models::language_decoder; the call API by layer; nanochat holds an LmDecoderModel ([#668](https://github.com/zspacelabs/bunsen/pull/668))
- *(bunsen)* [**breaking**] LmDecoderModel, the generic decoder-only language model; Qwen3.5, Gemma and Qwen3 onto it ([#667](https://github.com/zspacelabs/bunsen/pull/667))
- *(bunsen)* [**breaking**] the error core without `std`; maps on `hashbrown` ([#651](https://github.com/zspacelabs/bunsen/pull/651))
- *(bunsen)* the core names what `alloc` gives it; float math without `std` goes through `Float` ([#650](https://github.com/zspacelabs/bunsen/pull/650))
- *(bunsen)* the core's dependencies take `std` from bunsen's `std` ([#649](https://github.com/zspacelabs/bunsen/pull/649))
- *(bunsen)* gates say only what the module around them does not ([#648](https://github.com/zspacelabs/bunsen/pull/648))
- *(bunsen)* items `core` or `alloc` holds are named from there; clippy keeps it so ([#641](https://github.com/zspacelabs/bunsen/pull/641))
- *(bunsen)* burn's `std` is always on; bunsen's `std` is the marker of what needs it ([#640](https://github.com/zspacelabs/bunsen/pull/640))
- test support chains through the repository's libraries, as dev-dependencies ([#639](https://github.com/zspacelabs/bunsen/pull/639))
- docs.rs builds bunsen's `nemo` and `fermion`, and `bunsen-fetch`'s `fetch` and `testing`; `bunsen-app` lists its features ([#638](https://github.com/zspacelabs/bunsen/pull/638))
- *(tools)* the dense Qwen3.5 toy fixtures ([#621](https://github.com/zspacelabs/bunsen/pull/621))
- [**breaking**] the blocks' attention sublayers are `ResidualSublayer` modules; the attention ops take no norm ([#613](https://github.com/zspacelabs/bunsen/pull/613))
- *(blocks)* [**breaking**] the blocks' MLP sublayers are `ResidualSublayer` modules; `norm_mlp` is gone ([#612](https://github.com/zspacelabs/bunsen/pull/612))
- *(kits)* nanochat's norm scales by type; Whisper's `.pt` loads through its canonical map ([#610](https://github.com/zspacelabs/bunsen/pull/610))
- [**breaking**] `burner::module::Adapter` is `TensorLoadTransform`, and `Rekey::adapt` is `Rekey::transform` ([#592](https://github.com/zspacelabs/bunsen/pull/592))
- [**breaking**] `HfConfigJson` is `TransformersConfigJson` ([#588](https://github.com/zspacelabs/bunsen/pull/588))
- [**breaking**] the kits' maps from `transformers`' layout are named for it ([#587](https://github.com/zspacelabs/bunsen/pull/587))
- [**breaking**] one `CausalDecoderBlock::layer_rekey` over `DecoderLayerKeys`; `load_hf` is `load_rekeyed` ([#586](https://github.com/zspacelabs/bunsen/pull/586))
- [**breaking**] `kits::speech` is grouped by task: `asr`, `diarization`, `vad` ([#581](https://github.com/zspacelabs/bunsen/pull/581))
- [**breaking**] `kits::gpts` is `kits::language`, and `driver_support` is `language::driver` ([#580](https://github.com/zspacelabs/bunsen/pull/580))
- [**breaking**] `kits::sims` is `bunsen::sims`, a top-level module beside `kits` ([#579](https://github.com/zspacelabs/bunsen/pull/579))
- *(kits)* [**breaking**] free functions over one kit type become its methods ([#578](https://github.com/zspacelabs/bunsen/pull/578))
- *(kits)* [**breaking**] the kits' duplicated helpers become one each, and kit-specific ops move to their homes ([#577](https://github.com/zspacelabs/bunsen/pull/577))
- `crates/public/bunsen/STYLE.md`, the crate's naming and placement guide ([#575](https://github.com/zspacelabs/bunsen/pull/575))
- *(blocks)* [**breaking**] the embedding fixtures move to `embedding::testing`; `progressive_dpr` is `linear_drop_path_rate_schedule` ([#574](https://github.com/zspacelabs/bunsen/pull/574))
- *(blocks)* [**breaking**] free functions become their types' methods, and move to `ops` and `burner` ([#573](https://github.com/zspacelabs/bunsen/pull/573))
- *(blocks)* [**breaking**] family-named blocks: `Transformer*` feed-forwards, `DecoderStack*` parts, `EncoderSubsampling`, owner-named orders, `BoundaryPermutes` ([#571](https://github.com/zspacelabs/bunsen/pull/571))
- *(blocks)* [**breaking**] `BunsenActivation` and `BunsenNormalization`, named as bunsen's shadows of burn's types ([#570](https://github.com/zspacelabs/bunsen/pull/570))
- *(blocks)* the norm and activation seams become directories ([#568](https://github.com/zspacelabs/bunsen/pull/568))
- *(gemma)* `gemma-model-validation`, bunsen's Gemma against `transformers`' decodes ([#558](https://github.com/zspacelabs/bunsen/pull/558))
- *(tools)* the Gemma toy fixtures ([#543](https://github.com/zspacelabs/bunsen/pull/543))
- `support::testing::ToyFixture` and `check_decoder_toy`; the four decoder kits' toy tests onto them ([#533](https://github.com/zspacelabs/bunsen/pull/533))
- burn 0.22.1, and with it cubecl 0.11.3 and cubek 0.3.1 ([#526](https://github.com/zspacelabs/bunsen/pull/526))
- *(conv)* the conv blocks' tests pass `clippy --all-targets` ([#517](https://github.com/zspacelabs/bunsen/pull/517))
- [**breaking**] the emission policy is not a preset: `--emission <offline|conservative|drafting>`, `EmissionMode` ([#495](https://github.com/zspacelabs/bunsen/pull/495))
- *(kits)* [**breaking**] `kits::support::model_config` holds the config side: `HfConfigJson` moves into it ([#482](https://github.com/zspacelabs/bunsen/pull/482))
- *(pretrained)* [**breaking**] the static row family is gone; a kit's table is its catalog ([#478](https://github.com/zspacelabs/bunsen/pull/478))
- *(kits)* [**breaking**] Whisper's pretrained table is its embedded catalog ([#477](https://github.com/zspacelabs/bunsen/pull/477))
- *(kits)* [**breaking**] Parakeet's, Qwen3-ASR's, Sortformer's and Voxtral's pretrained tables are their embedded catalogs ([#476](https://github.com/zspacelabs/bunsen/pull/476))
- *(kits)* [**breaking**] nanochat's and Qwen3's pretrained tables are their embedded catalogs ([#475](https://github.com/zspacelabs/bunsen/pull/475))
- *(kits)* [**breaking**] Silero's and ResNet's pretrained tables are their embedded catalogs ([#474](https://github.com/zspacelabs/bunsen/pull/474))
- [**breaking**] each kit's in-memory assemblage is its construct: `XBundle` is `XConstruct` ([#469](https://github.com/zspacelabs/bunsen/pull/469))
- [**breaking**] each kit's construct config is its hook: `ConstructInit`, built by `{Kit}ConstructConfig` ([#468](https://github.com/zspacelabs/bunsen/pull/468))
- [**breaking**] the construct side of the pretrained pathway moves to `kits::support::construct` ([#467](https://github.com/zspacelabs/bunsen/pull/467))
- *(kits)* [**breaking**] `kits::support` holds what kits of more than one family share: `tokens` and `decoding` move under it ([#466](https://github.com/zspacelabs/bunsen/pull/466))
- *(pretrained)* [**breaking**] `ResourceMap` is `ResourceBundle`, and what speaks of it is named for it ([#465](https://github.com/zspacelabs/bunsen/pull/465))
- *(nanochat-model-validation)* bunsen's nanochat held to upstream nanochat's own decodes of five community checkpoints, in float32 and in bf16 on CUDA ([#439](https://github.com/zspacelabs/bunsen/pull/439))
- two workspaces: the book, CONTRIBUTING, STYLE and the READMEs on `validation/` ([#433](https://github.com/zspacelabs/bunsen/pull/433))
- the validation and ONNX reference crates move to a `validation/` workspace of their own ([#430](https://github.com/zspacelabs/bunsen/pull/430))
- [**breaking**] the bundled-asset crates are ONNX binding crates, `crates/onnx/bind-{model}-onnx`, none published ([#416](https://github.com/zspacelabs/bunsen/pull/416))
- *(decoding)* [**breaking**] `kits::decoding`, the search machinery Whisper's decode used, shared: logit filters, greedy and beam search, sampling, ranking, and the temperature ladder ([#404](https://github.com/zspacelabs/bunsen/pull/404))
- *(qwen3-model-validation)* bunsen's Qwen3 held to onnxruntime, to a generated reference model, and to transformers' greedy decodes up to 4B, through every KV cache storage ([#403](https://github.com/zspacelabs/bunsen/pull/403))

## [0.40.0](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.39.0...bunsen-v0.40.0) - 2026-10-23

### Added

- *(rekey)* [**breaking**] `Indices`, how `mount_indexed_with` numbers a stack; `Rekey::plan_for` sees the module; ResNet loads through `ResNet::torchvision_rekey` ([#380](https://github.com/zspacelabs/bunsen/pull/380))
- *(rekey)* `Rekey::plan` resolves a whole checkpoint's names; `apply_rekeyed_tensors` refuses a plan that cannot load as written ([#378](https://github.com/zspacelabs/bunsen/pull/378))
- *(conv)* `ConvSeq{1,2}d::one_based_rekey`, a checkpoint's `conv1`, `conv2`, ... onto a sequence's blocks ([#377](https://github.com/zspacelabs/bunsen/pull/377))
- *(attention)* `KVCache` holds cross-attention keys and values, shared by a `group`, and `reorder`s its history ([#368](https://github.com/zspacelabs/bunsen/pull/368))
- *(attention)* [**breaking**] `KVCacheStorage`, the KV cache stores its history as its config's policy says ([#365](https://github.com/zspacelabs/bunsen/pull/365))
- *(attention)* [**breaking**] `KVCacheModel`, a model hands out its own `KVCacheConfig` ([#364](https://github.com/zspacelabs/bunsen/pull/364))
- *(blocks)* [**breaking**] `CausalDecoderBlock`, the generic decoder-only layer; NanoChat's and Qwen3's layers are one ([#358](https://github.com/zspacelabs/bunsen/pull/358))
- *(blocks)* [**breaking**] layout orders are block config, and a block's key map permutes a weight to match ([#357](https://github.com/zspacelabs/bunsen/pull/357))
- *(blocks)* [**breaking**] `SubsampledEncoder`, a front end then an encoder stack, with `BoundaryPermutes` at its boundary; Sortformer's encoder is one ([#354](https://github.com/zspacelabs/bunsen/pull/354))
- *(blocks)* [**breaking**] `EncoderTransformer`, any encoder stack chosen by config; the Conformer's stack is its own type ([#352](https://github.com/zspacelabs/bunsen/pull/352))
- *(bunsen-asr)* [**breaking**] profiles, speech to text by what it is for; the families under `family` ([#344](https://github.com/zspacelabs/bunsen/pull/344))
- *(sortformer)* `hf:` repos that hold a `.nemo`, their config read first ([#339](https://github.com/zspacelabs/bunsen/pull/339))
- *(sortformer)* the streaming Sortformer v2 and v2.1 as well-known rows ([#338](https://github.com/zspacelabs/bunsen/pull/338))
- *(sortformer)* a Sortformer `.nemo`'s config, as bunsen's ([#336](https://github.com/zspacelabs/bunsen/pull/336))
- *(sortformer)* streaming presets by family and latency ([#335](https://github.com/zspacelabs/bunsen/pull/335))
- *(sortformer)* stream Sortformer v2, held to NeMo's sync streaming ([#333](https://github.com/zspacelabs/bunsen/pull/333))
- *(sortformer)* the Sortformer v2 model, held to NeMo on a toy ([#332](https://github.com/zspacelabs/bunsen/pull/332))
- *(blocks)* the residual encoder block's norm is an optional NormalizationConfig ([#331](https://github.com/zspacelabs/bunsen/pull/331))
- *(speech)* read `.nemo` checkpoints, their configs, and NeMo's names ([#329](https://github.com/zspacelabs/bunsen/pull/329))
- *(blocks)* post-norm and a configurable activation in the residual encoder block ([#327](https://github.com/zspacelabs/bunsen/pull/327))
- *(blocks)* ConformerEncoder splits at its subsampling ([#326](https://github.com/zspacelabs/bunsen/pull/326))
- *(speech)* engines cut windows at speaker turns; speech scoring in kits::speech::testing ([#318](https://github.com/zspacelabs/bunsen/pull/318))
- *(sortformer)* pretrained Nemotron-3-Diarization, the bundle, and the diarizer ([#315](https://github.com/zspacelabs/bunsen/pull/315))
- *(sortformer)* stream a Sortformer through the Arrival-Order Speaker Cache ([#314](https://github.com/zspacelabs/bunsen/pull/314))
- *(sortformer)* the Sortformer kit's model, held to transformers' Nemotron-3-Diarization ([#313](https://github.com/zspacelabs/bunsen/pull/313))
- *(blocks)* `blocks::frame_rate`, FeatureStacking and a sub-pixel upsample ([#312](https://github.com/zspacelabs/bunsen/pull/312))
- *(blocks)* bidirectional rotary self-attention and a pre-norm RoPE encoder ([#311](https://github.com/zspacelabs/bunsen/pull/311))
- *(speech)* `kits::speech::nemo`, NeMo's mel front end, shared by Parakeet and Sortformer ([#310](https://github.com/zspacelabs/bunsen/pull/310))
- *(speech)* attach a diarizer to the ASR stream driver ([#308](https://github.com/zspacelabs/bunsen/pull/308))
- *(speech)* diarization's model-independent parts: activity, turns, RTTM, DER ([#306](https://github.com/zspacelabs/bunsen/pull/306))
- *(speech)* add `ToneConfig` for test tone generation and refactor usage across engines ([#304](https://github.com/zspacelabs/bunsen/pull/304))

### Fixed

- *(rekey)* `mount_indexed` claims only a decimal index; `Rekey::pass_rest`, a map that claims only what its rules claim ([#376](https://github.com/zspacelabs/bunsen/pull/376))
- *(asr)* exit with the device idle: `burner::device::DeviceSession`, opened through `bunsen-app` ([#363](https://github.com/zspacelabs/bunsen/pull/363))
- *(descriptors)* unsigned dtypes are Int tensors in TensorKindDesc::from ([#316](https://github.com/zspacelabs/bunsen/pull/316))

### Other

- *(transformers)* [**breaking**] the remaining layers take `Normalization`; `norm_self_attn` and friends take any norm ([#390](https://github.com/zspacelabs/bunsen/pull/390))
- *(parakeet)* streamed features match the one-shot front end within `Tolerance::permissive` ([#375](https://github.com/zspacelabs/bunsen/pull/375))
- *(whisper)* [**breaking**] Whisper's `transformers` loader is a `Rekey` over its blocks' maps ([#373](https://github.com/zspacelabs/bunsen/pull/373))
- *(silero)* [**breaking**] Silero's upstream safetensors loader is a `Rekey`; `FusedLstm::torch_cell_rekey` ([#372](https://github.com/zspacelabs/bunsen/pull/372))
- *(qwen3)* the Qwen3 model's blocks move into `qwen3::blocks` ([#371](https://github.com/zspacelabs/bunsen/pull/371))
- *(blocks)* [**breaking**] `decoders::cross::CrossDecoderBlock`, the encoder-decoder layer; Whisper's `ResidualDecoderAttentionBlock` retires ([#370](https://github.com/zspacelabs/bunsen/pull/370))
- *(whisper)* [**breaking**] Whisper decodes through the shared `KVCache`; `TextDecoderCache` and `AttnKvPair` retire ([#369](https://github.com/zspacelabs/bunsen/pull/369))
- *(kits)* [**breaking**] a family's checkpoint names map in its kit; blocks keep the shared key-map machinery ([#362](https://github.com/zspacelabs/bunsen/pull/362))
- *(speech)* [**breaking**] Qwen3-ASR's loader is a `Rekey`; the residual encoder block owns its `transformers` names ([#360](https://github.com/zspacelabs/bunsen/pull/360))
- *(blocks)* [**breaking**] the encoder and decoder layers name their fields by role ([#359](https://github.com/zspacelabs/bunsen/pull/359))
- *(blocks)* [**breaking**] `blocks::frame_rate` is `blocks::signals`, home of the encoder front ends ([#356](https://github.com/zspacelabs/bunsen/pull/356))
- *(blocks)* [**breaking**] the FastConformer is a policy for a `SubsampledEncoder`; `ConformerEncoder` is no longer a type ([#355](https://github.com/zspacelabs/bunsen/pull/355))
- *(blocks)* [**breaking**] `Rekey`, checkpoint names onto module paths by composed rules; blocks own their maps ([#351](https://github.com/zspacelabs/bunsen/pull/351))
- *(blocks)* [**breaking**] Sortformer's transformer is the generic `ResidualEncoderTransformer` ([#350](https://github.com/zspacelabs/bunsen/pull/350))
- *(blocks)* [**breaking**] the Conformer is a transformer encoder: `blocks::conformer` moves to `blocks::transformers::encoders::conformer` ([#349](https://github.com/zspacelabs/bunsen/pull/349))
- *(speech)* [**breaking**] no build fetches by default; the bundled-weight checks move to the validation crates ([#345](https://github.com/zspacelabs/bunsen/pull/345))
- *(blocks)* attention without a key bias through `with_key_bias(false)` ([#342](https://github.com/zspacelabs/bunsen/pull/342))
- *(speech)* the Sortformer v2 rows across the kits index, the book, and the dev crates ([#341](https://github.com/zspacelabs/bunsen/pull/341))
- *(sortformer)* Sortformer v2 and v2.1 diarize AMI as NeMo does ([#340](https://github.com/zspacelabs/bunsen/pull/340))
- *(sortformer)* a Sortformer v2.1 ONNX reference, held to onnxruntime ([#330](https://github.com/zspacelabs/bunsen/pull/330))
- *(blocks)* [**breaking**] encoder layers under `blocks::transformers::encoders` ([#325](https://github.com/zspacelabs/bunsen/pull/325))
- *(burner)* bf16 rounding lives in burner::tensor ([#320](https://github.com/zspacelabs/bunsen/pull/320))
- collect the test audio into the bunsen-test-audio dev crate ([#305](https://github.com/zspacelabs/bunsen/pull/305))
- *(logging)* replace `stderrlog` with `env_logger`, add custom logging policies ([#303](https://github.com/zspacelabs/bunsen/pull/303))

## [0.39.0](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.38.0...bunsen-v0.39.0) - 2026-10-17

### Added

- [**breaking**] whisper-cli is retired; bunsen-asr covers it ([#295](https://github.com/zspacelabs/bunsen/pull/295))
- [**breaking**] publish bunsen-app and bunsen-asr ([#291](https://github.com/zspacelabs/bunsen/pull/291))
- *(pretrained)* list and remove what a pretrained cache holds ([#287](https://github.com/zspacelabs/bunsen/pull/287))
- *(qwen3_asr)* a full Qwen3-ASR window is cut at its quietest stretch before decoding ([#283](https://github.com/zspacelabs/bunsen/pull/283))
- *(qwen3_asr)* a reply's attention onto its audio, and the heads that time words ([#282](https://github.com/zspacelabs/bunsen/pull/282))
- *(asr_driver)* Parakeet commits a segment per word; Qwen3-ASR's window is settable ([#281](https://github.com/zspacelabs/bunsen/pull/281))
- *(parakeet)* Parakeet streams through the asr_driver core ([#279](https://github.com/zspacelabs/bunsen/pull/279))
- *(qwen3_asr)* Qwen3-ASR streams through the asr_driver core ([#278](https://github.com/zspacelabs/bunsen/pull/278))
- *(asr_driver)* the stream driver core and the engine trait ([#275](https://github.com/zspacelabs/bunsen/pull/275))
- *(asr_driver)* a level policy shared by every model's front end ([#274](https://github.com/zspacelabs/bunsen/pull/274))
- *(contracts)* shape contracts on the Conformer, Parakeet and Qwen3 bodies ([#269](https://github.com/zspacelabs/bunsen/pull/269))
- *(bunsen-asr)* one speech-to-text CLI, a subcommand per model family ([#267](https://github.com/zspacelabs/bunsen/pull/267))
- *(asr)* `hf:` loaders for Parakeet and Qwen3-ASR, geometry from config.json ([#266](https://github.com/zspacelabs/bunsen/pull/266))
- *(silero-vad)* load upstream's silero_vad_16k.safetensors by name ([#264](https://github.com/zspacelabs/bunsen/pull/264))
- *(qwen3-asr)* pretrained Phonon-1 and Qwen3-ASR-0.6B, held to transformers ([#260](https://github.com/zspacelabs/bunsen/pull/260))
- *(qwen3-asr)* the prompt, transcript parsing and Qwen3AsrBundle ([#259](https://github.com/zspacelabs/bunsen/pull/259))
- *(qwen3-asr)* the Qwen3 decoder and the Qwen3-ASR model ([#257](https://github.com/zspacelabs/bunsen/pull/257))
- *(blocks)* share attention, encoder and feed-forward blocks across kits ([#256](https://github.com/zspacelabs/bunsen/pull/256))
- *(pretrained)* shared readers for FermionResearch's formats and MLX affine tensors ([#255](https://github.com/zspacelabs/bunsen/pull/255))
- *(qwen3-asr)* ONNX reference for Qwen3-ASR, held to onnxruntime ([#254](https://github.com/zspacelabs/bunsen/pull/254))
- *(phonon-cli)* `phonon`, speech to text with Parakeet TDT models ([#252](https://github.com/zspacelabs/bunsen/pull/252))
- *(parakeet)* Phonon-2 and parakeet-tdt-0.6b-v3 pretrained, held to their references ([#251](https://github.com/zspacelabs/bunsen/pull/251))
- *(parakeet)* greedy TDT decoding and the piece vocabulary ([#250](https://github.com/zspacelabs/bunsen/pull/250))
- *(parakeet)* the Parakeet feature extractor ([#249](https://github.com/zspacelabs/bunsen/pull/249))
- *(parakeet)* FastConformer blocks and the Parakeet TDT model ([#248](https://github.com/zspacelabs/bunsen/pull/248))

### Other

- *(lstm)* remove ExtLstmState and related utilities, pending upstream adoption ([#297](https://github.com/zspacelabs/bunsen/pull/297))
- *(asr_driver)* Whisper's streaming log-mels are asr_driver::LogMelFeatures ([#277](https://github.com/zspacelabs/bunsen/pull/277))
- *(whisper)* [**breaking**] the Whisper stream driver runs on the asr_driver core ([#276](https://github.com/zspacelabs/bunsen/pull/276))
- *(speech)* [**breaking**] lift the model-independent driver parts into kits::speech::asr::driver ([#272](https://github.com/zspacelabs/bunsen/pull/272))
- *(qwen3-asr)* the audio encoder's convolution stem is a ConvSeq2d ([#270](https://github.com/zspacelabs/bunsen/pull/270))
- *(silero-vad)* [**breaking**] ship no Silero weights; upstream's safetensors is the model ([#265](https://github.com/zspacelabs/bunsen/pull/265))
- *(fetch)* one fetch implementation for the cache and the build scripts ([#263](https://github.com/zspacelabs/bunsen/pull/263))
- *(kits)* list the Qwen3 and Qwen3-ASR kits in the kit index and the anatomy table ([#262](https://github.com/zspacelabs/bunsen/pull/262))
- *(blocks)* promote shared attention, mask and long-audio pieces ([#258](https://github.com/zspacelabs/bunsen/pull/258))
- *(whisper)* keep the stream's log-mels in a frame ring ([#246](https://github.com/zspacelabs/bunsen/pull/246))
- Intro Blurb ([#244](https://github.com/zspacelabs/bunsen/pull/244))

## [0.38.0](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.37.0...bunsen-v0.38.0) - 2026-10-07

### Added

- [**breaking**] migrate to burn 0.22 ([#239](https://github.com/zspacelabs/bunsen/pull/239))

## [0.37.0](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.36.1...bunsen-v0.37.0) - 2026-10-06

### Added

- *(errors)* [**breaking**] kinds, context frames and typed causes for BunsenError ([#238](https://github.com/zspacelabs/bunsen/pull/238))
- [**breaking**] reconcile the book and rustdoc; restructure modules; fix defects ([#237](https://github.com/zspacelabs/bunsen/pull/237))
- *(audit)* [**breaking**] move audit probes to `bunsen::audit`; add audit streams and baselines ([#236](https://github.com/zspacelabs/bunsen/pull/236))

## [0.36.1](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.36.0...bunsen-v0.36.1) - 2026-09-25

### Added

- *(dyn_tensor)* add `downcast_ref` and `unwrap` methods for enhanced tensor conversion options ([#234](https://github.com/zspacelabs/bunsen/pull/234))

### Other

- *(dyn_tensor)* change `to_data` to borrow `self` instead of taking ownership ([#233](https://github.com/zspacelabs/bunsen/pull/233))

## [0.36.0](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.35.1...bunsen-v0.36.0) - 2026-09-24

### Other

- Refactor and enhance tensor descriptor functionality ([#231](https://github.com/zspacelabs/bunsen/pull/231))

## [0.35.0](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.34.2...bunsen-v0.35.0) - 2026-09-22

### Other

- Fix LBM mass correction and ensure state validity ([#225](https://github.com/zspacelabs/bunsen/pull/225))

## [0.34.2](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.34.1...bunsen-v0.34.2) - 2026-09-22

### Other

- improve bunsen readme ([#223](https://github.com/zspacelabs/bunsen/pull/223))

## [0.34.0](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.33.0...bunsen-v0.34.0) - 2026-09-22

### Other

- Resource maps, the pretrained cache and the construction hook: a pretrained is as many files as it is ([#217](https://github.com/zspacelabs/bunsen/pull/217))

## [0.33.0](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.32.0...bunsen-v0.33.0) - 2026-09-21

### Added

- *(bunsen)* add `Display` impl for `LocationDesc`, enhance `AuditProbeEventParams`, and improve miscomparison error reporting ([#203](https://github.com/zspacelabs/bunsen/pull/203))
- *(tensor)* add `copy_slice` method to `TensorOpExt` and refactor Conway's wrapping logic to use it ([#191](https://github.com/zspacelabs/bunsen/pull/191))
- *(vulkan, update)* vulkan + cargo update ([#188](https://github.com/zspacelabs/bunsen/pull/188))
- *(bunsen)* introduce dtype inspection and boundary casting for Whi… ([#186](https://github.com/zspacelabs/bunsen/pull/186))
- *(TensorDataTestStream)* initial work on TensorData record/verifier stream. ([#184](https://github.com/zspacelabs/bunsen/pull/184))

### Fixed

- *(bunsen)* format tensor name in `DynTensorEnv::expect_*` panics ([#206](https://github.com/zspacelabs/bunsen/pull/206))
- *(bunsen)* return errors instead of panicking in DynTensor::slice_assign* ([#215](https://github.com/zspacelabs/bunsen/pull/215))
- *(bunsen)* convert test read-outs to f64 on the host, not the device ([#208](https://github.com/zspacelabs/bunsen/pull/208))

### Other

- Bundled Whisper loading retired, the bundle crate fetches nothing by default, and the prefab-map small adds ([#213](https://github.com/zspacelabs/bunsen/pull/213))
- Pretrained providers, the weights cache, the name-to-model pathway, and the Whisper vocabularies as sources ([#212](https://github.com/zspacelabs/bunsen/pull/212))
- Disk cache transfers, shard sets, and the pretrained descriptor lift ([#211](https://github.com/zspacelabs/bunsen/pull/211))
- *(trailing_comma)* clean up some trailing commas. ([#210](https://github.com/zspacelabs/bunsen/pull/210))
- Implement GPU test serialization and memory pool cleanup ([#204](https://github.com/zspacelabs/bunsen/pull/204))
- *(bunsen)* consolidate tensor comparison APIs, update `AuditProbeEventParams`, and enhance approximate equality handling ([#202](https://github.com/zspacelabs/bunsen/pull/202))
- *(bunsen)* rename variables and methods for consistency in Whisper driver and context ([#201](https://github.com/zspacelabs/bunsen/pull/201))
- *(cargo)* update dependencies and align with the latest versions of the `arrow`, `parquet`, `symphonia`, `clap`, and other related crates ([#200](https://github.com/zspacelabs/bunsen/pull/200))
- Refactor testing utilities into modular components ([#197](https://github.com/zspacelabs/bunsen/pull/197))
- Refactor tests: replace `Default::default()` with `default_device()` or `backend_device()` across multiple modules for device initialization consistency. ([#196](https://github.com/zspacelabs/bunsen/pull/196))
- Refactor audit stream handling and modularize event logic ([#195](https://github.com/zspacelabs/bunsen/pull/195))
- *(conway)* unify 2D and 3D wrapping logic for toroidal simulations by introducing `project_wrapped_toroidal_boarders` utility ([#193](https://github.com/zspacelabs/bunsen/pull/193))
- *(cargo)* update dependencies in `Cargo.lock` to latest versions. ([#190](https://github.com/zspacelabs/bunsen/pull/190))
- iterate on stream design. ([#187](https://github.com/zspacelabs/bunsen/pull/187))
- Refactor and unify Conway examples ([#189](https://github.com/zspacelabs/bunsen/pull/189))
- crutcher/ts ([#185](https://github.com/zspacelabs/bunsen/pull/185))

## [0.32.0](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.31.0...bunsen-v0.32.0) - 2026-09-07

### Added

- *(cli)* modularize `whisper-cli`, add `clap-common` crate, and introduce `transcribe` command
  ([#182](https://github.com/zspacelabs/bunsen/pull/182))
- *(bunsen)* enhance `DynTensorEnv` with deep copy support and improved tests
  ([#180](https://github.com/zspacelabs/bunsen/pull/180))
- *(bunsen)* introduce `DynTensorEnv` for dynamic tensor binding and management
  ([#179](https://github.com/zspacelabs/bunsen/pull/179))

### Other

- crutcher/dte iter ([#181](https://github.com/zspacelabs/bunsen/pull/181))
- crutcher/dyn tensor ([#177](https://github.com/zspacelabs/bunsen/pull/177))

## [0.31.0](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.30.1...bunsen-v0.31.0) - 2026-09-03

### Added

- *(whisper)* the stream driver, all eleven phases, and whisper-cli
  ([#167](https://github.com/zspacelabs/bunsen/pull/167))
- [**breaking**] Whisper reference parity, and split bundled assets from model validation
  ([#163](https://github.com/zspacelabs/bunsen/pull/163))

### Other

- Refactor beam search decoder: rename variables for clarity, consolidate tail clipping, and optimize test structure.
  Update device handling to `PerformanceBackend`. ([#173](https://github.com/zspacelabs/bunsen/pull/173))
- Modularize LSTM components by relocating and reorganizing `fused_lstm` implementation. Integrate `fused_lstm` into
  core RNN module and refactor dependencies in `silero_vad` accordingly.
  ([#172](https://github.com/zspacelabs/bunsen/pull/172))
- More whisper refactoring. ([#171](https://github.com/zspacelabs/bunsen/pull/171))
- More whisper cleanup. ([#170](https://github.com/zspacelabs/bunsen/pull/170))
- Crutcher/whisper rf ([#169](https://github.com/zspacelabs/bunsen/pull/169))
- VAD filter cleanup, driver layout, and model-owned front end + token layout
  ([#168](https://github.com/zspacelabs/bunsen/pull/168))
- Add `window_padded` operation for zero-padded dimensional windowing with accompanying tests. Extend test coverage for
  `split_padded` and update module documentation to describe new functionality.
  ([#166](https://github.com/zspacelabs/bunsen/pull/166))
- Refactor `MelFilterbank` into `MelFilterbankConfig` for improved configuration and validation. Rewrite tests for API
  updates and streamline related logic for cleaner organization. ([#165](https://github.com/zspacelabs/bunsen/pull/165))
- Switch to `PerformanceBackend` and enhance testing configurations
  ([#164](https://github.com/zspacelabs/bunsen/pull/164))

## [0.30.1](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.30.0...bunsen-v0.30.1) - 2026-07-24

### Fixed

- *(tensor)* correct range handling in `bounded_elem` by replacing `bool_or` with `bool_and`, add test coverage
  ([#146](https://github.com/zspacelabs/bunsen/pull/146))

### Other

- *(tensor)* remove redundant clone in `bool_or` operation within `bounded_elem` method
  ([#145](https://github.com/zspacelabs/bunsen/pull/145))

## [0.30.0](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.29.1...bunsen-v0.30.0) - 2026-07-23

### Added

- *(tensor)* add comprehensive tensor operation extensions, including traits for `swap`, `release`, `select_dim`, range
  masks, counting, and more ([#143](https://github.com/zspacelabs/bunsen/pull/143))
- *(tensor)* add `select_dim` method to `TensorOpExt` for slicing and squeezing dimensions, and update related
  implementations ([#142](https://github.com/zspacelabs/bunsen/pull/142))
- *(tensor)* add `bounded_elem` method to `TensorIntOpExt`, refactor Conway simulations to use it for range checks
  ([#138](https://github.com/zspacelabs/bunsen/pull/138))
- *(stft)* initial stft sliding support. ([#134](https://github.com/zspacelabs/bunsen/pull/134))

### Other

- *(signal)* remove redundant intermediate variables in cosine window implementation
  ([#140](https://github.com/zspacelabs/bunsen/pull/140))
- *(life3d)* extract range utilities into `range_util` module and simplify range handling with utility methods
  ([#141](https://github.com/zspacelabs/bunsen/pull/141))
- Refactor life3d state update logic and range handling ([#139](https://github.com/zspacelabs/bunsen/pull/139))
- Add boolean and integer tensor operation extensions ([#137](https://github.com/zspacelabs/bunsen/pull/137))
- crutcher/l3d ([#136](https://github.com/zspacelabs/bunsen/pull/136))
- *(bunsen)* optimize state updates with inplace operations in simulations
  ([#135](https://github.com/zspacelabs/bunsen/pull/135))

## [0.29.1](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.29.0...bunsen-v0.29.1) - 2026-07-19

### Other

- *(builds)* fix no_default_features builds. ([#132](https://github.com/zspacelabs/bunsen/pull/132))

## [0.29.0](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.28.0...bunsen-v0.29.0) - 2026-07-17

### Added

- *(ten-vad)* initial shape contracts for ten-vad. ([#128](https://github.com/zspacelabs/bunsen/pull/128))

### Fixed

- fix docs ([#122](https://github.com/zspacelabs/bunsen/pull/122))

### Other

- crutcher/key index ([#130](https://github.com/zspacelabs/bunsen/pull/130))
- *(ten)* minor shape refactor ([#129](https://github.com/zspacelabs/bunsen/pull/129))
- Refactor and modularize TenVad implementation ([#126](https://github.com/zspacelabs/bunsen/pull/126))
- Backport LstmState updates ([#127](https://github.com/zspacelabs/bunsen/pull/127))

## [0.28.0](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.27.0...bunsen-v0.28.0) - 2026-07-13

### Other

- Remove Unused util ([#120](https://github.com/zspacelabs/bunsen/pull/120))

## [0.27.0](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.26.0...bunsen-v0.27.0) - 2026-07-13

### Other

- *(silero)* move SileroVadContext to a dif file ([#118](https://github.com/zspacelabs/bunsen/pull/118))
- *(silero-vad)* modularize pretrained model loading with 16kHz and 8kHz support
  ([#117](https://github.com/zspacelabs/bunsen/pull/117))

## [0.26.0](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.25.0...bunsen-v0.26.0) - 2026-07-13

### Added

- *(cuda, silero-vad)* add CUDA test support, document features, and update configurations
  ([#110](https://github.com/zspacelabs/bunsen/pull/110))
- *(silero-vad)* add golden context cross-test, expected output checks, and refine benchmark logic
  ([#107](https://github.com/zspacelabs/bunsen/pull/107))
- *(silero-vad bench)* benchmark tool ([#105](https://github.com/zspacelabs/bunsen/pull/105))

### Fixed

- make downloader and directories-next optional, activated by the cache feature
  ([#112](https://github.com/zspacelabs/bunsen/pull/112))

### Other

- *(silero-vad)* modularize pretrained model loading with 16kHz and 8kHz support
  ([#115](https://github.com/zspacelabs/bunsen/pull/115))
- *(bunsen)* update README component library names and document `silero_vad` and `whisper` modules in speech kits
  ([#111](https://github.com/zspacelabs/bunsen/pull/111))
- *(life2d)* optimize tensor updates, improve backend feature handling, and simplify wrap_state_2d logic
  ([#109](https://github.com/zspacelabs/bunsen/pull/109))
- *(life2d)* update data casting to `i32`, simplify slice handling, and enhance boolean conversion logic
  ([#108](https://github.com/zspacelabs/bunsen/pull/108))
- *(silero-vad)* replace `VadRunningContext` with `SileroVadContext`, update context handling methods, and streamline
  API usage in benchmarks ([#106](https://github.com/zspacelabs/bunsen/pull/106))
- Refactor Silero VAD for improved immutability and clarity ([#104](https://github.com/zspacelabs/bunsen/pull/104))
- Refactor Silero VAD for consistency, readability, and streaming support
  ([#102](https://github.com/zspacelabs/bunsen/pull/102))
- Refactor Silero VAD module for clarity and optimization ([#101](https://github.com/zspacelabs/bunsen/pull/101))
- *(silero)* improve test coverage. ([#99](https://github.com/zspacelabs/bunsen/pull/99))
- *(silero)* Silero VAD for improved clarity and structure ([#98](https://github.com/zspacelabs/bunsen/pull/98))

## [0.25.0](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.24.2...bunsen-v0.25.0) - 2026-06-24

### Added

- add Silero VAD model implementation ([#94](https://github.com/zspacelabs/bunsen/pull/94))

### Other

- cleanup unused imports and add conditional imports for feature-specific modules
  ([#96](https://github.com/zspacelabs/bunsen/pull/96))

## [0.24.2](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.24.1...bunsen-v0.24.2) - 2026-06-10

### Other

- usage docs. ([#92](https://github.com/zspacelabs/bunsen/pull/92))

## [0.24.1](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.24.0...bunsen-v0.24.1) - 2026-06-09

### Added

- add `with_act` and `with_norm` methods to `ConvSeq1dConfig` and `ConvSeq2dConfig`
  ([#90](https://github.com/zspacelabs/bunsen/pull/90))

## [0.24.0](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.23.0...bunsen-v0.24.0) - 2026-06-09

### Fixed

- conditionally import `contracts` APIs only in debug builds ([#84](https://github.com/zspacelabs/bunsen/pull/84))

### Other

- crutcher/convseq ([#88](https://github.com/zspacelabs/bunsen/pull/88))
- consolidate module organization under `blocks` directories across kits
  ([#87](https://github.com/zspacelabs/bunsen/pull/87))
- remove `ResNetDownsample`, migrate to `ConvBlock2d` for downsampling
  ([#86](https://github.com/zspacelabs/bunsen/pull/86)) ([#86](https://github.com/zspacelabs/bunsen/pull/86))
- replace `ResNetDownsample` with `ConvBlock2d` for residual connections
  ([#85](https://github.com/zspacelabs/bunsen/pull/85))

## [0.23.0](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.22.2...bunsen-v0.23.0) - 2026-06-08

### Added

- unify around reusable Conv blocks. ([#81](https://github.com/zspacelabs/bunsen/pull/81))
- add `shape` deref tests and examples for TensorDataIndexView and TensorDataIndexMutView
  ([#76](https://github.com/zspacelabs/bunsen/pull/76))

### Fixed

- update module path for `unpack_shape_contract` in debug/test builds
  ([#80](https://github.com/zspacelabs/bunsen/pull/80))

### Other

- make `AudioEncoder` fields public with detailed rustdoc comments ([#82](https://github.com/zspacelabs/bunsen/pull/82))
- add API examples showcasing key `bunsen` features ([#77](https://github.com/zspacelabs/bunsen/pull/77))

## [0.22.2](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.22.1...bunsen-v0.22.2) - 2026-06-06

### Fixed

- fix a README link. ([#74](https://github.com/zspacelabs/bunsen/pull/74))

## [0.22.1](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.22.0...bunsen-v0.22.1) - 2026-06-05

### Added

- restructure READMEs. ([#72](https://github.com/zspacelabs/bunsen/pull/72))

### Other

- Expanded TensorDataIndexView, added TensorDataIndexMutView. ([#70](https://github.com/zspacelabs/bunsen/pull/70))
- Add STYLE.md and enforce tensor shape conventions across rustdoc ([#68](https://github.com/zspacelabs/bunsen/pull/68))

## [0.22.0](https://github.com/zspacelabs/bunsen/compare/bunsen-v0.21.3...bunsen-v0.22.0) - 2026-06-05

### Fixed

- Update the README. ([#66](https://github.com/zspacelabs/bunsen/pull/66))

### Other

- Refactor and optimize DropBlock, Whisper, and SwinTransformer modules
  ([#61](https://github.com/zspacelabs/bunsen/pull/61))
- Modularize and implement Dropout mechanisms ([#60](https://github.com/zspacelabs/bunsen/pull/60))
  ([#60](https://github.com/zspacelabs/bunsen/pull/60))
- Introduce `ModuleInit` trait for standardized module initialization
  ([#59](https://github.com/zspacelabs/bunsen/pull/59))
- Define and reuse constant for Whisper head dimensionality ([#58](https://github.com/zspacelabs/bunsen/pull/58))
- Refactor MLP and Whisper modules for improved configuration clarity
  ([#57](https://github.com/zspacelabs/bunsen/pull/57))
- Update embedding utilities and refactor Whisper modules ([#56](https://github.com/zspacelabs/bunsen/pull/56))
- Modularize pretrained Whisper model support by adding `pretrained` module
  ([#55](https://github.com/zspacelabs/bunsen/pull/55)) ([#55](https://github.com/zspacelabs/bunsen/pull/55))
- Refactor and add `whisper-dev` example for PyTorch Whisper models
  ([#54](https://github.com/zspacelabs/bunsen/pull/54))
- Fix Inconsistency ([#42](https://github.com/zspacelabs/bunsen/pull/42))
- crutcher/wblocks ([#53](https://github.com/zspacelabs/bunsen/pull/53))
- Add `n_heads` and `n_layers` methods to `TextDecoder` and `AudioEncoder`; refactor `WhisperApiConfig` with
  `PassConfig` for improved structural clarity ([#51](https://github.com/zspacelabs/bunsen/pull/51))
- Improve utility methods in Whisper modules and boost test coverage
  ([#49](https://github.com/zspacelabs/bunsen/pull/49))
- Rename `n_states` to `d_model` across Whisper modules ([#48](https://github.com/zspacelabs/bunsen/pull/48))
- Standardize naming conventions in Whisper modules ([#47](https://github.com/zspacelabs/bunsen/pull/47))
- Refactor Whisper model and enhance testing infrastructure ([#46](https://github.com/zspacelabs/bunsen/pull/46))
- Add Whisper model and refactor TextDecoder and AudioEncoder ([#45](https://github.com/zspacelabs/bunsen/pull/45))
- Add Whisper TextDecoder module and refine audio context handling ([#44](https://github.com/zspacelabs/bunsen/pull/44))
- crutcher/whisper ([#43](https://github.com/zspacelabs/bunsen/pull/43))
- Merge sub-workspaces ([#41](https://github.com/zspacelabs/bunsen/pull/41))
- crutcher/chatloader ([#38](https://github.com/zspacelabs/bunsen/pull/38))
- Migrate cache components ([#37](https://github.com/zspacelabs/bunsen/pull/37))
- Partial move of prefab ([#36](https://github.com/zspacelabs/bunsen/pull/36))
- Replace `anyhow` with `BunsenError` in validators and bounds modules
  ([#35](https://github.com/zspacelabs/bunsen/pull/35))
- Partial impl of bunsen::data::cache ([#34](https://github.com/zspacelabs/bunsen/pull/34))
