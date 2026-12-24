//! # Kits: complete models
//!
//! A kit is a whole thing you can pick up and use: a model family with its
//! configs, the weights it can load and a program that runs it. The
//! simulations, built the same way, are [`crate::sims`]. [`crate::blocks`] is a
//! library of parts; a kit is what the parts are for. Kits are built on the
//! rest of the crate: [`crate::blocks`] and [`crate::ops`] supply the layers
//! and kernels, [`crate::contracts`] checks tensor shapes, [`crate::burner`]
//! holds the module conventions, and [`crate::data`] fetches, caches and
//! verifies the bytes a kit loads.
//!
//! # The kits
//!
//! | Kit | What it is |
//! |---|---|
//! | [`language::decision::laya`] | Laya, an open decision model: a `ModernBERT` encoder and a head that answers typed questions with calibrated probabilities over their options. |
//! | [`images::classification::resnet`] | `ResNet` image classifiers, with 140 torchvision and `timm` checkpoints by name. |
//! | [`images::classification::vit`] | The Vision Transformer, as the generic vision encoder: 142 architecture classes (the CLIP towers, `SigLIP`, `DINOv2`, C-RADIO, `AIMv2`, `BEiT3`, the hybrids on a `ResNetV2`) and 305 `timm` checkpoints by name. |
//! | [`images::classification::deit`] | `DeiT` and `DeiT` III, `ViT`s with an optional distillation token and second classifier, with 16 `timm` checkpoints by name. |
//! | [`images::classification::beit`] | `BEiT` and `BEiT` v2, `ViT`s whose attention adds a relative position bias per layer, with `timm`'s checkpoints by name. |
//! | [`images::classification::cait`] | `CaiT`, `ViT`s with talking-heads attention whose class token joins after the transformer, with `timm`'s checkpoints by name. |
//! | [`images::classification::xcit`] | `XCiT`, image transformers whose attention mixes channels, over a conv stem, their class token joining after the transformer, as the generic vision encoder, with `timm`'s checkpoints by name. |
//! | [`images::classification::regnet`] | `RegNetX`, `RegNetY`, `RegNetV` and `RegNetZ`, as the generic conv net, their widths generated from `timm`'s configs, with `timm`'s checkpoints by name. |
//! | [`images::classification::resnetv2`] | The pre-activation `ResNetV2` and `BiT`, as the generic conv net, with `timm`'s checkpoints by name. |
//! | [`images::classification::res2net`] | `Res2Net` and `Res2NeXt`, `ResNet`s whose bottlenecks mix by a scale split, with `timm`'s checkpoints by name. |
//! | [`images::classification::resnest`] | `ResNeSt`, `ResNet`s whose bottlenecks mix by a split attention, with `timm`'s checkpoints by name. |
//! | [`images::classification::sknet`] | Selective Kernel Networks, `ResNet`s whose mixer selects its kernel, with `timm`'s checkpoints by name. |
//! | [`images::classification::swin::v1`] | Swin Transformer (V1) and Swin-S3 image classifiers, the generic staged vision encoder, with 19 `timm` checkpoints by name. |
//! | [`images::classification::swin::v2`] | Swin Transformer V2 image classifiers, the generic staged vision encoder, with 12 `timm` checkpoints by name. |
//! | [`images::classification::yolo`] | Ultralytics' YOLO image classifiers (preview), `YOLOv8`'s, `YOLO11`'s and `YOLO26`'s, as the generic conv net, with the release files by name. |
//! | [`language::generation::nanochat`] | karpathy's nanochat GPT, upstream's 2025 and 2026 models: a pretrained index of community checkpoints (`nanochat-students/rl-d20` by default), upstream's own checkpoint files loaded as they are, cached decoding, and the corpus it trains on. |
//! | [`language::generation::attention_lm`] | The softmax-attention decoder line, one contract with the query/key norm and the experts as policy: pretrained indexes, one per upstream layout, of Meta's Llama 2 to 3.2 and Llama Guard 3 (`meta/llama/llama-3.2-1b-instruct` by default), the Qwen3 checkpoints, dense and mixtures of experts (`qwen/qwen3/qwen3-0.6b` by default), and Ai2's `OLMoE` mixtures of experts, a QK-norm over each projection's width (`allenai/olmoe/olmoe-1b-7b-0125-instruct` by default); loaded from their `transformers` checkpoints; cached decoding through a KV cache; and the text model of [`speech::asr::qwen3_asr`]. |
//! | [`language::generation::hybrid_lm`] | The hybrid linear/full-attention decoder line, gated `DeltaNet` and gated full-attention layers, one contract with the gate, the positions, the embedding's scale and norm, the peri-norms and the experts as policy: pretrained indexes, one per upstream layout, of the Qwen3.5 checkpoints' text models, dense and mixtures of experts (`qwen/qwen3.5/qwen3.5-0.8b` by default), and Ai2's Olmicro base models, without positions, peri-norm (`allenai/olmicro/olmicro-275m-base` by default); loaded from their `transformers` checkpoints; cached decoding through a KV cache and the linear layers' states. |
//! | [`language::generation::gemma`] | Google's Gemma decoder, generations 1, 2 and 3 (their text models): a pretrained index of the Gemma checkpoints up to 9B. |
//! | [`language::generation::mllama`] | Meta's Llama 3.2 Vision: a vision encoder over an image's tiles, a Llama decoder that cross-attends to them, the image processor, and a pretrained index of its 11B checkpoints (`meta/mllama/llama-3.2-11b-vision-instruct` by default). |
//! | [`speech::asr::whisper`] | `OpenAI`'s Whisper: the model, a pretrained index, decoders, and a stream driver. |
//! | [`speech::asr::parakeet`] | NVIDIA's Parakeet TDT: the model, a pretrained index (`FermionResearch`'s Phonon-2 by default), and greedy decoding. |
//! | [`speech::diarization::sortformer`] | NVIDIA's Sortformer speaker diarizers (`Nemotron-3-Diarization`, the streaming Sortformer v2 and v2.1): the model, its streaming through a speaker cache, and a pretrained index of `transformers` and `.nemo` checkpoints. |
//! | [`speech::asr::qwen3_asr`] | Qwen's Qwen3-ASR: the model, a pretrained index (`FermionResearch`'s Phonon-1 by default), the prompt, and greedy decoding. |
//! | [`speech::asr::voxtral`] | Mistral's Voxtral Realtime: the model, a pretrained index (`mistralai/voxtral-mini-4b-realtime-2602` by default), its stream layout and delay, greedy decoding, and a stream driver. |
//! | [`speech::vad::silero_vad`] | The Silero voice-activity detector, with weights a build can bundle. |
//! | [`speech::tts::qwen3_tts`] | Qwen's Qwen3-TTS text to speech (the 12 Hz line): a Qwen3 talker over summed text and codec embeddings, its code predictor (a depth decoder), the dual-track prompt and the take loop, the 12 Hz codec's decoder, and a pretrained index (`qwen/qwen3-tts/qwen3-tts-12hz-0.6b-customvoice` by default). |
//! | [`speech::tts::voxcpm`] | `OpenBMB`'s `VoxCPM` text to speech: a language model over patches of continuous audio latents, each patch solved from noise by a flow-matching diffusion transformer and fed back through a local encoder, stored voices as key/value prefixes, the prompt and the take loop, the vocoder, and a pretrained index, one loader per upstream layout (Cloudy's `cloudy/caramel/caramel-2` and its community fine-tunes). |
//! | [`speech::tts::zonos3`] | Zyphra's ZONOS3-Mini text to speech: a language model over rows of audio codec codes and text, without a residual stream, its prompt layout and stock voices, the codec decoder, a sampler and a driver (text and a voice to speech), and a pretrained index (`zyphra/zonos3/zonos3-mini`). |
//! | [`language::encoders::modernbert`] | Answer.AI's `ModernBERT` text encoder: the model, loaded from a `transformers` `ModernBertModel` state dict and its `config.json`. |
//! | [`support`] | Not a model: what kits of more than one family share: [`support::tokens`], the ids-to-text seam, and [`support::decoding`], the search machinery (logit filters, greedy and beam search, sampling, ranking, and the temperature ladder). |
//!
//! The area modules, [`images`], [`language`] and [`speech`], group the kits
//! by domain, and within it by task: a kit's path is `{area}::{task}::{kit}`
//! (`speech::asr::whisper`, `language::generation::attention_lm`). Each says
//! what the kits in it have in common.
//!
//! - **A task module holds its kits and the task's model-generic parts:** a
//!   stream driver (`speech::asr::driver`, `language::generation::driver`), a
//!   seam (`speech::diarization`'s diarizer).
//! - **Shared parts sit at the lowest level that covers every user:** what two
//!   tasks of one area share is the area's `support` ([`speech::support`]);
//!   what two areas share is [`support`].
//! - **Dependencies run one way:** a speech kit may build on a language kit
//!   (Qwen3-ASR's text model is `language::generation::attention_lm`); a
//!   language kit never depends on a speech one, and the image kits on neither.
//!
//! # Anatomy of a kit
//!
//! No trait makes a module a kit. A kit is a module with a shared shape,
//! and it has the pieces of this list that its domain needs:
//!
//! - **The model and its configs.** A `Module`, and the config that builds it,
//!   in one of the two [config
//!   shapes](crate::burner::module::ModuleInit#two-config-shapes). A Simple
//!   config builds its module directly. A Stacked family has a policy config
//!   (`ResNetContractConfig`, `WhisperApiConfig`) that lowers through
//!   [`ToStructureConfig`](crate::burner::module::ToStructureConfig) to a
//!   structure config, the unrolled tree, which builds the module through
//!   [`ModuleInit`](crate::burner::module::ModuleInit). A narrow `{Name}Meta`
//!   trait reads back what the forms share.
//! - **Geometries.** A model's geometry is its build's: stated as an argument,
//!   inherited from a template class (a timm kit's architecture classes,
//!   [`catalog_architectures`](crate::data::catalog::catalog_architectures)),
//!   or read from a file the build binds (an LM's `config.json`). No table in
//!   code names shapes.
//! - **Builds and providers.** The builds of the kit's contract in the built-in
//!   catalog, each stating the geometry it is built in, behind the `catalog:`
//!   provider. `default_{kit}_providers()` lists the kit's providers in search
//!   order.
//! - **A catalog contract.** `contract.yml`, beside the providers
//!   (`{KIT}_CONTRACT`): the signature its loader implements, the resource
//!   slots and arguments a build catalog's builds bind
//!   ([`catalog_contracts`](support::pretrained::catalog_contracts)).
//! - **A construct config.** `{Kit}ConstructConfig` is the kit's hook, its
//!   [`ConstructInit`](crate::data::builds::ConstructInit): the kit's name
//!   (`{KIT}_KIT`, the kit module's snake name: `qwen3_asr`, `silero_vad`; its
//!   catalog contract, file and CLI family keep their dashes), and how the
//!   loaded files become its construct, `{Kit}Construct`.
//! - **`default_{kit}_factory()`.** A
//!   [`BuildFactory`](crate::data::builds::BuildFactory) over the default
//!   providers, behind the construct config. A name to a model is one call:
//!   `default_{kit}_factory()?.load(name, &cache, &device)`. There is [no
//!   registry](crate::data::builds::BuildFactory#no-registry): a caller who
//!   wants another provider adds it to the factory.
//! - **The built handle.** What `load` returns: a
//!   [`Loaded`](crate::data::builds::Loaded) whose `handle` is an `Arc` of the
//!   config's `Construct` type, the model or a construct around it.
//! - **A driver or context.** Optional. The state a stream or a decode carries
//!   is injected, never owned by the model ([the
//!   rule](crate::ops#ops-and-blocks)): the model is immutable, and the caller
//!   creates a context or cache and passes it back in, so one loaded model
//!   serves several streams at once.
//! - **A bundled-asset crate.** Optional. `validation/onnx/bind-{model}-onnx`,
//!   in the validation workspace, unpublished: the checkpoints and reference
//!   graphs its validation crate compares, fetched at build time and laid out
//!   as a resource cache, and the reference model generated from the graphs.
//! - **A validation crate.** Optional. A crate under `validation/models`, in
//!   the validation workspace, that compares the kit's outputs with its
//!   upstream reference implementation.
//! - **An example.** A runnable program under `examples/`.
//!
//! The machinery behind the rows, the hook and the factory is
//! [`data::builds`](crate::data::builds): what rows and resources are, how a factory dispatches a spec, and how the cache
//! fetches and pins files. A kit contributes tables and a hook.
//!
//! The kits that load weights, piece by piece (the attention LM kit's three
//! loaders, Llama's, Qwen3's and `OLMoE`'s, share a column, and the hybrid LM
//! kit's two, Qwen3.5's and Olmicro's, another):
//!
//! | Piece | `ResNet` | Whisper | Silero VAD | Parakeet | Qwen3-ASR | Sortformer | Attention LM | Gemma | Mllama | Hybrid LM | Voxtral | `NanoChat` | ZONOS3 | Qwen3-TTS | `VoxCPM` |
//! |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
//! | Configs | [`ResNetContractConfig`](images::classification::resnet::ResNetContractConfig) -> [`ConvNetContractConfig`](crate::blocks::images::models::conv_net::ConvNetContractConfig) -> [`ConvNetStructureConfig`](crate::blocks::images::models::conv_net::ConvNetStructureConfig) | [`WhisperApiConfig`](speech::asr::whisper::WhisperApiConfig) -> [`WhisperStructureConfig`](speech::asr::whisper::WhisperStructureConfig) | [`SileroVadSignalConfig`](speech::vad::silero_vad::SileroVadSignalConfig) -> [`SileroVadStftConfig`](speech::vad::silero_vad::SileroVadStftConfig) -> [`SileroVadStructureConfig`](speech::vad::silero_vad::SileroVadStructureConfig) | [`ParakeetTdtConfig`](speech::asr::parakeet::ParakeetTdtConfig) | [`Qwen3AsrConfig`](speech::asr::qwen3_asr::Qwen3AsrConfig) | [`NemotronDiarizationConfig`](speech::diarization::sortformer::NemotronDiarizationConfig) or [`SortformerV2Config`](speech::diarization::sortformer::SortformerV2Config) -> [`SortformerStructureConfig`](speech::diarization::sortformer::SortformerStructureConfig) | [`AttentionLmContractConfig`](language::generation::attention_lm::AttentionLmContractConfig) | [`GemmaContractConfig`](language::generation::gemma::GemmaContractConfig) | [`MllamaConfig`](language::generation::mllama::blocks::MllamaConfig) (an [`AttentionLmContractConfig`](language::generation::attention_lm::AttentionLmContractConfig) and an [`MllamaVisionConfig`](language::generation::mllama::blocks::MllamaVisionConfig)) | [`HybridLmContractConfig`](language::generation::hybrid_lm::HybridLmContractConfig) | [`VoxtralRealtimeConfig`](speech::asr::voxtral::VoxtralRealtimeConfig) | [`NanoChatGptContractConfig`](language::generation::nanochat::NanoChatGptContractConfig) -> [`NanoChatGptStructureConfig`](language::generation::nanochat::NanoChatGptStructureConfig) | [`Zonos3LmConfig`](speech::tts::zonos3::blocks::Zonos3LmConfig), [`Zonos3CodecConfig`](speech::tts::zonos3::blocks::Zonos3CodecConfig), from [`Zonos3Mirror`](speech::tts::zonos3::interop::zonos::Zonos3Mirror) | [`Qwen3TtsModelConfig`](speech::tts::qwen3_tts::blocks::Qwen3TtsModelConfig) (talker, code predictor), [`Qwen3TtsCodecDecoderContractConfig`](speech::tts::qwen3_tts::blocks::Qwen3TtsCodecDecoderContractConfig) -> [`Qwen3TtsCodecDecoderStructureConfig`](speech::tts::qwen3_tts::blocks::Qwen3TtsCodecDecoderStructureConfig), from their `config.json`s | [`VoxCpmModelConfig`](speech::tts::voxcpm::blocks::VoxCpmModelConfig), [`VoxCpmVocoderConfig`](speech::tts::voxcpm::blocks::VoxCpmVocoderConfig), from [`CaramelConfigMirror`](speech::tts::voxcpm::interop::caramel::CaramelConfigMirror) |
//! | Geometry | its architecture classes, in the built-in catalog ([`catalog_architectures`](crate::data::catalog::catalog_architectures)) | stated by each build | the kit's, fixed | the checkpoint | stated, or `config.json` | the checkpoint | `config.json` | `config.json` | `config.json` | `config.json` | stated, or `config.json` | the meta | `config.json` | `config.json`s | `config.json`, and the vocoder's width its file's |
//! | Contract | [`RESNET_CATALOG_CONTRACT`](images::classification::resnet::pretrained::RESNET_CATALOG_CONTRACT) | [`WHISPER_CATALOG_CONTRACT`](speech::asr::whisper::pretrained::WHISPER_CATALOG_CONTRACT) | [`SILERO_CATALOG_CONTRACT`](speech::vad::silero_vad::pretrained::SILERO_CATALOG_CONTRACT) | [`PARAKEET_CATALOG_CONTRACT`](speech::asr::parakeet::pretrained::PARAKEET_CATALOG_CONTRACT) | [`QWEN3_ASR_CATALOG_CONTRACT`](speech::asr::qwen3_asr::pretrained::QWEN3_ASR_CATALOG_CONTRACT) | [`SORTFORMER_CATALOG_CONTRACT`](speech::diarization::sortformer::pretrained::SORTFORMER_CATALOG_CONTRACT) | [`LLAMA_CATALOG_CONTRACT`](language::generation::attention_lm::pretrained::LLAMA_CATALOG_CONTRACT), [`QWEN3_CATALOG_CONTRACT`](language::generation::attention_lm::pretrained::QWEN3_CATALOG_CONTRACT), [`OLMOE_CATALOG_CONTRACT`](language::generation::attention_lm::pretrained::OLMOE_CATALOG_CONTRACT) | [`GEMMA_CATALOG_CONTRACT`](language::generation::gemma::pretrained::GEMMA_CATALOG_CONTRACT) | [`MLLAMA_CATALOG_CONTRACT`](language::generation::mllama::pretrained::MLLAMA_CATALOG_CONTRACT) | [`QWEN3_5_CATALOG_CONTRACT`](language::generation::hybrid_lm::pretrained::QWEN3_5_CATALOG_CONTRACT), [`OLMICRO_CATALOG_CONTRACT`](language::generation::hybrid_lm::pretrained::OLMICRO_CATALOG_CONTRACT) | [`VOXTRAL_CATALOG_CONTRACT`](speech::asr::voxtral::pretrained::VOXTRAL_CATALOG_CONTRACT) | [`NANOCHAT_CATALOG_CONTRACT`](language::generation::nanochat::pretrained::NANOCHAT_CATALOG_CONTRACT) | [`ZONOS3_CATALOG_CONTRACT`](speech::tts::zonos3::pretrained::ZONOS3_CATALOG_CONTRACT) | [`QWEN3_TTS_CATALOG_CONTRACT`](speech::tts::qwen3_tts::pretrained::QWEN3_TTS_CATALOG_CONTRACT) | [`CARAMEL_CATALOG_CONTRACT`](speech::tts::voxcpm::pretrained::CARAMEL_CATALOG_CONTRACT) |
//! | Providers | [`default_resnet_providers`](images::classification::resnet::pretrained::default_resnet_providers) | [`default_whisper_providers`](speech::asr::whisper::pretrained::default_whisper_providers) | [`default_silero_providers`](speech::vad::silero_vad::pretrained::default_silero_providers) | [`default_parakeet_providers`](speech::asr::parakeet::pretrained::default_parakeet_providers) | [`default_qwen3_asr_providers`](speech::asr::qwen3_asr::pretrained::default_qwen3_asr_providers) | [`default_sortformer_providers`](speech::diarization::sortformer::pretrained::default_sortformer_providers) | [`default_llama_providers`](language::generation::attention_lm::pretrained::default_llama_providers), [`default_qwen3_providers`](language::generation::attention_lm::pretrained::default_qwen3_providers), [`default_olmoe_providers`](language::generation::attention_lm::pretrained::default_olmoe_providers) | [`default_gemma_providers`](language::generation::gemma::pretrained::default_gemma_providers) | [`default_mllama_providers`](language::generation::mllama::pretrained::default_mllama_providers) | [`default_qwen3_5_providers`](language::generation::hybrid_lm::pretrained::default_qwen3_5_providers), [`default_olmicro_providers`](language::generation::hybrid_lm::pretrained::default_olmicro_providers) | [`default_voxtral_providers`](speech::asr::voxtral::pretrained::default_voxtral_providers) | [`default_nanochat_providers`](language::generation::nanochat::pretrained::default_nanochat_providers) | [`default_zonos3_providers`](speech::tts::zonos3::pretrained::default_zonos3_providers) | [`default_qwen3_tts_providers`](speech::tts::qwen3_tts::pretrained::default_qwen3_tts_providers) | [`default_caramel_providers`](speech::tts::voxcpm::pretrained::default_caramel_providers) |
//! | Construct config | [`ResNetConstructConfig`](images::classification::resnet::pretrained::ResNetConstructConfig) | [`WhisperConstructConfig`](speech::asr::whisper::pretrained::WhisperConstructConfig) | [`SileroConstructConfig`](speech::vad::silero_vad::pretrained::SileroConstructConfig) | [`ParakeetConstructConfig`](speech::asr::parakeet::pretrained::ParakeetConstructConfig) | [`Qwen3AsrConstructConfig`](speech::asr::qwen3_asr::pretrained::Qwen3AsrConstructConfig) | [`SortformerConstructConfig`](speech::diarization::sortformer::pretrained::SortformerConstructConfig) | [`LlamaConstructConfig`](language::generation::attention_lm::pretrained::LlamaConstructConfig), [`Qwen3ConstructConfig`](language::generation::attention_lm::pretrained::Qwen3ConstructConfig), [`OlmoeConstructConfig`](language::generation::attention_lm::pretrained::OlmoeConstructConfig) | [`GemmaConstructConfig`](language::generation::gemma::pretrained::GemmaConstructConfig) | [`MllamaConstructConfig`](language::generation::mllama::pretrained::MllamaConstructConfig) | [`Qwen3_5ConstructConfig`](language::generation::hybrid_lm::pretrained::Qwen3_5ConstructConfig), [`OlmicroConstructConfig`](language::generation::hybrid_lm::pretrained::OlmicroConstructConfig) | [`VoxtralConstructConfig`](speech::asr::voxtral::pretrained::VoxtralConstructConfig) | [`NanoChatConstructConfig`](language::generation::nanochat::pretrained::NanoChatConstructConfig) | [`Zonos3ConstructConfig`](speech::tts::zonos3::pretrained::Zonos3ConstructConfig) | [`Qwen3TtsConstructConfig`](speech::tts::qwen3_tts::pretrained::Qwen3TtsConstructConfig) | [`CaramelConstructConfig`](speech::tts::voxcpm::pretrained::CaramelConstructConfig) |
//! | Factory | [`default_resnet_factory`](images::classification::resnet::pretrained::default_resnet_factory) | [`default_whisper_factory`](speech::asr::whisper::pretrained::default_whisper_factory) | [`default_silero_factory`](speech::vad::silero_vad::pretrained::default_silero_factory) | [`default_parakeet_factory`](speech::asr::parakeet::pretrained::default_parakeet_factory) | [`default_qwen3_asr_factory`](speech::asr::qwen3_asr::pretrained::default_qwen3_asr_factory) | [`default_sortformer_factory`](speech::diarization::sortformer::pretrained::default_sortformer_factory) | [`default_llama_factory`](language::generation::attention_lm::pretrained::default_llama_factory), [`default_qwen3_factory`](language::generation::attention_lm::pretrained::default_qwen3_factory), [`default_olmoe_factory`](language::generation::attention_lm::pretrained::default_olmoe_factory) | [`default_gemma_factory`](language::generation::gemma::pretrained::default_gemma_factory) | [`default_mllama_factory`](language::generation::mllama::pretrained::default_mllama_factory) | [`default_qwen3_5_factory`](language::generation::hybrid_lm::pretrained::default_qwen3_5_factory), [`default_olmicro_factory`](language::generation::hybrid_lm::pretrained::default_olmicro_factory) | [`default_voxtral_factory`](speech::asr::voxtral::pretrained::default_voxtral_factory) | [`default_nanochat_factory`](language::generation::nanochat::pretrained::default_nanochat_factory) | [`default_zonos3_factory`](speech::tts::zonos3::pretrained::default_zonos3_factory) | [`default_qwen3_tts_factory`](speech::tts::qwen3_tts::pretrained::default_qwen3_tts_factory) | [`default_caramel_factory`](speech::tts::voxcpm::pretrained::default_caramel_factory) |
//! | Construct | [`ImageModelConstruct`](images::support::card::ImageModelConstruct): model, eval transform, labels | [`WhisperConstruct`](speech::asr::whisper::WhisperConstruct): model, token layout, vocabulary | [`SileroVadCollection`](speech::vad::silero_vad::SileroVadCollection): one model per sample rate | [`ParakeetConstruct`](speech::asr::parakeet::ParakeetConstruct): model, front end, vocabulary | [`Qwen3AsrConstruct`](speech::asr::qwen3_asr::Qwen3AsrConstruct): model, front end, vocabulary, prompt, decoder | [`SortformerConstruct`](speech::diarization::sortformer::SortformerConstruct): model, front end | [`AttentionLmConstruct`](language::generation::attention_lm::AttentionLmConstruct): model, trained length, tokenizer and generation files | [`GemmaConstruct`](language::generation::gemma::GemmaConstruct): model, trained length, tokenizer, generation and template files | [`MllamaConstruct`](language::generation::mllama::MllamaConstruct): model, trained length, tokenizer, generation and image processor files | [`HybridLmConstruct`](language::generation::hybrid_lm::HybridLmConstruct): model, trained length, tokenizer, generation and template files | [`VoxtralConstruct`](speech::asr::voxtral::VoxtralConstruct): model, front end, vocabulary, layout, decoder | [`NanoChatConstruct`](language::generation::nanochat::NanoChatConstruct): model, generation, meta, tokenizer files | [`Zonos3Construct`](speech::tts::zonos3::Zonos3Construct): language model, codec, prompt layout, generation settings, voices, tokenizer file | [`Qwen3TtsConstruct`](speech::tts::qwen3_tts::Qwen3TtsConstruct): model, codec, prompt ids, take settings, tokenizer files | [`VoxCpmConstruct`](speech::tts::voxcpm::VoxCpmConstruct): model, vocoder, prompt layout, take settings, voices, tokenizer file |
//! | Driver, context | none | [`WhisperStreamDriver`](speech::asr::whisper::driver::WhisperStreamDriver), [`WhisperStreamContext`](speech::asr::whisper::driver::WhisperStreamContext) | [`SileroVadContext`](speech::vad::silero_vad::SileroVadContext) | [`ParakeetStreamDriver`](speech::asr::parakeet::driver::ParakeetStreamDriver), [`ParakeetStreamContext`](speech::asr::parakeet::driver::ParakeetStreamContext) | [`Qwen3AsrStreamDriver`](speech::asr::qwen3_asr::driver::Qwen3AsrStreamDriver), [`Qwen3AsrStreamContext`](speech::asr::qwen3_asr::driver::Qwen3AsrStreamContext) | [`SortformerDiarizer`](speech::diarization::sortformer::SortformerDiarizer), [`SortformerStream`](speech::diarization::sortformer::SortformerStream): a diarizer for any ASR stream driver | a [`StackedLm`](support::decoding::StackedLm)'s [`DecoderStackCache`](crate::blocks::transformers::decoders::stack::DecoderStackCache) through [`decode_cached`](support::decoding::decode_cached); `bunsen_tool::language::chat`'s `ChatSession` | a [`StackedLm`](support::decoding::StackedLm)'s [`DecoderStackCache`](crate::blocks::transformers::decoders::stack::DecoderStackCache) through [`decode_cached`](support::decoding::decode_cached) | an [`MllamaDecodeState`](language::generation::mllama::decode::MllamaDecodeState), its images set by [`set_images`](language::generation::mllama::blocks::Mllama::set_images), through [`decode_cached`](support::decoding::decode_cached); a [`DynCachedLm`](language::generation::driver::DynCachedLm) of the [LM kit table](language::generation::pretrained::lm_kit_factories); `bunsen_tool::language::chat`'s `ChatSession`, text only | a [`StackedLm`](support::decoding::StackedLm)'s [`DecoderStackCache`](crate::blocks::transformers::decoders::stack::DecoderStackCache), its KV cache and its linear layers' states, through [`decode_cached`](support::decoding::decode_cached); `bunsen_tool::language::chat`'s `ChatSession` | [`VoxtralStreamDriver`](speech::asr::voxtral::driver::VoxtralStreamDriver), [`VoxtralStreamContext`](speech::asr::voxtral::driver::VoxtralStreamContext) | [`NanoChatDecodeState`](language::generation::nanochat::NanoChatDecodeState) through [`decode_cached`](support::decoding::decode_cached) | [`Zonos3Driver`](speech::tts::zonos3::driver::Zonos3Driver), the [TTS driver](speech::tts::driver) over [`Zonos3Engine`](speech::tts::zonos3::driver::Zonos3Engine): a take through the language model's [`DecoderStackCache`](crate::blocks::transformers::decoders::stack::DecoderStackCache), sampled by [`Zonos3Sampler`](speech::tts::zonos3::sampler::Zonos3Sampler), decoded by the codec; `bunsen_tool::speech::speak` | [`Qwen3TtsDriver`](speech::tts::qwen3_tts::driver::Qwen3TtsDriver), the [TTS driver](speech::tts::driver) over [`Qwen3TtsEngine`](speech::tts::qwen3_tts::driver::Qwen3TtsEngine): a take through [`generate_codes`](speech::tts::qwen3_tts::blocks::Qwen3TtsModel::generate_codes), the talker's KV cache and a fresh one per frame for the code predictor | a [`VoxCpmTake`](speech::tts::voxcpm::VoxCpmTake): patches one at a time over the language models' caches |
//! | Bundled crate (validation only) | none | `bind-whisper-onnx` | `bind-silero-onnx` | `bind-parakeet-onnx` | `bind-qwen3-asr-onnx` | `bind-sortformer-onnx` | `bind-qwen3-onnx` (Qwen3) | none | none | none | `bind-voxtral-onnx` | `fetch-nanochat` | none | none | none |
//! | Validation crate | none | `asr-model-validation` (`whisper::whisper`) | `vad-model-validation` (`silero_vad::silero_vad`) | `asr-model-validation` (`parakeet::parakeet`) | `asr-model-validation` (`qwen3_asr::qwen3_asr`) | `diarization-model-validation` (`sortformer::sortformer`) | `generation-model-validation` (`lm_decoder::llama`, `lm_decoder::qwen3`, `lm_decoder::olmo::olmoe`) | `generation-model-validation` (`lm_decoder::gemma`) | `generation-model-validation` (`mllama::mllama`) | `generation-model-validation` (`lm_decoder::qwen3_5`, `lm_decoder::olmo::olmicro`) | `asr-model-validation` (`voxtral::voxtral`) | `generation-model-validation` (`nanochat::nanochat`) | `tts-model-validation` (`zonos3::zonos3`) | `tts-model-validation` (`qwen3_tts::qwen3_tts`) | none |
//! | Example | `examples/resnet_finetune`, `examples/resnet_tiny` | `bunsen-tool speech transcribe` | `bunsen-tool speech transcribe`, as the VAD gate | `bunsen-tool speech transcribe` | `bunsen-tool speech transcribe` | none | `bunsen-tool language chat` | `bunsen-tool language chat` | none | `bunsen-tool language chat`, `bunsen-tool language generate` | `bunsen-tool speech transcribe` | `examples/train-chat` | none | none | none |
//!
//! The ten image kits share every row but the config with `ResNet`'s column:
//! each is a `timm` image kit, its hook the generic
//! [`ImageConstructConfig`](images::support::pretrained::ImageConstructConfig), its
//! construct an `ImageModelConstruct`. `ModernBERT` has a model, its configs
//! and an interop, and no table of its own: Laya's checkpoints carry it.
//! `NanoChat` is Stacked, and adds a table of the corpus it trains on, a
//! [`data::datasets`](crate::data::datasets) shard set (`examples/train-chat`).
//!
//! Three seams are shared across kits:
//! [`data::builds`](crate::data::builds) for loading,
//! [`support::tokens::Detokenizer`] for turning ids into text, and
//! [`support::decoding::TokenSearch`] for choosing them.
//!
//! # Design Rules
//!
//! Also binding here: the config lifecycle
//! ([`burner::module`'s Design Rules](crate::burner::module#design-rules)) and
//! the crate root's [names and layers](crate#design-rules).
//! [Anatomy of a kit](#anatomy-of-a-kit) is the reference for each piece
//! named below.
//!
//! - **A kit that loads weights has the named pieces:** its configs, in one of
//!   the two shapes; `{KIT}_KIT`; a `contract.yml` beside its providers
//!   (`{KIT}_CATALOG_CONTRACT`); `default_{kit}_providers()`; a
//!   `{Kit}ConstructConfig` hook that builds a `{Kit}Construct`; and
//!   `default_{kit}_factory()`. A kit that reads several upstream layouts into
//!   one contract has a loader per layout, each named for its layout
//!   (`LlamaConstructConfig`, `LLAMA_CATALOG_CONTRACT`,
//!   `default_llama_factory()`), and shares the rest: the tag, the
//!   `contract.yml`, the config and the construct. There is no registry. A name
//!   to a model is one call, and the catalog builder and tools find every kit
//!   the same way ([`images::classification::resnet::pretrained`],
//!   [`language::generation::attention_lm::pretrained`]).
//! - **A kit's tag (`{KIT}_KIT`) is snake case**: `swin_v1`, `hybrid_lm`,
//!   `yolo_det`. Its rows, factory, errors and converted copies carry it.
//!   Catalog names (namespaces, layer files, contracts) keep their own
//!   kebab-case spelling (`qwen3-asr` for `qwen3_asr`).
//! - **A family's type names follow its paper's casing**: `ViT`, `DeiT`,
//!   `BEiT`, `CaiT`, `XCiT`
//!   ([`BEiTContractConfig`](images::classification::beit::BEiTContractConfig)).
//!   An upstream class's own casing (timm's `Beit`) appears only as that
//!   library's, in docs. Modules, functions and tags stay snake case (`beit`,
//!   `load_beit`), and constants upper case (`BEIT_KIT`).
//! - **Kits group by domain, then by task where a domain's kits serve different
//!   tasks**: `speech::{asr, diarization, tts, vad}`. A task's
//!   model-independent parts sit beside its models ([`speech::asr::driver`]); a
//!   family layer that crosses tasks ([`speech::support::nemo`]) and the
//!   domain's `testing` sit beside the tasks. [`support`] holds what kits of
//!   more than one domain share, and simulations are [`crate::sims`], not kits.
//!   A kit's module is named for its model, as close to the model's own name as
//!   a Rust identifier allows, even when that repeats its group
//!   ([`speech::asr::qwen3_asr`]); a kit that several model families' layouts
//!   read into, one contract for an architecture line, is named for the line
//!   ([`language::generation::attention_lm`]), and the families stay the
//!   catalog's and the layouts' names. An op that only one kit uses lives in
//!   that kit's `ops`. A kit is found by what it is, and kit-only code stays
//!   out of the shared layers.
//! - **A kit's own tensor code checks its shapes with
//!   [`contracts`](crate::contracts)**, as
//!   [`blocks`](crate::blocks#design-rules) does, and keeps them when it moves
//!   into a shared block: the crate root's [contracts
//!   rule](crate#design-rules).
//! - **A loaded model is immutable.** Decode and stream state is a context or a
//!   cache that the caller creates and passes back in
//!   ([`WhisperStreamContext`](speech::asr::whisper::driver::WhisperStreamContext)),
//!   so one loaded model serves several streams at once.
//! - **Everything a kit knows about an external ecosystem lives in an interop
//!   module**: the upstream mirrors, their conversions to the kit's configs,
//!   the rekeys and the loaders. What several kits share about an ecosystem
//!   sits at the lowest level that covers them, ecosystem first and then its
//!   use: `support::{ecosystem}::interop` for any kit
//!   ([`support::transformers::interop`]),
//!   `{area}::support::{ecosystem}::interop` for one area's
//!   ([`speech::support::nemo::interop`], beside the front end its models
//!   share, [`speech::support::nemo::front_end`]); what no ecosystem owns is
//!   [`support::interop`]. A kit's own mapping of its model onto one is
//!   `{kit}::interop::{ecosystem}`
//!   ([`speech::tts::qwen3_tts::interop::qwen_tts`]). An ecosystem is named for
//!   the schema's owner (`transformers`, `nemo`, `torch`, `qwen_tts`,
//!   `phonon`), never the organization, and a module's path names the source,
//!   so its maps and loaders need no prefix. A kit's model modules hold only
//!   bunsen types and carry no `store` gate; its `pretrained` resolves files
//!   and the catalog's facts and calls its interop. A second source or an
//!   export direction then adds a module, not files under every component.
//!   Every kit is on this layout, and `cargo run -p source-checks -- interop`
//!   holds it: any mirror, rekey, loader or `store` gate outside one fails.
//! - **A mirror is named `*Mirror`, and names every field exactly as the
//!   upstream schema does**, renaming only what Rust cannot spell (`_target_`);
//!   bunsen's vocabulary starts in the config the mirror converts to. Each
//!   field then greps straight to the upstream source
//!   ([`NemoTransformerEncoderMirror`](speech::support::nemo::interop::NemoTransformerEncoderMirror)'
//!   s `pre_ln`). A generic parsed document
//!   ([`TransformersConfigJson`](support::transformers::interop::TransformersConfigJson))
//!   is not a mirror.
//! - **A conversion lives on the upstream side.** When it reads one mirror,
//!   it is a method on that mirror, named for its target
//!   ([`codec_decoder_config`](speech::tts::qwen3_tts::interop::qwen_tts::Qwen3TtsCodecDecoderMirror::codec_decoder_config));
//!   otherwise (several sources, or a parsed document) a free function in the
//!   interop module, named the same way. It is never a method on the bunsen
//!   config nor a `From` / `TryFrom` impl, and it takes the parsed form, never
//!   raw text. The bunsen config then knows nothing about the upstream.
//! - **An upstream flag whose values bunsen's blocks all build is a config
//!   field**, at the default the config documents, and each layout's conversion
//!   states the value its checkpoints use (Olmicro's `use_attention_gate` is
//!   [`attn_output_gate`](language::generation::hybrid_lm::HybridLmContractConfig::attn_output_gate),
//!   whose default is Qwen3.5's gate, the line's base, and which
//!   [`olmicro_config`](language::generation::hybrid_lm::interop::transformers::olmicro_config)
//!   sets from the file). A flag whose other value they do not build has no
//!   field: the conversion checks it and refuses another value as
//!   [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported), naming
//!   the field and the value (`OLMoE`'s `clip_qkv`). A config then states every
//!   model its blocks can build, and a conversion never drops what it cannot.
//! - **A kit's interop entry points follow one ladder of names**:
//!   `{target}_config` (a conversion), `{target}_config_from_str` and
//!   `{target}_config_from_path` (for a config a caller starts from),
//!   `load_{target}_tensors` (a rekey and a load) and `load_{target}(loaded,
//!   &config, device, policy)` (a loaded component; a self-describing
//!   container, a `.nemo`, reads its own config). The kit's own root config's
//!   target is the kit's name (`parakeet_tdt_config`,
//!   `load_parakeet_tdt_tensors`). A reader of one kit can then find every
//!   other's. A `transformers` language model kit's loader rungs are its
//!   construct config's
//!   [`TransformersLmKit`](support::pretrained::TransformersLmKit), one load
//!   for every kit over the kit's rekey; its interop holds the config and the
//!   names.
//! - **An interop module is ungated; its loaders sit in a `store`-gated
//!   child**, so a build without `store` still reads a `config.json` into a
//!   bunsen config. A kit's toy tests load through its interop's rungs, so a
//!   toy catches a broken rekey or config read. Its files are `mirror.rs` (the
//!   mirrors), `config.rs` (the conversions and the ladder's `_from_str` /
//!   `_from_path`), `rekey.rs` (the names), `weights.rs` (the loaders) and
//!   `tests.rs`; its `mod.rs` holds the docs, the `mod`s and the `pub use`s.
//! - **A kit's tests read no fetched asset.** They run toy fixtures and
//!   committed recordings, and a validation crate holds the kit's checkpoints
//!   to their upstream reference, on an accelerator in a half dtype as well as
//!   in f32. A plain build never reaches the network, and mixed-dtype faults
//!   show only in half precision.
//! - **A driver drops or rewrites user input only when told to.** By default,
//!   input the model cannot use is an error that names the opt-in, and when
//!   input is dropped, the result says so. A silent strip hides the failure
//!   from the user.
//!
//! # Stability
//!
//! Kits are added incrementally and their surfaces may evolve faster
//! than the rest of the crate while their respective domains are being
//! filled in. Pin a specific `bunsen` version when you need a stable
//! API.

pub mod images;
pub mod language;
#[cfg(feature = "speech")]
pub mod speech;
pub mod support;
