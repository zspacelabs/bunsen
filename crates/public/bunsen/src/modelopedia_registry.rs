//! The Bunsen Modelopedia's concept registry, as intra-doc links: `cargo doc`
//! fails on an item a rename left behind.
//!
//! Written from `book/modelopedia/concepts.toml` by `cargo make doc-links`;
//! never by hand.
//!
//! `model_names`:
//! - [`crate::kits::images::classification::pretrained`]
//! - [`crate::kits::support::pretrained`]
//!
//! `conv_net_algebra`:
//! - [`crate::blocks::images::models::conv_net`]
//! - [`crate::blocks::images::models::conv_net::ConvNetModel`]
//! - [`crate::blocks::images::models::conv_net::ConvNetContractConfig`]
//!
//! `convolution`:
//! - [`crate::blocks::conv::ConvBlock2d`]
//! - [`crate::blocks::activation::BunsenActivation`]
//! - [`crate::ops::conv::weight_standardized_conv2d`]
//!
//! `normalization`:
//! - [`crate::blocks::norm::BunsenNormalization`]
//! - [`crate::blocks::norm::EvoNormS0`]
//! - [`crate::ops::conv::weight_standardized_conv2d`]
//!
//! `residual_unit`:
//! - [`crate::blocks::maps::MapResidual2d`]
//! - [`crate::blocks::conv::PreActConv`]
//!
//! `unit_kinds`:
//! - [`crate::blocks::images::models::conv_net::ConvUnitKind`]
//!
//! `shortcut`:
//! - [`crate::blocks::images::models::conv_net::ConvShortcutKind`]
//! - [`crate::blocks::maps::MapShortcutKind`]
//!
//! `channel_attention`:
//! - [`crate::blocks::images::attention::ChannelAttention`]
//! - [`crate::blocks::images::attention::SqueezeExcite`]
//! - [`crate::blocks::images::attention::Eca`]
//! - [`crate::blocks::images::models::conv_net::ConvAttentionPlace`]
//!
//! `scale_split`:
//! - [`crate::blocks::images::mixers::Res2Conv`]
//!
//! `split_attention`:
//! - [`crate::blocks::images::mixers::SplitAttn`]
//!
//! `selective_kernel`:
//! - [`crate::blocks::images::mixers::SelectiveKernel`]
//!
//! `stems_and_downsampling`:
//! - [`crate::blocks::images::models::conv_net::ConvStemContractConfig`]
//! - [`crate::blocks::images::models::conv_net::ConvAaKind`]
//! - [`crate::blocks::images::anti_alias::BlurPool2d`]
//!
//! `structured_dropout`:
//! - [`crate::blocks::images::drop`]
//! - [`crate::blocks::images::drop::drop_path::DropPath`]
//! - [`crate::blocks::images::drop::drop_block::DropBlock2d`]
//!
//! `classifier_head`:
//! - [`crate::blocks::images::models::classifier_head::ClassifierHead`]
//! - [`crate::blocks::images::models::conv_net::GlobalPool2d`]
//! - [`crate::blocks::images::models::conv_net::ConvFinalKind`]
//!
//! `resnet`:
//! - [`crate::kits::images::classification::resnet`]
//! - [`crate::kits::images::classification::resnet::ResNetContractConfig`]
//!
//! `resnext`:
//! - [`crate::kits::images::classification::resnet`]
//!
//! `resnetv2`:
//! - [`crate::kits::images::classification::resnetv2`]
//! - [`crate::kits::images::classification::resnetv2::ResNetV2ContractConfig`]
//!
//! `res2net`:
//! - [`crate::kits::images::classification::res2net`]
//!
//! `sknet`:
//! - [`crate::kits::images::classification::sknet`]
//!
//! `resnest`:
//! - [`crate::kits::images::classification::resnest`]
//!
//! `regnet`:
//! - [`crate::kits::images::classification::regnet`]
//! - [`crate::kits::images::classification::regnet::RegNetContractConfig`]
//!
//! `vision_transformer_algebra`:
//! - [`crate::blocks::transformers::models::vision_encoder`]
//! - [`crate::blocks::transformers::models::vision_encoder::VisionEncoderModel`]
//! - [`crate::blocks::transformers::models::staged_vision_encoder`]
//! - [`crate::blocks::transformers::decoders::causal::CausalDecoderBlock`]
//!
//! `patch_embedding`:
//! - [`crate::blocks::images::patching`]
//! - [`crate::blocks::images::patching::patch_embed::PatchEmbed`]
//! - [`crate::blocks::images::patching::conv_patch_embed::ConvPatchEmbed`]
//! - [`crate::blocks::images::patching::prefix_tokens::PrefixTokens`]
//! - [`crate::blocks::images::patching::fourier_position::FourierPositionEncoding`]
//!
//! `self_attention`:
//! - [`crate::blocks::transformers::attention::csa::CausalSelfAttention`]
//! - [`crate::blocks::transformers::attention::position_bias::RelativePositionBias`]
//! - [`crate::blocks::transformers::attention::talking_heads::TalkingHeads`]
//!
//! `mlp`:
//! - [`crate::blocks::transformers::mlp::TransformerFeedForward`]
//! - [`crate::blocks::mlp::BunsenMlp`]
//! - [`crate::blocks::mlp::BunsenGatedMlp`]
//!
//! `residual_sublayer`:
//! - [`crate::blocks::transformers::sublayer::ResidualSublayer`]
//! - [`crate::blocks::transformers::sublayer::NormPlacement`]
//! - [`crate::blocks::images::drop::drop_path::DropPath`]
//!
//! `window_attention`:
//! - [`crate::blocks::transformers::attention::window::WindowAttention`]
//! - [`crate::blocks::transformers::attention::position_bias::ContinuousPositionBias`]
//!
//! `cross_covariance_attention`:
//! - [`crate::blocks::transformers::encoders::cross_covariance::CrossCovarianceStack`]
//! - [`crate::blocks::transformers::attention::cross_covariance::CrossCovarianceAttention`]
//! - [`crate::blocks::transformers::encoders::cross_covariance::LocalPatchInteraction`]
//!
//! `class_attention`:
//! - [`crate::blocks::transformers::models::vision_encoder::ClassAttentionTail`]
//! - [`crate::blocks::transformers::models::vision_encoder::ClassAttentionBlock`]
//! - [`crate::blocks::transformers::attention::class_attention::ClassAttention`]
//!
//! `patch_merging`:
//! - [`crate::blocks::images::patching::patch_merge::PatchMerge`]
//! - [`crate::blocks::transformers::models::staged_vision_encoder::VisionStage`]
//!
//! `token_pooling`:
//! - [`crate::blocks::transformers::models::vision_encoder::TokenPool`]
//! - [`crate::blocks::transformers::models::vision_encoder::TokenPoolKind`]
//! - [`crate::blocks::pooling::LatentAttentionPool`]
//!
//! `vit`:
//! - [`crate::kits::images::classification::vit`]
//! - [`crate::kits::images::classification::vit::ViTContractConfig`]
//!
//! `deit`:
//! - [`crate::kits::images::classification::deit`]
//!
//! `clip`:
//! - [`crate::kits::images::classification::vit`]
//!
//! `dinov2`:
//! - [`crate::kits::images::classification::vit`]
//!
//! `beit`:
//! - [`crate::kits::images::classification::beit`]
//!
//! `cait`:
//! - [`crate::kits::images::classification::cait`]
//!
//! `xcit`:
//! - [`crate::kits::images::classification::xcit`]
//!
//! `swin`:
//! - [`crate::kits::images::classification::swin`]
//! - [`crate::kits::images::classification::swin::v1`]
//! - [`crate::kits::images::classification::swin::v2`]
//!
//! `language_model_algebra`:
//! - [`crate::blocks::transformers::models::language_decoder`]
//! - [`crate::blocks::transformers::models::language_decoder::LmDecoderModel`]
//! - [`crate::blocks::transformers::decoders::stack::DecoderStack`]
//! - [`crate::blocks::transformers::decoders::causal::CausalDecoderBlock`]
//!
//! `embedding_and_head`:
//! - [`crate::blocks::transformers::embedding::TokenEmbedding`]
//! - [`crate::blocks::transformers::head::LmHead`]
//!
//! `causal_self_attention`:
//! - [`crate::blocks::transformers::attention::csa::CausalSelfAttention`]
//! - [`crate::blocks::transformers::attention::csa::AttentionOutputGate`]
//! - [`crate::blocks::transformers::attention::cross_attention::CrossAttention`]
//!
//! `rotary_positions`:
//! - [`crate::blocks::transformers::embedding::RotaryEmbedding`]
//! - [`crate::blocks::transformers::embedding::RopeScaling`]
//! - [`crate::blocks::transformers::embedding::RotarySet`]
//!
//! `attention_masks`:
//! - [`crate::blocks::transformers::attention::csa::AttentionMask`]
//! - [`crate::blocks::transformers::decoders::stack::PatternedStackConfig`]
//!
//! `logit_control`:
//! - [`crate::blocks::transformers::attention::csa::QkNormPlacement`]
//! - [`crate::ops::transformers::attention::ScaledDotProductAttentionOptions`]
//! - [`crate::blocks::transformers::head::LmHead`]
//!
//! `feed_forward`:
//! - [`crate::blocks::transformers::mlp::TransformerFeedForward`]
//! - [`crate::blocks::mlp::BunsenGatedMlp`]
//! - [`crate::blocks::mlp::BunsenMlp`]
//!
//! `sparse_moe`:
//! - [`crate::blocks::transformers::moe::sparse::SparseMoe`]
//! - [`crate::blocks::transformers::moe::experts::ExpertStack`]
//! - [`crate::blocks::transformers::moe::router::TopKRouter`]
//! - [`crate::ops::transformers::moe::PackedExperts`]
//!
//! `sublayer_norms`:
//! - [`crate::blocks::transformers::sublayer::ResidualSublayer`]
//! - [`crate::blocks::transformers::sublayer::NormPlacement`]
//! - [`crate::blocks::norm::BunsenNormalization`]
//!
//! `gated_deltanet`:
//! - [`crate::blocks::transformers::mixers::GatedDeltaNet`]
//! - [`crate::ops::transformers::linear_attention::GatedDeltaRule`]
//! - [`crate::ops::transformers::linear_attention::DeltaNetState`]
//!
//! `residual_stream_extras`:
//! - [`crate::blocks::transformers::decoders::stack::DecoderStackResidualMix`]
//! - [`crate::blocks::transformers::decoders::stack::DecoderStackSides`]
//! - [`crate::blocks::transformers::attention::csa::AttentionSides`]
//! - [`crate::kits::language::generation::nanochat::NanoChatGpt`]
//!
//! `decoding_state`:
//! - [`crate::ops::transformers::attention::KVCache`]
//! - [`crate::blocks::transformers::decoders::stack::DecoderStackCache`]
//! - [`crate::ops::transformers::linear_attention::DeltaNetCache`]
//! - [`crate::kits::support::decoding`]
//!
//! `llama`:
//! - [`crate::kits::language::generation::attention_lm`]
//! - [`crate::kits::language::generation::attention_lm::AttentionLmContractConfig`]
//! - [`crate::kits::language::generation::attention_lm::interop::transformers::llama_config`]
//!
//! `mllama`:
//! - [`crate::kits::language::generation::mllama`]
//! - [`crate::kits::language::generation::mllama::blocks::Mllama`]
//!
//! `nanochat`:
//! - [`crate::kits::language::generation::nanochat`]
//! - [`crate::kits::language::generation::nanochat::NanoChatGpt`]
//!
//! `qwen3`:
//! - [`crate::kits::language::generation::attention_lm`]
//! - [`crate::kits::language::generation::attention_lm::AttentionLmContractConfig`]
//! - [`crate::kits::language::generation::attention_lm::interop::transformers::qwen3_config`]
//!
//! `gemma`:
//! - [`crate::kits::language::generation::gemma`]
//! - [`crate::kits::language::generation::gemma::GemmaContractConfig`]
//!
//! `qwen3_5`:
//! - [`crate::kits::language::generation::hybrid_lm`]
//! - [`crate::kits::language::generation::hybrid_lm::HybridLmContractConfig`]
//! - [`crate::kits::language::generation::hybrid_lm::interop::transformers::qwen3_5_config`]
//!
//! `olmicro`:
//! - [`crate::kits::language::generation::hybrid_lm`]
//! - [`crate::kits::language::generation::hybrid_lm::HybridLmContractConfig`]
//! - [`crate::kits::language::generation::hybrid_lm::interop::transformers::olmicro_config`]
//!
//! `olmoe`:
//! - [`crate::kits::language::generation::attention_lm`]
//! - [`crate::kits::language::generation::attention_lm::AttentionLmContractConfig`]
//! - [`crate::kits::language::generation::attention_lm::interop::transformers::olmoe_config`]
//!
//! `modernbert`:
//! - [`crate::kits::language::encoders::modernbert`]
//! - [`crate::kits::language::encoders::modernbert::ModernBertModel`]
//!
//! `laya`:
//! - [`crate::kits::language::decision::laya`]
//! - [`crate::kits::language::decision::laya::LayaModel`]
//!
//! `speech_algebra`:
//! - [`crate::kits::speech`]
//! - [`crate::blocks::transformers::decoders::stack::DecoderStack`]
//! - [`crate::blocks::transformers::decoders::causal::CausalDecoderBlock`]
//!
//! `log_mel_front_end`:
//! - [`crate::kits::speech::support::log_mel`]
//! - [`crate::kits::speech::support::nemo::front_end::NemoMelFrontEnd`]
//! - [`crate::kits::speech::support::LevelStatistic`]
//! - [`crate::ops::signal::kernels::mel`]
//!
//! `audio_stem`:
//! - [`crate::blocks::signals::EncoderSubsampling`]
//! - [`crate::blocks::signals::DwStridingSubsampling`]
//! - [`crate::blocks::signals::FeatureStacking`]
//!
//! `audio_encoder`:
//! - [`crate::blocks::transformers::encoders::SubsampledEncoder`]
//! - [`crate::blocks::transformers::encoders::EncoderTransformer`]
//! - [`crate::blocks::transformers::decoders::stack::DecoderStack`]
//! - [`crate::blocks::transformers::attention::csa::AttentionMask`]
//!
//! `conformer`:
//! - [`crate::blocks::transformers::encoders::conformer`]
//! - [`crate::blocks::transformers::encoders::conformer::ConformerBlock`]
//! - [`crate::blocks::transformers::encoders::conformer::ConformerConvolution`]
//! - [`crate::blocks::transformers::attention::rel_pos::RelPosSelfAttention`]
//!
//! `audio_bridge`:
//! - [`crate::blocks::transformers::decoders::cross::CrossDecoderBlock`]
//! - [`crate::blocks::transformers::conditioning::AdaptiveScale`]
//! - [`crate::kits::speech::asr::voxtral::blocks::VoxtralProjector`]
//! - [`crate::kits::speech::asr::parakeet::blocks::TdtJoint`]
//!
//! `transducer`:
//! - [`crate::kits::speech::asr::parakeet::blocks::TdtJoint`]
//! - [`crate::kits::speech::asr::parakeet::blocks::TdtPredictionNetwork`]
//! - [`crate::kits::speech::asr::parakeet::TdtGreedyDecoderConfig`]
//!
//! `neural_codec`:
//! - [`crate::blocks::quantization::ResidualVectorQuantizer`]
//! - [`crate::blocks::quantization::SplitResidualVectorQuantizer`]
//! - [`crate::blocks::signals::DacDecoder`]
//! - [`crate::kits::speech::tts::qwen3_tts::blocks::Qwen3TtsCodecDecoder`]
//! - [`crate::kits::speech::tts::zonos3::blocks::Zonos3Codec`]
//! - [`crate::ops::signal::InverseStft`]
//!
//! `code_language_models`:
//! - [`crate::blocks::transformers::decoders::depth::DepthDecoder`]
//! - [`crate::kits::speech::tts::zonos3::prompt::shear`]
//! - [`crate::kits::support::decoding::CodeSampler`]
//!
//! `residual_routes`:
//! - [`crate::blocks::transformers::decoders::attn_res::AttnResRoutes`]
//! - [`crate::ops::transformers::attn_res::attn_res_route`]
//! - [`crate::blocks::transformers::moe::sparse::SparseMoe`]
//! - [`crate::blocks::transformers::moe::router::ChoiceBias`]
//!
//! `speech_streaming`:
//! - [`crate::kits::speech::asr::driver::AsrStreamDriver`]
//! - [`crate::kits::speech::asr::driver::EmissionPolicy`]
//! - [`crate::kits::speech::support::StreamingFeatures`]
//!
//! `whisper`:
//! - [`crate::kits::speech::asr::whisper`]
//! - [`crate::kits::speech::asr::whisper::Whisper`]
//!
//! `qwen3_asr`:
//! - [`crate::kits::speech::asr::qwen3_asr`]
//! - [`crate::kits::speech::asr::qwen3_asr::Qwen3Asr`]
//!
//! `voxtral_realtime`:
//! - [`crate::kits::speech::asr::voxtral`]
//! - [`crate::kits::speech::asr::voxtral::VoxtralRealtime`]
//!
//! `parakeet`:
//! - [`crate::kits::speech::asr::parakeet`]
//! - [`crate::kits::speech::asr::parakeet::ParakeetTdt`]
//!
//! `qwen3_tts`:
//! - [`crate::kits::speech::tts::qwen3_tts`]
//! - [`crate::kits::speech::tts::qwen3_tts::blocks::Qwen3TtsModel`]
//!
//! `zonos3`:
//! - [`crate::kits::speech::tts::zonos3`]
//! - [`crate::kits::speech::tts::zonos3::blocks::Zonos3Lm`]
//! - [`crate::kits::speech::tts::zonos3::blocks::Zonos3SpeakerEncoder`]
//!
//! `voxcpm`:
//! - [`crate::kits::speech::tts::voxcpm`]
//! - [`crate::kits::speech::tts::voxcpm::blocks::VoxCpmModel`]
//! - [`crate::kits::speech::tts::voxcpm::blocks::VoxCpmBackbone`]
//! - [`crate::kits::speech::tts::voxcpm::blocks::VoxCpmLocalEncoder`]
//! - [`crate::kits::speech::tts::voxcpm::blocks::VoxCpmLocalDit`]
//! - [`crate::ops::flow`]
//!
//! `dense_prediction_algebra`:
//! - [`crate::blocks::images::models::dense_prediction`]
//! - [`crate::blocks::images::models::dense_prediction::DensePredictionModel`]
//!
//! `map_algebra`:
//! - [`crate::blocks::maps`]
//! - [`crate::blocks::maps::MapSeq2d`]
//! - [`crate::blocks::maps::MapAggregate2d`]
//!
//! `pyramid_fusion`:
//! - [`crate::blocks::images::pyramid`]
//! - [`crate::blocks::images::pyramid::PyramidFusion`]
//! - [`crate::blocks::images::pyramid::PyramidReassemble`]
//!
//! `dense_heads`:
//! - [`crate::blocks::images::heads`]
//! - [`crate::blocks::images::heads::PyramidTowerHead`]
//! - [`crate::blocks::images::heads::PyramidMapHead`]
//! - [`crate::ops::images::boxes`]
//!
//! `mask_prototypes`:
//! - [`crate::ops::images::masks`]
//! - [`crate::kits::images::detection::driver::InstanceMask`]
//!
//! `class_maps`:
//! - [`crate::ops::images::class_maps`]
//! - [`crate::ops::images::source_maps`]
//! - [`crate::kits::images::segmentation::driver::ClassMap`]
//!
//! `depth_outputs`:
//! - [`crate::kits::images::depth::driver`]
//! - [`crate::kits::images::depth::driver::video`]
//! - [`crate::blocks::maps::MapExpAffine2d`]
//! - [`crate::blocks::maps::MapScale2d`]
//!
//! `frame_attention`:
//! - [`crate::blocks::images::attention::FrameSelfAttention`]
//! - [`crate::blocks::images::attention::FrameSelfAttentionCache`]
//! - [`crate::blocks::maps::FrameAttentionRun`]
//! - [`crate::blocks::images::models::dense_prediction::DenseFrameCache`]
//! - [`crate::kits::images::depth::driver::video::VideoDepthStreamCaches`]
//!
//! `yolo`:
//! - [`crate::kits::images::support::yolo`]
//! - [`crate::kits::images::detection::yolo`]
//! - [`crate::kits::images::segmentation::yolo`]
//! - [`crate::kits::images::depth::yolo`]
//!
//! `depth_anything`:
//! - [`crate::kits::images::depth::depth_anything`]
//! - [`crate::kits::images::depth::depth_anything::DepthAnythingContractConfig`]
//! - [`crate::kits::images::depth::depth_anything::DepthAnythingTemporalConfig`]
//! - [`crate::kits::images::depth::depth_anything::DepthAnythingOutput`]
