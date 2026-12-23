# The Bunsen Modelopedia

The kits' architectures have a book of their own:
**[The Bunsen Modelopedia](../modelopedia/index.html)**. It reads every model family bunsen builds, from ResNet and ViT
to Llama, Gemma, Qwen3.5, Whisper, ZONOS3, YOLO and Depth Anything, as one modular algebra: five generic models, the
sockets each family fills, and the combinators that fill them, each with its theory and diagrams.

- **I · Conv nets**: the residual unit, conv blocks, norms, spatial mixers and channel attention; ResNet through
  RegNet.
- **II · Vision transformers**: patches, attention, the residual sublayer, windows, cross-covariance attention,
  class attention and pools; ViT, DeiT, CLIP, SigLIP, DINOv2, BEiT, CaiT, XCiT and Swin.
- **III · Language models**: rotary positions and their scaling, masks and windows, logit control, cross-attention
  and gated residuals, mixtures of experts, the gated DeltaNet; Llama, Llama 3.2 Vision, nanochat, Qwen3, Gemma,
  Qwen3.5, Olmicro, OLMoE, ModernBERT and Laya.
- **IV · Speech**: front ends, audio encoders, bridges, transducers and codecs; Whisper, Qwen3-ASR, Voxtral
  Realtime, Parakeet TDT, Qwen3-TTS, ZONOS3, and VoxCPM with Caramel-2.
- **V · Dense prediction**: backbone taps, reassemble, pyramid fusion, heads and named sets of maps; the map algebra
  of steps, residuals and cross-stage aggregations; box decoding, suppression and one-to-one heads; instance masks from
  prototypes and class maps; relative and metric depth, and their scale and shift; attention across a clip's frames,
  its windows and a streaming cache; YOLOv8, YOLO11 and YOLO26 as one policy of generation and scale; DPT and the
  Depth Anything line, V1 to Video Depth Anything, as one policy of size, output and frames.

It documents architecture, not APIs: for those, see [Kits](kits.md) and the API docs. It is HTML rather than
chapters of this book, built from `book/modelopedia/` by an mdBook preprocessor on every book build.
