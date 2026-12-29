# bunsen-tool

[bunsen](https://crates.io/crates/bunsen)'s models on the command line: speech to text and who spoke when, text to
speech, chat, and typed decisions, each loading its models by name from bunsen's catalog.

This README is a tour. Every command and flag documents itself: `bunsen-tool --help`, `bunsen-tool <command> --help`,
and `-h` for the short form.

## Install

```sh
cargo install bunsen-tool --features wgpu     # or vulkan, metal, cuda; the CPU is always there
bunsen-tool speech transcribe run recording.wav
```

Builds by what they run:

| Build | Runs |
|-------|------|
| default features | every command; `video depth run` reads its frames from image files, and `video depth live` is refused |
| `--features video` | adds a video file as `video depth run`'s input and `video depth live`, a camera's depth in a preview window, through the `ffmpeg` on the `PATH` |
| `--no-default-features --features speech` | `speech` without audio devices (no microphone or speaker) and without the `webhook` and `mqtt` publish targets |
| `--no-default-features` | the tool without `speech` |
| `--features wgpu`, `vulkan`, `metal` or `cuda` | adds that backend's devices; the CPU is always there |

On Linux, the microphone and speaker commands link ALSA (`libasound2-dev`); the preview window loads `libX11` at run
time, so building it needs no system package. `bunsen-tool devices` lists the backends a build has, and what each
device does with each float dtype; `bunsen-tool devices --audio`, the microphones and speakers that `--input-device`
and `--output-device` name.

## Errors and exit codes

A failure prints a brief report to stderr: what failed, what the command was doing, the causes, and any advice as
`help:` lines, "did you mean" among them:

```text
error[Absent/User]: no ASR preset "multy"; there are: en, default, multi, translate-en
help: did you mean `multi`?
```

A bug prints the full report, with the source location of each error and frame; so does any failure under `-v`, given
before the command (`bunsen-tool -v cache list`) or as a command's own (where it also raises the log levels). The exit
code says what kind of failure it was, sysexits-style:

| Code | Failure |
|------|---------|
| 64 | a flag's value breaks a rule |
| 65 | data is malformed or does not match what was expected |
| 66 | a name, file or URL is not there |
| 69 | a valid request this build or model does not do |
| 70 | a bug |
| 71 | the host failed |
| 75 | a temporary failure: the network, a server; a retry may succeed |
| 78 | a setting refuses the request (downloads off, an offline cache) |

A bad command line itself (an unknown flag, a value clap rejects) exits 2, as clap does.

## Models

[The Bunsen Modelopedia](https://zspacelabs.ai/bunsen/book/modelopedia/index.html) reads the architecture of
every model family here as one modular algebra: the generic models, the sockets each family fills, and the
combinators that fill them.

`bunsen-tool summary` lists every model this binary runs, by command, contract and publisher, with its size, dtypes,
presets (the default starred) and aliases; each command's `list` adds licences and what is cached. As it prints them
(`cargo make cards` rebuilds this card):

<details>
<summary>Click to expand the pretrained catalog summary.</summary>

<!-- card: bunsen-tool summary -->

```text
# bunsen-tool images classify ...
# Image Classification

# contract: resnet-classifier
# A ResNet image classifier: a PyTorch state dict in the geometry its build
# states, or a timm hub repo's safetensors and `config.json`.
# publisher: torchvision - TorchVision, PyTorch's computer vision library.

* torchvision/resnet18: [47.6 MB f32]
  TorchVision ResNet-18.

* torchvision/resnet34: [88.1 MB f32]
  TorchVision ResNet-34.

* torchvision/resnet50: [103.3 MB f32]
  TorchVision ResNet-50.

* torchvision/resnet101: [179.5 MB f32]
  TorchVision ResNet-101.

* torchvision/resnet152: [242.4 MB f32]
  TorchVision ResNet-152.

# publisher: timm - pytorch-image-models (timm), Ross Wightman's.

* timm/resnet18.a1_in1k: [47.6 MB]
  - resnet18_a1
  timm's `resnet18`, its `a1_in1k` weights.

* timm/resnet18.a2_in1k: [47.6 MB]
  - resnet18_a2
  timm's `resnet18`, its `a2_in1k` weights.

* timm/resnet18.a3_in1k: [47.6 MB]
  - resnet18_a3
  timm's `resnet18`, its `a3_in1k` weights.

* timm/resnet18.fb_ssl_yfcc100m_ft_in1k: [47.6 MB]
  timm's `resnet18`, its `fb_ssl_yfcc100m_ft_in1k` weights.

* timm/resnet18.fb_swsl_ig1b_ft_in1k: [47.6 MB]
  timm's `resnet18`, its `fb_swsl_ig1b_ft_in1k` weights.

* timm/resnet18.gluon_in1k: [47.6 MB]
  timm's `resnet18`, its `gluon_in1k` weights.

* timm/resnet26.bt_in1k: [64.9 MB]
  - resnet26
  timm's `resnet26`, its `bt_in1k` weights.

* timm/resnet34.a1_in1k: [88.0 MB]
  - resnet34_a1
  timm's `resnet34`, its `a1_in1k` weights.

* timm/resnet34.a2_in1k: [88.0 MB]
  - resnet34_a2
  timm's `resnet34`, its `a2_in1k` weights.

* timm/resnet34.a3_in1k: [88.0 MB]
  - resnet34_a3
  timm's `resnet34`, its `a3_in1k` weights.

* timm/resnet34.bt_in1k: [88.0 MB]
  - resnet34
  timm's `resnet34`, its `bt_in1k` weights.

* timm/resnet34.gluon_in1k: [88.0 MB]
  timm's `resnet34`, its `gluon_in1k` weights.

* timm/resnet34.ra4_e3600_r224_in1k: [88.0 MB]
  timm's `resnet34`, its `ra4_e3600_r224_in1k` weights.

* timm/resnet50.a1_in1k: [103.2 MB]
  timm's `resnet50`, its `a1_in1k` weights.

* timm/resnet50.a1h_in1k: [103.2 MB]
  timm's `resnet50`, its `a1h_in1k` weights.

* timm/resnet50.a2_in1k: [103.2 MB]
  timm's `resnet50`, its `a2_in1k` weights.

* timm/resnet50.a3_in1k: [103.2 MB]
  timm's `resnet50`, its `a3_in1k` weights.

* timm/resnet50.am_in1k: [103.2 MB]
  timm's `resnet50`, its `am_in1k` weights.

* timm/resnet50.b1k_in1k: [103.2 MB]
  timm's `resnet50`, its `b1k_in1k` weights.

* timm/resnet50.b2k_in1k: [103.2 MB]
  timm's `resnet50`, its `b2k_in1k` weights.

* timm/resnet50.bt_in1k: [103.2 MB]
  timm's `resnet50`, its `bt_in1k` weights.

* timm/resnet50.c1_in1k: [103.2 MB]
  timm's `resnet50`, its `c1_in1k` weights.

* timm/resnet50.c2_in1k: [103.2 MB]
  timm's `resnet50`, its `c2_in1k` weights.

* timm/resnet50.d_in1k: [103.2 MB]
  timm's `resnet50`, its `d_in1k` weights.

* timm/resnet50.fb_ssl_yfcc100m_ft_in1k: [103.2 MB]
  timm's `resnet50`, its `fb_ssl_yfcc100m_ft_in1k` weights.

* timm/resnet50.fb_swsl_ig1b_ft_in1k: [103.2 MB]
  timm's `resnet50`, its `fb_swsl_ig1b_ft_in1k` weights.

* timm/resnet50.gluon_in1k: [103.2 MB]
  timm's `resnet50`, its `gluon_in1k` weights.

* timm/resnet50.ra_in1k: [103.2 MB]
  timm's `resnet50`, its `ra_in1k` weights.

* timm/resnet50.ram_in1k: [103.2 MB]
  timm's `resnet50`, its `ram_in1k` weights.

* timm/resnet50.tv2_in1k: [103.2 MB]
  timm's `resnet50`, its `tv2_in1k` weights.

* timm/resnet50_gn.a1h_in1k: [103.0 MB]
  timm's `resnet50_gn`, its `a1h_in1k` weights.

* timm/resnet101.a1_in1k: [179.4 MB]
  - resnet101_a1
  timm's `resnet101`, its `a1_in1k` weights.

* timm/resnet101.a1h_in1k: [179.4 MB]
  timm's `resnet101`, its `a1h_in1k` weights.

* timm/resnet101.a2_in1k: [179.4 MB]
  timm's `resnet101`, its `a2_in1k` weights.

* timm/resnet101.a3_in1k: [179.4 MB]
  timm's `resnet101`, its `a3_in1k` weights.

* timm/resnet101.gluon_in1k: [179.4 MB]
  timm's `resnet101`, its `gluon_in1k` weights.

* timm/resnet101.tv2_in1k: [179.4 MB]
  timm's `resnet101`, its `tv2_in1k` weights.

* timm/resnet152.a1_in1k: [242.2 MB]
  timm's `resnet152`, its `a1_in1k` weights.

* timm/resnet152.a1h_in1k: [242.2 MB]
  timm's `resnet152`, its `a1h_in1k` weights.

* timm/resnet152.a2_in1k: [242.2 MB]
  timm's `resnet152`, its `a2_in1k` weights.

* timm/resnet152.a3_in1k: [242.2 MB]
  timm's `resnet152`, its `a3_in1k` weights.

* timm/resnet152.gluon_in1k: [242.2 MB]
  timm's `resnet152`, its `gluon_in1k` weights.

* timm/resnet152.tv2_in1k: [242.2 MB]
  timm's `resnet152`, its `tv2_in1k` weights.

* timm/resnet10t.c3_in1k: [22.5 MB]
  timm's `resnet10t`, its `c3_in1k` weights.

* timm/resnet14t.c3_in1k: [41.2 MB]
  timm's `resnet14t`, its `c3_in1k` weights.

* timm/resnet18d.ra2_in1k: [47.6 MB]
  timm's `resnet18d`, its `ra2_in1k` weights.

* timm/resnet18d.ra4_e3600_r224_in1k: [47.6 MB]
  timm's `resnet18d`, its `ra4_e3600_r224_in1k` weights.

* timm/resnet26d.bt_in1k: [65.0 MB]
  timm's `resnet26d`, its `bt_in1k` weights.

* timm/resnet26t.ra2_in1k: [64.9 MB]
  timm's `resnet26t`, its `ra2_in1k` weights.

* timm/resnet34d.ra2_in1k: [88.1 MB]
  timm's `resnet34d`, its `ra2_in1k` weights.

* timm/resnet50c.gluon_in1k: [103.3 MB]
  timm's `resnet50c`, its `gluon_in1k` weights.

* timm/resnet50d.a1_in1k: [103.3 MB]
  timm's `resnet50d`, its `a1_in1k` weights.

* timm/resnet50d.a2_in1k: [103.3 MB]
  timm's `resnet50d`, its `a2_in1k` weights.

* timm/resnet50d.a3_in1k: [103.3 MB]
  timm's `resnet50d`, its `a3_in1k` weights.

* timm/resnet50d.gluon_in1k: [103.3 MB]
  timm's `resnet50d`, its `gluon_in1k` weights.

* timm/resnet50d.ra2_in1k: [103.3 MB]
  timm's `resnet50d`, its `ra2_in1k` weights.

* timm/resnet50d.ra4_e3600_r224_in1k: [103.3 MB]
  timm's `resnet50d`, its `ra4_e3600_r224_in1k` weights.

* timm/resnet50s.gluon_in1k: [103.7 MB]
  timm's `resnet50s`, its `gluon_in1k` weights.

* timm/resnet101c.gluon_in1k: [179.5 MB]
  timm's `resnet101c`, its `gluon_in1k` weights.

* timm/resnet101d.gluon_in1k: [179.5 MB]
  timm's `resnet101d`, its `gluon_in1k` weights.

* timm/resnet101d.ra2_in1k: [179.5 MB]
  timm's `resnet101d`, its `ra2_in1k` weights.

* timm/resnet101s.gluon_in1k: [179.9 MB]
  timm's `resnet101s`, its `gluon_in1k` weights.

* timm/resnet152c.gluon_in1k: [242.3 MB]
  timm's `resnet152c`, its `gluon_in1k` weights.

* timm/resnet152d.gluon_in1k: [242.3 MB]
  timm's `resnet152d`, its `gluon_in1k` weights.

* timm/resnet152d.ra2_in1k: [242.3 MB]
  timm's `resnet152d`, its `ra2_in1k` weights.

* timm/resnet152s.gluon_in1k: [242.7 MB]
  timm's `resnet152s`, its `gluon_in1k` weights.

* timm/resnet200d.ra2_in1k: [260.3 MB]
  timm's `resnet200d`, its `ra2_in1k` weights.

* timm/resnext50d_32x4d.bt_in1k: [101.2 MB]
  timm's `resnext50d_32x4d`, its `bt_in1k` weights.

* timm/resnext50_32x4d.a1_in1k: [101.2 MB]
  timm's `resnext50_32x4d`, its `a1_in1k` weights.

* timm/resnext50_32x4d.a1h_in1k: [101.2 MB]
  timm's `resnext50_32x4d`, its `a1h_in1k` weights.

* timm/resnext50_32x4d.a2_in1k: [101.2 MB]
  timm's `resnext50_32x4d`, its `a2_in1k` weights.

* timm/resnext50_32x4d.a3_in1k: [101.2 MB]
  timm's `resnext50_32x4d`, its `a3_in1k` weights.

* timm/resnext50_32x4d.fb_ssl_yfcc100m_ft_in1k: [101.2 MB]
  timm's `resnext50_32x4d`, its `fb_ssl_yfcc100m_ft_in1k` weights.

* timm/resnext50_32x4d.fb_swsl_ig1b_ft_in1k: [101.2 MB]
  timm's `resnext50_32x4d`, its `fb_swsl_ig1b_ft_in1k` weights.

* timm/resnext50_32x4d.gluon_in1k: [101.2 MB]
  timm's `resnext50_32x4d`, its `gluon_in1k` weights.

* timm/resnext50_32x4d.ra_in1k: [101.2 MB]
  timm's `resnext50_32x4d`, its `ra_in1k` weights.

* timm/resnext50_32x4d.tv2_in1k: [101.2 MB]
  timm's `resnext50_32x4d`, its `tv2_in1k` weights.

* timm/resnext50_32x4d.tv_in1k: [101.2 MB]
  timm's `resnext50_32x4d`, its `tv_in1k` weights.

* timm/resnext101_32x4d.fb_ssl_yfcc100m_ft_in1k: [178.1 MB]
  timm's `resnext101_32x4d`, its `fb_ssl_yfcc100m_ft_in1k` weights.

* timm/resnext101_32x4d.fb_swsl_ig1b_ft_in1k: [178.1 MB]
  timm's `resnext101_32x4d`, its `fb_swsl_ig1b_ft_in1k` weights.

* timm/resnext101_32x4d.gluon_in1k: [178.1 MB]
  timm's `resnext101_32x4d`, its `gluon_in1k` weights.

* timm/resnext101_32x8d.fb_ssl_yfcc100m_ft_in1k: [356.8 MB]
  timm's `resnext101_32x8d`, its `fb_ssl_yfcc100m_ft_in1k` weights.

* timm/resnext101_32x8d.fb_swsl_ig1b_ft_in1k: [356.8 MB]
  timm's `resnext101_32x8d`, its `fb_swsl_ig1b_ft_in1k` weights.

* timm/resnext101_32x8d.fb_wsl_ig1b_ft_in1k: [356.8 MB]
  timm's `resnext101_32x8d`, its `fb_wsl_ig1b_ft_in1k` weights.

* timm/resnext101_32x8d.tv2_in1k: [356.8 MB]
  timm's `resnext101_32x8d`, its `tv2_in1k` weights.

* timm/resnext101_32x8d.tv_in1k: [356.8 MB]
  timm's `resnext101_32x8d`, its `tv_in1k` weights.

* timm/resnext101_32x16d.fb_ssl_yfcc100m_ft_in1k: [778.2 MB]
  timm's `resnext101_32x16d`, its `fb_ssl_yfcc100m_ft_in1k` weights.

* timm/resnext101_32x16d.fb_swsl_ig1b_ft_in1k: [778.2 MB]
  timm's `resnext101_32x16d`, its `fb_swsl_ig1b_ft_in1k` weights.

* timm/resnext101_32x16d.fb_wsl_ig1b_ft_in1k: [778.2 MB]
  timm's `resnext101_32x16d`, its `fb_wsl_ig1b_ft_in1k` weights.

* timm/resnext101_32x32d.fb_wsl_ig1b_ft_in1k: [1.88 GB]
  timm's `resnext101_32x32d`, its `fb_wsl_ig1b_ft_in1k` weights.

* timm/resnext101_64x4d.c1_in1k: [335.4 MB]
  timm's `resnext101_64x4d`, its `c1_in1k` weights.

* timm/resnext101_64x4d.gluon_in1k: [335.4 MB]
  timm's `resnext101_64x4d`, its `gluon_in1k` weights.

* timm/resnext101_64x4d.tv_in1k: [335.4 MB]
  timm's `resnext101_64x4d`, its `tv_in1k` weights.

* timm/wide_resnet50_2.racm_in1k: [276.6 MB]
  timm's `wide_resnet50_2`, its `racm_in1k` weights.

* timm/wide_resnet50_2.tv2_in1k: [276.6 MB]
  timm's `wide_resnet50_2`, its `tv2_in1k` weights.

* timm/wide_resnet50_2.tv_in1k: [276.6 MB]
  timm's `wide_resnet50_2`, its `tv_in1k` weights.

* timm/wide_resnet101_2.tv2_in1k: [508.9 MB]
  timm's `wide_resnet101_2`, its `tv2_in1k` weights.

* timm/wide_resnet101_2.tv_in1k: [508.9 MB]
  timm's `wide_resnet101_2`, its `tv_in1k` weights.

* timm/ecaresnet26t.ra2_in1k: [64.9 MB]
  timm's `ecaresnet26t`, its `ra2_in1k` weights.

* timm/ecaresnet50d.miil_in1k: [103.3 MB]
  timm's `ecaresnet50d`, its `miil_in1k` weights.

* timm/ecaresnet50t.a1_in1k: [103.3 MB]
  timm's `ecaresnet50t`, its `a1_in1k` weights.

* timm/ecaresnet50t.a2_in1k: [103.3 MB]
  timm's `ecaresnet50t`, its `a2_in1k` weights.

* timm/ecaresnet50t.a3_in1k: [103.3 MB]
  timm's `ecaresnet50t`, its `a3_in1k` weights.

* timm/ecaresnet50t.ra2_in1k: [103.3 MB]
  timm's `ecaresnet50t`, its `ra2_in1k` weights.

* timm/ecaresnetlight.miil_in1k: [121.7 MB]
  timm's `ecaresnetlight`, its `miil_in1k` weights.

* timm/ecaresnet101d.miil_in1k: [179.5 MB]
  timm's `ecaresnet101d`, its `miil_in1k` weights.

* timm/ecaresnet269d.ra2_in1k: [410.3 MB]
  timm's `ecaresnet269d`, its `ra2_in1k` weights.

* timm/seresnet50.a1_in1k: [113.4 MB]
  timm's `seresnet50`, its `a1_in1k` weights.

* timm/seresnet50.a2_in1k: [113.4 MB]
  timm's `seresnet50`, its `a2_in1k` weights.

* timm/seresnet50.a3_in1k: [113.4 MB]
  timm's `seresnet50`, its `a3_in1k` weights.

* timm/seresnet50.ra2_in1k: [113.4 MB]
  timm's `seresnet50`, its `ra2_in1k` weights.

* timm/seresnet152d.ra2_in1k: [268.8 MB]
  timm's `seresnet152d`, its `ra2_in1k` weights.

* timm/seresnext26d_32x4d.bt_in1k: [68.2 MB]
  timm's `seresnext26d_32x4d`, its `bt_in1k` weights.

* timm/seresnext26t_32x4d.bt_in1k: [68.2 MB]
  timm's `seresnext26t_32x4d`, its `bt_in1k` weights.

* timm/seresnext50_32x4d.gluon_in1k: [111.3 MB]
  timm's `seresnext50_32x4d`, its `gluon_in1k` weights.

* timm/seresnext50_32x4d.racm_in1k: [111.3 MB]
  timm's `seresnext50_32x4d`, its `racm_in1k` weights.

* timm/seresnext101_32x4d.gluon_in1k: [197.2 MB]
  timm's `seresnext101_32x4d`, its `gluon_in1k` weights.

* timm/seresnext101_32x8d.ah_in1k: [375.9 MB]
  timm's `seresnext101_32x8d`, its `ah_in1k` weights.

* timm/seresnext101d_32x8d.ah_in1k: [376.0 MB]
  timm's `seresnext101d_32x8d`, its `ah_in1k` weights.

* timm/seresnext101_64x4d.gluon_in1k: [354.6 MB]
  timm's `seresnext101_64x4d`, its `gluon_in1k` weights.

* timm/resnetblur50.bt_in1k: [103.2 MB]
  timm's `resnetblur50`, its `bt_in1k` weights.

* timm/resnetaa50.a1h_in1k: [103.2 MB]
  timm's `resnetaa50`, its `a1h_in1k` weights.

* timm/resnetaa50d.d_in12k: [192.1 MB]
  timm's `resnetaa50d`, its `d_in12k` weights.

* timm/resnetaa50d.sw_in12k: [192.1 MB]
  timm's `resnetaa50d`, its `sw_in12k` weights.

* timm/resnetaa50d.sw_in12k_ft_in1k: [103.3 MB]
  timm's `resnetaa50d`, its `sw_in12k_ft_in1k` weights.

* timm/resnetaa101d.sw_in12k: [268.3 MB]
  timm's `resnetaa101d`, its `sw_in12k` weights.

* timm/resnetaa101d.sw_in12k_ft_in1k: [179.5 MB]
  timm's `resnetaa101d`, its `sw_in12k_ft_in1k` weights.

* timm/seresnextaa101d_32x8d.ah_in1k: [376.0 MB]
  timm's `seresnextaa101d_32x8d`, its `ah_in1k` weights.

* timm/seresnextaa101d_32x8d.sw_in12k: [464.8 MB]
  timm's `seresnextaa101d_32x8d`, its `sw_in12k` weights.

* timm/seresnextaa101d_32x8d.sw_in12k_ft_in1k: [376.0 MB]
  timm's `seresnextaa101d_32x8d`, its `sw_in12k_ft_in1k` weights.

* timm/seresnextaa101d_32x8d.sw_in12k_ft_in1k_288: [376.0 MB]
  timm's `seresnextaa101d_32x8d`, its `sw_in12k_ft_in1k_288` weights.

* timm/seresnextaa201d_32x8d.sw_in12k: [688.7 MB]
  timm's `seresnextaa201d_32x8d`, its `sw_in12k` weights.

* timm/seresnextaa201d_32x8d.sw_in12k_ft_in1k_384: [599.9 MB]
  timm's `seresnextaa201d_32x8d`, its `sw_in12k_ft_in1k_384` weights.

* timm/resnetrs50.tf_in1k: [143.8 MB]
  timm's `resnetrs50`, its `tf_in1k` weights.

* timm/resnetrs101.tf_in1k: [255.7 MB]
  timm's `resnetrs101`, its `tf_in1k` weights.

* timm/resnetrs152.tf_in1k: [348.0 MB]
  timm's `resnetrs152`, its `tf_in1k` weights.

* timm/resnetrs200.tf_in1k: [374.4 MB]
  timm's `resnetrs200`, its `tf_in1k` weights.

* timm/resnetrs270.tf_in1k: [521.4 MB]
  timm's `resnetrs270`, its `tf_in1k` weights.

* timm/resnetrs350.tf_in1k: [658.1 MB]
  timm's `resnetrs350`, its `tf_in1k` weights.

* timm/resnetrs420.tf_in1k: [770.1 MB]
  timm's `resnetrs420`, its `tf_in1k` weights.

# contract: resnetv2-classifier
# A ResNetV2 image classifier: a timm hub repo's checkpoint (safetensors)
# and `config.json`.
# publisher: timm - pytorch-image-models (timm), Ross Wightman's.

* timm/resnetv2_18.ra4_e3600_r224_in1k: [47.5 MB]
  timm's `resnetv2_18`, its `ra4_e3600_r224_in1k` weights.

* timm/resnetv2_18d.ra4_e3600_r224_in1k: [47.6 MB]
  timm's `resnetv2_18d`, its `ra4_e3600_r224_in1k` weights.

* timm/resnetv2_34.ra4_e3600_r224_in1k: [88.0 MB]
  timm's `resnetv2_34`, its `ra4_e3600_r224_in1k` weights.

* timm/resnetv2_34d.ra4_e3600_r224_in1k: [88.1 MB]
  timm's `resnetv2_34d`, its `ra4_e3600_r224_in1k` weights.

* timm/resnetv2_34d.ra4_e3600_r384_in1k: [88.1 MB]
  timm's `resnetv2_34d`, its `ra4_e3600_r384_in1k` weights.

* timm/resnetv2_50.a1h_in1k: [103.2 MB]
  timm's `resnetv2_50`, its `a1h_in1k` weights.

* timm/resnetv2_50d_evos.ah_in1k: [103.1 MB]
  timm's `resnetv2_50d_evos`, its `ah_in1k` weights.

* timm/resnetv2_50d_gn.ah_in1k: [103.0 MB]
  timm's `resnetv2_50d_gn`, its `ah_in1k` weights.

* timm/resnetv2_101.a1h_in1k: [179.4 MB]
  timm's `resnetv2_101`, its `a1h_in1k` weights.

* timm/resnetv2_50x1_bit.goog_distilled_in1k: [103.0 MB]
  timm's `resnetv2_50x1_bit`, its `goog_distilled_in1k` weights.

* timm/resnetv2_50x1_bit.goog_in21k: [274.0 MB]
  timm's `resnetv2_50x1_bit`, its `goog_in21k` weights.

* timm/resnetv2_50x1_bit.goog_in21k_ft_in1k: [103.0 MB]
  timm's `resnetv2_50x1_bit`, its `goog_in21k_ft_in1k` weights.

* timm/resnetv2_50x3_bit.goog_in21k: [1.38 GB]
  timm's `resnetv2_50x3_bit`, its `goog_in21k` weights.

* timm/resnetv2_50x3_bit.goog_in21k_ft_in1k: [870.0 MB]
  timm's `resnetv2_50x3_bit`, its `goog_in21k_ft_in1k` weights.

* timm/resnetv2_101x1_bit.goog_in21k: [350.0 MB]
  timm's `resnetv2_101x1_bit`, its `goog_in21k` weights.

* timm/resnetv2_101x1_bit.goog_in21k_ft_in1k: [178.9 MB]
  timm's `resnetv2_101x1_bit`, its `goog_in21k_ft_in1k` weights.

* timm/resnetv2_101x3_bit.goog_in21k: [2.07 GB]
  timm's `resnetv2_101x3_bit`, its `goog_in21k` weights.

* timm/resnetv2_101x3_bit.goog_in21k_ft_in1k: [1.55 GB]
  timm's `resnetv2_101x3_bit`, its `goog_in21k_ft_in1k` weights.

* timm/resnetv2_152x2_bit.goog_in21k: [1.29 GB]
  timm's `resnetv2_152x2_bit`, its `goog_in21k` weights.

* timm/resnetv2_152x2_bit.goog_in21k_ft_in1k: [946.1 MB]
  timm's `resnetv2_152x2_bit`, its `goog_in21k_ft_in1k` weights.

* timm/resnetv2_152x2_bit.goog_teacher_in21k_ft_in1k: [946.1 MB]
  timm's `resnetv2_152x2_bit`, its `goog_teacher_in21k_ft_in1k` weights.

* timm/resnetv2_152x2_bit.goog_teacher_in21k_ft_in1k_384: [946.1 MB]
  timm's `resnetv2_152x2_bit`, its `goog_teacher_in21k_ft_in1k_384`
  weights.

* timm/resnetv2_152x4_bit.goog_in21k: [4.43 GB]
  timm's `resnetv2_152x4_bit`, its `goog_in21k` weights.

* timm/resnetv2_152x4_bit.goog_in21k_ft_in1k: [3.75 GB]
  timm's `resnetv2_152x4_bit`, its `goog_in21k_ft_in1k` weights.

# contract: res2net-classifier
# A Res2Net image classifier: a timm hub repo's checkpoint (safetensors)
# and `config.json`.
# publisher: timm - pytorch-image-models (timm), Ross Wightman's.

* timm/res2net50_14w_8s.in1k: [101.3 MB]
  timm's `res2net50_14w_8s`, its `in1k` weights.

* timm/res2net50_26w_4s.in1k: [103.8 MB]
  timm's `res2net50_26w_4s`, its `in1k` weights.

* timm/res2net50_26w_6s.in1k: [149.3 MB]
  timm's `res2net50_26w_6s`, its `in1k` weights.

* timm/res2net50_26w_8s.in1k: [194.8 MB]
  timm's `res2net50_26w_8s`, its `in1k` weights.

* timm/res2net50_48w_2s.in1k: [102.2 MB]
  timm's `res2net50_48w_2s`, its `in1k` weights.

* timm/res2net50d.in1k: [103.9 MB]
  timm's `res2net50d`, its `in1k` weights.

* timm/res2next50.in1k: [99.7 MB]
  timm's `res2next50`, its `in1k` weights.

* timm/res2net101_26w_4s.in1k: [182.2 MB]
  timm's `res2net101_26w_4s`, its `in1k` weights.

* timm/res2net101d.in1k: [182.2 MB]
  timm's `res2net101d`, its `in1k` weights.

# contract: resnest-classifier
# A ResNeSt image classifier: a timm hub repo's checkpoint (safetensors)
# and `config.json`.
# publisher: timm - pytorch-image-models (timm), Ross Wightman's.

* timm/resnest14d.gluon_in1k: [43.3 MB]
  timm's `resnest14d`, its `gluon_in1k` weights.

* timm/resnest26d.gluon_in1k: [69.2 MB]
  timm's `resnest26d`, its `gluon_in1k` weights.

* timm/resnest50d.in1k: [111.0 MB]
  timm's `resnest50d`, its `in1k` weights.

* timm/resnest50d_1s4x24d.in1k: [103.8 MB]
  timm's `resnest50d_1s4x24d`, its `in1k` weights.

* timm/resnest50d_4s2x40d.in1k: [122.8 MB]
  timm's `resnest50d_4s2x40d`, its `in1k` weights.

* timm/resnest101e.in1k: [194.5 MB]
  timm's `resnest101e`, its `in1k` weights.

* timm/resnest200e.in1k: [282.6 MB]
  timm's `resnest200e`, its `in1k` weights.

* timm/resnest269e.in1k: [446.0 MB]
  timm's `resnest269e`, its `in1k` weights.

# contract: sknet-classifier
# A SKNet image classifier: a timm hub repo's checkpoint (safetensors) and
# `config.json`.
# publisher: timm - pytorch-image-models (timm), Ross Wightman's.

* timm/skresnet18.ra_in1k: [48.7 MB]
  timm's `skresnet18`, its `ra_in1k` weights.

* timm/skresnet34.ra_in1k: [90.0 MB]
  timm's `skresnet34`, its `ra_in1k` weights.

* timm/skresnext50_32x4d.ra_in1k: [111.1 MB]
  timm's `skresnext50_32x4d`, its `ra_in1k` weights.

# contract: regnet-classifier
# A RegNet image classifier, or headless trunk: a timm hub repo's
# checkpoint (safetensors) and `config.json`.
# publisher: timm - pytorch-image-models (timm), Ross Wightman's.

* timm/regnetx_002.pycls_in1k: [11.6 MB]
  timm's `regnetx_002`, its `pycls_in1k` weights.

* timm/regnetx_004.pycls_in1k: [21.6 MB]
  timm's `regnetx_004`, its `pycls_in1k` weights.

* timm/regnetx_004_tv.tv2_in1k: [22.9 MB]
  timm's `regnetx_004_tv`, its `tv2_in1k` weights.

* timm/regnetx_006.pycls_in1k: [25.7 MB]
  timm's `regnetx_006`, its `pycls_in1k` weights.

* timm/regnetx_008.pycls_in1k: [30.0 MB]
  timm's `regnetx_008`, its `pycls_in1k` weights.

* timm/regnetx_008.tv2_in1k: [30.0 MB]
  timm's `regnetx_008`, its `tv2_in1k` weights.

* timm/regnetx_016.pycls_in1k: [37.7 MB]
  timm's `regnetx_016`, its `pycls_in1k` weights.

* timm/regnetx_016.tv2_in1k: [37.7 MB]
  timm's `regnetx_016`, its `tv2_in1k` weights.

* timm/regnetx_032.pycls_in1k: [62.2 MB]
  timm's `regnetx_032`, its `pycls_in1k` weights.

* timm/regnetx_032.tv2_in1k: [62.2 MB]
  timm's `regnetx_032`, its `tv2_in1k` weights.

* timm/regnetx_040.pycls_in1k: [89.6 MB]
  timm's `regnetx_040`, its `pycls_in1k` weights.

* timm/regnetx_064.pycls_in1k: [105.9 MB]
  timm's `regnetx_064`, its `pycls_in1k` weights.

* timm/regnetx_080.pycls_in1k: [159.4 MB]
  timm's `regnetx_080`, its `pycls_in1k` weights.

* timm/regnetx_080.tv2_in1k: [159.4 MB]
  timm's `regnetx_080`, its `tv2_in1k` weights.

* timm/regnetx_120.pycls_in1k: [185.6 MB]
  timm's `regnetx_120`, its `pycls_in1k` weights.

* timm/regnetx_160.pycls_in1k: [218.4 MB]
  timm's `regnetx_160`, its `pycls_in1k` weights.

* timm/regnetx_160.tv2_in1k: [218.4 MB]
  timm's `regnetx_160`, its `tv2_in1k` weights.

* timm/regnetx_320.pycls_in1k: [432.7 MB]
  timm's `regnetx_320`, its `pycls_in1k` weights.

* timm/regnetx_320.tv2_in1k: [432.7 MB]
  timm's `regnetx_320`, its `tv2_in1k` weights.

* timm/regnety_002.pycls_in1k: [13.5 MB]
  timm's `regnety_002`, its `pycls_in1k` weights.

* timm/regnety_004.pycls_in1k: [18.3 MB]
  timm's `regnety_004`, its `pycls_in1k` weights.

* timm/regnety_004.tv2_in1k: [18.3 MB]
  timm's `regnety_004`, its `tv2_in1k` weights.

* timm/regnety_006.pycls_in1k: [25.1 MB]
  timm's `regnety_006`, its `pycls_in1k` weights.

* timm/regnety_008.pycls_in1k: [26.0 MB]
  timm's `regnety_008`, its `pycls_in1k` weights.

* timm/regnety_008_tv.tv2_in1k: [26.6 MB]
  timm's `regnety_008_tv`, its `tv2_in1k` weights.

* timm/regnety_016.pycls_in1k: [45.8 MB]
  timm's `regnety_016`, its `pycls_in1k` weights.

* timm/regnety_016.tv2_in1k: [45.8 MB]
  timm's `regnety_016`, its `tv2_in1k` weights.

* timm/regnety_032.pycls_in1k: [78.8 MB]
  timm's `regnety_032`, its `pycls_in1k` weights.

* timm/regnety_032.ra_in1k: [78.8 MB]
  timm's `regnety_032`, its `ra_in1k` weights.

* timm/regnety_032.tv2_in1k: [78.8 MB]
  timm's `regnety_032`, its `tv2_in1k` weights.

* timm/regnety_040.pycls_in1k: [83.6 MB]
  timm's `regnety_040`, its `pycls_in1k` weights.

* timm/regnety_040.ra3_in1k: [83.6 MB]
  timm's `regnety_040`, its `ra3_in1k` weights.

* timm/regnety_064.pycls_in1k: [123.5 MB]
  timm's `regnety_064`, its `pycls_in1k` weights.

* timm/regnety_064.ra3_in1k: [123.5 MB]
  timm's `regnety_064`, its `ra3_in1k` weights.

* timm/regnety_080.pycls_in1k: [157.9 MB]
  timm's `regnety_080`, its `pycls_in1k` weights.

* timm/regnety_080.ra3_in1k: [157.9 MB]
  timm's `regnety_080`, its `ra3_in1k` weights.

* timm/regnety_080_tv.tv2_in1k: [158.7 MB]
  timm's `regnety_080_tv`, its `tv2_in1k` weights.

* timm/regnety_120.pycls_in1k: [208.5 MB]
  timm's `regnety_120`, its `pycls_in1k` weights.

* timm/regnety_120.sw_in12k: [305.6 MB]
  timm's `regnety_120`, its `sw_in12k` weights.

* timm/regnety_120.sw_in12k_ft_in1k: [208.5 MB]
  timm's `regnety_120`, its `sw_in12k_ft_in1k` weights.

* timm/regnety_160.deit_in1k: [335.6 MB]
  timm's `regnety_160`, its `deit_in1k` weights.

* timm/regnety_160.lion_in12k_ft_in1k: [335.6 MB]
  timm's `regnety_160`, its `lion_in12k_ft_in1k` weights.

* timm/regnety_160.pycls_in1k: [335.6 MB]
  timm's `regnety_160`, its `pycls_in1k` weights.

* timm/regnety_160.sw_in12k: [466.7 MB]
  timm's `regnety_160`, its `sw_in12k` weights.

* timm/regnety_160.sw_in12k_ft_in1k: [335.6 MB]
  timm's `regnety_160`, its `sw_in12k_ft_in1k` weights.

* timm/regnety_160.swag_ft_in1k: [335.6 MB]
  timm's `regnety_160`, its `swag_ft_in1k` weights.

* timm/regnety_160.swag_lc_in1k: [335.6 MB]
  timm's `regnety_160`, its `swag_lc_in1k` weights.

* timm/regnety_160.tv2_in1k: [335.6 MB]
  timm's `regnety_160`, its `tv2_in1k` weights.

* timm/regnety_320.pycls_in1k: [581.6 MB]
  timm's `regnety_320`, its `pycls_in1k` weights.

* timm/regnety_320.seer: [566.0 MB]
  timm's `regnety_320`, its `seer` weights.

* timm/regnety_320.seer_ft_in1k: [581.6 MB]
  timm's `regnety_320`, its `seer_ft_in1k` weights.

* timm/regnety_320.swag_ft_in1k: [581.6 MB]
  timm's `regnety_320`, its `swag_ft_in1k` weights.

* timm/regnety_320.swag_lc_in1k: [581.6 MB]
  timm's `regnety_320`, its `swag_lc_in1k` weights.

* timm/regnety_320.tv2_in1k: [581.6 MB]
  timm's `regnety_320`, its `tv2_in1k` weights.

* timm/regnety_640.seer: [1.11 GB]
  timm's `regnety_640`, its `seer` weights.

* timm/regnety_640.seer_ft_in1k: [1.13 GB]
  timm's `regnety_640`, its `seer_ft_in1k` weights.

* timm/regnety_1280.seer: [2.55 GB]
  timm's `regnety_1280`, its `seer` weights.

* timm/regnety_1280.seer_ft_in1k: [2.58 GB]
  timm's `regnety_1280`, its `seer_ft_in1k` weights.

* timm/regnety_1280.swag_ft_in1k: [2.58 GB]
  timm's `regnety_1280`, its `swag_ft_in1k` weights.

* timm/regnety_1280.swag_lc_in1k: [2.58 GB]
  timm's `regnety_1280`, its `swag_lc_in1k` weights.

* timm/regnety_2560.seer_ft_in1k: [5.13 GB]
  timm's `regnety_2560`, its `seer_ft_in1k` weights.

* timm/regnetv_040.ra3_in1k: [83.6 MB]
  timm's `regnetv_040`, its `ra3_in1k` weights.

* timm/regnetv_064.ra3_in1k: [123.4 MB]
  timm's `regnetv_064`, its `ra3_in1k` weights.

* timm/regnetz_040.ra3_in1k: [109.8 MB]
  timm's `regnetz_040`, its `ra3_in1k` weights.

* timm/regnetz_040_h.ra3_in1k: [117.1 MB]
  timm's `regnetz_040_h`, its `ra3_in1k` weights.

# contract: yolo-classifier
# A YOLO image classifier: an Ultralytics release file (a pickled module,
# its weights in fp16) in the geometry its build states.
# publisher: ultralytics - Ultralytics, the YOLO releases' publisher.

* ultralytics/yolov8n-cls: [6.3 MB f16]
  Ultralytics YOLOv8n-cls (nano), an ImageNet-1k classifier.

* ultralytics/yolov8s-cls: [13.6 MB f16]
  Ultralytics YOLOv8s-cls (small), an ImageNet-1k classifier.

* ultralytics/yolov8m-cls: [35.0 MB f16]
  Ultralytics YOLOv8m-cls (medium), an ImageNet-1k classifier.

* ultralytics/yolov8l-cls: [75.9 MB f16]
  Ultralytics YOLOv8l-cls (large), an ImageNet-1k classifier.

* ultralytics/yolov8x-cls: [115.8 MB f16]
  Ultralytics YOLOv8x-cls (extra-large), an ImageNet-1k classifier.

* ultralytics/yolo11n-cls: [6.5 MB f16]
  Ultralytics YOLO11n-cls (nano), an ImageNet-1k classifier.

* ultralytics/yolo11s-cls: [14.4 MB f16]
  Ultralytics YOLO11s-cls (small), an ImageNet-1k classifier.

* ultralytics/yolo11m-cls: [24.2 MB f16]
  Ultralytics YOLO11m-cls (medium), an ImageNet-1k classifier.

* ultralytics/yolo11l-cls: [29.3 MB f16]
  Ultralytics YOLO11l-cls (large), an ImageNet-1k classifier.

* ultralytics/yolo11x-cls: [60.4 MB f16]
  Ultralytics YOLO11x-cls (extra-large), an ImageNet-1k classifier.

* ultralytics/yolo26n-cls: [6.5 MB f16]
  Ultralytics YOLO26n-cls (nano), an ImageNet-1k classifier.

* ultralytics/yolo26s-cls: [14.4 MB f16]
  Ultralytics YOLO26s-cls (small), an ImageNet-1k classifier.

* ultralytics/yolo26m-cls: [24.2 MB f16]
  Ultralytics YOLO26m-cls (medium), an ImageNet-1k classifier.

* ultralytics/yolo26l-cls: [29.3 MB f16]
  Ultralytics YOLO26l-cls (large), an ImageNet-1k classifier.

* ultralytics/yolo26x-cls: [60.4 MB f16]
  Ultralytics YOLO26x-cls (extra-large), an ImageNet-1k classifier.

# contract: vit-classifier
# A ViT image encoder, or classifier: a timm hub repo's checkpoint
# (safetensors, or an older repo's PyTorch state dict) and `config.json`.
# publisher: timm - pytorch-image-models (timm), Ross Wightman's.

* timm/vit_tiny_patch16_224.augreg_in21k: [39.9 MB]
  timm's `vit_tiny_patch16_224`, its `augreg_in21k` weights.

* timm/vit_tiny_patch16_224.augreg_in21k_ft_in1k: [23.6 MB]
  timm's `vit_tiny_patch16_224`, its `augreg_in21k_ft_in1k` weights.

* timm/vit_tiny_patch16_384.augreg_in21k_ft_in1k: [23.9 MB]
  timm's `vit_tiny_patch16_384`, its `augreg_in21k_ft_in1k` weights.

* timm/vit_small_patch32_224.augreg_in21k: [124.6 MB]
  timm's `vit_small_patch32_224`, its `augreg_in21k` weights.

* timm/vit_small_patch32_224.augreg_in21k_ft_in1k: [92.3 MB]
  timm's `vit_small_patch32_224`, its `augreg_in21k_ft_in1k` weights.

* timm/vit_small_patch32_384.augreg_in21k_ft_in1k: [92.4 MB]
  timm's `vit_small_patch32_384`, its `augreg_in21k_ft_in1k` weights.

* timm/vit_small_patch16_224.augreg_in1k: [89.0 MB]
  timm's `vit_small_patch16_224`, its `augreg_in1k` weights.

* timm/vit_small_patch16_224.augreg_in21k: [121.3 MB]
  timm's `vit_small_patch16_224`, its `augreg_in21k` weights.

* timm/vit_small_patch16_224.augreg_in21k_ft_in1k: [89.0 MB]
  timm's `vit_small_patch16_224`, its `augreg_in21k_ft_in1k` weights.

* timm/vit_small_patch16_224.dino: [86.7 MB]
  timm's `vit_small_patch16_224`, its `dino` weights.

* timm/vit_small_patch16_384.augreg_in1k: [89.6 MB]
  timm's `vit_small_patch16_384`, its `augreg_in1k` weights.

* timm/vit_small_patch16_384.augreg_in21k_ft_in1k: [89.6 MB]
  timm's `vit_small_patch16_384`, its `augreg_in21k_ft_in1k` weights.

* timm/vit_small_patch8_224.dino: [86.7 MB]
  timm's `vit_small_patch8_224`, its `dino` weights.

* timm/vit_base_patch32_224.augreg_in1k: [353.7 MB]
  timm's `vit_base_patch32_224`, its `augreg_in1k` weights.

* timm/vit_base_patch32_224.augreg_in21k: [418.0 MB]
  timm's `vit_base_patch32_224`, its `augreg_in21k` weights.

* timm/vit_base_patch32_224.augreg_in21k_ft_in1k: [353.7 MB]
  timm's `vit_base_patch32_224`, its `augreg_in21k_ft_in1k` weights.

* timm/vit_base_patch32_224.orig_in21k: [349.8 MB]
  timm's `vit_base_patch32_224`, its `orig_in21k` weights.

* timm/vit_base_patch32_224.sam_in1k: [353.7 MB]
  timm's `vit_base_patch32_224`, its `sam_in1k` weights.

* timm/vit_base_patch32_384.augreg_in1k: [354.0 MB]
  timm's `vit_base_patch32_384`, its `augreg_in1k` weights.

* timm/vit_base_patch32_384.augreg_in21k_ft_in1k: [354.0 MB]
  timm's `vit_base_patch32_384`, its `augreg_in21k_ft_in1k` weights.

* timm/vit_base_patch16_224.augreg2_in21k_ft_in1k: [347.0 MB]
  timm's `vit_base_patch16_224`, its `augreg2_in21k_ft_in1k` weights.

* timm/vit_base_patch16_224.augreg_in1k: [347.0 MB]
  timm's `vit_base_patch16_224`, its `augreg_in1k` weights.

* timm/vit_base_patch16_224.augreg_in21k: [411.4 MB]
  timm's `vit_base_patch16_224`, its `augreg_in21k` weights.

* timm/vit_base_patch16_224.augreg_in21k_ft_in1k: [347.0 MB]
  timm's `vit_base_patch16_224`, its `augreg_in21k_ft_in1k` weights.

* timm/vit_base_patch16_224.dino: [343.2 MB]
  timm's `vit_base_patch16_224`, its `dino` weights.

* timm/vit_base_patch16_224.mae: [343.2 MB]
  timm's `vit_base_patch16_224`, its `mae` weights.

* timm/vit_base_patch16_224.orig_in21k: [343.2 MB]
  timm's `vit_base_patch16_224`, its `orig_in21k` weights.

* timm/vit_base_patch16_224.orig_in21k_ft_in1k: [347.0 MB]
  timm's `vit_base_patch16_224`, its `orig_in21k_ft_in1k` weights.

* timm/vit_base_patch16_224.sam_in1k: [347.0 MB]
  timm's `vit_base_patch16_224`, its `sam_in1k` weights.

* timm/vit_base_patch16_384.augreg_in1k: [348.2 MB]
  timm's `vit_base_patch16_384`, its `augreg_in1k` weights.

* timm/vit_base_patch16_384.augreg_in21k_ft_in1k: [348.2 MB]
  timm's `vit_base_patch16_384`, its `augreg_in21k_ft_in1k` weights.

* timm/vit_base_patch16_384.orig_in21k_ft_in1k: [348.2 MB]
  timm's `vit_base_patch16_384`, its `orig_in21k_ft_in1k` weights.

* timm/vit_base_patch8_224.augreg2_in21k_ft_in1k: [347.1 MB]
  timm's `vit_base_patch8_224`, its `augreg2_in21k_ft_in1k` weights.

* timm/vit_base_patch8_224.augreg_in21k: [411.4 MB]
  timm's `vit_base_patch8_224`, its `augreg_in21k` weights.

* timm/vit_base_patch8_224.augreg_in21k_ft_in1k: [347.1 MB]
  timm's `vit_base_patch8_224`, its `augreg_in21k_ft_in1k` weights.

* timm/vit_base_patch8_224.dino: [343.2 MB]
  timm's `vit_base_patch8_224`, its `dino` weights.

* timm/vit_large_patch32_224.orig_in21k: [1.22 GB]
  timm's `vit_large_patch32_224`, its `orig_in21k` weights.

* timm/vit_large_patch32_384.orig_in21k_ft_in1k: [1.23 GB]
  timm's `vit_large_patch32_384`, its `orig_in21k_ft_in1k` weights.

* timm/vit_large_patch16_224.augreg_in21k: [1.30 GB]
  timm's `vit_large_patch16_224`, its `augreg_in21k` weights.

* timm/vit_large_patch16_224.augreg_in21k_ft_in1k: [1.22 GB]
  timm's `vit_large_patch16_224`, its `augreg_in21k_ft_in1k` weights.

* timm/vit_large_patch16_224.mae: [1.21 GB]
  timm's `vit_large_patch16_224`, its `mae` weights.

* timm/vit_large_patch16_224.orig_in21k: [1.21 GB]
  timm's `vit_large_patch16_224`, its `orig_in21k` weights.

* timm/vit_large_patch16_384.augreg_in21k_ft_in1k: [1.22 GB]
  timm's `vit_large_patch16_384`, its `augreg_in21k_ft_in1k` weights.

* timm/vit_huge_patch14_224.mae: [2.52 GB]
  timm's `vit_huge_patch14_224`, its `mae` weights.

* timm/vit_huge_patch14_224.orig_in21k: [2.52 GB]
  timm's `vit_huge_patch14_224`, its `orig_in21k` weights.

* timm/vit_base_patch16_224_miil.in21k: [378.5 MB]
  timm's `vit_base_patch16_224_miil`, its `in21k` weights.

* timm/vit_base_patch16_224_miil.in21k_ft_in1k: [346.9 MB]
  timm's `vit_base_patch16_224_miil`, its `in21k_ft_in1k` weights.

* timm/vit_xsmall_patch16_clip_224.tinyclip_yfcc15m: [33.1 MB]
  timm's `vit_xsmall_patch16_clip_224`, its `tinyclip_yfcc15m` weights.

* timm/vit_medium_patch32_clip_224.tinyclip_laion400m: [158.8 MB]
  timm's `vit_medium_patch32_clip_224`, its `tinyclip_laion400m` weights.

* timm/vit_medium_patch16_clip_224.tinyclip_yfcc15m: [154.4 MB]
  timm's `vit_medium_patch16_clip_224`, its `tinyclip_yfcc15m` weights.

* timm/vit_betwixt_patch32_clip_224.tinyclip_laion400m: [245.7 MB]
  timm's `vit_betwixt_patch32_clip_224`, its `tinyclip_laion400m` weights.

* timm/vit_base_patch32_clip_224.datacompxl: [351.4 MB]
  timm's `vit_base_patch32_clip_224`, its `datacompxl` weights.

* timm/vit_base_patch32_clip_224.laion2b: [351.4 MB]
  timm's `vit_base_patch32_clip_224`, its `laion2b` weights.

* timm/vit_base_patch32_clip_224.laion2b_ft_in12k_in1k: [353.7 MB]
  timm's `vit_base_patch32_clip_224`, its `laion2b_ft_in12k_in1k` weights.

* timm/vit_base_patch32_clip_224.laion2b_ft_in1k: [353.7 MB]
  timm's `vit_base_patch32_clip_224`, its `laion2b_ft_in1k` weights.

* timm/vit_base_patch32_clip_224.laion400m_e32: [351.4 MB]
  timm's `vit_base_patch32_clip_224`, its `laion400m_e32` weights.

* timm/vit_base_patch32_clip_224.metaclip_2pt5b: [351.4 MB]
  timm's `vit_base_patch32_clip_224`, its `metaclip_2pt5b` weights.

* timm/vit_base_patch32_clip_224.metaclip_400m: [351.4 MB]
  timm's `vit_base_patch32_clip_224`, its `metaclip_400m` weights.

* timm/vit_base_patch32_clip_224.openai: [605.2 MB]
  timm's `vit_base_patch32_clip_224`, its `openai` weights.

* timm/vit_base_patch32_clip_224.openai_ft_in1k: [353.7 MB]
  timm's `vit_base_patch32_clip_224`, its `openai_ft_in1k` weights.

* timm/vit_base_patch32_clip_256.datacompxl: [351.5 MB]
  timm's `vit_base_patch32_clip_256`, its `datacompxl` weights.

* timm/vit_base_patch32_clip_384.laion2b_ft_in12k_in1k: [354.0 MB]
  timm's `vit_base_patch32_clip_384`, its `laion2b_ft_in12k_in1k` weights.

* timm/vit_base_patch32_clip_384.openai_ft_in12k_in1k: [354.0 MB]
  timm's `vit_base_patch32_clip_384`, its `openai_ft_in12k_in1k` weights.

* timm/vit_base_patch32_clip_448.laion2b_ft_in12k_in1k: [354.1 MB]
  timm's `vit_base_patch32_clip_448`, its `laion2b_ft_in12k_in1k` weights.

* timm/vit_base_patch16_clip_224.datacompxl: [344.8 MB]
  timm's `vit_base_patch16_clip_224`, its `datacompxl` weights.

* timm/vit_base_patch16_clip_224.dfn2b: [344.8 MB]
  timm's `vit_base_patch16_clip_224`, its `dfn2b` weights.

* timm/vit_base_patch16_clip_224.laion2b: [344.8 MB]
  timm's `vit_base_patch16_clip_224`, its `laion2b` weights.

* timm/vit_base_patch16_clip_224.laion2b_ft_in12k: [380.4 MB]
  timm's `vit_base_patch16_clip_224`, its `laion2b_ft_in12k` weights.

* timm/vit_base_patch16_clip_224.laion2b_ft_in12k_in1k: [347.0 MB]
  timm's `vit_base_patch16_clip_224`, its `laion2b_ft_in12k_in1k` weights.

* timm/vit_base_patch16_clip_224.laion2b_ft_in1k: [347.0 MB]
  timm's `vit_base_patch16_clip_224`, its `laion2b_ft_in1k` weights.

* timm/vit_base_patch16_clip_224.laion400m_e32: [344.8 MB]
  timm's `vit_base_patch16_clip_224`, its `laion400m_e32` weights.

* timm/vit_base_patch16_clip_224.metaclip_2pt5b: [344.8 MB]
  timm's `vit_base_patch16_clip_224`, its `metaclip_2pt5b` weights.

* timm/vit_base_patch16_clip_224.metaclip_400m: [344.8 MB]
  timm's `vit_base_patch16_clip_224`, its `metaclip_400m` weights.

* timm/vit_base_patch16_clip_224.openai: [598.6 MB]
  timm's `vit_base_patch16_clip_224`, its `openai` weights.

* timm/vit_base_patch16_clip_224.openai_ft_in12k: [380.4 MB]
  timm's `vit_base_patch16_clip_224`, its `openai_ft_in12k` weights.

* timm/vit_base_patch16_clip_224.openai_ft_in12k_in1k: [347.0 MB]
  timm's `vit_base_patch16_clip_224`, its `openai_ft_in12k_in1k` weights.

* timm/vit_base_patch16_clip_224.openai_ft_in1k: [347.0 MB]
  timm's `vit_base_patch16_clip_224`, its `openai_ft_in1k` weights.

* timm/vit_base_patch16_clip_384.laion2b_ft_in12k_in1k: [348.2 MB]
  timm's `vit_base_patch16_clip_384`, its `laion2b_ft_in12k_in1k` weights.

* timm/vit_base_patch16_clip_384.laion2b_ft_in1k: [348.2 MB]
  timm's `vit_base_patch16_clip_384`, its `laion2b_ft_in1k` weights.

* timm/vit_base_patch16_clip_384.openai_ft_in12k_in1k: [348.2 MB]
  timm's `vit_base_patch16_clip_384`, its `openai_ft_in12k_in1k` weights.

* timm/vit_base_patch16_clip_384.openai_ft_in1k: [348.2 MB]
  timm's `vit_base_patch16_clip_384`, its `openai_ft_in1k` weights.

* timm/vit_base_patch16_plus_clip_240.laion400m_e32: [468.9 MB]
  timm's `vit_base_patch16_plus_clip_240`, its `laion400m_e32` weights.

* timm/vit_large_patch14_clip_224.apple_mclip2_dfndr2b: [1.22 GB]
  timm's `vit_large_patch14_clip_224`, its `apple_mclip2_dfndr2b` weights.

* timm/vit_large_patch14_clip_224.datacompxl: [1.22 GB]
  timm's `vit_large_patch14_clip_224`, its `datacompxl` weights.

* timm/vit_large_patch14_clip_224.dfn2b: [1.22 GB]
  timm's `vit_large_patch14_clip_224`, its `dfn2b` weights.

* timm/vit_large_patch14_clip_224.dfn2b_s39b: [1.22 GB]
  timm's `vit_large_patch14_clip_224`, its `dfn2b_s39b` weights.

* timm/vit_large_patch14_clip_224.laion2b: [1.22 GB]
  timm's `vit_large_patch14_clip_224`, its `laion2b` weights.

* timm/vit_large_patch14_clip_224.laion2b_ft_in12k: [1.26 GB]
  timm's `vit_large_patch14_clip_224`, its `laion2b_ft_in12k` weights.

* timm/vit_large_patch14_clip_224.laion2b_ft_in12k_in1k: [1.22 GB]
  timm's `vit_large_patch14_clip_224`, its `laion2b_ft_in12k_in1k` weights.

* timm/vit_large_patch14_clip_224.laion2b_ft_in1k: [1.22 GB]
  timm's `vit_large_patch14_clip_224`, its `laion2b_ft_in1k` weights.

* timm/vit_large_patch14_clip_224.laion400m_e32: [1.22 GB]
  timm's `vit_large_patch14_clip_224`, its `laion400m_e32` weights.

* timm/vit_large_patch14_clip_224.metaclip_2pt5b: [1.22 GB]
  timm's `vit_large_patch14_clip_224`, its `metaclip_2pt5b` weights.

* timm/vit_large_patch14_clip_224.metaclip_400m: [1.22 GB]
  timm's `vit_large_patch14_clip_224`, its `metaclip_400m` weights.

* timm/vit_large_patch14_clip_224.openai: [1.71 GB]
  timm's `vit_large_patch14_clip_224`, its `openai` weights.

* timm/vit_large_patch14_clip_224.openai_ft_in12k: [1.26 GB]
  timm's `vit_large_patch14_clip_224`, its `openai_ft_in12k` weights.

* timm/vit_large_patch14_clip_224.openai_ft_in12k_in1k: [1.22 GB]
  timm's `vit_large_patch14_clip_224`, its `openai_ft_in12k_in1k` weights.

* timm/vit_large_patch14_clip_224.openai_ft_in1k: [1.22 GB]
  timm's `vit_large_patch14_clip_224`, its `openai_ft_in1k` weights.

* timm/vit_large_patch14_clip_336.datacompxl_ft_augreg_inat21: [1.26 GB]
  timm's `vit_large_patch14_clip_336`, its `datacompxl_ft_augreg_inat21`
  weights.

* timm/vit_large_patch14_clip_336.datacompxl_ft_inat21: [1.26 GB]
  timm's `vit_large_patch14_clip_336`, its `datacompxl_ft_inat21` weights.

* timm/vit_large_patch14_clip_336.laion2b_ft_augreg_inat21: [1.26 GB]
  timm's `vit_large_patch14_clip_336`, its `laion2b_ft_augreg_inat21`
  weights.

* timm/vit_large_patch14_clip_336.laion2b_ft_in12k_in1k: [1.22 GB]
  timm's `vit_large_patch14_clip_336`, its `laion2b_ft_in12k_in1k` weights.

* timm/vit_large_patch14_clip_336.laion2b_ft_in12k_in1k_inat21: [1.26 GB]
  timm's `vit_large_patch14_clip_336`, its `laion2b_ft_in12k_in1k_inat21`
  weights.

* timm/vit_large_patch14_clip_336.laion2b_ft_in1k: [1.22 GB]
  timm's `vit_large_patch14_clip_336`, its `laion2b_ft_in1k` weights.

* timm/vit_large_patch14_clip_336.openai: [1.22 GB]
  timm's `vit_large_patch14_clip_336`, its `openai` weights.

* timm/vit_large_patch14_clip_336.openai_ft_in12k_in1k: [1.22 GB]
  timm's `vit_large_patch14_clip_336`, its `openai_ft_in12k_in1k` weights.

* timm/vit_huge_patch14_clip_224.dfn5b: [2.53 GB]
  timm's `vit_huge_patch14_clip_224`, its `dfn5b` weights.

* timm/vit_huge_patch14_clip_224.laion2b: [2.53 GB]
  timm's `vit_huge_patch14_clip_224`, its `laion2b` weights.

* timm/vit_huge_patch14_clip_224.laion2b_ft_in12k: [2.58 GB]
  timm's `vit_huge_patch14_clip_224`, its `laion2b_ft_in12k` weights.

* timm/vit_huge_patch14_clip_224.laion2b_ft_in12k_in1k: [2.53 GB]
  timm's `vit_huge_patch14_clip_224`, its `laion2b_ft_in12k_in1k` weights.

* timm/vit_huge_patch14_clip_224.laion2b_ft_in1k: [2.53 GB]
  timm's `vit_huge_patch14_clip_224`, its `laion2b_ft_in1k` weights.

* timm/vit_huge_patch14_clip_224.metaclip2_worldwide: [2.53 GB]
  timm's `vit_huge_patch14_clip_224`, its `metaclip2_worldwide` weights.

* timm/vit_huge_patch14_clip_224.metaclip_2pt5b: [2.53 GB]
  timm's `vit_huge_patch14_clip_224`, its `metaclip_2pt5b` weights.

* timm/vit_huge_patch14_clip_224.metaclip_altogether: [2.53 GB]
  timm's `vit_huge_patch14_clip_224`, its `metaclip_altogether` weights.

* timm/vit_huge_patch14_clip_336.laion2b_ft_in12k_in1k: [2.53 GB]
  timm's `vit_huge_patch14_clip_336`, its `laion2b_ft_in12k_in1k` weights.

* timm/vit_huge_patch14_clip_378.dfn5b: [2.53 GB]
  timm's `vit_huge_patch14_clip_378`, its `dfn5b` weights.

* timm/vit_huge_patch14_clip_378.metaclip2_worldwide: [2.53 GB]
  timm's `vit_huge_patch14_clip_378`, its `metaclip2_worldwide` weights.

* timm/vit_giant_patch14_clip_224.laion2b: [4.05 GB]
  timm's `vit_giant_patch14_clip_224`, its `laion2b` weights.

* timm/vit_gigantic_patch14_clip_224.laion2b: [7.38 GB]
  timm's `vit_gigantic_patch14_clip_224`, its `laion2b` weights.

* timm/vit_gigantic_patch14_clip_224.metaclip2_worldwide: [7.38 GB]
  timm's `vit_gigantic_patch14_clip_224`, its `metaclip2_worldwide`
  weights.

* timm/vit_gigantic_patch14_clip_224.metaclip_2pt5b: [7.38 GB]
  timm's `vit_gigantic_patch14_clip_224`, its `metaclip_2pt5b` weights.

* timm/vit_gigantic_patch14_clip_378.metaclip2_worldwide: [7.38 GB]
  timm's `vit_gigantic_patch14_clip_378`, its `metaclip2_worldwide`
  weights.

* timm/aimv2_large_patch14_224.apple_pt: [1.24 GB]
  timm's `aimv2_large_patch14_224`, its `apple_pt` weights.

* timm/aimv2_large_patch14_224.apple_pt_dist: [1.24 GB]
  timm's `aimv2_large_patch14_224`, its `apple_pt_dist` weights.

* timm/aimv2_large_patch14_336.apple_pt: [1.24 GB]
  timm's `aimv2_large_patch14_336`, its `apple_pt` weights.

* timm/aimv2_large_patch14_336.apple_pt_dist: [1.24 GB]
  timm's `aimv2_large_patch14_336`, its `apple_pt_dist` weights.

* timm/aimv2_large_patch14_448.apple_pt: [1.24 GB]
  timm's `aimv2_large_patch14_448`, its `apple_pt` weights.

* timm/aimv2_huge_patch14_224.apple_pt: [2.72 GB]
  timm's `aimv2_huge_patch14_224`, its `apple_pt` weights.

* timm/aimv2_huge_patch14_336.apple_pt: [2.73 GB]
  timm's `aimv2_huge_patch14_336`, its `apple_pt` weights.

* timm/aimv2_huge_patch14_448.apple_pt: [2.73 GB]
  timm's `aimv2_huge_patch14_448`, its `apple_pt` weights.

* timm/aimv2_1b_patch14_224.apple_pt: [4.94 GB]
  timm's `aimv2_1b_patch14_224`, its `apple_pt` weights.

* timm/aimv2_1b_patch14_336.apple_pt: [4.94 GB]
  timm's `aimv2_1b_patch14_336`, its `apple_pt` weights.

* timm/aimv2_1b_patch14_448.apple_pt: [4.95 GB]
  timm's `aimv2_1b_patch14_448`, its `apple_pt` weights.

* timm/aimv2_3b_patch14_224.apple_pt: [10.88 GB]
  timm's `aimv2_3b_patch14_224`, its `apple_pt` weights.

* timm/aimv2_3b_patch14_336.apple_pt: [10.89 GB]
  timm's `aimv2_3b_patch14_336`, its `apple_pt` weights.

* timm/aimv2_3b_patch14_448.apple_pt: [10.89 GB]
  timm's `aimv2_3b_patch14_448`, its `apple_pt` weights.

* timm/beit3_base_patch16_224.in22k_ft_in1k: [347.4 MB]
  timm's `beit3_base_patch16_224`, its `in22k_ft_in1k` weights.

* timm/beit3_base_patch16_224.indomain_in22k_ft_in1k: [347.4 MB]
  timm's `beit3_base_patch16_224`, its `indomain_in22k_ft_in1k` weights.

* timm/beit3_base_patch16_224.indomain_pt: [343.6 MB]
  timm's `beit3_base_patch16_224`, its `indomain_pt` weights.

* timm/beit3_base_patch16_224.pt: [343.6 MB]
  timm's `beit3_base_patch16_224`, its `pt` weights.

* timm/beit3_large_patch16_224.in22k_ft_in1k: [1.22 GB]
  timm's `beit3_large_patch16_224`, its `in22k_ft_in1k` weights.

* timm/beit3_large_patch16_224.indomain_in22k_ft_in1k: [1.22 GB]
  timm's `beit3_large_patch16_224`, its `indomain_in22k_ft_in1k` weights.

* timm/beit3_large_patch16_224.indomain_pt: [1.21 GB]
  timm's `beit3_large_patch16_224`, its `indomain_pt` weights.

* timm/beit3_large_patch16_224.pt: [1.21 GB]
  timm's `beit3_large_patch16_224`, its `pt` weights.

* timm/eva_large_patch14_196.in22k_ft_in1k: [1.22 GB]
  timm's `eva_large_patch14_196`, its `in22k_ft_in1k` weights.

* timm/eva_large_patch14_196.in22k_ft_in22k_in1k: [1.22 GB]
  timm's `eva_large_patch14_196`, its `in22k_ft_in22k_in1k` weights.

* timm/eva_large_patch14_336.in22k_ft_in1k: [1.22 GB]
  timm's `eva_large_patch14_336`, its `in22k_ft_in1k` weights.

* timm/eva_large_patch14_336.in22k_ft_in22k_in1k: [1.22 GB]
  timm's `eva_large_patch14_336`, its `in22k_ft_in22k_in1k` weights.

* timm/flexivit_small.1200ep_in1k: [89.0 MB]
  timm's `flexivit_small`, its `1200ep_in1k` weights.

* timm/flexivit_small.300ep_in1k: [89.0 MB]
  timm's `flexivit_small`, its `300ep_in1k` weights.

* timm/flexivit_small.600ep_in1k: [89.0 MB]
  timm's `flexivit_small`, its `600ep_in1k` weights.

* timm/flexivit_base.1000ep_in21k: [411.4 MB]
  timm's `flexivit_base`, its `1000ep_in21k` weights.

* timm/flexivit_base.1200ep_in1k: [347.1 MB]
  timm's `flexivit_base`, its `1200ep_in1k` weights.

* timm/flexivit_base.300ep_in1k: [347.1 MB]
  timm's `flexivit_base`, its `300ep_in1k` weights.

* timm/flexivit_base.300ep_in21k: [411.4 MB]
  timm's `flexivit_base`, its `300ep_in21k` weights.

* timm/flexivit_base.600ep_in1k: [347.1 MB]
  timm's `flexivit_base`, its `600ep_in1k` weights.

* timm/flexivit_base.patch16_in21k: [411.4 MB]
  timm's `flexivit_base`, its `patch16_in21k` weights.

* timm/flexivit_base.patch30_in21k: [411.4 MB]
  timm's `flexivit_base`, its `patch30_in21k` weights.

* timm/flexivit_large.1200ep_in1k: [1.22 GB]
  timm's `flexivit_large`, its `1200ep_in1k` weights.

* timm/flexivit_large.300ep_in1k: [1.22 GB]
  timm's `flexivit_large`, its `300ep_in1k` weights.

* timm/flexivit_large.600ep_in1k: [1.22 GB]
  timm's `flexivit_large`, its `600ep_in1k` weights.

* timm/vit_base_patch32_clip_quickgelu_224.laion400m_e32: [351.4 MB]
  timm's `vit_base_patch32_clip_quickgelu_224`, its `laion400m_e32`
  weights.

* timm/vit_base_patch32_clip_quickgelu_224.metaclip_2pt5b: [351.4 MB]
  timm's `vit_base_patch32_clip_quickgelu_224`, its `metaclip_2pt5b`
  weights.

* timm/vit_base_patch32_clip_quickgelu_224.metaclip_400m: [351.4 MB]
  timm's `vit_base_patch32_clip_quickgelu_224`, its `metaclip_400m`
  weights.

* timm/vit_base_patch16_clip_quickgelu_224.metaclip_2pt5b: [344.8 MB]
  timm's `vit_base_patch16_clip_quickgelu_224`, its `metaclip_2pt5b`
  weights.

* timm/vit_base_patch16_clip_quickgelu_224.metaclip_400m: [344.8 MB]
  timm's `vit_base_patch16_clip_quickgelu_224`, its `metaclip_400m`
  weights.

* timm/vit_large_patch14_clip_quickgelu_224.dfn2b: [1.22 GB]
  timm's `vit_large_patch14_clip_quickgelu_224`, its `dfn2b` weights.

* timm/vit_large_patch14_clip_quickgelu_224.metaclip_2pt5b: [1.22 GB]
  timm's `vit_large_patch14_clip_quickgelu_224`, its `metaclip_2pt5b`
  weights.

* timm/vit_large_patch14_clip_quickgelu_224.metaclip_400m: [1.22 GB]
  timm's `vit_large_patch14_clip_quickgelu_224`, its `metaclip_400m`
  weights.

* timm/vit_large_patch14_clip_quickgelu_336.openai: [1.22 GB]
  timm's `vit_large_patch14_clip_quickgelu_336`, its `openai` weights.

* timm/vit_huge_patch14_clip_quickgelu_224.dfn5b: [2.53 GB]
  timm's `vit_huge_patch14_clip_quickgelu_224`, its `dfn5b` weights.

* timm/vit_huge_patch14_clip_quickgelu_224.metaclip2_worldwide: [2.53 GB]
  timm's `vit_huge_patch14_clip_quickgelu_224`, its `metaclip2_worldwide`
  weights.

* timm/vit_huge_patch14_clip_quickgelu_224.metaclip_2pt5b: [2.53 GB]
  timm's `vit_huge_patch14_clip_quickgelu_224`, its `metaclip_2pt5b`
  weights.

* timm/vit_huge_patch14_clip_quickgelu_378.dfn5b: [2.53 GB]
  timm's `vit_huge_patch14_clip_quickgelu_378`, its `dfn5b` weights.

* timm/vit_gigantic_patch14_clip_quickgelu_224.metaclip_2pt5b: [7.38 GB]
  timm's `vit_gigantic_patch14_clip_quickgelu_224`, its `metaclip_2pt5b`
  weights.

* timm/vit_small_patch14_dinov2.lvd142m: [88.2 MB]
  timm's `vit_small_patch14_dinov2`, its `lvd142m` weights.

* timm/vit_base_patch14_dinov2.lvd142m: [346.3 MB]
  timm's `vit_base_patch14_dinov2`, its `lvd142m` weights.

* timm/vit_large_patch14_dinov2.lvd142m: [1.22 GB]
  timm's `vit_large_patch14_dinov2`, its `lvd142m` weights.

* timm/vit_giant_patch14_dinov2.lvd142m: [4.55 GB]
  timm's `vit_giant_patch14_dinov2`, its `lvd142m` weights.

* timm/vit_medium_patch16_gap_240.sw_in12k: [178.5 MB]
  timm's `vit_medium_patch16_gap_240`, its `sw_in12k` weights.

* timm/vit_medium_patch16_gap_256.sw_in12k_ft_in1k: [156.2 MB]
  timm's `vit_medium_patch16_gap_256`, its `sw_in12k_ft_in1k` weights.

* timm/vit_medium_patch16_gap_384.sw_in12k_ft_in1k: [156.9 MB]
  timm's `vit_medium_patch16_gap_384`, its `sw_in12k_ft_in1k` weights.

* timm/vit_tiny_r_s16_p8_224.augreg_in21k: [42.4 MB]
  timm's `vit_tiny_r_s16_p8_224`, its `augreg_in21k` weights.

* timm/vit_tiny_r_s16_p8_224.augreg_in21k_ft_in1k: [26.1 MB]
  timm's `vit_tiny_r_s16_p8_224`, its `augreg_in21k_ft_in1k` weights.

* timm/vit_tiny_r_s16_p8_384.augreg_in21k_ft_in1k: [26.2 MB]
  timm's `vit_tiny_r_s16_p8_384`, its `augreg_in21k_ft_in1k` weights.

* timm/vit_small_r26_s32_224.augreg_in21k: [178.8 MB]
  timm's `vit_small_r26_s32_224`, its `augreg_in21k` weights.

* timm/vit_small_r26_s32_224.augreg_in21k_ft_in1k: [146.5 MB]
  timm's `vit_small_r26_s32_224`, its `augreg_in21k_ft_in1k` weights.

* timm/vit_small_r26_s32_384.augreg_in21k_ft_in1k: [146.7 MB]
  timm's `vit_small_r26_s32_384`, its `augreg_in21k_ft_in1k` weights.

* timm/vit_base_r50_s16_224.orig_in21k: [391.6 MB]
  timm's `vit_base_r50_s16_224`, its `orig_in21k` weights.

* timm/vit_base_r50_s16_384.orig_in21k_ft_in1k: [396.6 MB]
  timm's `vit_base_r50_s16_384`, its `orig_in21k_ft_in1k` weights.

* timm/vit_large_r50_s32_224.augreg_in21k: [1.40 GB]
  timm's `vit_large_r50_s32_224`, its `augreg_in21k` weights.

* timm/vit_large_r50_s32_224.augreg_in21k_ft_in1k: [1.32 GB]
  timm's `vit_large_r50_s32_224`, its `augreg_in21k_ft_in1k` weights.

* timm/vit_large_r50_s32_384.augreg_in21k_ft_in1k: [1.32 GB]
  timm's `vit_large_r50_s32_384`, its `augreg_in21k_ft_in1k` weights.

* timm/vit_base_patch16_radio_v3.c_radio: [345.8 MB]
  timm's `vit_base_patch16_radio_v3`, its `c_radio` weights.

* timm/vit_large_patch16_radio_v3.c_radio: [1.22 GB]
  timm's `vit_large_patch16_radio_v3`, its `c_radio` weights.

* timm/vit_huge_patch16_radio_v3.c_radio: [2.53 GB]
  timm's `vit_huge_patch16_radio_v3`, its `c_radio` weights.

* timm/vit_giant_patch16_radio_v3.c_radio: [4.54 GB]
  timm's `vit_giant_patch16_radio_v3`, its `c_radio` weights.

* timm/vit_so400m_patch16_radio_v4.c_radio: [1.65 GB]
  timm's `vit_so400m_patch16_radio_v4`, its `c_radio` weights.

* timm/vit_huge_patch16_radio_v4.c_radio: [2.53 GB]
  timm's `vit_huge_patch16_radio_v4`, its `c_radio` weights.

* timm/vit_wee_patch16_reg1_gap_256.sbb_in1k: [54.5 MB]
  timm's `vit_wee_patch16_reg1_gap_256`, its `sbb_in1k` weights.

* timm/vit_little_patch16_reg1_gap_256.sbb_in12k: [104.8 MB]
  timm's `vit_little_patch16_reg1_gap_256`, its `sbb_in12k` weights.

* timm/vit_little_patch16_reg1_gap_256.sbb_in12k_ft_in1k: [90.8 MB]
  timm's `vit_little_patch16_reg1_gap_256`, its `sbb_in12k_ft_in1k`
  weights.

* timm/vit_medium_patch16_reg1_gap_256.sbb_in1k: [156.3 MB]
  timm's `vit_medium_patch16_reg1_gap_256`, its `sbb_in1k` weights.

* timm/vit_betwixt_patch16_reg1_gap_256.sbb_in1k: [242.4 MB]
  timm's `vit_betwixt_patch16_reg1_gap_256`, its `sbb_in1k` weights.

* timm/vit_so150m2_patch16_reg1_gap_256.sbb_e200_in12k: [581.2 MB]
  timm's `vit_so150m2_patch16_reg1_gap_256`, its `sbb_e200_in12k` weights.

* timm/vit_so150m2_patch16_reg1_gap_256.sbb_e200_in12k_ft_in1k: [545.0 MB]
  timm's `vit_so150m2_patch16_reg1_gap_256`, its `sbb_e200_in12k_ft_in1k`
  weights.

* timm/vit_so150m2_patch16_reg1_gap_384.sbb_e200_in12k_ft_in1k: [546.1 MB]
  timm's `vit_so150m2_patch16_reg1_gap_384`, its `sbb_e200_in12k_ft_in1k`
  weights.

* timm/vit_so150m2_patch16_reg1_gap_448.sbb_e200_in12k_ft_in1k: [546.8 MB]
  timm's `vit_so150m2_patch16_reg1_gap_448`, its `sbb_e200_in12k_ft_in1k`
  weights.

* timm/vit_base_patch14_reg1_tipsv2.webli: [345.3 MB]
  timm's `vit_base_patch14_reg1_tipsv2`, its `webli` weights.

* timm/vit_large_patch14_reg1_tipsv2.webli: [1.22 GB]
  timm's `vit_large_patch14_reg1_tipsv2`, its `webli` weights.

* timm/vit_so400m_patch14_reg1_tipsv2.webli: [1.65 GB]
  timm's `vit_so400m_patch14_reg1_tipsv2`, its `webli` weights.

* timm/vit_giant_patch14_reg1_tipsv2.webli: [4.54 GB]
  timm's `vit_giant_patch14_reg1_tipsv2`, its `webli` weights.

* timm/vit_small_patch14_reg4_dinov2.lvd142m: [88.2 MB]
  timm's `vit_small_patch14_reg4_dinov2`, its `lvd142m` weights.

* timm/vit_base_patch14_reg4_dinov2.lvd142m: [346.3 MB]
  timm's `vit_base_patch14_reg4_dinov2`, its `lvd142m` weights.

* timm/vit_large_patch14_reg4_dinov2.lvd142m: [1.22 GB]
  timm's `vit_large_patch14_reg4_dinov2`, its `lvd142m` weights.

* timm/vit_giant_patch14_reg4_dinov2.lvd142m: [4.55 GB]
  timm's `vit_giant_patch14_reg4_dinov2`, its `lvd142m` weights.

* timm/vit_little_patch16_reg4_gap_256.sbb_in1k: [90.8 MB]
  timm's `vit_little_patch16_reg4_gap_256`, its `sbb_in1k` weights.

* timm/vit_medium_patch16_reg4_gap_256.sbb_in12k: [178.6 MB]
  timm's `vit_medium_patch16_reg4_gap_256`, its `sbb_in12k` weights.

* timm/vit_medium_patch16_reg4_gap_256.sbb_in12k_ft_in1k: [156.3 MB]
  timm's `vit_medium_patch16_reg4_gap_256`, its `sbb_in12k_ft_in1k`
  weights.

* timm/vit_medium_patch16_reg4_gap_256.sbb_in1k: [156.3 MB]
  timm's `vit_medium_patch16_reg4_gap_256`, its `sbb_in1k` weights.

* timm/vit_mediumd_patch16_reg4_gap_256.sbb2_e200_in12k: [279.5 MB]
  timm's `vit_mediumd_patch16_reg4_gap_256`, its `sbb2_e200_in12k` weights.

* timm/vit_mediumd_patch16_reg4_gap_256.sbb2_e200_in12k_ft_in1k: [257.2 MB]
  timm's `vit_mediumd_patch16_reg4_gap_256`, its `sbb2_e200_in12k_ft_in1k`
  weights.

* timm/vit_mediumd_patch16_reg4_gap_256.sbb_in12k: [279.5 MB]
  timm's `vit_mediumd_patch16_reg4_gap_256`, its `sbb_in12k` weights.

* timm/vit_mediumd_patch16_reg4_gap_256.sbb_in12k_ft_in1k: [257.2 MB]
  timm's `vit_mediumd_patch16_reg4_gap_256`, its `sbb_in12k_ft_in1k`
  weights.

* timm/vit_mediumd_patch16_reg4_gap_384.sbb2_e200_in12k_ft_in1k: [257.9 MB]
  timm's `vit_mediumd_patch16_reg4_gap_384`, its `sbb2_e200_in12k_ft_in1k`
  weights.

* timm/vit_betwixt_patch16_reg4_gap_256.sbb2_e200_in12k: [270.2 MB]
  timm's `vit_betwixt_patch16_reg4_gap_256`, its `sbb2_e200_in12k` weights.

* timm/vit_betwixt_patch16_reg4_gap_256.sbb2_e200_in12k_ft_in1k: [242.4 MB]
  timm's `vit_betwixt_patch16_reg4_gap_256`, its `sbb2_e200_in12k_ft_in1k`
  weights.

* timm/vit_betwixt_patch16_reg4_gap_256.sbb_in12k: [270.2 MB]
  timm's `vit_betwixt_patch16_reg4_gap_256`, its `sbb_in12k` weights.

* timm/vit_betwixt_patch16_reg4_gap_256.sbb_in12k_ft_in1k: [242.4 MB]
  timm's `vit_betwixt_patch16_reg4_gap_256`, its `sbb_in12k_ft_in1k`
  weights.

* timm/vit_betwixt_patch16_reg4_gap_256.sbb_in1k: [242.4 MB]
  timm's `vit_betwixt_patch16_reg4_gap_256`, its `sbb_in1k` weights.

* timm/vit_betwixt_patch16_reg4_gap_384.sbb2_e200_in12k_ft_in1k: [243.2 MB]
  timm's `vit_betwixt_patch16_reg4_gap_384`, its `sbb2_e200_in12k_ft_in1k`
  weights.

* timm/vit_so150m_patch16_reg4_gap_256.sbb_e250_in12k: [576.2 MB]
  timm's `vit_so150m_patch16_reg4_gap_256`, its `sbb_e250_in12k` weights.

* timm/vit_so150m_patch16_reg4_gap_256.sbb_e250_in12k_ft_in1k: [537.3 MB]
  timm's `vit_so150m_patch16_reg4_gap_256`, its `sbb_e250_in12k_ft_in1k`
  weights.

* timm/vit_so150m_patch16_reg4_gap_384.sbb_e250_in12k_ft_in1k: [538.4 MB]
  timm's `vit_so150m_patch16_reg4_gap_384`, its `sbb_e250_in12k_ft_in1k`
  weights.

* timm/vit_base_patch16_rpn_224.sw_in1k: [346.9 MB]
  timm's `vit_base_patch16_rpn_224`, its `sw_in1k` weights.

* timm/vit_base_patch32_siglip_256.v2_webli: [378.2 MB]
  timm's `vit_base_patch32_siglip_256`, its `v2_webli` weights.

* timm/vit_base_patch16_siglip_224.v2_webli: [371.6 MB]
  timm's `vit_base_patch16_siglip_224`, its `v2_webli` weights.

* timm/vit_base_patch16_siglip_224.webli: [371.6 MB]
  timm's `vit_base_patch16_siglip_224`, its `webli` weights.

* timm/vit_base_patch16_siglip_256.v2_webli: [371.7 MB]
  timm's `vit_base_patch16_siglip_256`, its `v2_webli` weights.

* timm/vit_base_patch16_siglip_256.webli: [371.7 MB]
  timm's `vit_base_patch16_siglip_256`, its `webli` weights.

* timm/vit_base_patch16_siglip_256.webli_i18n: [371.7 MB]
  timm's `vit_base_patch16_siglip_256`, its `webli_i18n` weights.

* timm/vit_base_patch16_siglip_384.v2_webli: [372.7 MB]
  timm's `vit_base_patch16_siglip_384`, its `v2_webli` weights.

* timm/vit_base_patch16_siglip_384.webli: [372.7 MB]
  timm's `vit_base_patch16_siglip_384`, its `webli` weights.

* timm/vit_base_patch16_siglip_512.v2_webli: [374.1 MB]
  timm's `vit_base_patch16_siglip_512`, its `v2_webli` weights.

* timm/vit_base_patch16_siglip_512.webli: [374.1 MB]
  timm's `vit_base_patch16_siglip_512`, its `webli` weights.

* timm/vit_large_patch16_siglip_256.v2_webli: [1.26 GB]
  timm's `vit_large_patch16_siglip_256`, its `v2_webli` weights.

* timm/vit_large_patch16_siglip_256.webli: [1.26 GB]
  timm's `vit_large_patch16_siglip_256`, its `webli` weights.

* timm/vit_large_patch16_siglip_384.v2_webli: [1.27 GB]
  timm's `vit_large_patch16_siglip_384`, its `v2_webli` weights.

* timm/vit_large_patch16_siglip_384.webli: [1.27 GB]
  timm's `vit_large_patch16_siglip_384`, its `webli` weights.

* timm/vit_large_patch16_siglip_512.v2_webli: [1.27 GB]
  timm's `vit_large_patch16_siglip_512`, its `v2_webli` weights.

* timm/vit_so400m_patch16_siglip_256.v2_webli: [1.71 GB]
  timm's `vit_so400m_patch16_siglip_256`, its `v2_webli` weights.

* timm/vit_so400m_patch16_siglip_256.webli_i18n: [1.71 GB]
  timm's `vit_so400m_patch16_siglip_256`, its `webli_i18n` weights.

* timm/vit_so400m_patch16_siglip_384.v2_webli: [1.71 GB]
  timm's `vit_so400m_patch16_siglip_384`, its `v2_webli` weights.

* timm/vit_so400m_patch16_siglip_512.v2_webli: [1.72 GB]
  timm's `vit_so400m_patch16_siglip_512`, its `v2_webli` weights.

* timm/vit_so400m_patch14_siglip_224.v2_webli: [1.71 GB]
  timm's `vit_so400m_patch14_siglip_224`, its `v2_webli` weights.

* timm/vit_so400m_patch14_siglip_224.webli: [1.71 GB]
  timm's `vit_so400m_patch14_siglip_224`, its `webli` weights.

* timm/vit_so400m_patch14_siglip_378.v2_webli: [1.71 GB]
  timm's `vit_so400m_patch14_siglip_378`, its `v2_webli` weights.

* timm/vit_so400m_patch14_siglip_378.webli: [1.71 GB]
  timm's `vit_so400m_patch14_siglip_378`, its `webli` weights.

* timm/vit_so400m_patch14_siglip_378.webli_ft_in1k: [1.72 GB]
  timm's `vit_so400m_patch14_siglip_378`, its `webli_ft_in1k` weights.

* timm/vit_so400m_patch14_siglip_384.webli: [1.71 GB]
  timm's `vit_so400m_patch14_siglip_384`, its `webli` weights.

* timm/vit_giantopt_patch16_siglip_256.v2_webli: [4.65 GB]
  timm's `vit_giantopt_patch16_siglip_256`, its `v2_webli` weights.

* timm/vit_giantopt_patch16_siglip_384.v2_webli: [4.65 GB]
  timm's `vit_giantopt_patch16_siglip_384`, its `v2_webli` weights.

* timm/vit_base_patch32_siglip_gap_256.v2_webli: [349.9 MB]
  timm's `vit_base_patch32_siglip_gap_256`, its `v2_webli` weights.

* timm/vit_base_patch16_siglip_gap_224.v2_webli: [343.2 MB]
  timm's `vit_base_patch16_siglip_gap_224`, its `v2_webli` weights.

* timm/vit_base_patch16_siglip_gap_224.webli: [343.2 MB]
  timm's `vit_base_patch16_siglip_gap_224`, its `webli` weights.

* timm/vit_base_patch16_siglip_gap_256.v2_webli: [343.4 MB]
  timm's `vit_base_patch16_siglip_gap_256`, its `v2_webli` weights.

* timm/vit_base_patch16_siglip_gap_256.webli: [343.4 MB]
  timm's `vit_base_patch16_siglip_gap_256`, its `webli` weights.

* timm/vit_base_patch16_siglip_gap_256.webli_i18n: [343.4 MB]
  timm's `vit_base_patch16_siglip_gap_256`, its `webli_i18n` weights.

* timm/vit_base_patch16_siglip_gap_384.v2_webli: [344.4 MB]
  timm's `vit_base_patch16_siglip_gap_384`, its `v2_webli` weights.

* timm/vit_base_patch16_siglip_gap_384.webli: [344.4 MB]
  timm's `vit_base_patch16_siglip_gap_384`, its `webli` weights.

* timm/vit_base_patch16_siglip_gap_512.v2_webli: [345.7 MB]
  timm's `vit_base_patch16_siglip_gap_512`, its `v2_webli` weights.

* timm/vit_base_patch16_siglip_gap_512.webli: [345.7 MB]
  timm's `vit_base_patch16_siglip_gap_512`, its `webli` weights.

* timm/vit_large_patch16_siglip_gap_256.v2_webli: [1.21 GB]
  timm's `vit_large_patch16_siglip_gap_256`, its `v2_webli` weights.

* timm/vit_large_patch16_siglip_gap_256.webli: [1.21 GB]
  timm's `vit_large_patch16_siglip_gap_256`, its `webli` weights.

* timm/vit_large_patch16_siglip_gap_384.v2_webli: [1.21 GB]
  timm's `vit_large_patch16_siglip_gap_384`, its `v2_webli` weights.

* timm/vit_large_patch16_siglip_gap_384.webli: [1.21 GB]
  timm's `vit_large_patch16_siglip_gap_384`, its `webli` weights.

* timm/vit_large_patch16_siglip_gap_512.v2_webli: [1.22 GB]
  timm's `vit_large_patch16_siglip_gap_512`, its `v2_webli` weights.

* timm/vit_so400m_patch16_siglip_gap_256.v2_webli: [1.65 GB]
  timm's `vit_so400m_patch16_siglip_gap_256`, its `v2_webli` weights.

* timm/vit_so400m_patch16_siglip_gap_256.webli_i18n: [1.65 GB]
  timm's `vit_so400m_patch16_siglip_gap_256`, its `webli_i18n` weights.

* timm/vit_so400m_patch16_siglip_gap_384.v2_webli: [1.65 GB]
  timm's `vit_so400m_patch16_siglip_gap_384`, its `v2_webli` weights.

* timm/vit_so400m_patch16_siglip_gap_512.v2_webli: [1.65 GB]
  timm's `vit_so400m_patch16_siglip_gap_512`, its `v2_webli` weights.

* timm/vit_so400m_patch14_siglip_gap_224.pali2_10b_pt: [1.65 GB]
  timm's `vit_so400m_patch14_siglip_gap_224`, its `pali2_10b_pt` weights.

* timm/vit_so400m_patch14_siglip_gap_224.pali2_3b_pt: [1.65 GB]
  timm's `vit_so400m_patch14_siglip_gap_224`, its `pali2_3b_pt` weights.

* timm/vit_so400m_patch14_siglip_gap_224.pali_mix: [1.65 GB]
  timm's `vit_so400m_patch14_siglip_gap_224`, its `pali_mix` weights.

* timm/vit_so400m_patch14_siglip_gap_224.pali_pt: [1.65 GB]
  timm's `vit_so400m_patch14_siglip_gap_224`, its `pali_pt` weights.

* timm/vit_so400m_patch14_siglip_gap_224.v2_webli: [1.65 GB]
  timm's `vit_so400m_patch14_siglip_gap_224`, its `v2_webli` weights.

* timm/vit_so400m_patch14_siglip_gap_224.webli: [1.65 GB]
  timm's `vit_so400m_patch14_siglip_gap_224`, its `webli` weights.

* timm/vit_so400m_patch14_siglip_gap_378.v2_webli: [1.65 GB]
  timm's `vit_so400m_patch14_siglip_gap_378`, its `v2_webli` weights.

* timm/vit_so400m_patch14_siglip_gap_378.webli: [1.65 GB]
  timm's `vit_so400m_patch14_siglip_gap_378`, its `webli` weights.

* timm/vit_so400m_patch14_siglip_gap_378.webli_ft_in1k: [1.66 GB]
  timm's `vit_so400m_patch14_siglip_gap_378`, its `webli_ft_in1k` weights.

* timm/vit_so400m_patch14_siglip_gap_384.webli: [1.65 GB]
  timm's `vit_so400m_patch14_siglip_gap_384`, its `webli` weights.

* timm/vit_so400m_patch14_siglip_gap_448.pali2_10b_docci: [1.65 GB]
  timm's `vit_so400m_patch14_siglip_gap_448`, its `pali2_10b_docci`
  weights.

* timm/vit_so400m_patch14_siglip_gap_448.pali2_10b_pt: [1.65 GB]
  timm's `vit_so400m_patch14_siglip_gap_448`, its `pali2_10b_pt` weights.

* timm/vit_so400m_patch14_siglip_gap_448.pali2_3b_docci: [1.65 GB]
  timm's `vit_so400m_patch14_siglip_gap_448`, its `pali2_3b_docci` weights.

* timm/vit_so400m_patch14_siglip_gap_448.pali2_3b_pt: [1.65 GB]
  timm's `vit_so400m_patch14_siglip_gap_448`, its `pali2_3b_pt` weights.

* timm/vit_so400m_patch14_siglip_gap_448.pali_mix: [1.65 GB]
  timm's `vit_so400m_patch14_siglip_gap_448`, its `pali_mix` weights.

* timm/vit_so400m_patch14_siglip_gap_448.pali_ocrvqa: [1.65 GB]
  timm's `vit_so400m_patch14_siglip_gap_448`, its `pali_ocrvqa` weights.

* timm/vit_so400m_patch14_siglip_gap_448.pali_pt: [1.65 GB]
  timm's `vit_so400m_patch14_siglip_gap_448`, its `pali_pt` weights.

* timm/vit_so400m_patch14_siglip_gap_448.pali_refcoco_seg: [1.65 GB]
  timm's `vit_so400m_patch14_siglip_gap_448`, its `pali_refcoco_seg`
  weights.

* timm/vit_so400m_patch14_siglip_gap_896.pali2_10b_pt: [1.67 GB]
  timm's `vit_so400m_patch14_siglip_gap_896`, its `pali2_10b_pt` weights.

* timm/vit_so400m_patch14_siglip_gap_896.pali2_3b_pt: [1.67 GB]
  timm's `vit_so400m_patch14_siglip_gap_896`, its `pali2_3b_pt` weights.

* timm/vit_so400m_patch14_siglip_gap_896.pali_ocrvqa: [1.67 GB]
  timm's `vit_so400m_patch14_siglip_gap_896`, its `pali_ocrvqa` weights.

* timm/vit_so400m_patch14_siglip_gap_896.pali_pt: [1.67 GB]
  timm's `vit_so400m_patch14_siglip_gap_896`, its `pali_pt` weights.

* timm/vit_so400m_patch14_siglip_gap_896.pali_refcoco_seg: [1.67 GB]
  timm's `vit_so400m_patch14_siglip_gap_896`, its `pali_refcoco_seg`
  weights.

* timm/vit_giantopt_patch16_siglip_gap_256.v2_webli: [4.54 GB]
  timm's `vit_giantopt_patch16_siglip_gap_256`, its `v2_webli` weights.

* timm/vit_giantopt_patch16_siglip_gap_384.v2_webli: [4.54 GB]
  timm's `vit_giantopt_patch16_siglip_gap_384`, its `v2_webli` weights.

# contract: deit-classifier
# A DeiT image classifier: a timm hub repo's checkpoint (safetensors, or an
# older repo's PyTorch state dict) and `config.json`.
# publisher: timm - pytorch-image-models (timm), Ross Wightman's.

* timm/deit_tiny_patch16_224.fb_in1k: [23.6 MB]
  timm's `deit_tiny_patch16_224`, its `fb_in1k` weights.

* timm/deit_small_patch16_224.fb_in1k: [89.0 MB]
  timm's `deit_small_patch16_224`, its `fb_in1k` weights.

* timm/deit_base_patch16_224.fb_in1k: [347.0 MB]
  timm's `deit_base_patch16_224`, its `fb_in1k` weights.

* timm/deit_base_patch16_384.fb_in1k: [348.2 MB]
  timm's `deit_base_patch16_384`, its `fb_in1k` weights.

* timm/deit_tiny_distilled_patch16_224.fb_in1k: [24.4 MB]
  timm's `deit_tiny_distilled_patch16_224`, its `fb_in1k` weights.

* timm/deit_small_distilled_patch16_224.fb_in1k: [90.5 MB]
  timm's `deit_small_distilled_patch16_224`, its `fb_in1k` weights.

* timm/deit_base_distilled_patch16_224.fb_in1k: [350.1 MB]
  timm's `deit_base_distilled_patch16_224`, its `fb_in1k` weights.

* timm/deit_base_distilled_patch16_384.fb_in1k: [351.3 MB]
  timm's `deit_base_distilled_patch16_384`, its `fb_in1k` weights.

* timm/deit3_small_patch16_224.fb_in1k: [89.0 MB]
  timm's `deit3_small_patch16_224`, its `fb_in1k` weights.

* timm/deit3_small_patch16_224.fb_in22k_ft_in1k: [89.0 MB]
  timm's `deit3_small_patch16_224`, its `fb_in22k_ft_in1k` weights.

* timm/deit3_small_patch16_384.fb_in1k: [89.6 MB]
  timm's `deit3_small_patch16_384`, its `fb_in1k` weights.

* timm/deit3_small_patch16_384.fb_in22k_ft_in1k: [89.6 MB]
  timm's `deit3_small_patch16_384`, its `fb_in22k_ft_in1k` weights.

* timm/deit3_medium_patch16_224.fb_in1k: [156.2 MB]
  timm's `deit3_medium_patch16_224`, its `fb_in1k` weights.

* timm/deit3_medium_patch16_224.fb_in22k_ft_in1k: [156.2 MB]
  timm's `deit3_medium_patch16_224`, its `fb_in22k_ft_in1k` weights.

* timm/deit3_base_patch16_224.fb_in1k: [347.1 MB]
  timm's `deit3_base_patch16_224`, its `fb_in1k` weights.

* timm/deit3_base_patch16_224.fb_in22k_ft_in1k: [347.1 MB]
  timm's `deit3_base_patch16_224`, its `fb_in22k_ft_in1k` weights.

* timm/deit3_base_patch16_384.fb_in1k: [348.3 MB]
  timm's `deit3_base_patch16_384`, its `fb_in1k` weights.

* timm/deit3_base_patch16_384.fb_in22k_ft_in1k: [348.3 MB]
  timm's `deit3_base_patch16_384`, its `fb_in22k_ft_in1k` weights.

* timm/deit3_large_patch16_224.fb_in1k: [1.22 GB]
  timm's `deit3_large_patch16_224`, its `fb_in1k` weights.

* timm/deit3_large_patch16_224.fb_in22k_ft_in1k: [1.22 GB]
  timm's `deit3_large_patch16_224`, its `fb_in22k_ft_in1k` weights.

* timm/deit3_large_patch16_384.fb_in1k: [1.22 GB]
  timm's `deit3_large_patch16_384`, its `fb_in1k` weights.

* timm/deit3_large_patch16_384.fb_in22k_ft_in1k: [1.22 GB]
  timm's `deit3_large_patch16_384`, its `fb_in22k_ft_in1k` weights.

* timm/deit3_huge_patch14_224.fb_in1k: [2.53 GB]
  timm's `deit3_huge_patch14_224`, its `fb_in1k` weights.

* timm/deit3_huge_patch14_224.fb_in22k_ft_in1k: [2.53 GB]
  timm's `deit3_huge_patch14_224`, its `fb_in22k_ft_in1k` weights.

# contract: beit-classifier
# A BEiT image classifier: a timm hub repo's checkpoint (safetensors, or an
# older repo's PyTorch state dict) and `config.json`.
# publisher: timm - pytorch-image-models (timm), Ross Wightman's.

* timm/beit_base_patch16_224.in22k_ft_in22k: [414.0 MB]
  timm's `beit_base_patch16_224`, its `in22k_ft_in22k` weights.

* timm/beit_base_patch16_224.in22k_ft_in22k_in1k: [350.6 MB]
  timm's `beit_base_patch16_224`, its `in22k_ft_in22k_in1k` weights.

* timm/beit_base_patch16_384.in22k_ft_in22k_in1k: [379.7 MB]
  timm's `beit_base_patch16_384`, its `in22k_ft_in22k_in1k` weights.

* timm/beit_large_patch16_224.in22k_ft_in22k: [1.31 GB]
  timm's `beit_large_patch16_224`, its `in22k_ft_in22k` weights.

* timm/beit_large_patch16_224.in22k_ft_in22k_in1k: [1.23 GB]
  timm's `beit_large_patch16_224`, its `in22k_ft_in22k_in1k` weights.

* timm/beit_large_patch16_384.in22k_ft_in22k_in1k: [1.28 GB]
  timm's `beit_large_patch16_384`, its `in22k_ft_in22k_in1k` weights.

* timm/beit_large_patch16_512.in22k_ft_in22k_in1k: [1.43 GB]
  timm's `beit_large_patch16_512`, its `in22k_ft_in22k_in1k` weights.

* timm/beitv2_base_patch16_224.in1k_ft_in1k: [350.6 MB]
  timm's `beitv2_base_patch16_224`, its `in1k_ft_in1k` weights.

* timm/beitv2_base_patch16_224.in1k_ft_in22k: [414.0 MB]
  timm's `beitv2_base_patch16_224`, its `in1k_ft_in22k` weights.

* timm/beitv2_base_patch16_224.in1k_ft_in22k_in1k: [350.6 MB]
  timm's `beitv2_base_patch16_224`, its `in1k_ft_in22k_in1k` weights.

* timm/beitv2_large_patch16_224.in1k_ft_in1k: [1.23 GB]
  timm's `beitv2_large_patch16_224`, its `in1k_ft_in1k` weights.

* timm/beitv2_large_patch16_224.in1k_ft_in22k: [1.31 GB]
  timm's `beitv2_large_patch16_224`, its `in1k_ft_in22k` weights.

* timm/beitv2_large_patch16_224.in1k_ft_in22k_in1k: [1.23 GB]
  timm's `beitv2_large_patch16_224`, its `in1k_ft_in22k_in1k` weights.

# contract: cait-classifier
# A CaiT image classifier: a timm hub repo's checkpoint (safetensors, or an
# older repo's PyTorch state dict) and `config.json`.
# publisher: timm - pytorch-image-models (timm), Ross Wightman's.

* timm/cait_xxs24_224.fb_dist_in1k: [48.6 MB]
  timm's `cait_xxs24_224`, its `fb_dist_in1k` weights.

* timm/cait_xxs24_384.fb_dist_in1k: [48.9 MB]
  timm's `cait_xxs24_384`, its `fb_dist_in1k` weights.

* timm/cait_xxs36_224.fb_dist_in1k: [70.0 MB]
  timm's `cait_xxs36_224`, its `fb_dist_in1k` weights.

* timm/cait_xxs36_384.fb_dist_in1k: [70.3 MB]
  timm's `cait_xxs36_384`, its `fb_dist_in1k` weights.

* timm/cait_xs24_384.fb_dist_in1k: [107.5 MB]
  timm's `cait_xs24_384`, its `fb_dist_in1k` weights.

* timm/cait_s24_224.fb_dist_in1k: [188.5 MB]
  timm's `cait_s24_224`, its `fb_dist_in1k` weights.

* timm/cait_s24_384.fb_dist_in1k: [189.0 MB]
  timm's `cait_s24_384`, its `fb_dist_in1k` weights.

* timm/cait_s36_384.fb_dist_in1k: [274.3 MB]
  timm's `cait_s36_384`, its `fb_dist_in1k` weights.

* timm/cait_m36_384.fb_dist_in1k: [1.09 GB]
  timm's `cait_m36_384`, its `fb_dist_in1k` weights.

* timm/cait_m48_448.fb_dist_in1k: [1.43 GB]
  timm's `cait_m48_448`, its `fb_dist_in1k` weights.

# contract: xcit-classifier
# An XCiT image classifier: a timm hub repo's checkpoint (safetensors, or
# an older repo's PyTorch state dict) and `config.json`.
# publisher: timm - pytorch-image-models (timm), Ross Wightman's.

* timm/xcit_nano_12_p16_224.fb_dist_in1k: [13.0 MB]
  timm's `xcit_nano_12_p16_224`, its `fb_dist_in1k` weights.

* timm/xcit_nano_12_p16_224.fb_in1k: [13.0 MB]
  timm's `xcit_nano_12_p16_224`, its `fb_in1k` weights.

* timm/xcit_nano_12_p16_384.fb_dist_in1k: [13.0 MB]
  timm's `xcit_nano_12_p16_384`, its `fb_dist_in1k` weights.

* timm/xcit_tiny_12_p16_224.fb_dist_in1k: [27.7 MB]
  timm's `xcit_tiny_12_p16_224`, its `fb_dist_in1k` weights.

* timm/xcit_tiny_12_p16_224.fb_in1k: [27.7 MB]
  timm's `xcit_tiny_12_p16_224`, its `fb_in1k` weights.

* timm/xcit_tiny_12_p16_384.fb_dist_in1k: [27.7 MB]
  timm's `xcit_tiny_12_p16_384`, its `fb_dist_in1k` weights.

* timm/xcit_small_12_p16_224.fb_dist_in1k: [105.8 MB]
  timm's `xcit_small_12_p16_224`, its `fb_dist_in1k` weights.

* timm/xcit_small_12_p16_224.fb_in1k: [105.8 MB]
  timm's `xcit_small_12_p16_224`, its `fb_in1k` weights.

* timm/xcit_small_12_p16_384.fb_dist_in1k: [105.8 MB]
  timm's `xcit_small_12_p16_384`, its `fb_dist_in1k` weights.

* timm/xcit_tiny_24_p16_224.fb_dist_in1k: [49.3 MB]
  timm's `xcit_tiny_24_p16_224`, its `fb_dist_in1k` weights.

* timm/xcit_tiny_24_p16_224.fb_in1k: [49.3 MB]
  timm's `xcit_tiny_24_p16_224`, its `fb_in1k` weights.

* timm/xcit_tiny_24_p16_384.fb_dist_in1k: [49.3 MB]
  timm's `xcit_tiny_24_p16_384`, its `fb_dist_in1k` weights.

* timm/xcit_small_24_p16_224.fb_dist_in1k: [191.6 MB]
  timm's `xcit_small_24_p16_224`, its `fb_dist_in1k` weights.

* timm/xcit_small_24_p16_224.fb_in1k: [191.6 MB]
  timm's `xcit_small_24_p16_224`, its `fb_in1k` weights.

* timm/xcit_small_24_p16_384.fb_dist_in1k: [191.6 MB]
  timm's `xcit_small_24_p16_384`, its `fb_dist_in1k` weights.

* timm/xcit_medium_24_p16_224.fb_dist_in1k: [338.5 MB]
  timm's `xcit_medium_24_p16_224`, its `fb_dist_in1k` weights.

* timm/xcit_medium_24_p16_224.fb_in1k: [338.5 MB]
  timm's `xcit_medium_24_p16_224`, its `fb_in1k` weights.

* timm/xcit_medium_24_p16_384.fb_dist_in1k: [338.5 MB]
  timm's `xcit_medium_24_p16_384`, its `fb_dist_in1k` weights.

* timm/xcit_large_24_p16_224.fb_dist_in1k: [757.4 MB]
  timm's `xcit_large_24_p16_224`, its `fb_dist_in1k` weights.

* timm/xcit_large_24_p16_224.fb_in1k: [757.4 MB]
  timm's `xcit_large_24_p16_224`, its `fb_in1k` weights.

* timm/xcit_large_24_p16_384.fb_dist_in1k: [757.4 MB]
  timm's `xcit_large_24_p16_384`, its `fb_dist_in1k` weights.

* timm/xcit_nano_12_p8_224.fb_dist_in1k: [13.0 MB]
  timm's `xcit_nano_12_p8_224`, its `fb_dist_in1k` weights.

* timm/xcit_nano_12_p8_224.fb_in1k: [13.0 MB]
  timm's `xcit_nano_12_p8_224`, its `fb_in1k` weights.

* timm/xcit_nano_12_p8_384.fb_dist_in1k: [13.0 MB]
  timm's `xcit_nano_12_p8_384`, its `fb_dist_in1k` weights.

* timm/xcit_tiny_12_p8_224.fb_dist_in1k: [27.6 MB]
  timm's `xcit_tiny_12_p8_224`, its `fb_dist_in1k` weights.

* timm/xcit_tiny_12_p8_224.fb_in1k: [27.6 MB]
  timm's `xcit_tiny_12_p8_224`, its `fb_in1k` weights.

* timm/xcit_tiny_12_p8_384.fb_dist_in1k: [27.6 MB]
  timm's `xcit_tiny_12_p8_384`, its `fb_dist_in1k` weights.

* timm/xcit_small_12_p8_224.fb_dist_in1k: [105.7 MB]
  timm's `xcit_small_12_p8_224`, its `fb_dist_in1k` weights.

* timm/xcit_small_12_p8_224.fb_in1k: [105.7 MB]
  timm's `xcit_small_12_p8_224`, its `fb_in1k` weights.

* timm/xcit_small_12_p8_384.fb_dist_in1k: [105.7 MB]
  timm's `xcit_small_12_p8_384`, its `fb_dist_in1k` weights.

* timm/xcit_tiny_24_p8_224.fb_dist_in1k: [49.3 MB]
  timm's `xcit_tiny_24_p8_224`, its `fb_dist_in1k` weights.

* timm/xcit_tiny_24_p8_224.fb_in1k: [49.3 MB]
  timm's `xcit_tiny_24_p8_224`, its `fb_in1k` weights.

* timm/xcit_tiny_24_p8_384.fb_dist_in1k: [49.3 MB]
  timm's `xcit_tiny_24_p8_384`, its `fb_dist_in1k` weights.

* timm/xcit_small_24_p8_224.fb_dist_in1k: [191.4 MB]
  timm's `xcit_small_24_p8_224`, its `fb_dist_in1k` weights.

* timm/xcit_small_24_p8_224.fb_in1k: [191.4 MB]
  timm's `xcit_small_24_p8_224`, its `fb_in1k` weights.

* timm/xcit_small_24_p8_384.fb_dist_in1k: [191.4 MB]
  timm's `xcit_small_24_p8_384`, its `fb_dist_in1k` weights.

* timm/xcit_medium_24_p8_224.fb_dist_in1k: [338.2 MB]
  timm's `xcit_medium_24_p8_224`, its `fb_dist_in1k` weights.

* timm/xcit_medium_24_p8_224.fb_in1k: [338.2 MB]
  timm's `xcit_medium_24_p8_224`, its `fb_in1k` weights.

* timm/xcit_medium_24_p8_384.fb_dist_in1k: [338.2 MB]
  timm's `xcit_medium_24_p8_384`, its `fb_dist_in1k` weights.

* timm/xcit_large_24_p8_224.fb_dist_in1k: [756.7 MB]
  timm's `xcit_large_24_p8_224`, its `fb_dist_in1k` weights.

* timm/xcit_large_24_p8_224.fb_in1k: [756.7 MB]
  timm's `xcit_large_24_p8_224`, its `fb_in1k` weights.

* timm/xcit_large_24_p8_384.fb_dist_in1k: [756.7 MB]
  timm's `xcit_large_24_p8_384`, its `fb_dist_in1k` weights.

# contract: swin-v1-classifier
# A Swin V1 image classifier: a timm hub repo's checkpoint (safetensors)
# and `config.json`.
# publisher: timm - pytorch-image-models (timm), Ross Wightman's.

* timm/swin_tiny_patch4_window7_224.ms_in1k: [115.0 MB]
  timm's `swin_tiny_patch4_window7_224`, its `ms_in1k` weights.

* timm/swin_tiny_patch4_window7_224.ms_in22k: [178.4 MB]
  timm's `swin_tiny_patch4_window7_224`, its `ms_in22k` weights.

* timm/swin_tiny_patch4_window7_224.ms_in22k_ft_in1k: [115.0 MB]
  timm's `swin_tiny_patch4_window7_224`, its `ms_in22k_ft_in1k` weights.

* timm/swin_small_patch4_window7_224.ms_in1k: [200.8 MB]
  timm's `swin_small_patch4_window7_224`, its `ms_in1k` weights.

* timm/swin_small_patch4_window7_224.ms_in22k: [264.1 MB]
  timm's `swin_small_patch4_window7_224`, its `ms_in22k` weights.

* timm/swin_small_patch4_window7_224.ms_in22k_ft_in1k: [200.8 MB]
  timm's `swin_small_patch4_window7_224`, its `ms_in22k_ft_in1k` weights.

* timm/swin_base_patch4_window7_224.ms_in1k: [353.4 MB]
  timm's `swin_base_patch4_window7_224`, its `ms_in1k` weights.

* timm/swin_base_patch4_window7_224.ms_in22k: [438.1 MB]
  timm's `swin_base_patch4_window7_224`, its `ms_in22k` weights.

* timm/swin_base_patch4_window7_224.ms_in22k_ft_in1k: [353.4 MB]
  timm's `swin_base_patch4_window7_224`, its `ms_in22k_ft_in1k` weights.

* timm/swin_base_patch4_window12_384.ms_in1k: [366.0 MB]
  timm's `swin_base_patch4_window12_384`, its `ms_in1k` weights.

* timm/swin_base_patch4_window12_384.ms_in22k: [450.7 MB]
  timm's `swin_base_patch4_window12_384`, its `ms_in22k` weights.

* timm/swin_base_patch4_window12_384.ms_in22k_ft_in1k: [366.0 MB]
  timm's `swin_base_patch4_window12_384`, its `ms_in22k_ft_in1k` weights.

* timm/swin_large_patch4_window7_224.ms_in22k: [915.9 MB]
  timm's `swin_large_patch4_window7_224`, its `ms_in22k` weights.

* timm/swin_large_patch4_window7_224.ms_in22k_ft_in1k: [788.5 MB]
  timm's `swin_large_patch4_window7_224`, its `ms_in22k_ft_in1k` weights.

* timm/swin_large_patch4_window12_384.ms_in22k: [928.7 MB]
  timm's `swin_large_patch4_window12_384`, its `ms_in22k` weights.

* timm/swin_large_patch4_window12_384.ms_in22k_ft_in1k: [801.3 MB]
  timm's `swin_large_patch4_window12_384`, its `ms_in22k_ft_in1k` weights.

* timm/swin_s3_tiny_224.ms_in1k: [116.8 MB]
  timm's `swin_s3_tiny_224`, its `ms_in1k` weights.

* timm/swin_s3_small_224.ms_in1k: [209.6 MB]
  timm's `swin_s3_small_224`, its `ms_in1k` weights.

* timm/swin_s3_base_224.ms_in1k: [295.4 MB]
  timm's `swin_s3_base_224`, its `ms_in1k` weights.

# contract: swin-v2-classifier
# A Swin V2 image classifier: a timm hub repo's checkpoint (safetensors)
# and `config.json`.
# publisher: timm - pytorch-image-models (timm), Ross Wightman's.

* timm/swinv2_tiny_window16_256.ms_in1k: [119.4 MB]
  timm's `swinv2_tiny_window16_256`, its `ms_in1k` weights.

* timm/swinv2_tiny_window8_256.ms_in1k: [115.7 MB]
  timm's `swinv2_tiny_window8_256`, its `ms_in1k` weights.

* timm/swinv2_small_window16_256.ms_in1k: [205.0 MB]
  timm's `swinv2_small_window16_256`, its `ms_in1k` weights.

* timm/swinv2_small_window8_256.ms_in1k: [201.6 MB]
  timm's `swinv2_small_window8_256`, its `ms_in1k` weights.

* timm/swinv2_base_window16_256.ms_in1k: [357.7 MB]
  timm's `swinv2_base_window16_256`, its `ms_in1k` weights.

* timm/swinv2_base_window8_256.ms_in1k: [354.4 MB]
  timm's `swinv2_base_window8_256`, its `ms_in1k` weights.

* timm/swinv2_base_window12_192.ms_in22k: [438.8 MB]
  timm's `swinv2_base_window12_192`, its `ms_in22k` weights.

* timm/swinv2_base_window12to16_192to256.ms_in22k_ft_in1k: [357.7 MB]
  timm's `swinv2_base_window12to16_192to256`, its `ms_in22k_ft_in1k`
  weights.

* timm/swinv2_base_window12to24_192to384.ms_in22k_ft_in1k: [379.0 MB]
  timm's `swinv2_base_window12to24_192to384`, its `ms_in22k_ft_in1k`
  weights.

* timm/swinv2_large_window12_192.ms_in22k: [916.8 MB]
  timm's `swinv2_large_window12_192`, its `ms_in22k` weights.

* timm/swinv2_large_window12to16_192to256.ms_in22k_ft_in1k: [793.0 MB]
  timm's `swinv2_large_window12to16_192to256`, its `ms_in22k_ft_in1k`
  weights.

* timm/swinv2_large_window12to24_192to384.ms_in22k_ft_in1k: [814.3 MB]
  timm's `swinv2_large_window12to24_192to384`, its `ms_in22k_ft_in1k`
  weights.

# bunsen-tool images detect ...
# Object Detection

# contract: yolo-detector
# A YOLO object detector: an Ultralytics release file (a pickled module,
# its weights in fp16) in the geometry its build states.
# publisher: ultralytics - Ultralytics, the YOLO releases' publisher.

* ultralytics/yolov8n: [6.5 MB f16]
  Ultralytics YOLOv8n (nano), a COCO 80-class object detector.

* ultralytics/yolov8s: [22.6 MB f16]
  Ultralytics YOLOv8s (small), a COCO 80-class object detector.

* ultralytics/yolov8m: [52.1 MB f16]
  Ultralytics YOLOv8m (medium), a COCO 80-class object detector.

* ultralytics/yolov8l: [87.8 MB f16]
  Ultralytics YOLOv8l (large), a COCO 80-class object detector.

* ultralytics/yolov8x: [136.9 MB f16]
  Ultralytics YOLOv8x (extra large), a COCO 80-class object detector.

* ultralytics/yolo11n: [5.6 MB f16]
  Ultralytics YOLO11n (nano), a COCO 80-class object detector.

* ultralytics/yolo11s: [19.3 MB f16]
  Ultralytics YOLO11s (small), a COCO 80-class object detector.

* ultralytics/yolo11m: [40.7 MB f16]
  Ultralytics YOLO11m (medium), a COCO 80-class object detector.

* ultralytics/yolo11l: [51.4 MB f16]
  Ultralytics YOLO11l (large), a COCO 80-class object detector.

* ultralytics/yolo11x: [114.6 MB f16]
  Ultralytics YOLO11x (extra-large), a COCO 80-class object detector.

* ultralytics/yolo26n: [5.5 MB f16]
  Ultralytics YOLO26n (nano), a COCO 80-class object detector.

* ultralytics/yolo26s: [20.4 MB f16]
  Ultralytics YOLO26s (small), a COCO 80-class object detector.

* ultralytics/yolo26m: [44.3 MB f16]
  Ultralytics YOLO26m (medium), a COCO 80-class object detector.

* ultralytics/yolo26l: [53.2 MB f16]
  Ultralytics YOLO26l (large), a COCO 80-class object detector.

* ultralytics/yolo26x: [118.7 MB f16]
  Ultralytics YOLO26x (extra-large), a COCO 80-class object detector.

* ultralytics/yolo26n-seg: [6.7 MB f16]
  Ultralytics YOLO26n-seg (nano), a COCO 80-class instance segmenter.

* ultralytics/yolo26s-seg: [23.5 MB f16]
  Ultralytics YOLO26s-seg (small), a COCO 80-class instance segmenter.

* ultralytics/yolo26m-seg: [54.8 MB f16]
  Ultralytics YOLO26m-seg (medium), a COCO 80-class instance segmenter.

* ultralytics/yolo26l-seg: [63.7 MB f16]
  Ultralytics YOLO26l-seg (large), a COCO 80-class instance segmenter.

* ultralytics/yolo26x-seg: [142.1 MB f16]
  Ultralytics YOLO26x-seg (extra-large), a COCO 80-class instance
  segmenter.

# bunsen-tool images segment ...
# Semantic Segmentation

# contract: yolo-semantic-segmenter
# A YOLO semantic segmenter: an Ultralytics release file (a pickled module,
# its weights in fp16) in the geometry its build states.
# publisher: ultralytics - Ultralytics, the YOLO releases' publisher.

* ultralytics/yolo26n-sem: [3.5 MB f16]
  Ultralytics YOLO26n-sem (nano), a Cityscapes 19-class semantic segmenter.

* ultralytics/yolo26s-sem: [13.3 MB f16]
  Ultralytics YOLO26s-sem (small), a Cityscapes 19-class semantic
  segmenter.

* ultralytics/yolo26m-sem: [28.9 MB f16]
  Ultralytics YOLO26m-sem (medium), a Cityscapes 19-class semantic
  segmenter.

* ultralytics/yolo26l-sem: [36.2 MB f16]
  Ultralytics YOLO26l-sem (large), a Cityscapes 19-class semantic
  segmenter.

* ultralytics/yolo26x-sem: [80.8 MB f16]
  Ultralytics YOLO26x-sem (extra-large), a Cityscapes 19-class semantic
  segmenter.

# bunsen-tool images depth ...
# Depth Estimation

# contract: yolo-depth-estimator
# A YOLO depth estimator: an Ultralytics release file (a pickled module,
# its weights in fp16) in the geometry its build states.
# publisher: ultralytics - Ultralytics, the YOLO releases' publisher.

* ultralytics/yolo26n-depth: [13.0 MB f16]
  Ultralytics YOLO26n-depth (nano), a monocular depth estimator, in metres.

* ultralytics/yolo26s-depth: [26.8 MB f16]
  Ultralytics YOLO26s-depth (small), a monocular depth estimator, in
  metres.

* ultralytics/yolo26m-depth: [46.9 MB f16]
  Ultralytics YOLO26m-depth (medium), a monocular depth estimator, in
  metres.

* ultralytics/yolo26l-depth: [55.9 MB f16]
  Ultralytics YOLO26l-depth (large), a monocular depth estimator, in
  metres.

* ultralytics/yolo26x-depth: [114.6 MB f16]
  Ultralytics YOLO26x-depth (extra-large), a monocular depth estimator, in
  metres.

# contract: depth-anything
# A Depth Anything depth estimator: a `transformers`
# `DepthAnythingForDepthEstimation` checkpoint (a Hub `-hf` repo's
# `model.safetensors`) and its `config.json`, or an upstream Video Depth
# Anything checkpoint (a `.pth` state dict) in the geometry its build
# states.
# publisher: depth-anything - Depth Anything's authors (the `depth-anything` Hub organisation).

* depth-anything/depth-anything-v2/depth-anything-v2-small: [99.2 MB f32]
  Depth Anything V2 Small: relative depth, a ViT-S/14 encoder (24.8M
  parameters).

* depth-anything/depth-anything-v2/depth-anything-v2-base: [389.9 MB f32]
  Depth Anything V2 Base: relative depth, a ViT-B/14 encoder (97.5M
  parameters).

* depth-anything/depth-anything-v2/depth-anything-v2-large: [1.34 GB f32]
  Depth Anything V2 Large: relative depth, a ViT-L/14 encoder (335.3M
  parameters).

* depth-anything/depth-anything-v2/depth-anything-v2-metric-indoor-small: [99.2 MB f32]
  Depth Anything V2 Metric Indoor Small: indoor metric depth to 20 metres
  (fine-tuned on Hypersim), a ViT-S/14 encoder (24.8M parameters).

* depth-anything/depth-anything-v2/depth-anything-v2-metric-indoor-base: [389.9 MB f32]
  Depth Anything V2 Metric Indoor Base: indoor metric depth to 20 metres
  (fine-tuned on Hypersim), a ViT-B/14 encoder (97.5M parameters).

* depth-anything/depth-anything-v2/depth-anything-v2-metric-indoor-large: [1.34 GB f32]
  Depth Anything V2 Metric Indoor Large: indoor metric depth to 20 metres
  (fine-tuned on Hypersim), a ViT-L/14 encoder (335.3M parameters).

* depth-anything/depth-anything-v2/depth-anything-v2-metric-outdoor-small: [99.2 MB f32]
  Depth Anything V2 Metric Outdoor Small: outdoor metric depth to 80 metres
  (fine-tuned on Virtual KITTI 2), a ViT-S/14 encoder (24.8M parameters).

* depth-anything/depth-anything-v2/depth-anything-v2-metric-outdoor-base: [389.9 MB f32]
  Depth Anything V2 Metric Outdoor Base: outdoor metric depth to 80 metres
  (fine-tuned on Virtual KITTI 2), a ViT-B/14 encoder (97.5M parameters).

* depth-anything/depth-anything-v2/depth-anything-v2-metric-outdoor-large: [1.34 GB f32]
  Depth Anything V2 Metric Outdoor Large: outdoor metric depth to 80 metres
  (fine-tuned on Virtual KITTI 2), a ViT-L/14 encoder (335.3M parameters).

* depth-anything/video-depth-anything/video-depth-anything-small: [116.4 MB f32]
  Video Depth Anything Small: relative depth over clips of 32 frames, a
  ViT-S/14 encoder (28.4M parameters).

* depth-anything/video-depth-anything/video-depth-anything-base: [458.2 MB f32]
  Video Depth Anything Base: relative depth over clips of 32 frames, a
  ViT-B/14 encoder (113.1M parameters).

* depth-anything/video-depth-anything/video-depth-anything-large: [1.54 GB f32]
  Video Depth Anything Large: relative depth over clips of 32 frames, a
  ViT-L/14 encoder (381.8M parameters).

* depth-anything/video-depth-anything/metric-video-depth-anything-small: [116.4 MB f32]
  Metric Video Depth Anything Small: depth in metres over clips of 32
  frames (trained on Virtual KITTI and IRS), a ReLU head, a ViT-S/14
  encoder (28.4M parameters).

* depth-anything/video-depth-anything/metric-video-depth-anything-base: [458.2 MB f32]
  Metric Video Depth Anything Base: depth in metres over clips of 32 frames
  (trained on Virtual KITTI and IRS), a ReLU head, a ViT-B/14 encoder
  (113.1M parameters).

* depth-anything/video-depth-anything/metric-video-depth-anything-large: [1.54 GB f32]
  Metric Video Depth Anything Large: depth in metres over clips of 32
  frames (trained on Virtual KITTI and IRS), a ReLU head, a ViT-L/14
  encoder (381.8M parameters).

# bunsen-tool language chat ...
# Chat and Text Generation

# contract: qwen3-lm
# A Qwen3 causal LM, dense or a mixture of experts, as transformers lays it
# out: its geometry from `config.json`.
# publisher: qwen - Qwen, Alibaba Cloud's model team.

* qwen/qwen3/qwen3-0.6b: [1.51 GB bf16; {thinking: *thinking|no-thinking}]
  Qwen3-0.6B: thinking and non-thinking chat.

* qwen/qwen3/qwen3-0.6b-base: [1.20 GB bf16; {thinking: no-thinking}]
  Qwen3-0.6B-Base: the pretrained model, no chat tuning.

* qwen/qwen3/qwen3-1.7b: [4.07 GB bf16; {thinking: *thinking|no-thinking}]
  Qwen3-1.7B: thinking and non-thinking chat.

* qwen/qwen3/qwen3-1.7b-base: [3.45 GB bf16; {thinking: no-thinking}]
  Qwen3-1.7B-Base: the pretrained model, no chat tuning.

* qwen/qwen3/qwen3-4b: [8.06 GB bf16; {thinking: *thinking|no-thinking}]
  Qwen3-4B: thinking and non-thinking chat.

* qwen/qwen3/qwen3-4b-base: [8.05 GB bf16; {thinking: no-thinking}]
  Qwen3-4B-Base: the pretrained model, no chat tuning.

* qwen/qwen3/qwen3-4b-instruct-2507: [8.06 GB bf16; {thinking: no-thinking}]
  Qwen3-4B-Instruct-2507: non-thinking chat, 256K context.

* qwen/qwen3/qwen3-4b-thinking-2507: [8.06 GB bf16; {thinking: thinking}]
  Qwen3-4B-Thinking-2507: thinking chat, 256K context.

* qwen/qwen3/qwen3-8b: [16.39 GB bf16; {thinking: *thinking|no-thinking}]
  Qwen3-8B: thinking and non-thinking chat.

* qwen/qwen3/qwen3-8b-base: [16.39 GB bf16; {thinking: no-thinking}]
  Qwen3-8B-Base: the pretrained model, no chat tuning.

* qwen/qwen3/qwen3-30b-a3b: [61.08 GB bf16; {thinking: *thinking|no-thinking}]
  Qwen3-30B-A3B: a mixture of 128 experts, 3B active; thinking and
  non-thinking chat.

* qwen/qwen3/qwen3-30b-a3b-base: [61.08 GB bf16; {thinking: no-thinking}]
  Qwen3-30B-A3B-Base: the pretrained mixture of experts, no chat tuning.

* qwen/qwen3/qwen3-30b-a3b-instruct-2507: [61.08 GB bf16; {thinking: no-thinking}]
  Qwen3-30B-A3B-Instruct-2507: a mixture of experts; non-thinking chat,
  256K context.

* qwen/qwen3/qwen3-30b-a3b-thinking-2507: [61.08 GB bf16; {thinking: thinking}]
  Qwen3-30B-A3B-Thinking-2507: a mixture of experts; thinking chat, 256K
  context.

* qwen/qwen3/qwen3-coder-30b-a3b-instruct: [61.08 GB bf16; {thinking: no-thinking}]
  Qwen3-Coder-30B-A3B-Instruct: a mixture of experts for agentic coding;
  non-thinking chat, 256K context.

* qwen/qwen3/qwen3-235b-a22b: [470.21 GB bf16; {thinking: *thinking|no-thinking}]
  Qwen3-235B-A22B: a mixture of 128 experts, 22B active; thinking and
  non-thinking chat. 470 GB in bf16.

* qwen/qwen3/qwen3-coder-480b-a35b-instruct: [960.32 GB bf16; {thinking: no-thinking}]
  Qwen3-Coder-480B-A35B-Instruct: a mixture of 160 experts, 35B active, for
  agentic coding; non-thinking chat, 256K context. 960 GB in bf16.

* qwen/qwen3/qwen3-4b-saferl: [8.06 GB bf16; {thinking: *thinking|no-thinking}]
  Qwen3-4B-SafeRL: Qwen3-4B tuned for safety by reinforcement learning,
  thinking and non-thinking chat.

* qwen/qwen3/qwen3guard-gen-0.6b: [1.51 GB bf16; {thinking: no-thinking}]
  Qwen3Guard-Gen-0.6B: safety moderation, rating a prompt or a reply Safe,
  Unsafe or Controversial, with its categories.

* qwen/qwen3/qwen3guard-gen-4b: [8.83 GB bf16; {thinking: no-thinking}]
  Qwen3Guard-Gen-4B: safety moderation, rating a prompt or a reply Safe,
  Unsafe or Controversial, with its categories.

* qwen/qwen3/qwen3guard-gen-8b: [16.39 GB bf16; {thinking: no-thinking}]
  Qwen3Guard-Gen-8B: safety moderation, rating a prompt or a reply Safe,
  Unsafe or Controversial, with its categories.

# contract: qwen3.5-lm
# A Qwen3.5 checkpoint's text model, dense or a mixture of experts, as
# transformers lays it out: its geometry from `config.json`.
# publisher: qwen - Qwen, Alibaba Cloud's model team.

* qwen/qwen3.5/qwen3.5-0.8b: [1.76 GB bf16; {thinking: thinking|*no-thinking}]
  Qwen3.5-0.8B: thinking and non-thinking chat (its text model).

* qwen/qwen3.5/qwen3.5-0.8b-base: [1.76 GB bf16; {thinking: no-thinking}]
  Qwen3.5-0.8B-Base: the pretrained model, no chat tuning (its text model).

* qwen/qwen3.5/qwen3.5-2b: [4.56 GB bf16; {thinking: thinking|*no-thinking}]
  Qwen3.5-2B: thinking and non-thinking chat (its text model).

* qwen/qwen3.5/qwen3.5-2b-base: [4.56 GB bf16; {thinking: no-thinking}]
  Qwen3.5-2B-Base: the pretrained model, no chat tuning (its text model).

* qwen/qwen3.5/qwen3.5-4b: [9.33 GB bf16; {thinking: *thinking|no-thinking}]
  Qwen3.5-4B: thinking and non-thinking chat (its text model).

* qwen/qwen3.5/qwen3.5-4b-base: [9.33 GB bf16; {thinking: no-thinking}]
  Qwen3.5-4B-Base: the pretrained model, no chat tuning (its text model).

* qwen/qwen3.5/qwen3.5-9b: [19.32 GB bf16; {thinking: *thinking|no-thinking}]
  Qwen3.5-9B: thinking and non-thinking chat (its text model).

* qwen/qwen3.5/qwen3.5-9b-base: [19.32 GB bf16; {thinking: no-thinking}]
  Qwen3.5-9B-Base: the pretrained model, no chat tuning (its text model).

* qwen/qwen3.5/qwen3.5-27b: [55.58 GB bf16; {thinking: *thinking|no-thinking}]
  Qwen3.5-27B: thinking and non-thinking chat (its text model); 54 GB in
  bf16, more than a card holds.

* qwen/qwen3.5/qwen3.5-35b-a3b: [71.92 GB bf16; {thinking: *thinking|no-thinking}]
  Qwen3.5-35B-A3B: a mixture of 256 experts, 3B active; thinking and
  non-thinking chat (its text model); 72 GB in bf16, more than a card
  holds.

* qwen/qwen3.5/qwen3.5-35b-a3b-base: [71.92 GB bf16; {thinking: no-thinking}]
  Qwen3.5-35B-A3B-Base: the pretrained model, no chat tuning (its text
  model).

* qwen/qwen3.5/qwen3.5-122b-a10b: [250.19 GB bf16; {thinking: *thinking|no-thinking}]
  Qwen3.5-122B-A10B: a mixture of 256 experts, 10B active; thinking and
  non-thinking chat (its text model). 250 GB in bf16.

* qwen/qwen3.5/qwen3.5-397b-a17b: [806.81 GB bf16; {thinking: *thinking|no-thinking}]
  Qwen3.5-397B-A17B: a mixture of 512 experts, 17B active; thinking and
  non-thinking chat (its text model). 807 GB in bf16.

# contract: gemma-lm
# A Gemma 1, 2 or 3 text model, as transformers lays it out: its geometry
# from `config.json`.
# publisher: gemma - Google's Gemma models, from their unsloth/ mirrors.

* gemma/gemma/gemma-3-270m: [570.8 MB bf16; {thinking: no-thinking}]
  Gemma 3 270M: the pretrained model.

* gemma/gemma/gemma-3-270m-it: [570.8 MB bf16; {thinking: no-thinking}]
  Gemma 3 270M, instruction-tuned.

* gemma/gemma/gemma-3-1b-pt: [2.03 GB bf16; {thinking: no-thinking}]
  Gemma 3 1B: the pretrained model.

* gemma/gemma/gemma-3-1b-it: [2.03 GB bf16; {thinking: no-thinking}]
  Gemma 3 1B, instruction-tuned.

* gemma/gemma/gemma-3-4b-pt: [8.63 GB bf16; {thinking: no-thinking}]
  Gemma 3 4B: the pretrained model's text model.

* gemma/gemma/gemma-3-4b-it: [8.63 GB bf16; {thinking: no-thinking}]
  Gemma 3 4B, instruction-tuned: its text model.

* gemma/gemma/gemma-2-2b: [5.25 GB bf16; {thinking: no-thinking}]
  Gemma 2 2B: the pretrained model, stored in f32.

* gemma/gemma/gemma-2-2b-it: [5.25 GB bf16; {thinking: no-thinking}]
  Gemma 2 2B, instruction-tuned.

* gemma/gemma/gemma-2-9b: [18.52 GB bf16; {thinking: no-thinking}]
  Gemma 2 9B: the pretrained model.

* gemma/gemma/gemma-2-9b-it: [18.50 GB bf16; {thinking: no-thinking}]
  Gemma 2 9B, instruction-tuned.

* gemma/gemma/gemma-2b: [5.03 GB bf16; {thinking: no-thinking}]
  Gemma 2B (Gemma 1): the pretrained model.

* gemma/gemma/gemma-2b-it: [5.03 GB bf16; {thinking: no-thinking}]
  Gemma 2B (Gemma 1), instruction-tuned.

* gemma/gemma/gemma-7b: [17.11 GB bf16; {thinking: no-thinking}]
  Gemma 7B (Gemma 1): the pretrained model.

* gemma/gemma/gemma-7b-it: [17.09 GB bf16; {thinking: no-thinking}]
  Gemma 7B (Gemma 1), instruction-tuned.

# contract: llama-lm
# A Llama causal LM, as transformers lays it out (`LlamaForCausalLM`): its
# geometry from `config.json`.
# publisher: meta - Meta, Llama's authors.

* meta/llama/llama-2-7b: [13.48 GB f16; {thinking: no-thinking}]
  Llama 2 7B: the pretrained model.

* meta/llama/llama-2-7b-chat: [13.48 GB f16; {thinking: no-thinking}]
  Llama 2 7B Chat: dialogue, as the `[INST]` turn format.

* meta/llama/llama-2-13b: [26.03 GB f16; {thinking: no-thinking}]
  Llama 2 13B: the pretrained model.

* meta/llama/llama-2-13b-chat: [26.03 GB f16; {thinking: no-thinking}]
  Llama 2 13B Chat: dialogue, as the `[INST]` turn format.

* meta/llama/llama-3-8b: [16.07 GB bf16; {thinking: no-thinking}]
  Llama 3 8B: the pretrained model.

* meta/llama/llama-3-8b-instruct: [16.07 GB bf16; {thinking: no-thinking}]
  Llama 3 8B Instruct: dialogue.

* meta/llama/llama-3.1-8b: [16.07 GB bf16; {thinking: no-thinking}]
  Llama 3.1 8B: the pretrained model, multilingual, 128K positions.

* meta/llama/llama-3.1-8b-instruct: [16.07 GB bf16; {thinking: no-thinking}]
  Llama 3.1 8B Instruct: multilingual dialogue and tool use, 128K
  positions.

* meta/llama/llama-3.2-1b: [2.48 GB bf16; {thinking: no-thinking}]
  Llama 3.2 1B: the pretrained model, multilingual.

* meta/llama/llama-3.2-1b-instruct: [2.48 GB bf16; {thinking: no-thinking}]
  Llama 3.2 1B Instruct: multilingual dialogue and tool use.

* meta/llama/llama-3.2-3b: [6.43 GB bf16; {thinking: no-thinking}]
  Llama 3.2 3B: the pretrained model, multilingual.

* meta/llama/llama-3.2-3b-instruct: [6.43 GB bf16; {thinking: no-thinking}]
  Llama 3.2 3B Instruct: multilingual dialogue and tool use.

* meta/llama/llama-guard-3-1b: [3.01 GB bf16; {thinking: no-thinking}]
  Llama Guard 3 1B: safety moderation, rating a prompt or a reply safe or
  unsafe, with its categories.

* meta/llama/llama-guard-3-8b: [16.07 GB bf16; {thinking: no-thinking}]
  Llama Guard 3 8B: safety moderation, rating a prompt or a reply safe or
  unsafe, with its categories.

# contract: nanochat-lm
# A nanochat GPT, as upstream's training run writes it: its geometry from
# the run's `meta_*.json`.
# publisher: nanochat-students - nanochat-students, who publish nanochat training runs.

* nanochat-students/base-d20: [2.08 GB bf16; {thinking: no-thinking}]
  - nanochat-d20-base
  nanochat-students' d20 after pretraining (step 21400): upstream's 2025
  model, 561M, base.

* nanochat-students/mid-d20: [2.08 GB bf16; {thinking: no-thinking}]
  - nanochat-d20-mid
  nanochat-students' d20 after midtraining (step 765): upstream's 2025
  model, 561M, chat format.

* nanochat-students/rl-d20: [2.08 GB bf16; {thinking: no-thinking}]
  - nanochat-d20-rl
  nanochat-students' d20 after its RL stage (step 650): upstream's 2025
  model, 561M, chat.

# publisher: nitishpandey04 - nitishpandey04, who publishes nanochat training runs.

* nitishpandey04/nanochat-d18-base: [2.05 GB; {thinking: no-thinking}]
  nitishpandey04's d18 after pretraining (step 3712): upstream's 2026
  model, 702M, base.

* nitishpandey04/nanochat-d18-sft: [2.05 GB; {thinking: no-thinking}]
  nitishpandey04's d18 after SFT (step 478): upstream's 2026 model, 702M,
  chat.

# contract: olmicro-lm
# An Olmicro causal LM, as its checkpoints' transformers remote code lays
# it out (`OlmicroForCausalLM`): its geometry from `config.json`.
# publisher: allenai - Ai2, the Allen Institute for AI, OLMo's authors.

* allenai/olmicro/olmicro-275m-base: [558.1 MB; {thinking: no-thinking}]
  Olmicro 275M: the base model, 10 layers of width 640, after its
  long-context extension.

* allenai/olmicro/olmicro-450m-base: [915.5 MB; {thinking: no-thinking}]
  Olmicro 450M: the base model, 15 layers of width 768, after its
  long-context extension.

* allenai/olmicro/olmicro-810m-base: [1.63 GB; {thinking: no-thinking}]
  Olmicro 810M: the base model, 15 layers of width 1024, after its
  long-context extension.

* allenai/olmicro/olmicro-1.4b-base: [2.85 GB; {thinking: no-thinking}]
  Olmicro 1.4B: the base model, 20 layers of width 1280, after its
  long-context extension.

* allenai/olmicro/olmicro-2.7b-base: [5.38 GB; {thinking: no-thinking}]
  Olmicro 2.7B: the base model, 30 layers of width 1536, after its
  long-context extension.

# contract: olmoe-lm
# An OLMoE causal LM, as transformers lays it out (`OlmoeForCausalLM`), its
# experts stored one tensor per expert: its geometry from `config.json`.
# publisher: allenai - Ai2, the Allen Institute for AI, OLMo's authors.

* allenai/olmoe/olmoe-1b-7b-0924: [13.84 GB bf16; {thinking: no-thinking}]
  OLMoE-1B-7B-0924: the base model, a mixture of 64 experts, 8 per token
  (1.3B parameters active of 6.9B). Its training checkpoints,
  `step<n>-tokens<m>B`, are its revisions.

* allenai/olmoe/olmoe-1b-7b-0924-sft: [13.84 GB bf16; {thinking: no-thinking}]
  OLMoE-1B-7B-0924-SFT: the 0924 base model, instruction-tuned; chat.

* allenai/olmoe/olmoe-1b-7b-0924-instruct: [13.84 GB bf16; {thinking: no-thinking}]
  OLMoE-1B-7B-0924-Instruct: the 0924 SFT model after DPO; chat. Its KTO
  and other variants are its revisions.

* allenai/olmoe/olmoe-1b-7b-0125: [27.68 GB f32; {thinking: no-thinking}]
  OLMoE-1B-7B-0125: the January 2025 base model, stored in f32. Its stage-2
  ingredient checkpoints are its revisions.

* allenai/olmoe/olmoe-1b-7b-0125-dpo: [13.84 GB bf16; {thinking: no-thinking}]
  OLMoE-1B-7B-0125-DPO: the 0125 base model, instruction-tuned and then
  DPO'd; chat.

* allenai/olmoe/olmoe-1b-7b-0125-instruct: [13.84 GB bf16; {thinking: no-thinking}]
  OLMoE-1B-7B-0125-Instruct: the 0125 DPO model after RLVR; chat. Its RL
  steps are its revisions.

# contract: mllama-lm
# A Llama 3.2 Vision model, as transformers lays it out
# (`MllamaForConditionalGeneration`): its geometry from `config.json`.
# publisher: meta - Meta, Llama's authors.

* meta/mllama/llama-3.2-11b-vision: [21.30 GB bf16; {thinking: no-thinking}]
  Llama 3.2 11B Vision: the pretrained model, images (448-pixel tiles) and
  text in, text out.

* meta/mllama/llama-3.2-11b-vision-instruct: [21.35 GB bf16; {thinking: no-thinking}]
  Llama 3.2 11B Vision Instruct: dialogue about images (560-pixel tiles)
  and text.

# bunsen-tool language generate ...
# Text Continuation

# contract: qwen3-lm
# A Qwen3 causal LM, dense or a mixture of experts, as transformers lays it
# out: its geometry from `config.json`.
# publisher: qwen - Qwen, Alibaba Cloud's model team.

* qwen/qwen3/qwen3-0.6b: [1.51 GB bf16; {thinking: *thinking|no-thinking}]
  Qwen3-0.6B: thinking and non-thinking chat.

* qwen/qwen3/qwen3-0.6b-base: [1.20 GB bf16; {thinking: no-thinking}]
  Qwen3-0.6B-Base: the pretrained model, no chat tuning.

* qwen/qwen3/qwen3-1.7b: [4.07 GB bf16; {thinking: *thinking|no-thinking}]
  Qwen3-1.7B: thinking and non-thinking chat.

* qwen/qwen3/qwen3-1.7b-base: [3.45 GB bf16; {thinking: no-thinking}]
  Qwen3-1.7B-Base: the pretrained model, no chat tuning.

* qwen/qwen3/qwen3-4b: [8.06 GB bf16; {thinking: *thinking|no-thinking}]
  Qwen3-4B: thinking and non-thinking chat.

* qwen/qwen3/qwen3-4b-base: [8.05 GB bf16; {thinking: no-thinking}]
  Qwen3-4B-Base: the pretrained model, no chat tuning.

* qwen/qwen3/qwen3-4b-instruct-2507: [8.06 GB bf16; {thinking: no-thinking}]
  Qwen3-4B-Instruct-2507: non-thinking chat, 256K context.

* qwen/qwen3/qwen3-4b-thinking-2507: [8.06 GB bf16; {thinking: thinking}]
  Qwen3-4B-Thinking-2507: thinking chat, 256K context.

* qwen/qwen3/qwen3-8b: [16.39 GB bf16; {thinking: *thinking|no-thinking}]
  Qwen3-8B: thinking and non-thinking chat.

* qwen/qwen3/qwen3-8b-base: [16.39 GB bf16; {thinking: no-thinking}]
  Qwen3-8B-Base: the pretrained model, no chat tuning.

* qwen/qwen3/qwen3-30b-a3b: [61.08 GB bf16; {thinking: *thinking|no-thinking}]
  Qwen3-30B-A3B: a mixture of 128 experts, 3B active; thinking and
  non-thinking chat.

* qwen/qwen3/qwen3-30b-a3b-base: [61.08 GB bf16; {thinking: no-thinking}]
  Qwen3-30B-A3B-Base: the pretrained mixture of experts, no chat tuning.

* qwen/qwen3/qwen3-30b-a3b-instruct-2507: [61.08 GB bf16; {thinking: no-thinking}]
  Qwen3-30B-A3B-Instruct-2507: a mixture of experts; non-thinking chat,
  256K context.

* qwen/qwen3/qwen3-30b-a3b-thinking-2507: [61.08 GB bf16; {thinking: thinking}]
  Qwen3-30B-A3B-Thinking-2507: a mixture of experts; thinking chat, 256K
  context.

* qwen/qwen3/qwen3-coder-30b-a3b-instruct: [61.08 GB bf16; {thinking: no-thinking}]
  Qwen3-Coder-30B-A3B-Instruct: a mixture of experts for agentic coding;
  non-thinking chat, 256K context.

* qwen/qwen3/qwen3-235b-a22b: [470.21 GB bf16; {thinking: *thinking|no-thinking}]
  Qwen3-235B-A22B: a mixture of 128 experts, 22B active; thinking and
  non-thinking chat. 470 GB in bf16.

* qwen/qwen3/qwen3-coder-480b-a35b-instruct: [960.32 GB bf16; {thinking: no-thinking}]
  Qwen3-Coder-480B-A35B-Instruct: a mixture of 160 experts, 35B active, for
  agentic coding; non-thinking chat, 256K context. 960 GB in bf16.

* qwen/qwen3/qwen3-4b-saferl: [8.06 GB bf16; {thinking: *thinking|no-thinking}]
  Qwen3-4B-SafeRL: Qwen3-4B tuned for safety by reinforcement learning,
  thinking and non-thinking chat.

* qwen/qwen3/qwen3guard-gen-0.6b: [1.51 GB bf16; {thinking: no-thinking}]
  Qwen3Guard-Gen-0.6B: safety moderation, rating a prompt or a reply Safe,
  Unsafe or Controversial, with its categories.

* qwen/qwen3/qwen3guard-gen-4b: [8.83 GB bf16; {thinking: no-thinking}]
  Qwen3Guard-Gen-4B: safety moderation, rating a prompt or a reply Safe,
  Unsafe or Controversial, with its categories.

* qwen/qwen3/qwen3guard-gen-8b: [16.39 GB bf16; {thinking: no-thinking}]
  Qwen3Guard-Gen-8B: safety moderation, rating a prompt or a reply Safe,
  Unsafe or Controversial, with its categories.

# contract: qwen3.5-lm
# A Qwen3.5 checkpoint's text model, dense or a mixture of experts, as
# transformers lays it out: its geometry from `config.json`.
# publisher: qwen - Qwen, Alibaba Cloud's model team.

* qwen/qwen3.5/qwen3.5-0.8b: [1.76 GB bf16; {thinking: thinking|*no-thinking}]
  Qwen3.5-0.8B: thinking and non-thinking chat (its text model).

* qwen/qwen3.5/qwen3.5-0.8b-base: [1.76 GB bf16; {thinking: no-thinking}]
  Qwen3.5-0.8B-Base: the pretrained model, no chat tuning (its text model).

* qwen/qwen3.5/qwen3.5-2b: [4.56 GB bf16; {thinking: thinking|*no-thinking}]
  Qwen3.5-2B: thinking and non-thinking chat (its text model).

* qwen/qwen3.5/qwen3.5-2b-base: [4.56 GB bf16; {thinking: no-thinking}]
  Qwen3.5-2B-Base: the pretrained model, no chat tuning (its text model).

* qwen/qwen3.5/qwen3.5-4b: [9.33 GB bf16; {thinking: *thinking|no-thinking}]
  Qwen3.5-4B: thinking and non-thinking chat (its text model).

* qwen/qwen3.5/qwen3.5-4b-base: [9.33 GB bf16; {thinking: no-thinking}]
  Qwen3.5-4B-Base: the pretrained model, no chat tuning (its text model).

* qwen/qwen3.5/qwen3.5-9b: [19.32 GB bf16; {thinking: *thinking|no-thinking}]
  Qwen3.5-9B: thinking and non-thinking chat (its text model).

* qwen/qwen3.5/qwen3.5-9b-base: [19.32 GB bf16; {thinking: no-thinking}]
  Qwen3.5-9B-Base: the pretrained model, no chat tuning (its text model).

* qwen/qwen3.5/qwen3.5-27b: [55.58 GB bf16; {thinking: *thinking|no-thinking}]
  Qwen3.5-27B: thinking and non-thinking chat (its text model); 54 GB in
  bf16, more than a card holds.

* qwen/qwen3.5/qwen3.5-35b-a3b: [71.92 GB bf16; {thinking: *thinking|no-thinking}]
  Qwen3.5-35B-A3B: a mixture of 256 experts, 3B active; thinking and
  non-thinking chat (its text model); 72 GB in bf16, more than a card
  holds.

* qwen/qwen3.5/qwen3.5-35b-a3b-base: [71.92 GB bf16; {thinking: no-thinking}]
  Qwen3.5-35B-A3B-Base: the pretrained model, no chat tuning (its text
  model).

* qwen/qwen3.5/qwen3.5-122b-a10b: [250.19 GB bf16; {thinking: *thinking|no-thinking}]
  Qwen3.5-122B-A10B: a mixture of 256 experts, 10B active; thinking and
  non-thinking chat (its text model). 250 GB in bf16.

* qwen/qwen3.5/qwen3.5-397b-a17b: [806.81 GB bf16; {thinking: *thinking|no-thinking}]
  Qwen3.5-397B-A17B: a mixture of 512 experts, 17B active; thinking and
  non-thinking chat (its text model). 807 GB in bf16.

# contract: gemma-lm
# A Gemma 1, 2 or 3 text model, as transformers lays it out: its geometry
# from `config.json`.
# publisher: gemma - Google's Gemma models, from their unsloth/ mirrors.

* gemma/gemma/gemma-3-270m: [570.8 MB bf16; {thinking: no-thinking}]
  Gemma 3 270M: the pretrained model.

* gemma/gemma/gemma-3-270m-it: [570.8 MB bf16; {thinking: no-thinking}]
  Gemma 3 270M, instruction-tuned.

* gemma/gemma/gemma-3-1b-pt: [2.03 GB bf16; {thinking: no-thinking}]
  Gemma 3 1B: the pretrained model.

* gemma/gemma/gemma-3-1b-it: [2.03 GB bf16; {thinking: no-thinking}]
  Gemma 3 1B, instruction-tuned.

* gemma/gemma/gemma-3-4b-pt: [8.63 GB bf16; {thinking: no-thinking}]
  Gemma 3 4B: the pretrained model's text model.

* gemma/gemma/gemma-3-4b-it: [8.63 GB bf16; {thinking: no-thinking}]
  Gemma 3 4B, instruction-tuned: its text model.

* gemma/gemma/gemma-2-2b: [5.25 GB bf16; {thinking: no-thinking}]
  Gemma 2 2B: the pretrained model, stored in f32.

* gemma/gemma/gemma-2-2b-it: [5.25 GB bf16; {thinking: no-thinking}]
  Gemma 2 2B, instruction-tuned.

* gemma/gemma/gemma-2-9b: [18.52 GB bf16; {thinking: no-thinking}]
  Gemma 2 9B: the pretrained model.

* gemma/gemma/gemma-2-9b-it: [18.50 GB bf16; {thinking: no-thinking}]
  Gemma 2 9B, instruction-tuned.

* gemma/gemma/gemma-2b: [5.03 GB bf16; {thinking: no-thinking}]
  Gemma 2B (Gemma 1): the pretrained model.

* gemma/gemma/gemma-2b-it: [5.03 GB bf16; {thinking: no-thinking}]
  Gemma 2B (Gemma 1), instruction-tuned.

* gemma/gemma/gemma-7b: [17.11 GB bf16; {thinking: no-thinking}]
  Gemma 7B (Gemma 1): the pretrained model.

* gemma/gemma/gemma-7b-it: [17.09 GB bf16; {thinking: no-thinking}]
  Gemma 7B (Gemma 1), instruction-tuned.

# contract: llama-lm
# A Llama causal LM, as transformers lays it out (`LlamaForCausalLM`): its
# geometry from `config.json`.
# publisher: meta - Meta, Llama's authors.

* meta/llama/llama-2-7b: [13.48 GB f16; {thinking: no-thinking}]
  Llama 2 7B: the pretrained model.

* meta/llama/llama-2-7b-chat: [13.48 GB f16; {thinking: no-thinking}]
  Llama 2 7B Chat: dialogue, as the `[INST]` turn format.

* meta/llama/llama-2-13b: [26.03 GB f16; {thinking: no-thinking}]
  Llama 2 13B: the pretrained model.

* meta/llama/llama-2-13b-chat: [26.03 GB f16; {thinking: no-thinking}]
  Llama 2 13B Chat: dialogue, as the `[INST]` turn format.

* meta/llama/llama-3-8b: [16.07 GB bf16; {thinking: no-thinking}]
  Llama 3 8B: the pretrained model.

* meta/llama/llama-3-8b-instruct: [16.07 GB bf16; {thinking: no-thinking}]
  Llama 3 8B Instruct: dialogue.

* meta/llama/llama-3.1-8b: [16.07 GB bf16; {thinking: no-thinking}]
  Llama 3.1 8B: the pretrained model, multilingual, 128K positions.

* meta/llama/llama-3.1-8b-instruct: [16.07 GB bf16; {thinking: no-thinking}]
  Llama 3.1 8B Instruct: multilingual dialogue and tool use, 128K
  positions.

* meta/llama/llama-3.2-1b: [2.48 GB bf16; {thinking: no-thinking}]
  Llama 3.2 1B: the pretrained model, multilingual.

* meta/llama/llama-3.2-1b-instruct: [2.48 GB bf16; {thinking: no-thinking}]
  Llama 3.2 1B Instruct: multilingual dialogue and tool use.

* meta/llama/llama-3.2-3b: [6.43 GB bf16; {thinking: no-thinking}]
  Llama 3.2 3B: the pretrained model, multilingual.

* meta/llama/llama-3.2-3b-instruct: [6.43 GB bf16; {thinking: no-thinking}]
  Llama 3.2 3B Instruct: multilingual dialogue and tool use.

* meta/llama/llama-guard-3-1b: [3.01 GB bf16; {thinking: no-thinking}]
  Llama Guard 3 1B: safety moderation, rating a prompt or a reply safe or
  unsafe, with its categories.

* meta/llama/llama-guard-3-8b: [16.07 GB bf16; {thinking: no-thinking}]
  Llama Guard 3 8B: safety moderation, rating a prompt or a reply safe or
  unsafe, with its categories.

# contract: olmicro-lm
# An Olmicro causal LM, as its checkpoints' transformers remote code lays
# it out (`OlmicroForCausalLM`): its geometry from `config.json`.
# publisher: allenai - Ai2, the Allen Institute for AI, OLMo's authors.

* allenai/olmicro/olmicro-275m-base: [558.1 MB; {thinking: no-thinking}]
  Olmicro 275M: the base model, 10 layers of width 640, after its
  long-context extension.

* allenai/olmicro/olmicro-450m-base: [915.5 MB; {thinking: no-thinking}]
  Olmicro 450M: the base model, 15 layers of width 768, after its
  long-context extension.

* allenai/olmicro/olmicro-810m-base: [1.63 GB; {thinking: no-thinking}]
  Olmicro 810M: the base model, 15 layers of width 1024, after its
  long-context extension.

* allenai/olmicro/olmicro-1.4b-base: [2.85 GB; {thinking: no-thinking}]
  Olmicro 1.4B: the base model, 20 layers of width 1280, after its
  long-context extension.

* allenai/olmicro/olmicro-2.7b-base: [5.38 GB; {thinking: no-thinking}]
  Olmicro 2.7B: the base model, 30 layers of width 1536, after its
  long-context extension.

# contract: olmoe-lm
# An OLMoE causal LM, as transformers lays it out (`OlmoeForCausalLM`), its
# experts stored one tensor per expert: its geometry from `config.json`.
# publisher: allenai - Ai2, the Allen Institute for AI, OLMo's authors.

* allenai/olmoe/olmoe-1b-7b-0924: [13.84 GB bf16; {thinking: no-thinking}]
  OLMoE-1B-7B-0924: the base model, a mixture of 64 experts, 8 per token
  (1.3B parameters active of 6.9B). Its training checkpoints,
  `step<n>-tokens<m>B`, are its revisions.

* allenai/olmoe/olmoe-1b-7b-0924-sft: [13.84 GB bf16; {thinking: no-thinking}]
  OLMoE-1B-7B-0924-SFT: the 0924 base model, instruction-tuned; chat.

* allenai/olmoe/olmoe-1b-7b-0924-instruct: [13.84 GB bf16; {thinking: no-thinking}]
  OLMoE-1B-7B-0924-Instruct: the 0924 SFT model after DPO; chat. Its KTO
  and other variants are its revisions.

* allenai/olmoe/olmoe-1b-7b-0125: [27.68 GB f32; {thinking: no-thinking}]
  OLMoE-1B-7B-0125: the January 2025 base model, stored in f32. Its stage-2
  ingredient checkpoints are its revisions.

* allenai/olmoe/olmoe-1b-7b-0125-dpo: [13.84 GB bf16; {thinking: no-thinking}]
  OLMoE-1B-7B-0125-DPO: the 0125 base model, instruction-tuned and then
  DPO'd; chat.

* allenai/olmoe/olmoe-1b-7b-0125-instruct: [13.84 GB bf16; {thinking: no-thinking}]
  OLMoE-1B-7B-0125-Instruct: the 0125 DPO model after RLVR; chat. Its RL
  steps are its revisions.

# contract: mllama-lm
# A Llama 3.2 Vision model, as transformers lays it out
# (`MllamaForConditionalGeneration`): its geometry from `config.json`.
# publisher: meta - Meta, Llama's authors.

* meta/mllama/llama-3.2-11b-vision: [21.30 GB bf16; {thinking: no-thinking}]
  Llama 3.2 11B Vision: the pretrained model, images (448-pixel tiles) and
  text in, text out.

* meta/mllama/llama-3.2-11b-vision-instruct: [21.35 GB bf16; {thinking: no-thinking}]
  Llama 3.2 11B Vision Instruct: dialogue about images (560-pixel tiles)
  and text.

# bunsen-tool language decide ...
# Typed Decisions

# contract: laya-decision
# A Laya decision model: a ModernBERT encoder and a decision head, in one
# safetensors file.
# publisher: laya - convaiinnovations, Laya's authors.

* laya/laya/laya: [846.2 MB f16]
  - laya-en
  Laya, English: ModernBERT-large (28 layers, 1024 wide), 421M parameters,
  prompts of 512 tokens.

* laya/laya/laya-multilingual: [678.2 MB f16]
  Laya, multilingual: mmBERT-base (22 layers, 768 wide, a 256k vocabulary),
  322M parameters, prompts of 1024 tokens.

* laya/laya/laya-typed-decisions: [846.2 MB f16]
  Laya, typed decisions: the English model trained on typed questions,
  prompts of 1024 tokens.

# bunsen-tool speech transcribe ...
# Automated Speech Recognition

# contract: whisper-asr
# An OpenAI Whisper checkpoint, as openai-whisper saves it, and its
# tiktoken vocabulary.
# publisher: openai - OpenAI.

* openai/whisper/large/large-v1: [3.09 GB f16; {task: *transcribe|translate}]
  1550 M parameters, multilingual.

* openai/whisper/large/large-v2: [3.09 GB f16; {task: *transcribe|translate}]
  1550 M parameters, multilingual.

* openai/whisper/large/large-v3: [3.09 GB f16; {task: *transcribe|translate}]
  - large
  1550 M parameters, multilingual, 128 mels.

* openai/whisper/large/large-v3-turbo: [1.62 GB f16]
  - turbo
  809 M parameters, multilingual, 128 mels, four-layer decoder.

* openai/whisper/tiny.en: [76.4 MB f16]
  39 M parameters, English-only.

* openai/whisper/tiny: [76.4 MB f16; {task: *transcribe|translate}]
  39 M parameters, multilingual.

* openai/whisper/base.en: [146.1 MB f16]
  74 M parameters, English-only.

* openai/whisper/base: [146.1 MB f16; {task: *transcribe|translate}]
  74 M parameters, multilingual.

* openai/whisper/small.en: [484.5 MB f16]
  244 M parameters, English-only.

* openai/whisper/small: [484.4 MB f16; {task: *transcribe|translate}]
  244 M parameters, multilingual.

* openai/whisper/medium.en: [1.53 GB f16]
  769 M parameters, English-only.

* openai/whisper/medium: [1.53 GB f16; {task: *transcribe|translate}]
  769 M parameters, multilingual.

# contract: parakeet-asr
# A Parakeet TDT speech recognizer: a Phonon-2 archive, or transformers'
# safetensors and its tokenizer.
# publisher: fermion - FermionResearch, Phonon's authors.

* fermion/phonon-2: [163.5 MB]
  - phonon
  Phonon-2: parakeet-tdt-0.6b-v3 with a five-value encoder, English.

# publisher: nvidia - NVIDIA.

* nvidia/parakeet-tdt-0.6b-v3: [2.51 GB f32]
  parakeet-tdt-0.6b-v3: 600 M parameters, 25 European languages.

# contract: qwen3-asr
# A Qwen3-ASR speech recognizer: a Phonon-1 archive or transformers'
# safetensors, and its tokenizer.
# publisher: fermion - FermionResearch, Phonon's authors.

* fermion/phonon-1: [415.1 MB]
  Phonon-1: Qwen3-ASR-0.6B fine-tuned for English, re-packed.

* fermion/phonon-1-micro: [285.1 MB]
  Phonon-1-Micro: Qwen3-ASR-0.6B fine-tuned for English, re-packed.

* fermion/phonon-1-big: [580.9 MB]
  Phonon-1-Big: Qwen3-ASR-0.6B fine-tuned for English, re-packed.

# publisher: qwen - Qwen, Alibaba Cloud's model team.

* qwen/qwen3-asr-0.6b: [1.58 GB bf16]
  Qwen3-ASR-0.6B: 0.8 B parameters, 30 languages.

* qwen/qwen3-asr-1.7b: [4.09 GB bf16]
  Qwen3-ASR-1.7B: 2.0 B parameters, 30 languages.

# contract: voxtral-asr
# A Voxtral Realtime speech recognizer: its safetensors and its tekken
# vocabulary.
# publisher: mistralai - Mistral AI.

* mistralai/voxtral/voxtral-mini-4b-realtime-2602: [8.87 GB bf16]
  - voxtral-mini-4b-realtime
  Voxtral-Mini-4B-Realtime-2602: 4.4 B parameters, 13 languages, streaming.

# contract: silero-vad
# The Silero voice-activity detector at 16 kHz: upstream's state dict.
# publisher: silero - Silero, snakers4/silero-vad's authors.

* silero/silero_vad/vad-16k: [1.2 MB f32; {vad-policy: *silero|faster-whisper}]
  Silero VAD, the 16 kHz model, from upstream's safetensors.

# bunsen-tool speech diarize ...
# Speaker Diarization

# contract: sortformer-diarizer
# A Sortformer speaker diarizer: a `.nemo` archive, which carries its
# config, or transformers' safetensors.
# publisher: nvidia - NVIDIA.

* nvidia/sortformer/nemotron-3-diarization: [397.0 MB f32; {latency: ultra-low|very-low|*low|offline, postprocess: *none|dihard3|callhome}]
  Nemotron-3-Diarization: 100 M parameters, up to 8 speakers, 10 ms frames,
  streaming.

* nvidia/sortformer/diar_streaming_sortformer_4spk-v2: [471.4 MB f32; {latency: ultra-low|*low|high|offline, postprocess: *none|dihard3|callhome}]
  - sortformer-v2
  Streaming Sortformer v2: 117 M parameters, up to 4 speakers, 80 ms
  frames.

* nvidia/sortformer/diar_streaming_sortformer_4spk-v2.1: [471.4 MB f32; {latency: ultra-low|*low|high|offline, postprocess: *none|dihard3|callhome}]
  - sortformer-v2.1
  Streaming Sortformer v2.1: 117 M parameters, up to 4 speakers, 80 ms
  frames.

# bunsen-tool speech speak ...
# Text to Speech

# contract: zonos3-tts
# A ZONOS3 text-to-speech model as Zyphra's transformers packaging lays it
# out: the language model and the codec decoder in one safetensors file,
# their geometry from `config.json`.
# publisher: zyphra - Zyphra.

* zyphra/zonos3/zonos3-mini: [2.39 GB bf16 f32]
  ZONOS3-Mini: 800 M parameters (100 M active), 44.1 kHz speech in 9
  languages, 27 stock voices.

# contract: qwen3-tts
# A Qwen3-TTS model as Qwen's repositories lay it out: the talker and its
# code predictor in one safetensors file, the 12 Hz codec in another, their
# geometry from their `config.json`s; the tokenizer as its slow files.
# publisher: qwen - Qwen, Alibaba Cloud's model team.

* qwen/qwen3-tts/qwen3-tts-12hz-0.6b-customvoice: [2.50 GB f32]
  Qwen3-TTS-12Hz-0.6B-CustomVoice: 9 stock voices in 10 languages and two
  Chinese dialects, 24 kHz speech; no style instruction.

* qwen/qwen3-tts/qwen3-tts-12hz-1.7b-customvoice: [4.52 GB f32]
  Qwen3-TTS-12Hz-1.7B-CustomVoice: 9 stock voices in 10 languages and two
  Chinese dialects, 24 kHz speech, steered by a style instruction.

* qwen/qwen3-tts/qwen3-tts-12hz-1.7b-voicedesign: [4.52 GB f32]
  Qwen3-TTS-12Hz-1.7B-VoiceDesign: a voice from a description, in 10
  languages, 24 kHz speech; no stock voices.

# contract: caramel-tts
# A Caramel text-to-speech model as Caramel-2's release lays it out: the
# acoustic model, the vocoder and the stock voices each in a safetensors
# file, their geometry from Caramel's own `config.json`.
# publisher: cloudy - Cloudy.

* cloudy/caramel/caramel-2: [2.39 GB bf16 f32]
  Caramel-2: 1.1 B parameters, 48 kHz English speech, 2 stock voices, a
  tone instruction and pause tags.

# publisher: pratos - pratos, who publish a community fine-tune of Caramel-2.

* pratos/caramel/caramel-2-hindi-marathi: [2.39 GB bf16 f32]
  Caramel-2 Hindi + Marathi: Caramel-2 fully fine-tuned on about 19 hours
  of Hindi and Marathi speech (AI4Bharat's Rasa and IndicVoices-R,
  CC-BY-4.0) with English kept; 48 kHz, Caramel-2's 2 stock voices, a tone
  instruction and pause tags. A pilot: its male voice drifts toward the
  training speakers in Hindi and Marathi.

# publisher: ekremcet - Ekrem Çetinkaya, who publishes a community fine-tune of Caramel-2.

* ekremcet/caramel/caramel-2-tr: [2.39 GB bf16 f32]
  Caramel-2 TR (v4.1): Caramel-2 fine-tuned (LoRA, with its embeddings,
  quantizer, stop head and projections trained) on about 135 hours of
  Turkish speech; 48 kHz Turkish speech, 4 stock voices of its own, a tone
  instruction and pause tags.
```

<!-- /card -->
</details>

Models are fetched into the weights cache on first use. `fetch NAME...` brings them in ahead of time, for a deployment
that runs `--offline`.

## speech transcribe: speech to text

Name a **preset**, a model chosen by what it is for, and `speech transcribe` picks the family, the model and its
settings, for files (`run`) or the microphone (`live`):

```sh
bunsen-tool speech transcribe run recording.wav                       # English, the default preset
bunsen-tool speech transcribe run --preset multi --format json recording.wav # any language, as JSON lines
bunsen-tool speech transcribe live --preset translate-en              # the microphone, translated to English
bunsen-tool speech transcribe run --language de --quality fast recording.wav
bunsen-tool speech transcribe presets list                            # what each preset is for, and runs
```

| preset | for | `run` runs | `live` runs |
|---|---|---|---|
| `en` (`default`) | English | Parakeet, `fermion/phonon-2` | the same |
| `multi` | many languages, found from the speech | Qwen3-ASR, `qwen/qwen3-asr-1.7b` | `qwen/qwen3-asr-0.6b` |
| `translate-en` | other speech, as English text | Whisper, `large-v3[translate]` | `tiny[translate]` |

A preset chooses its model by the catalog's tags, so a better model, when it arrives, is chosen without the command line
changing. `--speech`, `--task`, `--quality` and `--language` choose a preset, or adjust one, by what is needed:

| command line | runs | task |
|---|---|---|
| (nothing) | `en`: Parakeet | transcribe |
| `--language de` | `multi`: Qwen3-ASR | transcribe |
| `--task translate` | `translate-en`: Whisper | translate |
| `--speech en --task translate` | `en`: Parakeet (English is never translated to English) | transcribe |
| `--preset multi --task translate` | `multi`, translating: Whisper | translate |
| `--preset en --language de` | an error: `en` hears only English | |

`presets show` prints what a preset runs as its `--family` command line, and `-v` logs the choice. The model is held
to the device as every command's is ([Choosing a model](#choosing-a-model)): on a card too small for Qwen3-ASR 1.7B,
`multi` runs the 0.6B; `--ignore-fit` keeps every model, and `presets list`, `show` and `fetch` take `--device` to choose
for it.

### Model families, directly

`--family` runs one family's model in place of a preset's: `parakeet`, `qwen3-asr`, `voxtral` or `whisper`, its default
model or `--model`'s. `list` and `fetch` take it too, to list or fetch one family's models. A family's own flags sit on
the same commands, marked in `--help`, and are refused on another family's model (Whisper's `--vocab` and
`--upstream-cache-dir`); `inspect` scans a Whisper checkpoint against the geometry its build states.

```sh
bunsen-tool speech transcribe list --family qwen3-asr
bunsen-tool speech transcribe run --family whisper --model 'openai/small[translate]{beam_size: 1}' recording.wav
bunsen-tool speech transcribe live --family parakeet --emission drafting
```

`--model` takes a lookup expression: a name, its presets in brackets, and a YAML patch of its settings in braces (quote
it: `[` and `]` glob). `list` shows each model's presets. The settings a patch can set:

| family | settings |
|---|---|
| `parakeet` | `window_seconds` (60) |
| `qwen3-asr` | `window_seconds` (30) |
| `voxtral` | `window_seconds` (30); `delay_ms` (480): how far the transcript runs behind the audio |
| `whisper` | `language`, `task`, `beam_size` (5), `timestamps`, `max_tokens`, `condition_on_previous_text`, `fallback` |

A model outside the built-in catalog loads from a catalog extension (`speech probe` writes one). `--emission` says
when to decode:
`offline` (whole windows), `conservative` (each speech region as it ends, found by a VAD) or `drafting` (conservative,
plus a draft of the speech so far, which `live` shows).

### Who spoke when

```sh
bunsen-tool speech diarize run --format rttm meeting.wav > meeting.rttm                # speaker turns alone
bunsen-tool speech transcribe run --preset multi --diarize --format json meeting.wav   # each statement with its speaker
bunsen-tool speech transcribe live --diarize
```

`diarize` runs NVIDIA's Sortformer diarizers, chosen as every run's model is (`--model`, `--select`, `--model list`):
`nvidia/nemotron-3-diarization` (up to 8 speakers) by default, or Sortformer v2 and v2.1 (up to 4). Their presets choose the latency (`ultra-low` to `offline`) and the post-processing.

### Where the transcript goes

Without `--publish`, to stdout, in `--format` `text` (the default), `json` lines or `rttm`. `--publish CONFIG` sends it to every target a
config names at once, inline or from a file, in YAML or JSON:

```yaml
times: true
targets:
  - type: stdout                    # text: [00:00:01.200 --> 00:00:03.400] [speaker_0] hello there
  - type: file
    path: meeting.jsonl
    format: jsonl                   # text (the default), jsonl, rttm (needs --diarize)
    append: false
  - type: log                       # a JSON line per record, at `level` under `target`
    level: info
    target: bunsen_tool::transcript
  - type: webhook                   # each record POSTed as JSON (the `webhook` feature)
    url: https://example.com/hook
    headers: {Authorization: Bearer TOKEN}
    events: [statement]
  - type: mqtt                      # each record published to {prefix}/{event} (the `mqtt` feature)
    broker: mqtt://broker.lan:1883  # plain TCP; 1883 by default
    prefix: bunsen-tool/room-1
    qos: 1                          # 0, 1 (the default) or 2
    retain: false
    client_id: bunsen-tool-room-1    # bunsen-tool-{pid} by default
    username: asr                   # and password, both optional
```

The records are `statement` (committed text, with its speaker under `--diarize`), `draft` (`live`'s latest draft) and
`transcript` (a file's whole transcript); `times`, `speakers` and `events` may be set for every target or per target. A
network target delivers from its own thread, so a slow one never holds the audio up.

## speech speak: text to speech

```sh
bunsen-tool speech speak run -o hello.wav "Hello, this is Caramel."
bunsen-tool speech speak run --play "Spoken, not saved."
bunsen-tool speech speak run --model qwen3-tts --voice ryan -o ryan.wav "Hello from Qwen."
bunsen-tool speech speak run --tone happy -o happy.wav "Hello from Caramel. <p:500> Bye!"
bunsen-tool speech speak run --family zonos3 -o zonos3.wav "Hello, this is ZONOS3."
bunsen-tool speech speak voices                                   # a model's stock voices
```

Caramel-2 is the default; ZONOS3-Mini is `--family zonos3`, and Qwen3-TTS's checkpoints add a style instruction
(`--instruct`) and a voice described in words (`--describe`). The text is normalized as the model's release normalizes
it, so `$12.50` is spoken as "twelve dollars fifty cents", and long text is spoken as several takes. A ZONOS3 or
Qwen3-TTS take is sampled (`--temperature`, `--top-k`, `--top-p`, and Qwen3-TTS's code predictor's
`--predictor-temperature`, `--predictor-top-k`, `--predictor-top-p`); `--seed` repeats one.

Caramel-2 (`--family caramel`) speaks English at 48 kHz in two stock voices, `caramel-2-female` (the default) and
`caramel-2-male`, the text as typed, with its pause tags (`<p:200>`, `<p:500>`, `<p:900>`) passed through. Its
instruction is a tone in words (`--instruct`), or one of the release's six by name with `--tone` (`normal`, `thinking`,
`happy`, `excited`, `serious`, `shout`). It samples no codes: each patch of its audio is solved from noise by a flow, so
the sampling flags are refused, and its take has flags of its own: `--flow-steps N` (at least 2; the release's 16) and
`--guidance-schedule PRESET` (`cosine125_180`, the release's; `cosine130_185`, `linear120_185`, `flat125`). Each take
is the best of `--best-of N` candidates (1 to 4; the release's 4), run as one batch from consecutive seeds and scored
as the release scores them (harmonic clarity, vocal fry, murmur in the pauses, speaker match, pace, a clean stop);
`--best-of 1` is the first candidate alone (the batch shares its work: four candidates took about 1.14 times one's
synthesis on wgpu). For speed, `--best-of 1 --flow-steps 10` (the release's faster setting) solves each patch in 9
flow steps rather than 15. A family's own flags are refused for another family, never ignored. `--seed` repeats a
take, though not the release's take for that seed: its noise is drawn by bunsen, not by MLX.

The `caramel` family also has two community fine-tunes of Caramel-2, each its own weights and voices in Caramel-2's
layout: `caramel-2-hindi-marathi` (`pratos/caramel/caramel-2-hindi-marathi`) speaks Hindi, Marathi and English in
Caramel-2's two voices, and `caramel-2-tr` (`ekremcet/caramel/caramel-2-tr`) speaks Turkish in four voices of its own,
`caramel-2-tr-female-2` (the default), `caramel-2-tr-male`, `caramel-2-tr-narrator` and `caramel-2-tr-assistant-m`
(`speech speak voices --model caramel-2-tr` lists them). Each takes Caramel-2's tones, pause tags and flags;
`--language` is one of the row's (`hi`, `mr`, `en`; `tr`). Caramel-2 TR's release spells out Turkish numbers, dates
and currency before synthesis; bunsen speaks its text as typed, so write numbers as words.

Each take is mastered as the model's release masters it (`--master release`, the default; `--master none` keeps the
raw render). Caramel-2's release high-passes at 72 Hz, adds +1 dB of presence at 2.7 kHz, round-trips the take through
Opus (libopus `voip`, 48 kbit/s) and normalizes to -16 LUFS under a peak limiter, leaving near silence as it is;
ZONOS3's and Qwen3-TTS's master nothing. The Opus round trip runs an `ffmpeg` (built with libopus) found on the `PATH`,
in a build with the `video` feature (bunsen's `ffmpeg`); without either it is skipped, as the release skips it with no
`ffmpeg`, and a note says so: logged at `-v` when `--master` is left out, a warning when `--master release` asks for it.

How a model speaks is its policy, as ASR's is: a patch in `--model`'s expression sets its settings, a YAML mapping
(quote it), and `--patch` is the same patch as a flag, merged over the expression's.

```sh
bunsen-tool speech speak run --model 'zonos3-mini{speaker_mode: Embedding}' -o out.wav "..."
bunsen-tool speech speak run --patch '{conditions: {speaking_rate: 15}}' -o out.wav "..."
bunsen-tool speech speak run --model 'qwen3-tts{placement: Interleaved}' --voice ryan -o out.wav "..."
```

| family | settings |
|---|---|
| `zonos3` | `conditions` (`loudness`, `fmax`, `speaking_rate`, each bucketed by the release's edges; unknown when not set); `silence_prefill_frames` (the release's 3); `speaker_mode` (`Codes`, the release's, or `Embedding`: a stock voice spoken through its speaker embedding, as a cloned voice is) |
| `qwen3-tts` | `placement` (`Upfront`, upstream's: the whole text before the first frame; or `Interleaved`, a text token with each frame) |

### Streaming

```sh
bunsen-tool speech speak run --stream --play "Spoken while the rest is still being made."
bunsen-tool speech speak run --stream -o out.wav "..."      # as without --stream, unmastered, no best-of
```

`--stream` speaks each take as it is generated: its frames are decoded as they become final, so `--play` starts once the
first frames are decoded and `--prebuffer-ms` (200 by default) is queued, rather than after the whole text. A fresh
process compiles its GPU kernels first, which can take seconds. The audio is the same as without it, but unmastered:
mastering works on whole takes, so a stream skips the release's (with a note) and refuses `--master release`. For the
same reason a Caramel-2 stream speaks each take's first candidate (with a note) and refuses `--best-of` over 1. When
synthesis is slower than real time, playback runs dry and fills again; the summary counts the underruns, and a larger
`--prebuffer-ms` waits longer before it starts. `--first-chunk` and `--max-chunk` set how many frames each decode takes
(1, then up to 15). Caramel-2's frames are its patches (0.16 s each); its release streams with `--flow-steps 7
--first-chunk 2 --max-chunk 2`.

### Cloning a voice

ZONOS3-Mini speaks in a voice cloned from recordings of a speaker. Qwen3-TTS's and Caramel-2's checkpoints clone none.

```sh
bunsen-tool speech speak clone ada.voice-ref ada-1.wav ada-2.mp3 --voice-dir voices
bunsen-tool speech speak run --voice ada --voice-dir voices -o ada.wav "Hello, in Ada's voice."
bunsen-tool speech speak voices --voice-dir voices           # stock voices, then the voice files
```

`clone` takes a reference directory to make, new or empty, and the clips: WAV, mp3, ..., at any rate and channels. Up
to a minute of one speaker, with no music or other voices, is used. It does two steps, which also run alone:

- `speech speak collect-voice ada.voice-ref CLIPS...` copies the clips into the reference directory as they are, with a
  `reference.json` that records them and what you give of the voice: `--name` (the reference directory's name, less
  `.voice-ref`, when omitted), `--language`, `--gender`, `--style` and `--transcript`. With the `live` feature,
  `--record` adds a clip from the microphone, until Ctrl-C or `--seconds`.
- `speech speak build-voice ada.voice-ref` builds the voice file from the reference for one checkpoint: `-o FILE`, or
  `--voice-dir DIR` for `DIR/NAME.voice.safetensors`. A voice file is never written over.

A voice file holds the speaker embedding, and is spoken only by checkpoints with the speaker encoder it was built with,
so keep the reference directory: `build-voice` makes the voice again for another checkpoint. `speech speak run` speaks
in a cloned voice three ways:

```sh
bunsen-tool speech speak run --voice ada --voice-dir voices -o out.wav "..."          # by name, from a voice directory
bunsen-tool speech speak run --voice-file ada.voice.safetensors -o out.wav "..."      # a voice file
bunsen-tool speech speak run --voice-reference ada.voice-ref -o out.wav "..."         # built for this run, not written
```

A stock voice's name wins over a voice file's: name a cloned voice so that it differs from the model's (`speech speak
voices`).

## language chat: Qwen3, Qwen3.5, Gemma, Llama, Llama 3.2 Vision, nanochat and OLMoE

```sh
bunsen-tool language chat run --no-think "What is the capital of France?"
bunsen-tool language chat repl --model qwen3-4b-instruct-2507 --stats
bunsen-tool language chat run --model gemma-3-270m-it "What is the capital of France?"
bunsen-tool language chat run --family nanochat "What is the capital of France?"
bunsen-tool language chat run --family olmo --device cuda "What is the capital of France?"
bunsen-tool language chat run --family mllama --device cuda "What is the capital of France?"
```

`run` answers one prompt; `repl` holds a conversation, prefilling only what the KV cache does not already hold;
`--family` chooses among one family's checkpoints, its default by default. A Llama 3.2 Vision (`--family mllama`) chats
in text alone: no command gives it an image. The chat driver is also a library,
[`bunsen_tool::language::chat`](https://docs.rs/bunsen-tool/latest/bunsen_tool/language/chat/).

## language generate: a text continued by a base model

```sh
bunsen-tool language generate run "The lighthouse keeper climbed the stairs every evening, and"
bunsen-tool language generate run --model olmicro-2.7b-base --device cuda --max-new-tokens 64 --stats "Once upon a time"
bunsen-tool language generate run --model olmicro-275m-base@stage1-step0161186 --greedy "Once upon a time"
bunsen-tool language generate run --model olmoe-1b-7b-0924@step10000-tokens41B --device cuda "Once upon a time"
```

A base model has no chat template: `language generate run` encodes the prompt as the model's tokenizer does a document
(its BOS, for a Llama) and streams the continuation, until a stop token or `--max-new-tokens`. Any text family's
checkpoint runs (Olmicro by default; an OLMoE, a Llama, Qwen or Gemma; a Llama 3.2 Vision, its text alone); a row's
training checkpoints are its revisions, `row@revision`
(`bunsen-tool catalog revisions allenai/olmicro/olmicro-275m-base` lists them). `language generate list` and `fetch` are
the checkpoints that continue text, `--family` one family's. It decodes as chat does: the sampling flags, `--stats`,
`--context` and `--kv-storage`.

## language decide: typed questions answered by Laya

`language decide run` answers questions about a context with calibrated probabilities over each question's options, in
one forward pass of a Laya decision model. The request is YAML or JSON:

```yaml
context: "Customer: my kettle arrived with a cracked lid and I asked for a refund twice with no answer."
choices:
  - type: choice                    # a pick among named options
    question: "What should the agent do next?"
    options: [refund, replace, {escalate: "hand the case to a supervisor"}, close]
  - type: noul                      # a yes/no probability; `score` is a level on a scale
    question: "Is the customer satisfied?"
```

```sh
bunsen-tool language decide run request.yml
```

Each result has each option's probability, the most probable (`answer`) and a `confidence`.

## images: classification, features, objects, pixel classes and depth

`bunsen-tool images` has one command per task: `images classify`, `images embed`, `images detect`, `images segment`
and `images depth`.

### images classify and images embed

`images classify run` gives each image file its top classes, most probable first, through the checkpoint's own eval
transform (timm's `pretrained_cfg`: its size, resize filter, crop and normalization), named by its labels:

```sh
bunsen-tool images classify run --model timm/resnet50.a1_in1k -k 3 cat.jpg dog.png
```

`--model` takes a catalog name (`images classify list` shows them, by family: the ResNets, torchvision's and timm's hub
repos; the ViTs, the DeiTs and the Swins, V1 and V2, timm's), or a build of a catalog extension (`images probe` writes
one for a timm hub repo of any family's architectures); the default is `timm/resnet50.a1_in1k`. `--format json` prints
JSON. `--family <kit>` (`resnet`, `vit`, `swin_v2`, ...) scopes `run`, `list` and `fetch` to one kit's checkpoints, and a
`run` without `--model` takes that kit's default: the task's when the kit lists it, else its first. Every image task takes
it. `images embed run` writes the images' pooled features (the model's pre-logits) as one safetensors file; it also
takes the headless towers, which `images classify` refuses (DINO's, MAE's). `images embed list` and `images embed fetch`
are its checkpoints, classify's:

```sh
bunsen-tool images embed run -o features.safetensors cat.jpg dog.png
bunsen-tool images embed run --model timm/vit_small_patch16_224.dino -o dino.safetensors cat.jpg
bunsen-tool images classify list --family vit
```

### images detect

`images detect run` gives each image file the objects in it, best first: each one's class, its name, its score and its
box, corners `[x1, y1, x2, y2]` in the image's own pixels. Each image goes through the checkpoint's own eval transform
(a YOLO detector's letterbox, each side padded to a multiple of 32):

```sh
bunsen-tool images detect run --model ultralytics/yolov8s bus.jpg street.png
```

`--model` takes a name `images detect list` shows (Ultralytics' YOLOv8, YOLO11 and YOLO26 detectors, trained on COCO's
80 classes, whose names come from the release file); the default is `ultralytics/yolov8n`. A YOLO26 detector has two
modes, `--mode top-k` (its default: the best pairs of its second, one-to-one tower copy, no suppression) and `--mode
suppression` (its first copy, as YOLOv8's and YOLO11's only mode). `--confidence`, `--overlap` and `--max-detections`
replace the mode's own selection (0.25, 0.5 and 1000, the reference predictor's). `--format json` prints JSON. The
release files are AGPL-3.0.

A YOLO26 segmenter (`ultralytics/yolo26n-seg` …) also finds each object's mask, under `--masks`, written in
`--mask-dir`: `--masks pngs` writes a PNG per object (`{image}.{i}.png`, 0 or 255, at the image's size) and names it
with the object; `--masks label-map` writes one 16-bit PNG per image (`{image}.masks.png`: 0 where no object is, `i + 1`
where object `i` is, the better object where two overlap); `--masks polygons` writes no files, but prints each object's
outlines with it, closed loops through pixel corners `[x, y]` (outer boundaries clockwise on screen, holes
anticlockwise; filled by the nonzero rule, they give back the mask exactly). Each object's mask area is printed with it.
Without `--masks`, a segmenter's masks are not computed:

```sh
bunsen-tool images detect run --model ultralytics/yolo26n-seg --masks pngs --mask-dir masks/ bus.jpg
```

### images segment

`images segment run` labels every pixel of each image file with a class, and prints each image's size and the classes
in it, largest first: each one's index, its name, its pixel count and its share of the image. Each image goes through
the checkpoint's own eval transform (a YOLO segmenter's letterbox to 1024, each side padded to a multiple of 32), and
its class map comes back at the image's own size:

```sh
bunsen-tool images segment run street.jpg
bunsen-tool images segment run --maps index,overlay --map-dir maps/ street.jpg bus.png
```

`--model` takes a name `images segment list` shows (Ultralytics' YOLO26 semantic segmenters, trained on Cityscapes' 19
street classes, whose names come from the release file); the default is `ultralytics/yolo26n-sem`. `--maps` writes class
map files in `--map-dir`, any of: `index` (`{image}.classes.png`, each pixel its class index, 8-bit; 16-bit past 256
classes), `color` (`{image}.colors.png`, each class a colour of a palette whose colours are printed with the classes)
and `overlay` (`{image}.overlay.png`, those colours blended half over the image). `--format json` prints JSON. The
release files are AGPL-3.0.

### images depth

`images depth run` estimates each pixel's depth in each image file and prints each image's size, the kind of depth the
model gives (`metric`, in metres; or `relative_inverse`, unitless, near large) and its depths: the least, the greatest,
the mean and the median. Each image goes through the checkpoint's own eval transform (a YOLO depth estimator's stretch
to 768x768, each axis on its own), and its depth map comes back at the image's own size:

```sh
bunsen-tool images depth run room.jpg
bunsen-tool images depth run --maps png16,color --map-dir depth/ room.jpg bus.png
```

`--model` takes a name `images depth list` shows (Ultralytics' YOLO26 depth estimators, Depth Anything V2's relative and
metric models); the default is `ultralytics/yolo26n-depth`. A video depth model (Video Depth Anything's) is refused,
with the hint to `video depth run`. `--maps` writes depth map files in `--map-dir`, any of: `png16`
(`{image}.depth.png`, a 16-bit greyscale PNG, the image's printed range scaled to the whole range of the PNG, near dark
for either kind: an inverse depth's levels are flipped, so a level grows with distance), `raw`
(`{image}.depth.safetensors`, the depths as the model gives them, as the f32 tensor `depth`, `[height, width]`, its
metadata naming the `kind` and, for metric depth, the `unit` `m`) and `color` (`{image}.depth.color.png`, a preview by
inverse depth, near bright and warm, far dark and cool). `--format json` prints JSON. The release files are AGPL-3.0.

## video: depth over a video's frames

`video depth run` estimates each pixel's depth in each frame of a video with Video Depth Anything, whose frame attention
keeps the depth consistent from frame to frame. The frames are a video file, a directory of image files, read in name
order (a frame number zero-padded to one width, as `ffmpeg`'s `%05d` writes it), or image files in order; every frame
is one size.

A video file (`.mp4`, `.webm`, `.mkv`, `.mov` and the like) is a run's only input, read with the `video` feature
(`cargo install bunsen-tool --features wgpu,video`): its first video stream, every frame, is decoded by the `ffmpeg` on
the `PATH`, which the tool runs and reads frames from over a pipe. Nothing links against ffmpeg's libraries, and the
tool never downloads an `ffmpeg`: install one (the system's `ffmpeg` package) first. A build without the feature
refuses a video file; extract its frames first:

```sh
bunsen-tool video depth run clip.mp4                       # with the `video` feature
ffmpeg -i clip.mp4 frames/%05d.png                         # without it
bunsen-tool video depth run frames/
bunsen-tool video depth run --mode streaming --maps png16,color --map-dir depth/ frames/
```

`--model` takes a name `images depth list` shows; the default is
`depth-anything/video-depth-anything/video-depth-anything-small`. A model of single images is refused, with the hint
to `images depth run`. `--mode windowed` (the default) runs the model on windows of its 32 frames, each re-feeding 10
of the last window's, and stitches them into one map per frame, a relative model's windows aligned on each other
(upstream's `infer_video_depth`); `--mode streaming` runs it a frame at a time over cached earlier frames, each map as
soon as its frame is in (upstream's streaming mode). `--frame-chunk` (4) is how many of a window's frames its encoder
and heads run at once: it bounds a window's memory and changes no depth; `--mode streaming` refuses it.

The summary prints the model, the mode, the kind of depth, for a video file its path and its frame rate (as `ffmpeg`
reads it), the frames' size, the clip's depth range, and each frame's index, image file (for frames from image files)
and depths (the least, the greatest, the mean and the median). `--maps` writes `images depth run`'s files in
`--map-dir`, one per frame, named by the frame's index from 0, zero-padded to five digits: `frame_00000.depth.png`
(`png16`), `frame_00000.depth.safetensors` (`raw`, its metadata naming the frame, its image file or video file, the
model, the `kind` and any `unit`) and `frame_00000.depth.color.png` (`color`). The PNGs span each frame's own range;
`raw` keeps the clip's one scale.

### video depth live: a camera's depth, as it captures

`video depth live` shows a camera's depth in a window as the camera captures, with the `video` feature
(`cargo install bunsen-tool --features wgpu,video`); a build without it refuses it. The camera is read by the `ffmpeg` on the `PATH` (`v4l2` on Linux; `avfoundation` on macOS and `dshow` on
Windows, untested), the window is `minifb`'s (X11 on Linux, through Xwayland in a Wayland session; `libX11` is loaded
at run time).

```sh
bunsen-tool video depth live                                   # /dev/video0, windowed, depth alone
bunsen-tool video depth live --camera /dev/video2 --fps 15 --size 640x480 --view dual
bunsen-tool video depth live --mode streaming -v
```

`--camera` names the camera as `ffmpeg`'s capture device does (`/dev/video0` on Linux and `0` on macOS by default;
Windows has no default); `--size WxH` asks the camera for a size it offers, its own by default. A thread reads the
camera as fast as it captures and keeps only its newest frame.

The run paces itself by D, the model's time over a block of W frames: a window's 22 new frames with `--mode windowed`
(the default, as `video depth run`'s; the first block is the whole first window, 32), one frame with `--mode
streaming`. It warms up first: the first camera frame repeated, a block's worth, through the model twice, the first
run compiling the kernels and the second timed as the first D (a few seconds). Then three threads run:

- a sampler takes the camera's newest frame every D/W, at most `--fps` a second, into blocks of W; a full block waits
  for the model, and when the model is late its last frame is resampled to the newest;
- the model runs each block as it is handed over, and D follows its time (rising at once when a block runs long,
  falling slowly);
- the window shows each frame's depth at its capture time plus one delay L, so the maps are as evenly spaced as the
  frames were sampled; a map that comes late is shown at once, and L grows by its lateness, then falls back slowly.

A block is captured while the one before it runs, so a frame's depth is shown about 2D after its capture: 2D + 8·D/W
windowed, where the stitch holds each window's last 8 maps for the next window (seconds at the model's pace), and 2D
streaming. `--fps N` binds when 1/N is longer than D/W: the sampler then samples every 1/N, whatever rate the camera
keeps (`--fps` asks `ffmpeg` for it too), and a block's W frames take W/N to capture, so the latency is W/N + D + 8/N
windowed (1/N + D streaming); at `--fps 8` windowed, 2.75 s + D + 1 s. `--frame-chunk` is windowed mode's, as `video
depth run`'s; streaming refuses it. Video Depth Anything's rows only: a model of single images is refused, with the
hint to `images depth run`. `-v` logs the warm-up, then every 5 s and at the end: D, L, the frames sampled, taken by
the model, resampled and left, the maps that came late, and the shown maps' interval and latency (mean, least,
greatest).

`--view depth` (the default) shows the depth alone, `--view dual` the camera's frame and its depth side by side, in
`--maps color`'s colours over each frame's own range: near bright and warm, far dark and cool. The window's title names
the model and the mode, and the maps shown a second. Closing the window, Esc, or Ctrl-C stops the run: the camera's
`ffmpeg` is stopped and reaped, and the reader, sampler and model threads joined. Nothing is recorded.

## text: normalization on its own

```sh
$ printf 'It costs $5.32\non 3/4/2025.\n' | bunsen-tool text normalize --normalize zyphra --normalize transcript --language en
it costs five dollars thirty two cents on march fourth twenty twenty five
```

The normalizers TTS speaks through and word error rates compare through; `text normalizers` lists them.

## Choosing a model

`language chat`, `generate` and `decide`, `speech speak`, and the `images` and `video` tasks choose their model by a
pipeline over the catalog's builds, by their tags:

```sh
bunsen-tool language chat run --model list                                                  # what chat chooses among
bunsen-tool language chat run --model qwen --select '{keep: {parameters: {le: 2e9}}}' "Hi"  # a group, filtered
bunsen-tool language chat run --model qwen/qwen3 --select file:choose.yml "Hi"              # stages from a file
bunsen-tool language chat run --select-help                                                 # the select language
```

`--model` takes a model expression, `NAME@REVISION[PRESETS]{PATCH}`, each part after the name optional:

- `NAME` is a build (its full name, bare name or alias), a group of builds, or a named selection (`default`);
  `catalog:` before it is optional.
- `@REVISION` is one of the build's revisions (`catalog revisions` lists them).
- `[PRESETS]` names presets: only builds that offer them are chosen, and the one chosen runs with them.
- `{PATCH}` is a YAML merge patch over the chosen model's config or policy.

```sh
bunsen-tool language chat run --model 'qwen3[thinking]' "Hi"                                # a Qwen3 that thinks
bunsen-tool language chat run --model 'qwen3-4b{generation: {sampling: {temperature: 0.6}}}' "Hi"
bunsen-tool language generate run --model 'olmicro-275m-base@stage1-step0001000' "Once"      # a training checkpoint
bunsen-tool images classify fetch 'resnet50.a1_in1k'                                         # a fetch name, too
```

The flags are shortcuts that add to the expression, after it: presets (`--preset`, `--on`, `--off`) add to its box,
and `--patch` is merged over its patch. `--select` takes stages in the select language (a stage or a list, inline
YAML or JSON, or `file:PATH`) that keep, weigh and order within the name; `--unset LABEL` drops one of the command's
defaults. `--model list` ranks the builds the command chooses among, by the defaults and any of these flags, and shows
what they leave out and why; `--select-help` prints the language and the command's defaults. Each command's `--help`
(not `-h`) ends with this orientation and examples for its models. `-v` logs the choice and why. `bunsen-tool catalog
select` runs the same pipeline on its own ([The catalog](#the-catalog)). `fetch` takes the same expressions: their
presets narrow the choice, and a patch changes no file.

The defaults keep only the builds whose weights fit three quarters of the device's memory (the stage `fits`: CUDA's,
Metal's or Vulkan's memory, or the CPU's RAM; plain `wgpu` reports none, and keeps every build), and a build chosen
past that, named or not, is refused before anything is fetched; `--ignore-fit` loads it anyway. `--model list` and
`fetch` open the device (`--device`) to hold to the same bound, so they choose what a run on it would.

## The catalog

`bunsen-tool catalog` reads the catalog the other commands choose from. It loads and fetches nothing.

```sh
bunsen-tool catalog tree allenai                                                 # a namespace, as a directory view
bunsen-tool catalog show qwen/qwen3                                              # one entry, as declared
bunsen-tool catalog resolve qwen3-4b --on thinking                               # one build, resolved
bunsen-tool catalog select qwen/qwen3 --select '{keep: {parameters: {le: 2e9}}}' # the builds a pipeline chooses
bunsen-tool catalog revisions olmicro-275m-base                                  # a build's other commits
bunsen-tool catalog releases openai/whisper/large/release                        # a release group, oldest first
```

Its two queries ask "what is this build?" and "which builds?".

`resolve` takes one build, by any unambiguous name, or as `row@revision`. It prints what a load of that build would
use:

- its template chain, memberships and contract;
- each tag, with where it came from (written by an entry, or implied by a facet, an axis or the contract);
- its axes, presets and files;
- the document its presets apply.

`--preset`, `--on`, `--off` and `--patch` apply as they do on a command:

```text
$ bunsen-tool catalog resolve olmicro-275m-base@stage1-step0001000
allenai/olmicro/olmicro-275m-base@stage1-step0001000  Olmicro 275M: the base model, 10 layers of width 640, ...
  chain        template_class_root > allenai/olmicro/olmicro
  contract     olmicro-lm
  revision     stage1-step0001000: allenai/olmicro-275m-base at a4efcc69465d60cdc51c7f72353e90e65dee8a5e
  tags
    parameters                     275493760                    written by allenai/olmicro/olmicro-275m-base
    thinking                       "never"                      implied by the axis
  ...
  resources
    checkpoint         allenai/olmicro/olmicro-275m-base/checkpoint (model.safetensors)
```

`select` runs a pipeline of stages over the catalog and prints YAML in four parts:

- `query`: the query it composed;
- `why`: each stage, the flag it came from and how many builds it dropped;
- `presets`: the presets applied;
- `results`: the builds left, in order, each resolved with its weight.

The names are the `from` stage, and `--select`, `--unset`, `--preset`, `--on` and `--off` are the flags the run
commands take, so a pipeline tried here chooses as it would after `language chat run --model`. A command's own defaults
(such as `fits`) are not applied; `--defaults` stands in for them. `--rank` also lists every build a stage removed,
and why. `--kind` selects other entries (`template_class`, `namespace`, `resource`), and `--select-help` prints the
language.

```text
$ bunsen-tool catalog select qwen/qwen3 --select '[{keep: {parameters: {le: 2e9}}}, {limit: 2}]'
why:
- index: 0
  op: from
  origin: query
  dropped: 772
- index: 1
  op: keep
  origin: "--select [{keep: {parameters: {le: 2e9}}}, {limit: 2}]"
  dropped: 16
  ...
results:
- name: qwen/qwen3/qwen3-0.6b
  weight: 1.0
  ...
```

A row's revisions are the other commits of its repo it can be had at, such as Olmicro's and OLMoE's training
checkpoints. `revisions` lists them, and `row@revision` names one, to `resolve` or to a run command's `--model`. A
release group is a line of drop-in updates, and `releases` lists its members by date:

```text
$ bunsen-tool catalog revisions olmicro-275m-base
allenai/olmicro/olmicro-275m-base: 212 revisions of allenai/olmicro-275m-base
  stage1-step0000000       db0d4dcf9141d4ecac7efbab38649c38cf0c2a4f
  ...
$ bunsen-tool catalog releases openai/whisper/large/release
2022-09      openai/whisper/large/large-v1
2022-12      openai/whisper/large/large-v2
2023-11-06   openai/whisper/large/large-v3  (latest)
```

The built-in catalog is a stack of layers: shared ones (`prelude`, `commons`, `hub`, ...), then one for each kit or
model family (`resnet`, `llama`, `olmo`, ...).
`layers` lists them, and `dump` prints them as declared.

`--catalog-ext-path PATH` and `--catalog-ext-yaml TEXT` (each repeatable, before the command) import
extension catalogs over them: the files first, then the texts, each in order. Every command reads the extended
catalog, so `catalog` shows what a run loads, and a model outside the built-in catalog runs as a build of an
extension. An extension can add builds, template classes, groups and resources, and can update or replace what the
built-in catalog declares, but it can't declare contracts.

### Probing a Hub repo

```sh
bunsen-tool language probe hf:unsloth/Qwen3-0.6B --class qwen/qwen3/hybrid -o unsloth-qwen3.yml
bunsen-tool --catalog-ext-path unsloth-qwen3.yml language chat run --model unsloth/qwen3-0.6b "Hello."
```

`language probe` writes an extension for a Hub repo's language model. Its `config.json`'s `architectures` pick the
kit's loader for that upstream layout, and so the contract. The build is named for the repo under a publisher for its
org (`--name` sets another), joins the family its contract's builds are in (`--join` when they are in several), and is
pinned at the commit the revision is
(`--revision`, `main` by default). It takes its license from the repo's card and its parameters from its safetensors
headers, binds its files to its contract's slots, and runs its template class's probes (`--class`, when the contract's
builds are of several; the error lists them). `--tag name=value` sets a tag the family requires that nothing else
does.
`--file slot=PATH` binds a slot to a file of the repo's (by default, the one file a slot's declared formats take,
preferring the one named for the slot); `--arg name=VALUE` (or `name=@FILE`, a YAML file) states a contract
argument, such as a geometry.

`speech probe --family F hf:org/repo` does the same for a speech model, its kit named with `--family` (`parakeet`,
`qwen3-asr`, `voxtral`, `whisper`, `sortformer`, `zonos3`, `qwen3-tts`, `voxcpm`): a repo's files don't say which kit reads
them. A contract with variants (Qwen3-ASR's, Voxtral's) takes its `probed` form when the repo has a `config.json`,
and its `stated` one otherwise, whose geometry is read from the checkpoint where the kit can (Whisper's `.pt`,
fetched into the weights cache) or given with `--arg geometry=@FILE`.

```sh
bunsen-tool speech probe --family qwen3-asr hf:Qwen/Qwen3-ASR-0.6B-hf --name qwen-probe/qwen3-asr-0.6b \
    --tag translate=false -o qwen3-asr.yml
bunsen-tool --catalog-ext-path qwen3-asr.yml speech transcribe run --family qwen3-asr \
    --model qwen-probe/qwen3-asr-0.6b talk.mp3
```

`images probe hf:org/repo` does the same for a timm image classifier. Its `config.json`'s `architecture` picks the
catalog's template class of that name (`resnet/resnet50`), and so the kit, the contract and the geometry; the build
takes the repo's classes, pool and input size over it when it loads. A head of an ImageNet label set's class count
binds that set and its lemmas, so the classes have names.

```sh
bunsen-tool images probe hf:timm/resnet18.a1_in1k --name probed/resnet18-a1 -o resnet18.yml
bunsen-tool --catalog-ext-path resnet18.yml images classify run --model probed/resnet18-a1 banana.png
```

The extension is checked over the catalog before it is written; one that doesn't import is printed to stderr with
its problems.

## The weights cache

```sh
bunsen-tool cache path                          # where it is
bunsen-tool cache list [NAME]                   # what it holds, and when each file was last used
bunsen-tool cache clear [NAME] --age 30d --yes  # what has not been used for 30 days
bunsen-tool cache gc                            # what gc would remove, and why; removes nothing
bunsen-tool cache gc --max-cache 200G --yes     # what no load needs, then the least used over 200 GB
```

Each file is listed under its resource's name in the catalog (`qwen/qwen3/qwen3-4b/checkpoint`). A file pinned at
several commits, such as a row's revisions, is listed once per pin. `NAME` narrows `list` and `clear` to one of:

- a catalog name at any depth (`qwen`, `openai/whisper/base`);
- `given`, for local paths.

A file's last use is the modification time a load sets. `cache list`, `catalog` and `--model list` load nothing, so
they change no file's last use. An age (`--age`, `--max-age`) never removes a file whose file system doesn't record
its last use.

`clear` removes by name and age: `--age` takes only files not loaded for that long (`90m`, `12h`, `30d`, `2w`), and
`--partial` takes only unfinished downloads. Without `--yes`, it only lists what it would remove.

A language model's first load also keeps a converted copy of its weights, as the load placed them,
under the build's `converted` name (`qwen/qwen3/qwen3-4b/converted`); later loads read it instead of
the checkpoint (Qwen3-4B on CUDA: 18 s the first time, under 5 s after), and still do with the
checkpoint cleared (`cache clear qwen/qwen3/qwen3-4b/checkpoint`). `--converted-weights off` keeps
and uses no copy; `--converted-weights drop-downloads` removes the checkpoint a load downloaded once
its copy is saved.

### Collecting the cache: `gc`

`cache gc` removes what no load needs. Without `--yes`, it removes nothing: it lists each file it would remove, with
its reason, then the totals:

```text
$ bunsen-tool cache gc
REASON  NAME                                                            FILE                                                  SIZE  FETCHED (UTC)     LAST USED (UTC)   PIN
aged    mistralai/voxtral/voxtral-mini-4b-realtime-2602/checkpoint      model.safetensors                                  8.86 GB  2026-11-03 06:05  2026-11-23 12:54  e745e4902df6
aged    torchvision/resnet34/checkpoint                                 resnet34-b627a593.pth                              87.3 MB  2026-11-12 04:55  2026-11-24 16:24  b627a593bcbe
...
30 files, 42.57 GB would be removed, keeping 564 files, 428.52 GB; pass --yes to remove them
```

Each file is given the first of these reasons that holds:

| Reason | What it removes | By default | Kept by |
|---|---|---|---|
| `partial` | an unfinished download, or an unfinished converted copy | always | nothing |
| `stale converted` | a converted copy no load of this bunsen reads (another version's, or one from before copies had manifests), and a manifest whose copy is gone | on | `--keep-stale-converted` |
| `aged` | a file not loaded within `--max-age` | 7 days (`7d`) | `--max-age none`, or a longer age |
| `shadowed` | a checkpoint that every current converted copy standing for it is newer than: no load has read it since those copies were made or last used | on | `--keep-shadowed` |
| `over max cache` | then the least recently used, until the rest fits `--max-cache` (`500M`, `50G`, `1.5T`) | no bound | leaving out `--max-cache` |

- **The default `--max-age` is a week.** `gc` with no flags removes every model not run in the last seven days,
  however large. To remove only what no load reads (unfinished downloads, stale copies, shadowed checkpoints), pass
  `--max-age none`, and add `--max-cache` to bound the size.
- **What `gc` won't touch:** a copy and its manifest are removed together, and `gc` removes only the cache's own
  files, never those in a local directory that `--model` names.
- **A removed file comes back:** a later load that needs it fetches it again.

Every fetched file is pinned to a SHA-256 and verified as it lands. `--cache-dir` moves the cache, and `--offline` never
reaches the network. Every command also takes `--device`, and the commands that load a model `--min-precision f32`, a
floor under the dtypes its weights are placed in.
