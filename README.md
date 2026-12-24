# bunsen - inventing tomorrow's burn problems today!

*by [ZSpaceLabs](https://zspacelabs.ai)*

[![Crates.io Version](https://img.shields.io/crates/v/bunsen)](https://crates.io/crates/bunsen)
[![Documentation](https://img.shields.io/docsrs/bunsen)](https://docs.rs/bunsen/latest/bunsen/)
[![license](https://shields.io/badge/license-MIT%2FApache--2.0-blue)](#license)
[![Discord](https://img.shields.io/discord/1475229838754316502?label=discord)](https://discord.gg/vBgXHWCeah)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/zspacelabs/bunsen)

- [bunsen-tool](https://crates.io/crates/bunsen-tool) - cli model tool: chat, asr, tts, and decision models.
- [The bunsen book](https://zspacelabs.ai/bunsen/book/) explains how bunsen is organized, the systems that cut across
  it, and how it is developed. Start with
  [Installing and first use](https://zspacelabs.ai/bunsen/book/organization/install.html).
- [The API docs](https://docs.rs/bunsen/latest/bunsen/) document every type and lifecycle, with worked examples.

#### Models

[The Bunsen Modelopedia](https://zspacelabs.ai/bunsen/book/organization/modelopedia.html) reads the architecture of
every model family here as one modular algebra: the generic models, the sockets each family fills, and the
combinators that fill them.

`bunsen` ships with an extensive catalog of pretrained models, and the caching and loading mechanisms needed to load and
run them.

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

## Join the bunsen raid party

[Discord](https://discord.gg/vBgXHWCeah) · [Repo](https://github.com/zspacelabs/bunsen) ·
[API docs](https://docs.rs/bunsen) · [The book](https://zspacelabs.ai/bunsen/book/)

Do you want HPC AI on Rust? Join the bunsen raid party.

Between a paper's model and a Rust program that runs it lies the dungeon of theory and practice:
missing layers, checkpoint formats, tokenizers, streaming, and the question of whether the port
computes what the original does. We clear it one model family at a time. **Expand**: port the
family. **Consolidate**: give it a real runtime, validated against the reference. **Unify**: fold
what the families share into common parts. **Upstream**: hand the stable parts to
[burn](https://burn.dev).

**[bunsen](https://crates.io/crates/bunsen)** is where that work lives: a "batteries included"
standard library for the frontier of burn. It has the blocks models are built from, a kit per
model family, a pinned catalog of pretrained checkpoints that load by name, and the drivers
that run them: streaming speech recognition, chat, text to speech, typed decisions.

**[bunsen-tool](https://crates.io/crates/bunsen-tool)** is the loot you can carry out today:
those models on the command line, in one `cargo install`:

```sh
cargo install bunsen-tool --features wgpu                   # or vulkan, metal, cuda; the CPU is always there
bunsen-tool speech transcribe live --diarize                # Parakeet, Qwen3-ASR, Voxtral, Whisper; Sortformer
bunsen-tool speech speak run --play "Hello from Rust."      # ZONOS3-Mini, Qwen3-TTS, Caramel-2
bunsen-tool language chat repl                              # Qwen3/3.5, Gemma, nanochat
bunsen-tool language decide run request.yml                 # Laya: typed questions, calibrated answers
```

The party needs model porters, hardware testers and opinionated reviewers.

## What is bunsen?

__bunsen - inventing tomorrow's burn problems today!__

The [burn](https://burn.dev) community is building a stable, long-term foundation for high-performance,
maintainable tensor programming in Rust; work which requires extensive incremental
novel research into Rust type and runtime extensions.

`bunsen` contributes to the community work as a "batteries included" standard library for the frontier, by driving real
models and
applications ahead of the `burn` foundation: exploring the novel problems they raise, unifying their partial
solutions incrementally, and upstreaming stabilized components back into `burn`.

The frontier has two halves: the components model families are built from, and the runtime around
those models (loading, driving and testing them). `bunsen` drives research through a development
pipeline in which each stage increases breadth:

- The frontier is **Expanded** by porting new model families and the components they need, widening
  what is possible.
- The model families are **Consolidated** by building and improving the runtime around those applications (loading,
  driving,
  testing), making them supportable.
- Bespoke solutions are incrementally **Unified** into shared parts, making the next family easier to develop.
- Stabilized foundations are **Upstreamed** into `burn`, making them standard.

Every idea in `bunsen` is headed for `burn`: refined and ported, or supplanted by `burn`'s own
solution.

<table>
  <tr>
    <th colspan="5" align="left">Expansion</th>
  </tr>
  <tr>
    <td colspan="5"><i>The frontier, expanded by porting new model families and the components they need,
      widening what is possible.</i></td>
  </tr>
  <tr>
    <th rowspan="2">Generative language</th>
    <th rowspan="2">Decision</th>
    <th colspan="2">Speech</th>
    <th rowspan="2">Image classification</th>
  </tr>
  <tr>
    <th>ASR</th>
    <th>VAD</th>
  </tr>
  <tr>
    <td>Gemma 1, 2, 3</td>
    <td>Laya</td>
    <td>Whisper</td>
    <td>Silero VAD</td>
    <td>ResNet</td>
  </tr>
  <tr>
    <td>Qwen3, 3.5</td>
    <td></td>
    <td>Qwen3-ASR</td>
    <th>Diarization</th>
    <td></td>
  </tr>
  <tr>
    <td>nanochat</td>
    <td></td>
    <td>Parakeet</td>
    <td>Sortformer</td>
    <td></td>
  </tr>
  <tr>
    <td></td>
    <td></td>
    <td>Voxtral</td>
    <th>TTS</th>
    <td></td>
  </tr>
  <tr>
    <td></td>
    <td></td>
    <td></td>
    <td>Qwen3-TTS</td>
    <td></td>
  </tr>
  <tr>
    <td></td>
    <td></td>
    <td></td>
    <td>ZONOS3</td>
    <td></td>
  </tr>
  <tr>
    <td></td>
    <td></td>
    <td></td>
    <td>Caramel-2</td>
    <td></td>
  </tr>
  <tr>
    <th colspan="5" align="left">Consolidation</th>
  </tr>
  <tr>
    <td colspan="5"><i>
Model family support consolidation (loading, driving, testing):</i></td>
  </tr>
  <tr>
    <td><b>chat driver:</b><br>cached LMs<br>streamed text<br>stop strings</td>
    <td><b>decision models:</b><br>prompt building<br>calibrated answers</td>
    <td><b>ASR stream driver:</b><br>emission policies<br>VAD gate<br>speaker attribution<br>stream clock<br>batched streams</td>
    <td><b>diarization:</b><br>turns, RTTM<br><b>TTS driver:</b><br>request stages<br>take splitting<br>seeding</td>
    <td></td>
  </tr>
  <tr>
    <td><code>bunsen-tool language chat</code></td>
    <td><code>bunsen-tool language decide</code></td>
    <td><code>bunsen-tool speech</code>:<br>microphone capture<br>transcript publishers</td>
    <td><code>bunsen-tool speech speak</code>:<br>speaker playback</td>
    <td></td>
  </tr>
  <tr>
    <th>find and fetch</th>
    <th>load</th>
    <th>text in and out</th>
    <th>decoding</th>
    <th>audio</th>
  </tr>
  <tr>
    <td>model catalog<br>pinned resources<br>disk cache<br>hub mirrors<br>offline bundles</td>
    <td>checkpoint readers<br>rekeying<br>dtype placement<br>config interop</td>
    <td>tokenizers<br>text normalizers<br>chat templates<br>stop strings</td>
    <td>searches, sampling<br>rewindable KV caches<br>linear-attention state</td>
    <td>streaming STFT<br>log-mel front ends<br>quiet-point cuts<br>audio decoding</td>
  </tr>
  <tr>
    <th>every command</th>
    <th colspan="2">testing</th>
    <th colspan="2">training</th>
  </tr>
  <tr>
    <td>device selection<br>precision flags</td>
    <td colspan="2">validation against reference implementations<br>audit probes and baselines<br>test
      devices</td>
    <td colspan="2">shard-set datasets<br>Arrow dataloaders<br>parameter groups</td>
  </tr>
  <tr>
    <th colspan="5" align="left">Unification</th>
  </tr>
  <tr>
    <td colspan="5"><i>Bespoke solutions, incrementally unified into shared parts, making the next family
      easier to develop.</i></td>
  </tr>
  <tr>
    <th colspan="2">runtime needs and meta-traits</th>
    <th colspan="3">model isomorphisms</th>
  </tr>
  <tr>
    <td colspan="2"><code>burn</code> reflective meta-descriptions<br>recurrent <code>Config</code> and
      <code>Module</code> traits<br>optimizer extensions<br>shape contracts<br>weight caching<br>common
      format loading and probing</td>
    <td colspan="3">~60 structural combinator <code>Module</code>s in <code>bunsen::blocks</code><br>~14
      model family kits in <code>bunsen::kits</code>, mostly near-trivial combinations of
      <code>bunsen::blocks</code></td>
  </tr>
  <tr>
    <th colspan="5" align="left">Upstreaming</th>
  </tr>
  <tr>
    <td colspan="5"><i>Stabilized foundations, upstreamed into <code>burn</code>, making them
      standard.</i></td>
  </tr>
  <tr>
    <td colspan="5"><a href="https://github.com/tracel-ai/burn/pulls?q=is%3Apr+state%3Aclosed+author%3Acrutcher">&gt;100 merged burn PRs</a></td>
  </tr>
</table>

## Simulations

Simulations written as tensor programs, built the way the kits are, a config and a state you step ([
`bunsen::sims`](https://docs.rs/bunsen/latest/bunsen/sims/index.html)):

- [`sims::conway`](https://docs.rs/bunsen/latest/bunsen/sims/conway/index.html): Conway's Game of Life on
  toroidal 2D and 3D boards.
- [`sims::lbm`](https://docs.rs/bunsen/latest/bunsen/sims/lbm/index.html): a D2Q9 lattice-Boltzmann fluid.

## The workspace

Most users depend on `bunsen` alone. This repository also publishes its companion crates (the firehose data
pipeline, a Parquet-to-tokens data loader, the shape-contract macro, and bundled model assets), and holds the
development, validation and example
crates. [The workspace](https://zspacelabs.ai/bunsen/book/organization/workspace.html)
describes each one.

## Examples

[`examples/`](examples) holds runnable programs, one or more per kit or system: speech to text, image-model training
and fine-tuning, GPT training, and live simulations. The book's
[Examples](https://zspacelabs.ai/bunsen/book/organization/examples.html) page says what each one shows.

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md) has the setup, the checks a pull request must pass, and the release process.

## License

`bunsen` is distributed under the terms of both the MIT license and the Apache License (Version 2.0).
See [LICENSE-APACHE](LICENSE-APACHE) and [LICENSE-MIT](LICENSE-MIT) for details. Opening a pull request is assumed to
signal agreement with these licensing terms.

The one exception is [`validation/tools/agpl/`](validation/tools/agpl/). Its scripts import AGPL-3.0 reference packages
to probe them and to generate fixtures from them, so they are AGPL-3.0 themselves; that directory's
[LICENSE](validation/tools/agpl/LICENSE) is the licence's text, and each file carries an SPDX header. They are run by hand,
never by CI or by any build, and nothing in the published crates imports or derives from them.
