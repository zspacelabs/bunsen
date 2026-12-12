# Bunsen examples

Runnable programs, one or more per kit or system. They are not published, and CI builds all of them. The book's
[Examples](https://zspacelabs.ai/bunsen/book/organization/examples.html) page says what each one shows and how to choose
a device; each example's own README says how to run it. [`bunsen-tool`](../crates/public/bunsen-tool) (bunsen's models
on the command line: `images`, `language` and `speech`) is a published binary rather than an example.

- [`conway`](conway): Conway's Game of Life in 2D and 3D, with `visual` and `benchmark` subcommands.
  Uses `sims::conway`, `support::geometry::GridShape2D` and `zspace::ravel_dims`.
- [`lbm2d_vis`](lbm2d_vis): a D2Q9 lattice-Boltzmann fluid simulation, rendered live.
  Uses `sims::lbm::d2q9` and `support::geometry::GridShape2D`.
- [`resnet_finetune`](resnet_finetune): fine-tunes a pretrained ResNet for multi-label classification, with model
  surgery. Uses `kits::images::classification::resnet::pretrained` (`default_resnet_factory`), `data::catalog` (the architecture classes),
  `data::resources::ResourceCache` and `burner::module` (`ModuleInit`, `DTypeMapper`).
- [`resnet_tiny`](resnet_tiny): trains a ResNet on CINIC-10 through a firehose image pipeline, optionally from a
  pretrained checkpoint. Uses `kits::images::classification::resnet`, `data::resources::ResourceCache`, `burner::module`
  (`ToStructureConfig`, `ModuleInit`, `DTypeMapper`), `bunsen-firehose` and `bunsen-firehose-image`.
- [`swin_tiny`](swin_tiny): trains a Swin Transformer V2 on CINIC-10 with DropBlock, sharing `resnet_tiny`'s
  pipeline. Uses `kits::images::classification::swin::v2`, `blocks::images::drop::drop_block`, `bunsen-firehose` and
  `bunsen-firehose-image`.
- [`train-chat`](train-chat): trains a NanoChat GPT on fineweb-edu shards, with Muon and AdamW parameter groups
  selected by module-tree reflection. Uses `kits::language::generation::nanochat` and its `datasets`, `data::datasets`,
  `data::cache::BunsenDiskCache`, `burner::module::reflection::XmlModuleTree`, `burner::optim` and
  `bunsen-arrow-dataloaders`.
