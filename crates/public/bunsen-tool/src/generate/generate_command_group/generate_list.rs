//! `language generate list`.

use bunsen::errors::BunsenResult;

use crate::{
    chat::LmFamily,
    generate::{
        generate_default,
        generating_families,
    },
    support::{
        ListArgs,
        ListSection,
    },
};

/// Lists the checkpoints that continue text, by family.
#[derive(clap::Args, Debug)]
pub struct GenerateListCommand {
    #[clap(flatten)]
    list: ListArgs,

    /// The family whose checkpoints are listed; every text family's when
    /// omitted.
    #[arg(long, value_enum)]
    family: Option<LmFamily>,
}

impl GenerateListCommand {
    pub fn run(&self) -> BunsenResult<()> {
        let families = generating_families(self.family)?;
        self.list.run(|| {
            families
                .iter()
                .map(|&family| {
                    Ok(ListSection {
                        title: family.name().to_string(),
                        default: generate_default(family).to_string(),
                        providers: family.providers()?,
                        rows: family.rows()?,
                    })
                })
                .collect()
        })
    }
}
