//! [`RevisionTable`]: a build's other revisions, its `$revisions`.

use alloc::{
    collections::BTreeMap,
    string::String,
};

use serde::{
    Deserialize,
    Serialize,
};

/// A build's other revisions: commits of one Hub repo that the build can be
/// had at besides its own, by name. A checkpoint suite's training
/// checkpoints, one branch each:
///
/// ```yaml
/// $revisions:
///   $repo: allenai/olmicro-275m-base
///   $at:
///     stage1-step0100000: "91d4dcc3bbdb4604bb1e2af21a4877f06f3743a6"
///     stage2-step0038000: "…"
/// ```
///
/// `row@stage1-step0100000` asks for one
/// ([`ResolvedBuild::at_revision`](crate::data::catalog::ResolvedBuild::at_revision)).
/// The row's own revision stays what each resource's `$hub` source says.
///
/// A revision's files are pinned when it is fetched, from the Hub's listing
/// at its commit; the table holds the commit alone.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RevisionTable {
    /// The repo whose `$hub` sources a revision moves: a resource bound from
    /// another repo (a shared tokenizer, say) stays where it is.
    #[serde(rename = "$repo")]
    pub repo: String,

    /// Each revision's commit, by revision name.
    #[serde(rename = "$at")]
    pub at: BTreeMap<String, String>,
}
