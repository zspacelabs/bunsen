use bunsen::data::catalog::{
    BunsenCatalogStack,
    CatalogErrorExt,
    CatalogName,
    ResolvedBuild,
    document::EntryKind,
    presets::PresetSelection,
    resolve::TagSource,
    revisions::split_revision,
};
use serde_json::Value;

use super::{
    PresetArgs,
    support::*,
};

pub(super) fn resolve(
    out: &mut String,
    stack: &BunsenCatalogStack,
    query: &str,
    args: &PresetArgs,
    patch: Option<&str>,
) -> Result<(), String> {
    let b = build_at(stack, query)?;
    match &b.revision {
        Some(revision) => emit!(out, "{}@{revision}  {}", b.name, b.description),
        None => emit!(out, "{}  {}", b.name, b.description),
    }
    let chain: Vec<String> = b.template_chain.iter().map(ToString::to_string).collect();
    emit!(out, "  chain        {}", chain.join(" > "));
    let groups: Vec<String> = b.memberships.iter().map(ToString::to_string).collect();
    emit!(out, "  memberships  {}", groups.join(", "));
    if let Some(contract) = b.contract.as_ref().and_then(CatalogName::contract_path) {
        emit!(out, "  contract     {contract}");
    }
    if let Some(table) = &b.revisions {
        let names = b.revision_names();
        emit!(
            out,
            "  revisions    {} of {} ({} .. {})",
            names.len(),
            table.repo,
            names.first().unwrap_or(&""),
            names.last().unwrap_or(&"")
        );
    }
    if let Some(revision) = &b.revision {
        let (table, commit) = b.revision_commit(revision).map_err(errors)?;
        emit!(out, "  revision     {revision}: {} at {commit}", table.repo);
    }
    if let Some(release) = &b.release {
        emit!(
            out,
            "  release      {} ({})",
            release.group,
            release.released
        );
    }
    emit!(out, "  tags");
    for (tag, value) in &b.tags {
        let source = match &value.source {
            TagSource::Written(owner) => format!("written by {owner}"),
            TagSource::Axis => "implied by the axis".into(),
            TagSource::Facet => "implied by the facet".into(),
            TagSource::Contract => "implied by the contract".into(),
        };
        emit!(
            out,
            "    {:<30} {:<28} {source}",
            tag.to_string(),
            value.value.to_string()
        );
    }
    emit!(out, "  axes");
    for using in &b.presets.axes {
        let fixed = if using.is_fixed() { "  (fixed)" } else { "" };
        emit!(
            out,
            "    {:<30} offers {:?}, default {}{fixed}",
            using.axis.name.to_string(),
            using.offers,
            using.default
        );
    }
    let names: Vec<&str> = b.presets.presets.iter().map(|p| p.name.as_str()).collect();
    emit!(out, "  presets      {}", names.join(", "));
    emit!(out, "  resources");
    for (slot, bound) in &b.resources {
        emit!(
            out,
            "    {slot:<18} {} ({})",
            bound.resource,
            bound.entry.file
        );
    }
    if !b.args.is_empty() {
        emit!(out, "  args");
        for (slot, bound) in &b.args {
            emit!(out, "    {slot:<18} {}", bound.value);
        }
    }
    // The flags as shortcuts, then the presets' document.
    let mut presets = args.presets.clone();
    for (axis, on) in args
        .on
        .iter()
        .map(|a| (a, true))
        .chain(args.off.iter().map(|a| (a, false)))
    {
        let flag = format!("--{} {axis}", if on { "on" } else { "off" });
        let name = find(stack, axis, &[EntryKind::Axis])?;
        let member = b
            .presets
            .bool_member(&name, on)
            .map_err(|e| format!("`{flag}` doesn't apply: {}", e.problem_message()))?;
        emit!(out, "  `{flag}` implies `--preset {member}`");
        presets.push(member);
    }
    let selection = PresetSelection {
        presets,
        patch: patch.map(parse_value).transpose()?,
    };
    let applied = b
        .presets
        .select(Value::Object(Default::default()), &selection)
        .map_err(|e| e.problem_message())?;
    emit!(out, "  applied      {}", applied.applied.join(", "));
    emit!(out, "  document     {}", applied.document);
    Ok(())
}

/// The build `query` names (`row`, or `row@revision` for the row at one of
/// its revisions, its moved files unpinned).
fn build_at(
    stack: &BunsenCatalogStack,
    query: &str,
) -> Result<ResolvedBuild, String> {
    let (row, revision) = split_revision(query);
    let name = find(stack, row, &[EntryKind::Build])?;
    let build = stack.resolve_build(&name).map_err(errors)?;
    match revision {
        None => Ok(build),
        Some(revision) => build.at_revision(revision, None).map_err(errors),
    }
}

/// A build's other revisions, one per line: its name and its commit.
pub(super) fn revisions(
    out: &mut String,
    stack: &BunsenCatalogStack,
    query: &str,
) -> Result<(), String> {
    let name = find(stack, query, &[EntryKind::Build])?;
    let b = stack.resolve_build(&name).map_err(errors)?;
    let table = b
        .revisions
        .as_ref()
        .ok_or_else(|| format!("{name} has no other revisions"))?;
    emit!(
        out,
        "{name}: {} revisions of {}",
        table.at.len(),
        table.repo
    );
    for (revision, commit) in &table.at {
        emit!(out, "  {revision:<24} {commit}");
    }
    Ok(())
}
