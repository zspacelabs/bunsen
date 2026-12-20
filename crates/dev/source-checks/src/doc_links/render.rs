//! The architecture fragments' HTML for the book: one snippet per fragment,
//! `<concept>/<section>.html`, which a page takes in by its placeholder
//! `{{frag:<concept>/<section>}}`.
//!
//! `pulldown-cmark` renders them, the parser rustdoc uses, under rustdoc's
//! options ([`RUSTDOC_OPTIONS`]), so the book reads a fragment as the API
//! docs do. A snippet keeps the pages' own HTML:
//!
//! - the summary is the page's opening, `<div class="prose">`; any other
//!   section is a `<section>`, its `###` heading the page's `<h2
//!   id="<section>">` (the anchor `[mp:<concept>/<section>]` names), and each
//!   heading below it a level up;
//! - `[..][ref:<key>]` is its text and then `{{cite:<key>}}`, the citation the
//!   book numbers per page; `[ref:<key>]` alone is the citation alone;
//! - `[..][mp:<concept>]` and `[..][mp:<concept>/<section>]` link the page,
//!   relative to the book's pages (`d-pyramid.html#passes`);
//! - `![..][fig:<name>]` is `{{fig:<name>}}`. Alone in its paragraph, it is a
//!   figure, `<figure class="fig">`, and a next paragraph that opens in bold is
//!   its `<figcaption>`; rustdoc shows the image, then that paragraph;
//! - bold and italics are `<b>` and `<i>`, a table sits in `<div
//!   class="tbl-wrap">`, and a `{` in the text is `&#123;`, which no
//!   placeholder reads.
//!
//! A label nothing resolves is its text alone; the check reports it.

use std::{
    fs,
    path::Path,
};

use pulldown_cmark::{
    BrokenLink,
    CowStr,
    Event,
    HeadingLevel,
    LinkType,
    Options,
    Parser,
    Tag,
    TagEnd,
    html,
};

use super::{
    check::BOOK_URL,
    fragments::{
        Fragment,
        Fragments,
        SUMMARY,
    },
};

/// rustdoc's Markdown options for doc comments.
pub const RUSTDOC_OPTIONS: Options = Options::ENABLE_TABLES
    .union(Options::ENABLE_FOOTNOTES)
    .union(Options::ENABLE_STRIKETHROUGH)
    .union(Options::ENABLE_TASKLISTS)
    .union(Options::ENABLE_SMART_PUNCTUATION);

/// The label prefixes the renderer reads: the tool's own, and figures'.
pub const RENDERED_PREFIXES: [&str; 3] = ["mp:", "ref:", "fig:"];

/// A figure's label prefix: `![..][fig:<name>]`.
const FIGURE: &str = "fig:";

impl Fragments {
    /// Writes each fragment's HTML ([`Fragment::html`]) to
    /// `<dir>/<concept>/<section>.html`, making `dir` if it isn't there, and
    /// returns how many it wrote.
    /// `resolve` is the check's: a label's URL, if it names anything.
    ///
    /// # Errors
    /// When a directory or a snippet can't be written.
    pub fn render(
        &self,
        dir: &Path,
        resolve: impl Fn(&str) -> Option<String>,
    ) -> Result<usize, String> {
        fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        for (id, fragment) in &self.by_id {
            let (_, section) = id.split_once('/').expect("a fragment id has a `/`");
            let path = dir.join(format!("{id}.html"));
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
            }
            fs::write(&path, fragment.html(section, &resolve))
                .map_err(|e| format!("{}: {e}", path.display()))?;
        }
        Ok(self.by_id.len())
    }
}

impl Fragment {
    /// Its HTML for the book, as the section `section` of its concept's
    /// page. `resolve` is the check's: a label's URL, if it names anything.
    pub fn html(
        &self,
        section: &str,
        resolve: impl Fn(&str) -> Option<String>,
    ) -> String {
        let labels = |link: BrokenLink<'_>| {
            let label = link.reference.to_string();
            RENDERED_PREFIXES
                .iter()
                .any(|p| label.starts_with(p))
                .then(|| (CowStr::from(label), CowStr::Borrowed("")))
        };
        let events: Vec<Event<'_>> =
            Parser::new_with_broken_link_callback(&self.text, RUSTDOC_OPTIONS, Some(labels))
                .collect();
        let mut snippet = Snippet::new(section, resolve);
        let mut i = 0;
        while i < events.len() {
            let Some((name, next)) = lone_figure(&events, i) else {
                snippet.push(events[i].clone());
                i += 1;
                continue;
            };
            let figure = format!("<figure class=\"fig\">{{{{fig:{name}}}}}");
            match bold_paragraph(&events, next) {
                Some(end) => {
                    snippet.push_html(format!("{figure}\n<figcaption>"));
                    for event in &events[next + 1..end] {
                        snippet.push(event.clone());
                    }
                    snippet.push_html("</figcaption></figure>\n".to_string());
                    i = end + 1;
                }
                None => {
                    snippet.push_html(format!("{figure}</figure>\n"));
                    i = next;
                }
            }
        }
        let mut body = String::new();
        html::push_html(&mut body, snippet.events.into_iter());
        if section == SUMMARY {
            format!("<div class=\"prose\">\n{body}</div>\n")
        } else {
            format!("<section>\n{body}</section>\n")
        }
    }
}

/// How the end of a link the renderer rewrote is written.
#[derive(Clone, Debug, PartialEq, Eq)]
enum LinkEnd {
    /// Its text, then this (a citation).
    Then(String),

    /// Nothing: its text was skipped, and the citation written for it.
    Skipped,

    /// The link's own end: it was written as a link.
    Close,

    /// Nothing: its text is written as text.
    Text,
}

/// The events of a snippet, as the renderer rewrites them.
struct Snippet<'a, F> {
    /// The section, for its heading's anchor.
    section: &'a str,

    /// The check's resolve.
    resolve: F,

    /// The rewritten events.
    events: Vec<Event<'a>>,

    /// Whether the section's own heading is written yet.
    headed: bool,

    /// How the open link the renderer rewrote ends, if one is open.
    link: Option<LinkEnd>,

    /// Whether a figure is open (its alt text is skipped).
    figure: bool,

    /// How many open images aren't figures: their text is an `alt`
    /// attribute, which `pulldown-cmark` escapes itself.
    images: usize,
}

impl<'a, F: Fn(&str) -> Option<String>> Snippet<'a, F> {
    fn new(
        section: &'a str,
        resolve: F,
    ) -> Self {
        Self {
            section,
            resolve,
            events: Vec::new(),
            headed: false,
            link: None,
            figure: false,
            images: 0,
        }
    }

    /// Writes raw HTML.
    fn push_html(
        &mut self,
        html: String,
    ) {
        self.events.push(Event::InlineHtml(html.into()));
    }

    /// Writes `event`, rewritten.
    fn push(
        &mut self,
        event: Event<'a>,
    ) {
        if self.figure {
            self.figure = !matches!(event, Event::End(TagEnd::Image));
            return;
        }
        if self.link == Some(LinkEnd::Skipped) && !matches!(event, Event::End(TagEnd::Link)) {
            return;
        }
        match event {
            Event::Start(Tag::Link {
                link_type,
                dest_url,
                ..
            }) if is_resolved_label(link_type, &dest_url) => self.open_link(link_type, &dest_url),
            Event::End(TagEnd::Link) if self.link.is_some() => {
                match self.link.take().expect("an open link") {
                    LinkEnd::Then(html) => self.push_html(html),
                    LinkEnd::Close => self.events.push(Event::End(TagEnd::Link)),
                    LinkEnd::Skipped | LinkEnd::Text => {}
                }
            }
            Event::Start(Tag::Image {
                link_type,
                dest_url,
                ..
            }) if is_resolved_label(link_type, &dest_url) && dest_url.starts_with(FIGURE) => {
                let name = &dest_url[FIGURE.len()..];
                self.push_html(format!("{{{{fig:{name}}}}}"));
                self.figure = true;
            }
            Event::Start(tag @ Tag::Image { .. }) => {
                self.images += 1;
                self.events.push(Event::Start(tag));
            }
            Event::End(TagEnd::Image) => {
                self.images -= 1;
                self.events.push(Event::End(TagEnd::Image));
            }
            Event::Text(text) if self.images == 0 => self.push_html(escape(&text)),
            Event::Code(code) if self.images == 0 => {
                self.push_html(format!("<code>{}</code>", escape(&code)));
            }
            Event::Start(Tag::Strong) => self.push_html("<b>".to_string()),
            Event::End(TagEnd::Strong) => self.push_html("</b>".to_string()),
            Event::Start(Tag::Emphasis) => self.push_html("<i>".to_string()),
            Event::End(TagEnd::Emphasis) => self.push_html("</i>".to_string()),
            Event::Start(Tag::Heading { level, .. }) => {
                let id = (!self.headed).then(|| CowStr::from(self.section.to_string()));
                self.headed = true;
                self.events.push(Event::Start(Tag::Heading {
                    level: up(level),
                    id,
                    classes: Vec::new(),
                    attrs: Vec::new(),
                }));
            }
            Event::End(TagEnd::Heading(level)) => {
                self.events.push(Event::End(TagEnd::Heading(up(level))));
            }
            Event::Start(tag @ Tag::Table(_)) => {
                self.events
                    .push(Event::Html("<div class=\"tbl-wrap\">".into()));
                self.events.push(Event::Start(tag));
            }
            Event::End(TagEnd::Table) => {
                self.events.push(Event::End(TagEnd::Table));
                self.events.push(Event::Html("</div>\n".into()));
            }
            event => self.events.push(event),
        }
    }

    /// Opens a link to the label `label`: a citation, a link to a page, or
    /// (a label nothing resolves, or a figure's) its text alone.
    fn open_link(
        &mut self,
        link_type: LinkType,
        label: &str,
    ) {
        let resolved = (self.resolve)(label);
        let end = if let Some(key) = label.strip_prefix("ref:")
            && resolved.is_some()
        {
            let cite = format!("{{{{cite:{key}}}}}");
            if link_type == LinkType::ReferenceUnknown {
                LinkEnd::Then(cite)
            } else {
                self.push_html(cite);
                LinkEnd::Skipped
            }
        } else if let Some(href) = label
            .starts_with("mp:")
            .then_some(resolved)
            .flatten()
            .and_then(|url| url.strip_prefix(BOOK_URL).map(str::to_string))
        {
            self.events.push(Event::Start(Tag::Link {
                link_type: LinkType::Inline,
                dest_url: href.into(),
                title: CowStr::Borrowed(""),
                id: CowStr::Borrowed(""),
            }));
            LinkEnd::Close
        } else {
            LinkEnd::Text
        };
        self.link = Some(end);
    }
}

/// Whether a link or image of `link_type` to `dest_url` is a label the
/// renderer reads, which no definition resolved (the broken-link callback
/// made its destination the label itself).
fn is_resolved_label(
    link_type: LinkType,
    dest_url: &str,
) -> bool {
    matches!(
        link_type,
        LinkType::ReferenceUnknown | LinkType::CollapsedUnknown | LinkType::ShortcutUnknown
    ) && RENDERED_PREFIXES.iter().any(|p| dest_url.starts_with(p))
}

/// If a paragraph holding a figure alone opens at `events[i]`, the figure's
/// name and the index past the paragraph.
fn lone_figure(
    events: &[Event<'_>],
    i: usize,
) -> Option<(String, usize)> {
    let [
        Event::Start(Tag::Paragraph),
        Event::Start(Tag::Image {
            link_type,
            dest_url,
            ..
        }),
        ..,
    ] = events.get(i..)?
    else {
        return None;
    };
    if !is_resolved_label(*link_type, dest_url) {
        return None;
    }
    let name = dest_url.strip_prefix(FIGURE)?.to_string();
    let end = i + events[i..]
        .iter()
        .position(|e| matches!(e, Event::End(TagEnd::Image)))?;
    matches!(events.get(end + 1), Some(Event::End(TagEnd::Paragraph))).then_some((name, end + 2))
}

/// If a paragraph that opens in bold opens at `events[i]`, the index of its
/// end.
fn bold_paragraph(
    events: &[Event<'_>],
    i: usize,
) -> Option<usize> {
    let [Event::Start(Tag::Paragraph), Event::Start(Tag::Strong), ..] = events.get(i..)? else {
        return None;
    };
    Some(
        i + events[i..]
            .iter()
            .position(|e| matches!(e, Event::End(TagEnd::Paragraph)))?,
    )
}

/// A heading's level one up: the page's level for a fragment's.
fn up(level: HeadingLevel) -> HeadingLevel {
    match level {
        HeadingLevel::H1 | HeadingLevel::H2 => HeadingLevel::H1,
        HeadingLevel::H3 => HeadingLevel::H2,
        HeadingLevel::H4 => HeadingLevel::H3,
        HeadingLevel::H5 => HeadingLevel::H4,
        HeadingLevel::H6 => HeadingLevel::H5,
    }
}

/// Text as HTML: `&`, `<` and `>` escaped, and `{` too, so the book reads no
/// placeholder in it.
fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('{', "&#123;")
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    fn resolve(label: &str) -> Option<String> {
        match label {
            "ref:he2016" => Some("https://arxiv.org/abs/1512.03385".into()),
            "mp:residual_unit" => Some(format!("{BOOK_URL}c-residual.html")),
            "mp:residual_unit/preact" => Some(format!("{BOOK_URL}c-residual.html#preact")),
            _ => None,
        }
    }

    fn html(
        section: &str,
        text: &str,
    ) -> String {
        Fragment {
            path: PathBuf::from("f.md"),
            text: text.to_string(),
        }
        .html(section, resolve)
    }

    #[test]
    fn test_summary_is_the_prose() {
        assert_eq!(
            html("summary", "A unit adds its input back.\n"),
            "<div class=\"prose\">\n<p>A unit adds its input back.</p>\n</div>\n"
        );
    }

    #[test]
    fn test_section_heading_is_the_page_anchor() {
        assert_eq!(
            html(
                "preact",
                "### Pre-activation\n\nText.\n\n#### Where\n\n##### Why\n"
            ),
            "<section>\n<h2 id=\"preact\">Pre-activation</h2>\n<p>Text.</p>\n<h3>Where</h3>\n<h4>Why</h4>\n</section>\n"
        );
    }

    #[test]
    fn test_citations() {
        assert_eq!(
            html(
                "summary",
                "As [He et al. 2016][ref:he2016] found [ref:he2016]; [ref:he2016][]. [Gone][ref:gone].\n"
            ),
            "<div class=\"prose\">\n<p>As He et al. 2016{{cite:he2016}} found {{cite:he2016}}; {{cite:he2016}}. Gone.</p>\n</div>\n"
        );
    }

    #[test]
    fn test_page_links() {
        assert_eq!(
            html(
                "summary",
                "See [the unit][mp:residual_unit], [pre-activation][mp:residual_unit/preact], [gone][mp:gone] and [a figure][fig:x].\n"
            ),
            "<div class=\"prose\">\n<p>See <a href=\"c-residual.html\">the unit</a>, <a href=\"c-residual.html#preact\">pre-activation</a>, gone and a figure.</p>\n</div>\n"
        );
    }

    #[test]
    fn test_links_the_renderer_leaves() {
        // A defined label, an inline link, a label of no prefix the
        // renderer reads, and an image that isn't a figure.
        assert_eq!(
            html(
                "summary",
                "[a][x], [b](https://b), [c][other] and ![d](d.png).\n\n[x]: https://x\n"
            ),
            "<div class=\"prose\">\n<p><a href=\"https://x\">a</a>, <a href=\"https://b\">b</a>, [c][other] and <img src=\"d.png\" alt=\"d\" />.</p>\n</div>\n"
        );
    }

    #[test]
    fn test_figure_and_caption() {
        assert_eq!(
            html(
                "preact",
                "### Pre\n\n![Post and pre][fig:post_vs_pre]\n\n**Where the nonlinearity sits.** In v2, after [He et al. 2016][ref:he2016].\n\nAfter.\n"
            ),
            "<section>\n<h2 id=\"preact\">Pre</h2>\n<figure class=\"fig\">{{fig:post_vs_pre}}\n<figcaption><b>Where the nonlinearity sits.</b> In v2, after He et al. 2016{{cite:he2016}}.</figcaption></figure>\n<p>After.</p>\n</section>\n"
        );
    }

    #[test]
    fn test_figure_without_caption_and_inline() {
        // Alone, with no bold paragraph after it: a figure with no caption.
        // In a sentence: the figure's placeholder alone.
        assert_eq!(
            html(
                "summary",
                "![A][fig:a]\n\nNot *bold*.\n\nInline ![B][fig:b] here.\n"
            ),
            "<div class=\"prose\">\n<figure class=\"fig\">{{fig:a}}</figure>\n<p>Not <i>bold</i>.</p>\n<p>Inline {{fig:b}} here.</p>\n</div>\n"
        );
    }

    #[test]
    fn test_tables_code_and_escapes() {
        assert_eq!(
            html(
                "summary",
                "| a | b |\n|---|---|\n| `{{x}}` | 1 < 2 & {{y}} |\n\n```\nfn f() {}\n```\n"
            ),
            "<div class=\"prose\">\n<div class=\"tbl-wrap\"><table><thead><tr><th>a</th><th>b</th></tr></thead><tbody>\n<tr><td><code>&#123;&#123;x}}</code></td><td>1 &lt; 2 &amp; &#123;&#123;y}}</td></tr>\n</tbody></table>\n</div>\n<pre><code>fn f() &#123;}\n</code></pre>\n</div>\n"
        );
    }

    #[test]
    fn test_smart_punctuation_as_rustdoc() {
        assert_eq!(
            html("summary", "A level's \"map\" -- one.\n"),
            "<div class=\"prose\">\n<p>A level’s “map” – one.</p>\n</div>\n"
        );
    }

    #[test]
    fn test_render_writes_each_fragment() {
        let mut fragments = Fragments::default();
        fragments.add("residual_unit/summary", "s.md".into(), "S.\n");
        fragments.add("residual_unit/preact", "p.md".into(), "### Pre\n");
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../target/source-checks-tests/render");
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(fragments.render(&dir, resolve).unwrap(), 2);
        assert_eq!(
            fs::read_to_string(dir.join("residual_unit/summary.html")).unwrap(),
            "<div class=\"prose\">\n<p>S.</p>\n</div>\n"
        );
        assert_eq!(
            fs::read_to_string(dir.join("residual_unit/preact.html")).unwrap(),
            "<section>\n<h2 id=\"preact\">Pre</h2>\n</section>\n"
        );
        fs::remove_dir_all(&dir).unwrap();
    }
}
