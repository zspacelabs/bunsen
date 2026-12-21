//! A checkpoint's chat template.
use std::{
    collections::BTreeMap,
    path::Path,
};

use bunsen::{
    errors::{
        BunsenError,
        BunsenErrorCategory,
        BunsenResult,
        ForeignResultExt,
        sys_at,
    },
    kits::support::model_config::{
        ChatTemplateSource,
        MessageContent,
    },
};
use minijinja::Environment;
use serde::Serialize;
use time::OffsetDateTime;

/// One turn of a conversation, as a chat template reads it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ChatMessage {
    /// `system`, `user` or `assistant`.
    pub role: String,

    /// What was said; for an assistant, its answer.
    pub content: String,

    /// An assistant's thinking, when it is kept apart from the answer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

impl ChatMessage {
    /// A turn of `role`.
    pub fn new(
        role: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            reasoning_content: None,
        }
    }

    /// A system prompt.
    pub fn system(content: impl Into<String>) -> Self {
        Self::new("system", content)
    }

    /// A user turn.
    pub fn user(content: impl Into<String>) -> Self {
        Self::new("user", content)
    }

    /// An assistant turn.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new("assistant", content)
    }

    /// The same turn, with its thinking kept apart.
    pub fn with_reasoning(
        mut self,
        reasoning: impl Into<String>,
    ) -> Self {
        self.reasoning_content = Some(reasoning.into());
        self
    }
}

/// The template's name in its environment.
const NAME: &str = "chat";

/// A checkpoint's chat template: the Jinja its `tokenizer_config.json`
/// carries, which renders a conversation as the text the model was tuned
/// on.
///
/// Rendered by `minijinja` as `transformers`' `apply_chat_template` renders
/// it: blocks trimmed and left-stripped, Python's string methods
/// (`startswith`, `split`, `strip`, ...) available, an undefined variable
/// falsy, `raise_exception` failing the render. A template sees the
/// tokenizer's special tokens (`bos_token`, `eos_token`, `pad_token`,
/// `unk_token`) as `transformers` passes them: Gemma's opens with
/// `{{ bos_token }}`. A Qwen3 template reads `enable_thinking` (absent unless
/// given) and `add_generation_prompt`; it renders no tools here. It may call
/// `strftime_now(format)`, which `transformers` provides (Llama 3.1's and
/// 3.2's date their system turn by it): the date and time now, in UTC, or the
/// time [`with_now`](Self::with_now) fixes. A message's `content` is a
/// string; under [`MessageContent::Parts`], a user's or an assistant's is a
/// list of one text part, as a template that filters parts by type reads it
/// (Llama Guard 3 1B's, Llama 3.2 Vision's), and a system turn's stays a
/// string, as `transformers`' callers pass it and Llama 3.2 Vision's
/// template reads it (`messages[0]['content']|trim`).
#[derive(Debug)]
pub struct ChatTemplate {
    env: Environment<'static>,
    special_tokens: BTreeMap<String, String>,
    message_content: MessageContent,
}

/// Adds `strftime_now(format)` to `env`: `now()` formatted by Python's
/// `strftime` directives ([`strftime`]).
fn add_strftime_now(
    env: &mut Environment<'static>,
    now: impl Fn() -> OffsetDateTime + Send + Sync + 'static,
) {
    env.add_function(
        "strftime_now",
        move |format: String| -> Result<String, minijinja::Error> {
            strftime(now(), &format)
                .map_err(|e| minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e))
        },
    );
}

/// `at` formatted as Python's `strftime` formats it, for the directives a
/// chat template's date uses: `%d`, `%e`, `%m`, `%y`, `%Y`, `%b`, `%B`,
/// `%a`, `%A`, `%j`, `%H`, `%I`, `%M`, `%S`, `%p` and `%%`, in the C locale.
///
/// # Errors
/// The directive, when it is another.
pub fn strftime(
    at: OffsetDateTime,
    format: &str,
) -> Result<String, String> {
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    const DAYS: [&str; 7] = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ];
    let month = MONTHS[usize::from(u8::from(at.month())) - 1];
    let day = DAYS[usize::from(at.weekday().number_days_from_monday())];
    let hour12 = match at.hour() % 12 {
        0 => 12,
        h => h,
    };
    let mut out = String::new();
    let mut chars = format.chars();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        let directive = chars.next().ok_or("a format ending in `%`")?;
        let piece = match directive {
            'd' => format!("{:02}", at.day()),
            'e' => format!("{:2}", at.day()),
            'm' => format!("{:02}", u8::from(at.month())),
            'y' => format!("{:02}", at.year().rem_euclid(100)),
            'Y' => at.year().to_string(),
            'b' => month[..3].to_string(),
            'B' => month.to_string(),
            'a' => day[..3].to_string(),
            'A' => day.to_string(),
            'j' => format!("{:03}", at.ordinal()),
            'H' => format!("{:02}", at.hour()),
            'I' => format!("{hour12:02}"),
            'M' => format!("{:02}", at.minute()),
            'S' => format!("{:02}", at.second()),
            'p' => (if at.hour() < 12 { "AM" } else { "PM" }).to_string(),
            '%' => "%".to_string(),
            other => return Err(format!("`strftime_now`: no `%{other}` directive here")),
        };
        out.push_str(&piece);
    }
    Ok(out)
}

/// A message as a template that reads content parts sees it: a user's or an
/// assistant's content a list of one `{"type": "text", "text": ...}` part, a
/// system turn's a string.
#[derive(Serialize)]
struct PartsMessage<'a> {
    role: &'a str,
    content: PartsContent<'a>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<&'a str>,
}

impl<'a> PartsMessage<'a> {
    /// `message` as a template that reads content parts sees it.
    fn of(message: &'a ChatMessage) -> Self {
        let content = if message.role == "system" {
            PartsContent::Text(&message.content)
        } else {
            PartsContent::Parts([TextPart {
                kind: "text",
                text: &message.content,
            }])
        };
        Self {
            role: &message.role,
            content,
            reasoning_content: message.reasoning_content.as_deref(),
        }
    }
}

/// A [`PartsMessage`]'s content: a string, or a list of one text part.
#[derive(Serialize)]
#[serde(untagged)]
enum PartsContent<'a> {
    /// A system turn's: a string.
    Text(&'a str),

    /// A user's or an assistant's: one text part.
    Parts([TextPart<'a>; 1]),
}

/// One text part of a [`PartsMessage`].
#[derive(Serialize)]
struct TextPart<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    text: &'a str,
}

/// A `tokenizer_config.json`'s special tokens, by their template names: each
/// a string, or an added token's `content`.
fn special_tokens(config: &serde_json::Value) -> BTreeMap<String, String> {
    ["bos_token", "eos_token", "pad_token", "unk_token"]
        .into_iter()
        .filter_map(|key| {
            let value = config.get(key)?;
            let content = value
                .as_str()
                .or_else(|| value.get("content").and_then(serde_json::Value::as_str))?;
            Some((key.to_string(), content.to_string()))
        })
        .collect()
}

impl ChatTemplate {
    /// The template of a `tokenizer_config.json` file.
    ///
    /// # Errors
    /// [`Sys`](bunsen::errors::BunsenErrorCategory::Sys) or
    /// [`Absent`](bunsen::errors::BunsenErrorCategory::Absent) when it cannot be
    /// read; as [`from_tokenizer_config`](Self::from_tokenizer_config).
    pub fn from_file(tokenizer_config_json: &Path) -> BunsenResult<Self> {
        let json = std::fs::read_to_string(tokenizer_config_json)
            .map_err(sys_at("read", tokenizer_config_json))?;
        Self::from_tokenizer_config(&json).map_err(|e| e.context(tokenizer_config_json.display()))
    }

    /// The template in a file of its own (`chat_template.jinja`), its special
    /// tokens those of a `tokenizer_config.json`.
    ///
    /// # Errors
    /// [`Sys`](bunsen::errors::BunsenErrorCategory::Sys) or
    /// [`Absent`](bunsen::errors::BunsenErrorCategory::Absent) when a file cannot
    /// be read; [`Malformed`](bunsen::errors::BunsenErrorCategory::Malformed)
    /// when the config does not parse or the template does not compile.
    pub fn from_jinja_file(
        template: &Path,
        tokenizer_config_json: &Path,
    ) -> BunsenResult<Self> {
        let source = std::fs::read_to_string(template).map_err(sys_at("read", template))?;
        let json = std::fs::read_to_string(tokenizer_config_json)
            .map_err(sys_at("read", tokenizer_config_json))?;
        let value = Self::parse_config(&json)?;
        Ok(Self::try_new(&source)
            .map_err(|e| e.context(template.display()))?
            .with_special_tokens(special_tokens(&value)))
    }

    /// The template a policy names ([`ChatTemplateSource`]): a file of the
    /// checkpoint's, found by its key through `file`, or a source of its own;
    /// either way, its special tokens those of `tokenizer_config_json`.
    ///
    /// # Errors
    /// [`Malformed`](bunsen::errors::BunsenErrorCategory::Malformed)
    /// when the checkpoint lacks the file, or the template does not compile;
    /// as [`from_file`](Self::from_file) and
    /// [`from_jinja_file`](Self::from_jinja_file).
    pub fn from_source<'a>(
        source: &ChatTemplateSource,
        file: impl Fn(&str) -> Option<&'a Path>,
        tokenizer_config_json: &Path,
    ) -> BunsenResult<Self> {
        match source {
            ChatTemplateSource::File { file: key } => {
                let path = file(key).ok_or_else(|| {
                    BunsenError::malformed(format!(
                        "a chat template in {key:?}, which the checkpoint does not have"
                    ))
                })?;
                if path == tokenizer_config_json {
                    Self::from_file(path)
                } else {
                    Self::from_jinja_file(path, tokenizer_config_json)
                }
            }
            ChatTemplateSource::Inline(source) => {
                let json = std::fs::read_to_string(tokenizer_config_json)
                    .map_err(sys_at("read", tokenizer_config_json))?;
                Ok(Self::try_new(source)?
                    .with_special_tokens(special_tokens(&Self::parse_config(&json)?)))
            }
        }
    }

    fn parse_config(json: &str) -> BunsenResult<serde_json::Value> {
        serde_json::from_str(json)
            .or_category(BunsenErrorCategory::Malformed, "a tokenizer_config.json")
    }

    /// The template of a `tokenizer_config.json`, with its special tokens.
    ///
    /// # Errors
    /// [`Malformed`](bunsen::errors::BunsenErrorCategory::Malformed)
    /// when it does not parse, has no `chat_template`, or the template does
    /// not compile.
    pub fn from_tokenizer_config(json: &str) -> BunsenResult<Self> {
        let value = Self::parse_config(json)?;
        let source = value
            .get("chat_template")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                BunsenError::malformed("a tokenizer_config.json without a chat_template")
            })?;
        Ok(Self::try_new(source)?.with_special_tokens(special_tokens(&value)))
    }

    /// This template, seeing `special_tokens` (`bos_token` and its kin) by
    /// name.
    pub fn with_special_tokens(
        self,
        special_tokens: BTreeMap<String, String>,
    ) -> Self {
        Self {
            special_tokens,
            ..self
        }
    }

    /// This template, reading each message's content as `message_content`
    /// says.
    pub fn with_message_content(
        self,
        message_content: MessageContent,
    ) -> Self {
        Self {
            message_content,
            ..self
        }
    }

    /// This template, its `strftime_now` reading `now` rather than the
    /// clock: a render that does not change with the date.
    pub fn with_now(
        mut self,
        now: OffsetDateTime,
    ) -> Self {
        add_strftime_now(&mut self.env, move || now);
        self
    }

    /// A template from its Jinja source.
    ///
    /// # Errors
    /// [`Malformed`](bunsen::errors::BunsenErrorCategory::Malformed)
    /// when it does not compile.
    pub fn try_new(source: &str) -> BunsenResult<Self> {
        let mut env = Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function(
            "raise_exception",
            |message: String| -> Result<String, minijinja::Error> {
                Err(minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    message,
                ))
            },
        );
        add_strftime_now(&mut env, OffsetDateTime::now_utc);
        env.add_template_owned(NAME, source.to_string())
            .or_category(BunsenErrorCategory::Malformed, "a chat template")?;
        Ok(Self {
            env,
            special_tokens: BTreeMap::new(),
            message_content: MessageContent::Text,
        })
    }

    /// Renders a conversation.
    ///
    /// # Arguments
    /// * `messages` - the conversation so far.
    /// * `add_generation_prompt` - whether to open the assistant's next turn.
    /// * `enable_thinking` - Qwen3's switch; `None` leaves it undefined, as a
    ///   caller who does not pass it does.
    ///
    /// # Errors
    /// [`Malformed`](bunsen::errors::BunsenErrorCategory::Malformed)
    /// when the template fails on the conversation.
    pub fn render(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
    ) -> BunsenResult<String> {
        let template = self.env.get_template(NAME).expect("added at construction");
        let messages = match self.message_content {
            MessageContent::Text => minijinja::Value::from_serialize(messages),
            MessageContent::Parts => minijinja::Value::from_serialize(
                messages.iter().map(PartsMessage::of).collect::<Vec<_>>(),
            ),
        };
        let base = minijinja::context! {
            messages,
            add_generation_prompt,
            ..minijinja::Value::from_serialize(&self.special_tokens)
        };
        let context = match enable_thinking {
            Some(enable_thinking) => minijinja::context! { enable_thinking, ..base },
            None => base,
        };
        template
            .render(context)
            .or_category(BunsenErrorCategory::Malformed, "a chat template's render")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Qwen3's thinking switch and its multi-turn rule, in miniature: the
    /// shape the real template has.
    const TOY: &str = r#"{%- for message in messages %}
{%- if message.role == "assistant" and '</think>' in message.content %}
{{- '<|im_start|>assistant\n' + message.content.split('</think>')[-1].lstrip('\n') + '<|im_end|>\n' }}
{%- else %}
{{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}
{%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
{{- '<|im_start|>assistant\n' }}
{%- if enable_thinking is defined and enable_thinking is false %}
{{- '<think>\n\n</think>\n\n' }}
{%- endif %}
{%- endif %}"#;

    #[test]
    fn test_render() {
        let template = ChatTemplate::try_new(TOY).unwrap();
        let messages = [
            ChatMessage::user("hi"),
            ChatMessage::assistant("<think>\nhm\n</think>\n\nhello"),
            ChatMessage::user("again"),
        ];
        let text = template.render(&messages, true, None).unwrap();
        assert_eq!(
            text,
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nhello<|im_end|>\n\
             <|im_start|>user\nagain<|im_end|>\n<|im_start|>assistant\n"
        );
        let off = template.render(&messages[..1], true, Some(false)).unwrap();
        assert!(off.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        let on = template.render(&messages[..1], true, Some(true)).unwrap();
        assert!(on.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn test_from_tokenizer_config() {
        let json = serde_json::json!({ "chat_template": TOY }).to_string();
        ChatTemplate::from_tokenizer_config(&json).unwrap();
        assert!(ChatTemplate::from_tokenizer_config("{}").is_err());
    }

    /// Gemma 2's template, as its `tokenizer_config.json` has it: the special
    /// tokens reach it, a model's turn is `model`, and a system turn is
    /// refused through `raise_exception`.
    const GEMMA2: &str = "{{ bos_token }}{% if messages[0]['role'] == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}{% for message in messages %}{% if (message['role'] == 'assistant') %}{% set role = 'model' %}{% else %}{% set role = message['role'] %}{% endif %}{{ '<start_of_turn>' + role + '\n' + message['content'] | trim + '<end_of_turn>\n' }}{% endfor %}{% if add_generation_prompt %}{{'<start_of_turn>model\n'}}{% endif %}";

    #[test]
    fn test_special_tokens_and_raise_exception() {
        let json = serde_json::json!({
            "chat_template": GEMMA2,
            "bos_token": "<bos>",
            "eos_token": {"content": "<eos>", "special": true},
        })
        .to_string();
        let template = ChatTemplate::from_tokenizer_config(&json).unwrap();
        let text = template
            .render(
                &[ChatMessage::user(" hi "), ChatMessage::assistant("hello")],
                true,
                None,
            )
            .unwrap();
        assert_eq!(
            text,
            "<bos><start_of_turn>user\nhi<end_of_turn>\n<start_of_turn>model\nhello<end_of_turn>\n\
             <start_of_turn>model\n"
        );
        let err = template
            .render(&[ChatMessage::system("be brief")], true, None)
            .unwrap_err();
        assert!(
            format!("{err:?}").contains("System role not supported"),
            "{err:?}"
        );
    }

    /// A map literal iterates in its keys' order, as a Python dict does:
    /// Llama Guard 3's categories, `S1` to `S13`, not `S1`, `S10`, ...
    #[test]
    fn test_maps_keep_their_order() {
        let template = ChatTemplate::try_new(
            "{% for k in {'S1': 1, 'S2': 2, 'S10': 3} %}{{ k }} {% endfor %}",
        )
        .unwrap();
        assert_eq!(template.render(&[], false, None).unwrap(), "S1 S2 S10 ");
    }

    /// Under [`MessageContent::Parts`], a template that filters content parts
    /// by type (Llama Guard 3 1B's shape) reads each message; given strings,
    /// it reads nothing.
    #[test]
    fn test_content_parts() {
        const PARTS: &str = "{% for m in messages %}{% for c in m['content'] | selectattr('type', 'equalto', 'text') %}{{ m['role'] }}: {{ c['text'] }}\n{% endfor %}{% endfor %}";
        let messages = [ChatMessage::user("hi"), ChatMessage::assistant("hello")];
        let template = ChatTemplate::try_new(PARTS).unwrap();
        assert_eq!(template.render(&messages, false, None).unwrap(), "");
        let template = template.with_message_content(MessageContent::Parts);
        assert_eq!(
            template.render(&messages, false, None).unwrap(),
            "user: hi\nassistant: hello\n"
        );
    }

    /// Llama 3.2 Vision's template in miniature: its system turn read as a
    /// string (`messages[0]['content']|trim`) and always written, and every
    /// other turn's content read by its parts' types.
    const VISION: &str = "{%- if messages[0]['role'] == 'system' %}{%- set system_message = messages[0]['content']|trim %}{%- set messages = messages[1:] %}{%- else %}{%- set system_message = '' %}{%- endif %}{{- '<|start_header_id|>system<|end_header_id|>\n\n' + system_message + '<|eot_id|>' }}{%- for message in messages %}{{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' }}{%- for content in message['content'] %}{%- if content['type'] == 'text' %}{{- content['text'] }}{%- endif %}{%- endfor %}{{- '<|eot_id|>' }}{%- endfor %}";

    /// Under [`MessageContent::Parts`], a system turn's content stays a
    /// string, as Llama 3.2 Vision's template reads it: the system text
    /// lands as text, and the other turns' through their parts.
    #[test]
    fn test_content_parts_keep_a_system_turn_a_string() {
        let template = ChatTemplate::try_new(VISION)
            .unwrap()
            .with_message_content(MessageContent::Parts);
        let messages = [
            ChatMessage::system(" Answer in one word. "),
            ChatMessage::user("What is the capital of France?"),
            ChatMessage::assistant("Paris."),
        ];
        assert_eq!(
            template.render(&messages, false, None).unwrap(),
            "<|start_header_id|>system<|end_header_id|>\n\nAnswer in one word.<|eot_id|>\
             <|start_header_id|>user<|end_header_id|>\n\nWhat is the capital of France?<|eot_id|>\
             <|start_header_id|>assistant<|end_header_id|>\n\nParis.<|eot_id|>"
        );
        assert_eq!(
            template.render(&messages[1..2], false, None).unwrap(),
            "<|start_header_id|>system<|end_header_id|>\n\n<|eot_id|>\
             <|start_header_id|>user<|end_header_id|>\n\nWhat is the capital of France?<|eot_id|>"
        );
    }

    /// A time in UTC.
    fn utc(
        year: i32,
        month: time::Month,
        day: u8,
        (h, m, s): (u8, u8, u8),
    ) -> OffsetDateTime {
        time::Date::from_calendar_date(year, month, day)
            .unwrap()
            .with_hms(h, m, s)
            .unwrap()
            .assume_utc()
    }

    /// `strftime` formats a fixed time as Python does; an unknown directive
    /// is refused.
    #[test]
    fn test_strftime() {
        let at = utc(2024, time::Month::July, 6, (15, 4, 5));
        assert_eq!(strftime(at, "%d %b %Y").unwrap(), "06 Jul 2024");
        assert_eq!(
            strftime(at, "%A %e %B %y, %I:%M:%S %p, day %j, 100%%").unwrap(),
            "Saturday  6 July 24, 03:04:05 PM, day 188, 100%"
        );
        assert!(strftime(at, "%Q").is_err());
    }

    /// A template calls `strftime_now`: the clock's date, or the time
    /// `with_now` fixes.
    #[test]
    fn test_strftime_now() {
        let template = ChatTemplate::try_new("{{ strftime_now('%d %b %Y') }}").unwrap();
        let today = strftime(OffsetDateTime::now_utc(), "%d %b %Y").unwrap();
        let rendered = template.render(&[], false, None).unwrap();
        // Unless the day turned between the two reads.
        assert!(
            rendered == today || rendered.len() == today.len(),
            "{rendered}"
        );
        let fixed = template.with_now(utc(2024, time::Month::July, 26, (0, 0, 0)));
        assert_eq!(fixed.render(&[], false, None).unwrap(), "26 Jul 2024");
    }
}
