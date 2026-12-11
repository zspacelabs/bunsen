//! The flags `language chat run` and `language chat repl` share.

use std::{
    io::{
        BufRead,
        Write,
    },
    sync::Arc,
};

use bunsen::{
    data::builds::BuildSummary,
    errors::{
        BunsenResult,
        sys_at,
    },
    ops::transformers::attention::KVCacheStorage,
};
use bunsen_app::{
    device::DeviceSession,
    logging::{
        LevelFilter,
        LogPolicy,
    },
    run::{
        ModelRun,
        ModelRunArgs,
    },
};

use crate::{
    chat::{
        ChatMessage,
        ChatModel,
        ChatReply,
        ChatSession,
        ChatSessionConfig,
        ChatThinkFlags,
        LmFamily,
        SamplingArgs,
        chat_menu,
        search_config,
    },
    support::{
        ChooseArgs,
        Chosen,
        ModelFit,
    },
};

/// How the checkpoint is loaded and a reply generated.
#[derive(clap::Args, Debug)]
pub struct ChatGenerateFlags {
    #[clap(flatten)]
    run: ModelRunArgs,

    /// The family `--model` chooses among; every family when omitted.
    ///
    /// Its default checkpoint when nothing is named; names an
    /// `hf:org/repo`'s family, which its `config.json` says otherwise.
    #[arg(long, value_enum)]
    pub family: Option<LmFamily>,

    /// The checkpoint, chosen among `--family`'s builds (every chat family's
    /// without it) by `--model` and `--select`, the presets keeping only the
    /// builds that offer them. The family's default when nothing is named.
    #[clap(flatten)]
    choose: ChooseArgs,

    /// A system prompt.
    #[arg(long)]
    system: Option<String>,

    /// The most tokens a reply generates.
    #[arg(long, default_value_t = 1024)]
    max_new_tokens: usize,

    #[clap(flatten)]
    sampling: SamplingArgs,

    /// The positions the KV cache holds; the checkpoint's trained length by
    /// default.
    #[arg(long)]
    context: Option<usize>,

    /// How the KV cache stores its history.
    #[arg(long, value_enum, default_value_t = ChatKvStorage::Auto)]
    kv_storage: ChatKvStorage,
}

/// `--kv-storage`.
#[derive(clap::ValueEnum, Clone, Copy, Debug)]
enum ChatKvStorage {
    Auto,
    Concat,
    PerLayer,
    MultiLayer,
}

impl ChatKvStorage {
    fn storage(self) -> KVCacheStorage {
        match self {
            Self::Auto => KVCacheStorage::Auto,
            Self::Concat => KVCacheStorage::Concat,
            Self::PerLayer => KVCacheStorage::PerLayer,
            Self::MultiLayer => KVCacheStorage::MultiLayer,
        }
    }
}

impl ChatGenerateFlags {
    /// The checkpoint these flags choose, with `presets` (the family flags'
    /// own, such as `--think`'s) among the presets, its family, and every
    /// preset to apply: within `family` (its default when nothing is named),
    /// or outside `family` across every family ([`choose_checkpoint`]); held to
    /// `fit`, the device's, when the device is open.
    pub(super) fn checkpoint(
        &self,
        family: Option<LmFamily>,
        presets: &[(&str, &str)],
        fit: Option<ModelFit>,
    ) -> BunsenResult<(Option<LmFamily>, Chosen<LmFamily>)> {
        let chosen = self.choose.choose(chat_menu(family)?, presets, fit)?;
        Ok((LmFamily::of_choice(family, &chosen.choice), chosen))
    }

    /// Answers `--select-help` and `--model list` over `family`'s menu (every
    /// family's outside `family`), `presets` among the presets, as
    /// [`ChooseArgs::answer_early`]; `true` when it answered.
    pub(super) fn answer_early(
        &self,
        family: Option<LmFamily>,
        presets: &[(&str, &str)],
    ) -> BunsenResult<bool> {
        self.choose.answer_early_on(
            || chat_menu(family),
            &self.run.device,
            self.run.load_policy(),
            presets,
        )
    }

    /// Opens the device, and loads the checkpoint on it: `family`'s, or
    /// outside `family` whichever `--model` names. Also returns the lookup
    /// expression it loaded (the checkpoint's name, with the presets
    /// `--preset` and `family`'s flags add), and the build that answered
    /// it, for a command to report ([`log_build`](crate::support::log_build)).
    pub(super) fn load(
        &self,
        family: Option<LmFamily>,
        presets: &[(&str, &str)],
    ) -> BunsenResult<(DeviceSession, Arc<ChatModel>, String, BuildSummary)> {
        self.run
            .init_logging(LogPolicy::new(LevelFilter::Warn, LevelFilter::Warn))?;
        let ModelRun {
            cache,
            device,
            policy,
        } = self.run.open()?;
        self.sampling.seed_device(&device);
        let fit = self.choose.fit(&device, policy);
        let (family, chosen) = self.checkpoint(family, presets, fit)?;
        let family = LmFamily::or_of_ref(family, &chosen.choice.spec(), &cache)?;
        let (chat, build) = family.chat(&chosen.spec, &cache, &device, policy)?;
        Ok((device, chat, chosen.spec, build))
    }

    /// The session config these flags and `family`'s give, over `chat`'s
    /// defaults.
    fn config(
        &self,
        chat: &ChatModel,
    ) -> ChatSessionConfig {
        let defaults = search_config(chat.generation());
        let search = self.sampling.search(defaults);
        ChatSessionConfig::new()
            .with_max_new_tokens(self.max_new_tokens)
            .with_search(Some(search))
            .with_context(self.context)
            .with_storage(self.kv_storage.storage())
    }

    /// A session over `chat`, opened with the system prompt.
    fn session(
        &self,
        chat: &Arc<ChatModel>,
        config: ChatSessionConfig,
        device: &DeviceSession,
    ) -> ChatSession {
        let mut session = chat.session(config, device);
        if let Some(system) = &self.system {
            session.push(ChatMessage::system(system.clone()));
        }
        session
    }

    /// Sends `user`, streaming the reply to stdout (its thinking only when
    /// `think` shows it), and reports it under `--stats`: `model`,
    /// the lookup expression loaded, on a line of its own, then the reply's
    /// numbers.
    fn reply(
        &self,
        session: &mut ChatSession,
        think: &ChatThinkFlags,
        model: &str,
        user: &str,
    ) -> BunsenResult<ChatReply> {
        let mut out = std::io::stdout().lock();
        let mut hidden = ChatThinkingFilter::new(think.hide_thinking());
        let mut failed = None;
        let reply = session.send(user, &mut |delta| {
            let shown = hidden.push(delta);
            if let Err(e) = out.write_all(shown.as_bytes()).and_then(|()| out.flush()) {
                failed.get_or_insert(e);
            }
        })?;
        writeln!(out).map_err(sys_at("write to", "stdout"))?;
        if !hidden.done {
            eprintln!("[the reply ran out of tokens while thinking; --show-thinking shows it]");
        }
        if let Some(e) = failed {
            return Err(sys_at("write to", "stdout")(e));
        }
        self.sampling
            .print_stats(model, session.model().float_dtype(), &reply, "reply");
        Ok(reply)
    }

    /// Answers `prompt` with `chat`, `model` the lookup expression loaded,
    /// once.
    pub(super) fn run_once(
        &self,
        chat: &Arc<ChatModel>,
        think: &ChatThinkFlags,
        device: &DeviceSession,
        model: &str,
        prompt: &str,
    ) -> BunsenResult<()> {
        let mut session = self.session(chat, self.config(chat), device);
        self.reply(&mut session, think, model, prompt)?;
        Ok(())
    }

    /// Holds a conversation on stdin with `chat`, `model` the lookup
    /// expression loaded.
    pub(super) fn converse(
        &self,
        chat: &Arc<ChatModel>,
        think: &ChatThinkFlags,
        device: &DeviceSession,
        model: &str,
    ) -> BunsenResult<()> {
        let config = self.config(chat);
        let mut session = self.session(chat, config.clone(), device);
        let stdin = std::io::stdin();
        let mut lines = stdin.lock().lines();
        loop {
            eprint!("> ");
            let Some(line) = lines.next() else { break };
            let line = line.map_err(sys_at("read", "stdin"))?;
            match line.trim() {
                "" => continue,
                "/quit" => break,
                "/reset" => {
                    session = self.session(chat, config.clone(), device);
                    eprintln!("[a new conversation]");
                }
                user => {
                    self.reply(&mut session, think, model, user)?;
                }
            }
        }
        Ok(())
    }
}

/// Hides a reply's thinking from the stream: everything up to and through
/// `</think>`, when the reply opens with `<think>`.
struct ChatThinkingFilter {
    seen: String,
    done: bool,
    /// The thinking just ended: the newlines before the answer are dropped.
    trim: bool,
}

impl ChatThinkingFilter {
    fn new(hide: bool) -> Self {
        Self {
            seen: String::new(),
            done: !hide,
            trim: false,
        }
    }

    fn push(
        &mut self,
        delta: &str,
    ) -> String {
        if self.done {
            if !self.trim {
                return delta.to_string();
            }
            let shown = delta.trim_start_matches('\n');
            self.trim = shown.is_empty();
            return shown.to_string();
        }
        self.seen.push_str(delta);
        let opening = self.seen.trim_start();
        if !"<think>".starts_with(opening) && !opening.starts_with("<think>") {
            // Not a thinking reply after all.
            self.done = true;
            return std::mem::take(&mut self.seen);
        }
        match self.seen.split_once("</think>") {
            Some((_, answer)) => {
                self.done = true;
                let answer = answer.trim_start_matches('\n').to_string();
                self.trim = answer.is_empty();
                self.seen.clear();
                answer
            }
            None => String::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use bunsen::kits::language::generation::{
        nanochat::pretrained::DEFAULT_NANOCHAT_MODEL,
        qwen3::pretrained::DEFAULT_QWEN3_MODEL,
    };
    use clap::Parser;

    use super::*;

    /// The flags alone, as `language chat run` and `language chat repl` flatten
    /// them.
    #[derive(clap::Parser, Debug)]
    struct Args {
        #[clap(flatten)]
        flags: ChatGenerateFlags,
    }

    #[test]
    fn test_thinking_filter() {
        let mut hide = ChatThinkingFilter::new(true);
        let shown: String = ["<thi", "nk>\nhm", "\n</think>", "\n\nBlue."]
            .iter()
            .map(|d| hide.push(d))
            .collect();
        assert_eq!(shown, "Blue.");

        let mut plain = ChatThinkingFilter::new(true);
        let shown: String = ["Bl", "ue."].iter().map(|d| plain.push(d)).collect();
        assert_eq!(shown, "Blue.");

        let mut show = ChatThinkingFilter::new(false);
        assert_eq!(show.push("<think>x"), "<think>x");
    }

    /// In `family`, an omitted `--model` is the family's default; outside
    /// it, Qwen3's.
    #[test]
    fn test_checkpoint() {
        let Args { flags } = Args::try_parse_from(["run"]).unwrap();
        let checkpoint = |family| {
            let (family, chosen) = flags.checkpoint(family, &[], None).unwrap();
            (family, chosen.spec, chosen.presets)
        };
        assert_eq!(
            checkpoint(None),
            (
                Some(LmFamily::Qwen3),
                DEFAULT_QWEN3_MODEL.to_string(),
                Vec::new()
            )
        );
        assert_eq!(
            checkpoint(Some(LmFamily::NanoChat)),
            (
                Some(LmFamily::NanoChat),
                DEFAULT_NANOCHAT_MODEL.to_string(),
                Vec::new()
            )
        );
    }

    /// A family flag's preset (`--think`'s) chooses among the builds that
    /// offer it and reaches the load for every family that has it, Qwen3.5's
    /// as well as Qwen3's (#673); a family without it chooses nothing.
    #[test]
    fn test_family_presets_choose_and_load() {
        let Args { flags } = Args::try_parse_from(["run"]).unwrap();
        let think = [("thinking", "--think")];
        let no_think = [("no-thinking", "--no-think")];

        let (family, chosen) = flags
            .checkpoint(Some(LmFamily::Qwen3_5), &think, None)
            .unwrap();
        assert_eq!(family, Some(LmFamily::Qwen3_5));
        assert_eq!(chosen.presets, ["thinking"]);
        assert!(chosen.spec.ends_with("[thinking]"), "{}", chosen.spec);
        let (family, chosen) = flags.checkpoint(None, &no_think, None).unwrap();
        assert_eq!(family, Some(LmFamily::Qwen3));
        assert_eq!(chosen.presets, ["no-thinking"]);
        assert!(
            flags
                .checkpoint(Some(LmFamily::NanoChat), &think, None)
                .is_err()
        );
    }
}
