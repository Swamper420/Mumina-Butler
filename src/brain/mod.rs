//! Conversation orchestration: system prompt, memory, optional web-search context and
//! streaming replies chunked into sentences for low-latency TTS.

pub mod memory;

use std::sync::{Arc, Mutex};

use futures::StreamExt;
use tokio::sync::mpsc;
use tracing::{info, warn};

use crate::config::{LlmConfig, ThinkSetting};
use crate::error::Result;
use crate::services::llm::{ChatMessage, ChatRequest, LlmClient};
use crate::services::search::{WebSearcher, format_search_context};
use crate::services::think::{SentenceChunker, clean_for_speech, clean_response_text};
use crate::util::lock;
use memory::Memory;

/// Spoken when the LLM cannot be reached at all.
pub const BRAIN_OFFLINE: &str = "My brain is offline.";
const NO_THINKING_NOTE: &str =
    " Never output thinking blocks or chain-of-thought; answer directly.";

/// Something someone said in voice chat (for hourly reports and DJ context).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Transcript {
    pub at: std::time::Instant,
    pub user: String,
    pub text: String,
}

pub struct Brain {
    llm: Arc<dyn LlmClient>,
    searcher: Arc<dyn WebSearcher>,
    memory: Mutex<Memory>,
    system_prompt: String,
    bot_name: String,
}

/// The system prompt for a chat turn (pure).
#[must_use]
pub fn build_system_prompt(base: &str, thinking_disabled: bool, now: &str, web: &str) -> String {
    let mut prompt = base.to_string();
    if thinking_disabled {
        prompt.push_str(NO_THINKING_NOTE);
    }
    prompt.push_str(&format!("\nContext: The time is {now}."));
    if !web.is_empty() {
        prompt.push_str("\n\n");
        prompt.push_str(web);
    }
    prompt
}

/// The hourly status-report prompt (pure).
#[must_use]
pub fn hourly_report_messages(
    system_prompt: &str,
    now: &str,
    users: &[String],
    transcripts: &[Transcript],
) -> Vec<ChatMessage> {
    let users_text = if users.is_empty() {
        "Nobody else is here.".to_string()
    } else {
        users.join(", ")
    };
    let transcript_text = if transcripts.is_empty() {
        "Nobody has spoken recently.".to_string()
    } else {
        transcripts
            .iter()
            .map(|t| format!("- {}: {}", t.user, t.text))
            .collect::<Vec<_>>()
            .join("\n")
    };
    vec![
        ChatMessage::system(format!(
            "{system_prompt} The time is currently {now}. You give a regular hourly status \
             update to the room. Mention the current time, note who is in the room \
             ({users_text}), and briefly summarize or comment on the vibe based on the last few \
             minutes of conversation, if any.\nKeep it short (under 4 sentences), witty, and \
             butler-like, in English."
        )),
        ChatMessage::user(format!(
            "Recent conversation:\n{transcript_text}\n\nGive the status update."
        )),
    ]
}

fn local_time() -> String {
    chrono::Local::now().format("%H:%M").to_string()
}

impl Brain {
    #[must_use]
    pub fn new(
        llm: Arc<dyn LlmClient>,
        searcher: Arc<dyn WebSearcher>,
        config: &LlmConfig,
        bot_name: &str,
    ) -> Self {
        Self {
            llm,
            searcher,
            memory: Mutex::new(Memory::new(
                config.max_history,
                config.context_size,
                config.memory_enabled,
            )),
            system_prompt: config.system_prompt.clone(),
            bot_name: bot_name.to_string(),
        }
    }

    #[must_use]
    pub fn llm(&self) -> &Arc<dyn LlmClient> {
        &self.llm
    }

    #[must_use]
    pub fn searcher(&self) -> &Arc<dyn WebSearcher> {
        &self.searcher
    }

    #[must_use]
    pub fn default_system_prompt(&self) -> &str {
        &self.system_prompt
    }

    // ---- memory -----------------------------------------------------------------------------

    pub fn reset_memory(&self) {
        lock(&self.memory).reset();
    }

    pub fn undo_memory(&self) -> bool {
        lock(&self.memory).undo()
    }

    pub fn toggle_memory(&self) -> bool {
        lock(&self.memory).toggle()
    }

    #[must_use]
    pub fn memory_enabled(&self) -> bool {
        lock(&self.memory).is_enabled()
    }

    #[must_use]
    pub fn memory_messages(&self) -> Vec<ChatMessage> {
        lock(&self.memory).messages()
    }

    // ---- prompting --------------------------------------------------------------------------

    /// Web-search context for `prompt`: `explicit` when given, otherwise a live search when the
    /// heuristic says the prompt needs real-time information.
    pub async fn search_context(&self, prompt: &str, explicit: Option<String>) -> String {
        if let Some(context) = explicit {
            return context;
        }
        if !self.searcher.should_search(prompt) {
            return String::new();
        }
        info!(prompt, "performing web search");
        match self
            .searcher
            .search(prompt, self.searcher.default_max_results())
            .await
        {
            Ok(results) => format_search_context(prompt, &results),
            Err(err) => {
                warn!(%err, "web search failed");
                String::new()
            }
        }
    }

    /// Full message list for a chat turn: system prompt (+ time, + web context), memory, prompt.
    pub async fn build_messages(
        &self,
        prompt: &str,
        dynamic_prompt: Option<&str>,
        search_context: Option<String>,
    ) -> Vec<ChatMessage> {
        let web = self.search_context(prompt, search_context).await;
        let base = dynamic_prompt.unwrap_or(&self.system_prompt);
        let system = build_system_prompt(base, self.llm.thinking_disabled(), &local_time(), &web);
        let mut messages = vec![ChatMessage::system(system)];
        messages.extend(self.memory_messages());
        messages.push(ChatMessage::user(prompt));
        messages
    }

    /// Stream a reply as speakable sentences. The exchange is remembered once complete.
    /// Dropping the receiver cancels the generation.
    pub fn respond_stream(
        self: &Arc<Self>,
        prompt: String,
        dynamic_prompt: Option<String>,
        search_context: Option<String>,
    ) -> mpsc::Receiver<String> {
        let (tx, rx) = mpsc::channel(32);
        let brain = Arc::clone(self);
        tokio::spawn(async move {
            let messages = brain
                .build_messages(&prompt, dynamic_prompt.as_deref(), search_context)
                .await;
            let mut stream = match brain.llm.chat_stream(ChatRequest::new(messages)).await {
                Ok(stream) => stream,
                Err(err) => {
                    warn!(%err, "LLM request failed");
                    let _ = tx.send(BRAIN_OFFLINE.to_string()).await;
                    return;
                }
            };
            let mut chunker = SentenceChunker::default();
            let mut full = String::new();
            let mut spoken = Vec::new();
            while let Some(item) = stream.next().await {
                match item {
                    Ok(token) => {
                        full.push_str(&token);
                        spoken.extend(chunker.feed(&token));
                    }
                    Err(err) => {
                        warn!(%err, "LLM stream failed");
                        break;
                    }
                }
                for sentence in spoken.drain(..) {
                    let speech = clean_for_speech(&clean_response_text(&sentence, &brain.bot_name));
                    if !speech.is_empty() && tx.send(speech).await.is_err() {
                        return; // interrupted: do not remember a reply nobody heard
                    }
                }
            }
            if let Some(rest) = chunker.flush() {
                let speech = clean_for_speech(&clean_response_text(&rest, &brain.bot_name));
                if !speech.is_empty() && tx.send(speech).await.is_err() {
                    return;
                }
            }
            let reply = clean_response_text(&full, &brain.bot_name);
            if !reply.is_empty() {
                info!(reply = %reply, "assistant reply");
                lock(&brain.memory).add_exchange(&prompt, &reply);
            }
        });
        rx
    }

    /// One-shot completion of `messages` (no memory), thinking-stripped.
    pub async fn complete(
        &self,
        messages: Vec<ChatMessage>,
        max_tokens: u32,
        temperature: Option<f32>,
        think: Option<ThinkSetting>,
    ) -> Result<String> {
        let mut request = ChatRequest::new(messages);
        request.max_tokens = Some(max_tokens);
        request.temperature = temperature;
        request.think = think;
        self.llm.chat(request).await
    }

    /// The witty hourly room report (with a plain fallback if the LLM fails).
    pub async fn hourly_report(&self, users: &[String], transcripts: &[Transcript]) -> String {
        let now = local_time();
        let messages = hourly_report_messages(&self.system_prompt, &now, users, transcripts);
        match self.complete(messages, 350, None, None).await {
            Ok(text) => clean_for_speech(&clean_response_text(&text, &self.bot_name)),
            Err(err) => {
                warn!(%err, "hourly report generation failed");
                format!(
                    "The time is {now}. Unable to assess the situation due to a processing error."
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_prompt_includes_time_and_context() {
        let p = build_system_prompt("Base.", true, "12:00", "");
        assert_eq!(
            p,
            format!("Base.{NO_THINKING_NOTE}\nContext: The time is 12:00.")
        );
        let p = build_system_prompt("Base.", false, "12:00", "[web]");
        assert!(p.ends_with("12:00.\n\n[web]"));
    }

    #[test]
    fn hourly_prompt_lists_users_and_transcripts() {
        let t = Transcript {
            at: std::time::Instant::now(),
            user: "alice".into(),
            text: "hello".into(),
        };
        let m = hourly_report_messages("Sys.", "13:00", &["alice".into(), "bob".into()], &[t]);
        assert!(m[0].content.contains("(alice, bob)"));
        assert!(m[1].content.contains("- alice: hello"));
        let m = hourly_report_messages("Sys.", "13:00", &[], &[]);
        assert!(m[0].content.contains("Nobody else is here."));
        assert!(m[1].content.contains("Nobody has spoken recently."));
    }
}
