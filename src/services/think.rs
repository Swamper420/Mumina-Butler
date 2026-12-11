//! Pure text processing for LLM output: reasoning-block (`<think>...</think>`) stripping, a
//! streaming filter that survives tags split across chunks, reply cleanup, and sentence
//! chunking for low-latency TTS.

use std::sync::LazyLock;

use regex::Regex;

use crate::util::{clean_spoken_text, collapse_whitespace};

const THINK_TAGS: [&str; 4] = ["think", "thinking", "reasoning", "thought"];

fn build(pattern: &str) -> Regex {
    Regex::new(pattern).unwrap_or_else(|_| unreachable!("static regex is valid: {pattern}"))
}

static THINK_BLOCK: LazyLock<Regex> = LazyLock::new(|| {
    build(
        r"(?is)<\s*(?:think|thinking|reasoning|thought)\b[^>]*>.*?</\s*(?:think|thinking|reasoning|thought)\s*>",
    )
});
static THINK_OPEN: LazyLock<Regex> =
    LazyLock::new(|| build(r"(?i)<\s*(?:think|thinking|reasoning|thought)\b[^>]*>"));
static THINK_CLOSE: LazyLock<Regex> =
    LazyLock::new(|| build(r"(?i)</\s*(?:think|thinking|reasoning|thought)\s*>"));
static THINK_TRAIL: LazyLock<Regex> =
    LazyLock::new(|| build(r"(?is)<\s*(?:think|thinking|reasoning|thought)\b[^>]*>.*$"));
static LONE_TAG: LazyLock<Regex> =
    LazyLock::new(|| build(r"(?i)</?\s*(?:think|thinking|reasoning|thought)\b[^>]*>"));
static MD_LINK: LazyLock<Regex> = LazyLock::new(|| build(r"\[([^\]]+)\]\([^)]+\)"));
static MD_MARKS: LazyLock<Regex> = LazyLock::new(|| build(r"[*_`#]+"));

const TEMPLATE_TOKENS: [&str; 5] = [
    "<|im_start|>",
    "<|im_end|>",
    "<|startoftext|>",
    "<start_of_turn>",
    "<end_of_turn>",
];

/// Remove reasoning blocks from a complete LLM reply.
///
/// Handles stray closing tags (`draft...</think>final answer`: the text after the last closing
/// tag wins when non-empty), unclosed trailing blocks, and lone leftover tags.
#[must_use]
pub fn strip_thinking(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let mut cleaned = THINK_BLOCK.replace_all(text, "").into_owned();
    if THINK_CLOSE.is_match(&cleaned) {
        let parts: Vec<&str> = THINK_CLOSE.split(&cleaned).collect();
        let after = parts.last().map_or("", |p| p.trim());
        cleaned = if after.is_empty() {
            parts[..parts.len().saturating_sub(1)]
                .iter()
                .map(|p| p.trim())
                .filter(|p| !p.is_empty())
                .collect::<Vec<_>>()
                .join(" ")
        } else {
            after.to_string()
        };
    }
    let cleaned = THINK_TRAIL.replace_all(&cleaned, "");
    LONE_TAG.replace_all(&cleaned, "").trim().to_string()
}

/// Strip thinking, chat-template tokens, a leading `Name:` speaker prefix and double quotes.
#[must_use]
pub fn clean_response_text(text: &str, bot_name: &str) -> String {
    let mut cleaned = strip_thinking(text);
    for token in TEMPLATE_TOKENS {
        cleaned = cleaned.replace(token, "");
    }
    let cleaned = strip_speaker_prefix(cleaned.trim(), bot_name);
    cleaned.replace('"', "").trim().to_string()
}

fn strip_speaker_prefix(text: &str, bot_name: &str) -> String {
    let pattern = format!(r"(?i)^(?:{}|assistant)\s*:\s*", regex::escape(bot_name));
    match Regex::new(&pattern) {
        Ok(re) => re.replace(text, "").into_owned(),
        Err(_) => text.to_string(),
    }
}

/// True for emoji / pictograph / variation-selector characters that should not reach TTS.
fn is_emoji_or_symbol(c: char) -> bool {
    matches!(
        c as u32,
        0x200D             // ZWJ
        | 0x231A..=0x23FA  // clocks, hourglasses, media symbols
        | 0x2600..=0x27BF  // misc symbols & dingbats
        | 0xFE0E..=0xFE0F  // variation selectors
        | 0x1F1E6..=0x1F1FF // regional indicator flags
        | 0x1F300..=0x1FAFF // emojis & pictographs
    )
}

/// Make one reply sentence safe to speak: no escapes, markdown links, emphasis marks or emojis.
#[must_use]
pub fn clean_for_speech(sentence: &str) -> String {
    let text = clean_spoken_text(sentence);
    let text = MD_LINK.replace_all(&text, "$1");
    let text = MD_MARKS.replace_all(&text, "");
    let text: String = text.chars().filter(|&c| !is_emoji_or_symbol(c)).collect();
    collapse_whitespace(&text)
}

/// Streaming filter that suppresses `<think>` blocks. Tags may be split across chunks, so a
/// possible partial tag at the end of the buffer is held back until the next chunk.
#[derive(Debug, Default)]
pub struct ThinkingFilter {
    buf: String,
    in_think: bool,
}

impl ThinkingFilter {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed raw tokens; returns the newly visible text (may be empty).
    pub fn feed(&mut self, token: &str) -> String {
        self.buf.push_str(token);
        let mut out = String::new();
        loop {
            if self.in_think {
                if let Some(m) = THINK_CLOSE.find(&self.buf) {
                    self.buf.drain(..m.end());
                    self.in_think = false;
                    continue;
                }
                let hold = partial_tag_tail(&self.buf);
                if hold == 0 {
                    self.buf.clear();
                } else if hold < self.buf.len() {
                    // Keep only a possible closing-tag prefix; the rest is thinking.
                    self.buf.drain(..self.buf.len() - hold);
                }
                break;
            }
            if let Some(m) = THINK_OPEN.find(&self.buf) {
                out.push_str(&self.buf[..m.start()]);
                self.buf.drain(..m.end());
                self.in_think = true;
                continue;
            }
            let hold = partial_tag_tail(&self.buf);
            let visible_end = self.buf.len() - hold;
            out.push_str(&self.buf[..visible_end]);
            self.buf.drain(..visible_end);
            break;
        }
        out
    }

    /// End of stream: emit the visible remainder, drop unclosed thinking.
    pub fn flush(&mut self) -> String {
        let remainder = std::mem::take(&mut self.buf);
        if std::mem::take(&mut self.in_think) {
            return String::new();
        }
        LONE_TAG.replace_all(&remainder, "").into_owned()
    }
}

/// Byte length of a trailing fragment that could still become a think tag.
fn partial_tag_tail(s: &str) -> usize {
    let Some(lt) = s.rfind('<') else {
        return 0;
    };
    let tail = &s[lt..];
    if tail.contains('>') {
        return 0;
    }
    let lower = tail.to_lowercase();
    let probe = format!("{lower}>>>>>>>>");
    for tag in THINK_TAGS {
        let open = format!("<{tag}");
        let close = format!("</{tag}");
        if open.starts_with(&lower)
            || close.starts_with(&lower)
            || probe.starts_with(&open)
            || probe.starts_with(&close)
        {
            return tail.len();
        }
    }
    if tail == "<" || tail == "</" {
        return tail.len();
    }
    0
}

/// Splits streamed text into speakable sentences as soon as they complete, so TTS can start
/// before the LLM finishes. Very short sentences are merged with the next one.
#[derive(Debug)]
pub struct SentenceChunker {
    buf: String,
    min_chars: usize,
}

impl Default for SentenceChunker {
    fn default() -> Self {
        Self::new(24)
    }
}

impl SentenceChunker {
    #[must_use]
    pub fn new(min_chars: usize) -> Self {
        Self {
            buf: String::new(),
            min_chars,
        }
    }

    /// Add text; returns every sentence completed by it.
    pub fn feed(&mut self, text: &str) -> Vec<String> {
        self.buf.push_str(text);
        let mut sentences = Vec::new();
        while let Some(end) = self.next_boundary() {
            let sentence: String = self.buf.drain(..end).collect();
            let sentence = sentence.trim();
            if !sentence.is_empty() {
                sentences.push(sentence.to_string());
            }
        }
        sentences
    }

    /// End of stream: whatever is left.
    pub fn flush(&mut self) -> Option<String> {
        let rest = std::mem::take(&mut self.buf);
        let rest = rest.trim();
        (!rest.is_empty()).then(|| rest.to_string())
    }

    /// Byte offset just past the first sentence end that leaves a long-enough sentence.
    fn next_boundary(&self) -> Option<usize> {
        let mut chars = self.buf.char_indices().peekable();
        while let Some((i, c)) = chars.next() {
            let end = i + c.len_utf8();
            let is_break = match c {
                '\n' => true,
                '.' | '!' | '?' | '…' => {
                    chars.peek().is_some_and(|(_, next)| next.is_whitespace())
                }
                _ => false,
            };
            if is_break && self.buf[..end].trim().chars().count() >= self.min_chars {
                return Some(end);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_complete_and_stray_blocks() {
        assert_eq!(strip_thinking("<think>plan</think>Hello"), "Hello");
        assert_eq!(
            strip_thinking("<THINKING a=1>x</thinking> Hi there"),
            "Hi there"
        );
        assert_eq!(
            strip_thinking("draft answer</think>final answer"),
            "final answer"
        );
        assert_eq!(strip_thinking("only draft</think>"), "only draft");
        assert_eq!(
            strip_thinking("Answer <think>unfinished reasoning"),
            "Answer"
        );
        assert_eq!(strip_thinking("a </reasoning> b <thought>"), "b");
        assert_eq!(strip_thinking("plain"), "plain");
    }

    #[test]
    fn cleans_replies() {
        assert_eq!(
            clean_response_text("<|im_start|>Obama: \"Good evening\"", "Obama"),
            "Good evening"
        );
        assert_eq!(clean_response_text("assistant : Hi", "Obama"), "Hi");
        assert_eq!(
            clean_response_text("Obamas are great", "Obama"),
            "Obamas are great"
        );
        assert_eq!(
            clean_for_speech("**Bold** [link](http://x) `code`\\n# end 🌏✨⏰⏳😊"),
            "Bold link code end"
        );
    }

    #[test]
    fn filter_handles_tags_split_across_chunks() {
        let mut f = ThinkingFilter::new();
        let mut out = String::new();
        for chunk in [
            "Hel",
            "lo <th",
            "ink>secret",
            " stuff</thi",
            "nk> world",
            " <",
            "b>",
        ] {
            out.push_str(&f.feed(chunk));
        }
        out.push_str(&f.flush());
        assert_eq!(out, "Hello  world <b>");
    }

    #[test]
    fn filter_drops_unclosed_thinking_at_end() {
        let mut f = ThinkingFilter::new();
        let mut out = f.feed("Yes. <reasoning>never closed");
        out.push_str(&f.flush());
        assert_eq!(out, "Yes. ");
    }

    #[test]
    fn chunker_emits_sentences_as_they_complete() {
        let mut c = SentenceChunker::new(10);
        assert!(c.feed("Hi. This is a long").is_empty());
        assert_eq!(
            c.feed(" sentence! And 3.5 more"),
            vec!["Hi. This is a long sentence!"]
        );
        assert_eq!(c.feed(" words.\nNext"), vec!["And 3.5 more words."]);
        assert_eq!(c.flush(), Some("Next".to_string()));
        assert_eq!(c.flush(), None);
    }
}
