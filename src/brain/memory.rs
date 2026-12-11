//! Bounded conversation memory with undo, reset and an on/off toggle.

use crate::services::llm::ChatMessage;

/// Replies that are error reports, not conversation, and must not be remembered.
const ERROR_PREFIXES: [&str; 2] = ["Thinking error:", "Virhe ajattelussa:"];

#[derive(Debug, Clone)]
pub struct Memory {
    history: Vec<ChatMessage>,
    max_messages: usize,
    max_chars: usize,
    enabled: bool,
}

impl Memory {
    /// `max_messages` caps stored messages; the character budget follows the LLM context size.
    #[must_use]
    pub fn new(max_messages: usize, context_size: u32, enabled: bool) -> Self {
        Self {
            history: Vec::new(),
            max_messages: max_messages.max(2),
            max_chars: (context_size as usize * 3 / 2).max(1000),
            enabled,
        }
    }

    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Flip memory on/off; turning it off forgets everything. Returns the new state.
    pub fn toggle(&mut self) -> bool {
        self.enabled = !self.enabled;
        if !self.enabled {
            self.history.clear();
        }
        self.enabled
    }

    /// Remember one user/assistant exchange (no-op when disabled or the reply is an error).
    pub fn add_exchange(&mut self, user: &str, assistant: &str) {
        let assistant = assistant.trim();
        if !self.enabled || user.trim().is_empty() || assistant.is_empty() {
            return;
        }
        if ERROR_PREFIXES.iter().any(|p| assistant.starts_with(p)) {
            return;
        }
        self.history.push(ChatMessage::user(user));
        self.history.push(ChatMessage::assistant(assistant));
        let excess = self.history.len().saturating_sub(self.max_messages);
        self.history.drain(..excess);
        while self.history.len() > 2 && self.total_chars() > self.max_chars {
            self.history.drain(..2);
        }
    }

    fn total_chars(&self) -> usize {
        self.history.iter().map(|m| m.content.chars().count()).sum()
    }

    /// Forget everything.
    pub fn reset(&mut self) {
        self.history.clear();
    }

    /// Forget the last exchange. Returns `false` when there was nothing to undo.
    pub fn undo(&mut self) -> bool {
        if self.history.is_empty() {
            return false;
        }
        let keep = self.history.len().saturating_sub(2);
        self.history.truncate(keep);
        true
    }

    /// Messages to replay into the next prompt (none when disabled).
    #[must_use]
    pub fn messages(&self) -> Vec<ChatMessage> {
        if self.enabled {
            self.history.clone()
        } else {
            Vec::new()
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.history.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.history.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_by_count_and_characters() {
        let mut m = Memory::new(4, 100, true);
        for i in 0..5 {
            m.add_exchange(&format!("q{i}"), &format!("a{i}"));
        }
        assert_eq!(m.len(), 4);
        assert_eq!(m.messages()[0].content, "q3");

        let mut m = Memory::new(20, 100, true); // 1000-char budget
        m.add_exchange("a", &"x".repeat(600));
        m.add_exchange("b", &"y".repeat(600));
        assert_eq!(m.len(), 2);
        assert_eq!(m.messages()[0].content, "b");
    }

    #[test]
    fn skips_errors_and_disabled_state() {
        let mut m = Memory::new(20, 8192, true);
        m.add_exchange("hi", "Thinking error: boom");
        m.add_exchange("hi", "   ");
        assert!(m.is_empty());
        m.add_exchange("hi", "hello");
        assert!(!m.toggle());
        assert!(m.is_empty());
        m.add_exchange("hi", "hello");
        assert!(m.messages().is_empty());
        assert!(m.toggle());
    }

    #[test]
    fn undo_and_reset() {
        let mut m = Memory::new(20, 8192, true);
        assert!(!m.undo());
        m.add_exchange("1", "one");
        m.add_exchange("2", "two");
        assert!(m.undo());
        assert_eq!(m.messages().last().map(|x| x.content.as_str()), Some("one"));
        m.reset();
        assert!(m.is_empty());
    }
}
