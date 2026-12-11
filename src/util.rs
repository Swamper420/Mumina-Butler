//! Small shared helpers.

use std::sync::{Mutex, MutexGuard, PoisonError};

/// Lock a std mutex, recovering the data if a panicking thread poisoned it.
pub fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Collapse runs of whitespace into single spaces and trim.
#[must_use]
pub fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Turn literal escape sequences that LLMs/users type (`\n`, `/n`, `\t`, `/t`) into spaces and
/// collapse whitespace: what reaches TTS should be one clean line.
#[must_use]
pub fn clean_spoken_text(text: &str) -> String {
    let replaced = text
        .replace("\\n", " ")
        .replace("/n", " ")
        .replace("\\t", " ")
        .replace("/t", " ");
    collapse_whitespace(&replaced)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleans_escapes_and_whitespace() {
        assert_eq!(clean_spoken_text("  hi\\nthere /t  you \n"), "hi there you");
        assert_eq!(collapse_whitespace(" a \t b "), "a b");
    }
}
