//! Real-time web search: a bilingual (EN/FI) "does this need the web?" heuristic and a
//! DuckDuckGo HTML client.

use std::sync::LazyLock;

use async_trait::async_trait;
use regex::Regex;

use super::{http_client, http_error};
use crate::config::SearchConfig;
use crate::error::Result;

const SERVICE: &str = "web search";
/// DuckDuckGo's HTML endpoint serves browsers; a generic browser UA avoids its bot wall.
const BROWSER_UA: &str = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchResult {
    pub title: String,
    pub snippet: String,
    pub url: String,
}

#[async_trait]
pub trait WebSearcher: Send + Sync {
    /// Whether `prompt` likely needs real-time information.
    fn should_search(&self, prompt: &str) -> bool;
    /// Search; failures yield an empty list (search is best-effort context).
    async fn search(&self, query: &str, max_results: usize) -> Result<Vec<SearchResult>>;
    fn default_max_results(&self) -> usize;
}

fn build(pattern: &str) -> Regex {
    Regex::new(pattern).unwrap_or_else(|_| unreachable!("static regex is valid: {pattern}"))
}

static USER_PREFIX: LazyLock<Regex> =
    LazyLock::new(|| build(r"(?i)^(?:User|Käyttäjä)\s+.*?\s+(?:says|asks|sanoo|kysyy):\s*"));
static SEARCH_VERB: LazyLock<Regex> = LazyLock::new(|| {
    build(r"(?i)^(?:search|google|look up|find info for|find info on|hae|etsi|googlaa)\s+")
});
static ARITHMETIC: LazyLock<Regex> =
    LazyLock::new(|| build(r"^\s*(?:what\s+is\s+|mikä\s+on\s+)?\d+[\s+\-*/^]+\d+\s*\??$"));
static RESULT_LINK: LazyLock<Regex> =
    LazyLock::new(|| build(r#"(?is)<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>"#));
static RESULT_SNIPPET: LazyLock<Regex> =
    LazyLock::new(|| build(r#"(?is)<a[^>]*class="result__snippet"[^>]*>(.*?)</a>"#));
static HTML_TAG: LazyLock<Regex> = LazyLock::new(|| build(r"<[^>]+>"));

const SMALL_TALK: &[&str] = &[
    "hi",
    "hello",
    "hey",
    "how are you",
    "who are you",
    "what is your name",
    "what's your name",
    "thank you",
    "thanks",
    "bye",
    "goodbye",
    "good morning",
    "good night",
    "ping",
    "shut up",
    "stop",
    "forget",
    "undo",
    "help",
    "what can you do",
    "tell me a joke",
    "tell a joke",
    "sing a song",
    "hei",
    "moi",
    "terve",
    "mitä kuuluu",
    "kuka olet",
    "mikä on nimesi",
    "kiitos",
    "heippa",
    "näkemiin",
    "hyvää huomenta",
    "hyvää yötä",
    "hiljaa",
    "unohda",
    "apua",
    "kerro vitsi",
    "laula laulu",
];
const GREETING_WORDS: &[&str] = &[
    "hi", "hello", "hey", "obama", "bot", "there", "yo", "hei", "moi", "terve",
];
const EXPLICIT_TRIGGERS: &[&str] = &[
    "search",
    "google",
    "look up",
    "find info",
    "browse",
    "weather",
    "news",
    "score",
    "stock price",
    "who won",
    "latest",
    "today",
    "current",
    "release date",
    "capital of",
    "president of",
    "prime minister",
    "schedule",
    "match result",
    "patch notes",
    "hae",
    "etsi",
    "googlaa",
    "sää",
    "uutiset",
    "tulos",
    "osake",
    "kuka voitti",
    "uusin",
    "tänään",
    "nykyinen",
    "julkaisupäivä",
    "pääkaupunki",
    "presidentti",
    "pääministeri",
    "aikataulu",
];
const FACTUAL_PREFIXES: &[&str] = &[
    "who is ",
    "where is ",
    "when is ",
    "what is the price",
    "what time is",
    "what happened to",
    "how much is",
    "how to ",
    "kuka on ",
    "missä on ",
    "milloin on ",
    "mikä on ",
    "paljonko ",
    "kuinka ",
    "mitä tapahtui ",
];
const TOPIC_KEYWORDS: &[&str] = &[
    "weather",
    "news",
    "score",
    "stock",
    "crypto",
    "election",
    "patch",
    "specs",
    "location",
    "address",
    "release date",
    "sää",
    "uutiset",
    "tulokset",
    "osakkeet",
    "kryptot",
    "vaalit",
    "sijainti",
    "osoite",
    "julkaisupäivä",
];

/// True when `phrase` occurs in `text` as whole word(s) (Unicode-aware boundaries).
#[must_use]
pub fn contains_phrase(text: &str, phrase: &str) -> bool {
    let is_word = |c: char| c.is_alphanumeric() || c == '_';
    let mut start = 0;
    while let Some(pos) = text[start..].find(phrase) {
        let begin = start + pos;
        let end = begin + phrase.len();
        let before_ok = text[..begin]
            .chars()
            .next_back()
            .is_none_or(|c| !is_word(c));
        let after_ok = text[end..].chars().next().is_none_or(|c| !is_word(c));
        if before_ok && after_ok {
            return true;
        }
        start = begin + phrase.chars().next().map_or(1, char::len_utf8);
    }
    false
}

/// Strip a `User X says:` prefix and a leading activation keyword (`obama, ...`).
fn strip_prefixes(query: &str, activation_keywords: &[String]) -> String {
    let q = USER_PREFIX.replace(query, "").trim().to_string();
    let lower = q.to_lowercase();
    let keyword = activation_keywords
        .iter()
        .filter(|kw| !kw.is_empty() && lower.starts_with(kw.as_str()))
        .max_by_key(|kw| kw.len());
    if let Some(rest) = keyword.and_then(|kw| q.get(kw.len()..))
        && (rest.is_empty() || rest.starts_with([',', ' ']))
    {
        return rest.trim_start_matches([',', ' ']).to_string();
    }
    q
}

/// Strip a `User X says:` prefix, a leading activation keyword and a search verb.
#[must_use]
pub fn clean_query(query: &str, activation_keywords: &[String]) -> String {
    let q = strip_prefixes(query, activation_keywords);
    let q = SEARCH_VERB.replace(&q, "").trim().to_string();
    if q.is_empty() {
        query.trim().to_string()
    } else {
        q
    }
}

/// The bilingual "needs real-time info?" heuristic (pure).
#[must_use]
pub fn should_search(prompt: &str, activation_keywords: &[String]) -> bool {
    let p = strip_prefixes(prompt, activation_keywords).to_lowercase();
    let p = p.trim();
    if p.is_empty() {
        return false;
    }
    let bare = p.trim_end_matches(['?', '!', '.']);
    if SMALL_TALK.contains(&p) || SMALL_TALK.contains(&bare) {
        return false;
    }
    let words: Vec<&str> = p.split_whitespace().collect();
    if words.len() <= 2 && words.iter().all(|w| GREETING_WORDS.contains(w)) {
        return false;
    }
    if ARITHMETIC.is_match(p) {
        return false;
    }
    if EXPLICIT_TRIGGERS.iter().any(|t| contains_phrase(p, t)) {
        return true;
    }
    if FACTUAL_PREFIXES.iter().any(|f| p.starts_with(f)) {
        return true;
    }
    TOPIC_KEYWORDS.iter().any(|t| contains_phrase(p, t))
}

fn decode_entities(text: &str) -> String {
    text.replace("&amp;", "&")
        .replace("&quot;", "\"")
        .replace("&#x27;", "'")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&nbsp;", " ")
}

/// Resolve DuckDuckGo's `/l/?uddg=<target>` redirect links to the real URL.
fn resolve_result_url(raw: &str) -> String {
    let raw = decode_entities(raw);
    if !raw.contains("uddg=") {
        return raw;
    }
    let absolute = if raw.starts_with("//") {
        format!("https:{raw}")
    } else if raw.starts_with('/') {
        format!("https://duckduckgo.com{raw}")
    } else {
        raw.clone()
    };
    url::Url::parse(&absolute)
        .ok()
        .and_then(|u| {
            u.query_pairs()
                .find(|(k, _)| k == "uddg")
                .map(|(_, v)| v.into_owned())
        })
        .unwrap_or(raw)
}

/// Parse DuckDuckGo HTML results (title + snippet + URL), skipping incomplete entries.
#[must_use]
pub fn parse_html_results(html: &str, max_results: usize) -> Vec<SearchResult> {
    let snippets: Vec<String> = RESULT_SNIPPET
        .captures_iter(html)
        .map(|c| c.get(1).map_or("", |m| m.as_str()).to_string())
        .collect();
    RESULT_LINK
        .captures_iter(html)
        .take(max_results)
        .enumerate()
        .filter_map(|(i, caps)| {
            let url = resolve_result_url(caps.get(1)?.as_str());
            let title = decode_entities(HTML_TAG.replace_all(caps.get(2)?.as_str(), "").trim());
            let snippet = snippets.get(i).map_or(String::new(), |s| {
                decode_entities(HTML_TAG.replace_all(s, "").trim())
            });
            (!title.is_empty() && !snippet.is_empty()).then_some(SearchResult {
                title,
                snippet,
                url,
            })
        })
        .collect()
}

/// Format results as LLM system-prompt context.
#[must_use]
pub fn format_search_context(query: &str, results: &[SearchResult]) -> String {
    if results.is_empty() {
        return String::new();
    }
    let mut lines = vec![format!(
        "[Real-time web search results for query: '{query}']"
    )];
    for (i, r) in results.iter().enumerate() {
        lines.push(format!("{}. {}", i + 1, r.title));
        lines.push(format!("   Summary: {}", r.snippet));
        lines.push(format!("   Source: {}", r.url));
    }
    lines.push(
        "IMPORTANT: Base your answer strictly on the real-time search context above. Do not \
         guess or invent facts unsupported by the results. Always answer in English."
            .into(),
    );
    lines.join("\n")
}

pub struct DuckDuckGoSearcher {
    client: reqwest::Client,
    endpoint: String,
    config: SearchConfig,
    activation_keywords: Vec<String>,
}

impl DuckDuckGoSearcher {
    pub fn new(config: SearchConfig, activation_keywords: Vec<String>) -> Result<Self> {
        Self::with_endpoint(
            config,
            activation_keywords,
            "https://html.duckduckgo.com/html/",
        )
    }

    /// Point at another endpoint (tests use a mock server).
    pub fn with_endpoint(
        config: SearchConfig,
        activation_keywords: Vec<String>,
        endpoint: &str,
    ) -> Result<Self> {
        Ok(Self {
            client: http_client(SERVICE, std::time::Duration::from_secs(6))?,
            endpoint: endpoint.to_string(),
            config,
            activation_keywords,
        })
    }
}

#[async_trait]
impl WebSearcher for DuckDuckGoSearcher {
    fn should_search(&self, prompt: &str) -> bool {
        self.config.enabled && should_search(prompt, &self.activation_keywords)
    }

    async fn search(&self, query: &str, max_results: usize) -> Result<Vec<SearchResult>> {
        if !self.config.enabled || query.trim().is_empty() {
            return Ok(Vec::new());
        }
        let q = clean_query(query, &self.activation_keywords);
        let html = self
            .client
            .post(&self.endpoint)
            .header(reqwest::header::USER_AGENT, BROWSER_UA)
            .form(&[("q", q.as_str())])
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map_err(|e| http_error(SERVICE, e))?
            .text()
            .await
            .map_err(|e| http_error(SERVICE, e))?;
        Ok(parse_html_results(&html, max_results))
    }

    fn default_max_results(&self) -> usize {
        self.config.max_results
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kws() -> Vec<String> {
        ["obama", "opama", "opal", "opa"].map(String::from).to_vec()
    }

    #[test]
    fn heuristic_matches_legacy_behaviour() {
        let k = kws();
        for yes in [
            "what's the weather in Helsinki",
            "User Joe says: who won the match yesterday",
            "obama, search rust release notes",
            "mikä on suomen pääkaupunki",
            "millainen sää on huomenna",
            "kuka voitti eilen",
            "how to cook rice",
        ] {
            assert!(should_search(yes, &k), "{yes}");
        }
        for no in [
            "hello",
            "Thanks!",
            "hey obama",
            "kiitos",
            "what is 2+2",
            "tell me a joke",
            "sing me something nice",
            "",
        ] {
            assert!(!should_search(no, &k), "{no}");
        }
    }

    #[test]
    fn whole_word_matching() {
        assert!(contains_phrase("is it sää today", "sää"));
        assert!(!contains_phrase("newsletter", "news"));
        assert!(contains_phrase("the news.", "news"));
        assert!(!contains_phrase("säätila", "sää"));
    }

    #[test]
    fn cleans_queries() {
        let k = kws();
        assert_eq!(clean_query("User Bob says: obama, search rust", &k), "rust");
        assert_eq!(clean_query("hae sää", &k), "sää");
        assert_eq!(clean_query("opal fruits", &k), "fruits");
        assert_eq!(clean_query("operation", &k), "operation");
    }

    #[test]
    fn parses_duckduckgo_html() {
        let html = r#"
          <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa&amp;rut=x">Example <b>A</b></a>
          <a class="result__snippet" href="x">Snippet &amp; <b>one</b></a>
          <a class="result__a" href="https://example.org/b">B</a>
          <a class="result__snippet" href="y">Two</a>
          <a class="result__a" href="https://example.org/c">C</a>
        "#;
        let results = parse_html_results(html, 5);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].url, "https://example.com/a");
        assert_eq!(results[0].title, "Example A");
        assert_eq!(results[0].snippet, "Snippet & one");
        assert_eq!(parse_html_results(html, 1).len(), 1);
        let ctx = format_search_context("q", &results);
        assert!(ctx.contains("1. Example A") && ctx.contains("Source: https://example.org/b"));
        assert!(format_search_context("q", &[]).is_empty());
    }
}
