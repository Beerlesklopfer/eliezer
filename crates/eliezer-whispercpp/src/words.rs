//! From the tokens of a `verbose_json` answer to words with a probability.
//!
//! whisper-server lists the tokens of a segment in `segments[].words`; despite the name an entry is one token (or several,
//! when a character is split over them), with its leading space (docs/Runtimes.md). The rule:
//!
//! - A token that starts with a space, or the first one of a segment, begins a word; the others continue it.
//! - The probability of a word is the lowest one of its tokens; punctuation does not count.
//! - Punctuation that stands alone (` –`) belongs to the word before it. An opening mark (` "` before `Hallo`) begins
//!   the word it opens.
//! - Special tokens (`[_BEG_]`, `<|endoftext|>`) are left out.

use eliezer_backend::TranscribedWord;
use serde_json::Value;

struct Token<'a> {
    text: &'a str,
    start: f64,
    end: f64,
    probability: f64,
}

/// A word under construction; `probability` is `None` as long as it consists of punctuation only.
struct Draft {
    text: String,
    start: f64,
    end: f64,
    probability: Option<f64>,
}

/// The words of one entry of `segments`, or `None` when the program sent no complete token data for it.
pub(crate) fn of_segment(segment: &Value, start: f64, text: &str) -> Option<Vec<TranscribedWord>> {
    let tokens = segment["words"]
        .as_array()?
        .iter()
        .map(|entry| {
            // The program writes a time it does not know as a negative one.
            let known = |time: f64, fallback: f64| if time < 0.0 { fallback } else { time };
            let from = known(entry["start"].as_f64()?, start);
            Some(Token {
                text: entry["word"].as_str()?,
                start: from,
                end: known(entry["end"].as_f64()?, from).max(from),
                probability: entry["probability"].as_f64()?.clamp(0.0, 1.0),
            })
        })
        .collect::<Option<Vec<_>>>()?;
    let mut drafts = join(&tokens);
    restore_characters(&mut drafts, text);
    Some(finish(drafts))
}

/// Joins the tokens at the spaces between them.
fn join(tokens: &[Token]) -> Vec<Draft> {
    let mut drafts: Vec<Draft> = Vec::new();
    // The token before ended with a space or was nothing else.
    let mut space = false;
    for token in tokens {
        if is_special(token.text) {
            continue;
        }
        let body = token.text.trim();
        if body.is_empty() {
            space |= !token.text.is_empty();
            continue;
        }
        let begins = space || token.text.starts_with(char::is_whitespace);
        space = token.text.ends_with(char::is_whitespace);
        let probability = (!body.chars().all(is_punctuation)).then_some(token.probability);
        match drafts.last_mut() {
            Some(word) if !begins => {
                word.text.push_str(body);
                word.end = word.end.max(token.end);
                word.probability = match (word.probability, probability) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                };
            }
            _ => drafts.push(Draft {
                text: body.to_owned(),
                start: token.start,
                end: token.end,
                probability,
            }),
        }
    }
    drafts
}

/// A program that does not put the bytes of a split character together again writes U+FFFD for each part. The text of
/// the segment has the whole character, so the word is taken from there when both have the same number of words.
fn restore_characters(drafts: &mut [Draft], text: &str) {
    let damaged = |s: &str| s.contains(char::REPLACEMENT_CHARACTER);
    if !drafts.iter().any(|d| damaged(&d.text)) || text.split_whitespace().count() != drafts.len() {
        return;
    }
    for (draft, whole) in drafts.iter_mut().zip(text.split_whitespace()) {
        if damaged(&draft.text) {
            draft.text = whole.to_owned();
        }
    }
}

/// Gives punctuation that stands alone to the word before it. At the start of a segment there is none: it stays an entry
/// of its own with the probability 1, because no speech in it is uncertain.
fn finish(drafts: Vec<Draft>) -> Vec<TranscribedWord> {
    let mut words: Vec<TranscribedWord> = Vec::with_capacity(drafts.len());
    for draft in drafts {
        match words.last_mut() {
            Some(word) if draft.probability.is_none() => {
                word.text.push(' ');
                word.text.push_str(&draft.text);
                word.end = word.end.max(draft.end);
            }
            _ => words.push(TranscribedWord {
                text: draft.text,
                start: draft.start,
                end: draft.end,
                probability: draft.probability.unwrap_or(1.0),
            }),
        }
    }
    words
}

fn is_special(text: &str) -> bool {
    let text = text.trim();
    (text.starts_with("[_") && text.ends_with(']'))
        || (text.starts_with("<|") && text.ends_with("|>"))
}

/// Punctuation marks, not the signs that are spoken (`%`, `€`, `+`, `&`).
fn is_punctuation(c: char) -> bool {
    match c {
        '$' | '%' | '&' | '+' | '<' | '=' | '>' | '@' | '#' => false,
        '«' | '»' | '¿' | '¡' | '·' => true,
        // Dashes, quotation marks, the ellipsis and the single angle quotation marks.
        '\u{2010}'..='\u{2027}' | '\u{2039}' | '\u{203A}' => true,
        // The marks of Chinese and Japanese.
        '\u{3001}'..='\u{3003}' | '\u{3008}'..='\u{3011}' => true,
        '！' | '（' | '）' | '，' | '．' | '：' | '；' | '？' => true,
        _ => c.is_ascii_punctuation(),
    }
}
