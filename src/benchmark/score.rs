//! Word and character error rates with one shared text normalizer.
//!
//! The normalizer ("keep"): lowercase, NFKC, every Unicode mark, symbol and
//! punctuation character becomes a space, whitespace collapses. It is Whisper's
//! `BasicTextNormalizer` minus its bracket removal: FLEURS speakers read
//! parentheticals aloud, so dropping "(...)" from the reference would turn
//! correctly transcribed words into insertions.
//!
//! It does not rewrite numbers ("30" vs "dreißig") or merge compounds
//! ("Sahel Zone" vs "Sahelzone"). Both cost every system WER, so absolute
//! numbers are only comparable within this scorer. CER (spaces removed) is
//! insensitive to compound splits.

use icu_normalizer::ComposingNormalizerBorrowed;
use icu_properties::CodePointMapData;
use icu_properties::props::{GeneralCategory, GeneralCategoryGroup};
use std::ops::AddAssign;

/// Normalize `text` for scoring (see the module docs).
pub fn normalize(text: &str) -> String {
    let lowered = text.to_lowercase();
    let composed = ComposingNormalizerBorrowed::new_nfkc().normalize(&lowered);
    let categories = CodePointMapData::<GeneralCategory>::new();
    let separated: String = composed
        .chars()
        .map(|ch| {
            if is_separator_category(categories.get(ch)) {
                ' '
            } else {
                ch
            }
        })
        .collect();
    separated.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn is_separator_category(category: GeneralCategory) -> bool {
    [
        GeneralCategoryGroup::Mark,
        GeneralCategoryGroup::Symbol,
        GeneralCategoryGroup::Punctuation,
    ]
    .iter()
    .any(|group| group.contains(category))
}

/// Edit counts against a reference, summed over any number of clips.
///
/// Rates are corpus-level: total edits over total reference length.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ErrorCounts {
    /// Word substitutions + deletions + insertions.
    pub word_edits: usize,
    /// Words in the normalized reference.
    pub reference_words: usize,
    /// Character edits, spaces removed.
    pub char_edits: usize,
    /// Characters in the normalized reference, spaces removed.
    pub reference_chars: usize,
}

impl ErrorCounts {
    /// Score one hypothesis against its reference.
    pub fn of(reference: &str, hypothesis: &str) -> Self {
        let reference = normalize(reference);
        let hypothesis = normalize(hypothesis);
        let reference_words: Vec<&str> = reference.split_whitespace().collect();
        let hypothesis_words: Vec<&str> = hypothesis.split_whitespace().collect();
        let reference_chars = reference.replace(' ', "");
        let hypothesis_chars = hypothesis.replace(' ', "");
        Self {
            word_edits: strsim::generic_levenshtein(&reference_words, &hypothesis_words),
            reference_words: reference_words.len(),
            char_edits: strsim::levenshtein(&reference_chars, &hypothesis_chars),
            reference_chars: reference_chars.chars().count(),
        }
    }

    /// Word error rate in percent; 0 for an empty reference.
    pub fn wer_percent(&self) -> f64 {
        percent(self.word_edits, self.reference_words)
    }

    /// Character error rate in percent; 0 for an empty reference.
    pub fn cer_percent(&self) -> f64 {
        percent(self.char_edits, self.reference_chars)
    }
}

impl AddAssign for ErrorCounts {
    fn add_assign(&mut self, other: Self) {
        self.word_edits += other.word_edits;
        self.reference_words += other.reference_words;
        self.char_edits += other.char_edits;
        self.reference_chars += other.reference_chars;
    }
}

fn percent(edits: usize, total: usize) -> f64 {
    if total == 0 {
        0.0
    } else {
        100.0 * edits as f64 / total as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_cases() {
        let cases = [
            ("lowercase", "Der Hund", "der hund"),
            ("umlauts and eszett kept", "Größe ÄRGER", "größe ärger"),
            (
                "punctuation to space",
                "Hallo, Welt! Wie geht's?",
                "hallo welt wie geht s",
            ),
            (
                "parentheses kept",
                "Er (der Hund) bellt.",
                "er der hund bellt",
            ),
            ("brackets kept", "a [b] <c>", "a b c"),
            ("symbols to space", "5 € + 3%", "5 3"),
            ("nfkc ligature and fullwidth", "ﬁnal ＡＢＣ", "final abc"),
            ("nfkc superscript", "m²", "m2"),
            ("combining mark to space", "e\u{301}x", "éx"),
            ("lone combining mark to space", "a \u{301}b", "a b"),
            ("hyphen splits words", "E-Mail", "e mail"),
            ("whitespace collapses", "  a \t\n b  ", "a b"),
            ("empty", "", ""),
            ("only punctuation", "...!?", ""),
        ];
        for (name, input, expected) in cases {
            assert_eq!(normalize(input), expected, "case: {name}");
        }
    }

    #[test]
    fn error_counts_cases() {
        // (name, reference, hypothesis, word_edits, reference_words, char_edits, reference_chars)
        let cases = [
            (
                "exact match",
                "der hund bellt",
                "der hund bellt",
                0,
                3,
                0,
                12,
            ),
            (
                "substitution",
                "der hund bellt",
                "der katze bellt",
                1,
                3,
                5,
                12,
            ),
            (
                "insertion",
                "der hund bellt",
                "der große hund bellt",
                1,
                3,
                5,
                12,
            ),
            ("deletion", "der hund bellt", "der bellt", 1, 3, 4, 12),
            ("umlaut substitution", "schön", "schon", 1, 1, 1, 5),
            ("punctuation ignored", "Ja, klar.", "ja klar", 0, 2, 0, 6),
            (
                "parenthesised words count",
                "Er (der Hund) bellt",
                "er der hund bellt",
                0,
                4,
                0,
                14,
            ),
            (
                "parenthesised words missing",
                "Er (der Hund) bellt",
                "er bellt",
                2,
                4,
                7,
                14,
            ),
            ("empty hypothesis", "der hund bellt", "", 3, 3, 12, 12),
            (
                "compound split costs words not chars",
                "sahelzone",
                "sahel zone",
                2,
                1,
                0,
                9,
            ),
        ];
        for (
            name,
            reference,
            hypothesis,
            word_edits,
            reference_words,
            char_edits,
            reference_chars,
        ) in cases
        {
            assert_eq!(
                ErrorCounts::of(reference, hypothesis),
                ErrorCounts {
                    word_edits,
                    reference_words,
                    char_edits,
                    reference_chars,
                },
                "case: {name}"
            );
        }
    }

    #[test]
    fn rates_are_corpus_level() {
        let mut total = ErrorCounts::default();
        total += ErrorCounts::of("der hund bellt", "der katze bellt");
        total += ErrorCounts::of("ja", "ja");
        // 1 word edit over 4 reference words; 5 char edits over 14 chars.
        assert_eq!(total.wer_percent(), 25.0);
        assert_eq!(total.cer_percent(), 100.0 * 5.0 / 14.0);
    }

    #[test]
    fn rates_of_empty_reference_are_zero() {
        let counts = ErrorCounts::default();
        assert_eq!(counts.wer_percent(), 0.0);
        assert_eq!(counts.cer_percent(), 0.0);
    }
}
