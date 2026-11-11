use vit_core::SecondDescription;

const STOP_WORDS: [&str; 34] = [
    "the", "and", "was", "were", "what", "when", "where", "who", "whom", "which", "why", "how", "did",
    "does", "any", "anyone", "anything", "there", "that", "this", "with", "from", "into", "for", "are",
    "has", "have", "had", "you", "can", "tell", "show", "video", "happen",
];

/// Text of a description that full-text search should cover.
pub(crate) fn searchable_text(description: &SecondDescription) -> String {
    [
        description.caption.as_str(),
        &description.actors.join(" "),
        &description.actions.join(" "),
        &description.objects.join(" "),
        &description.change,
        &description.environment_change,
    ]
    .join(" ")
}

/// Builds an FTS5 query that matches any meaningful word of a question.
///
/// Each word is quoted, so punctuation and FTS operators in the question
/// cannot change the query's meaning. Returns `None` when no word is left
/// after dropping short and common words.
#[must_use]
pub fn match_query(question: &str) -> Option<String> {
    let mut words: Vec<String> = question
        .split(|c: char| !c.is_alphanumeric())
        .map(str::to_lowercase)
        .filter(|word| word.chars().count() >= 3 && !STOP_WORDS.contains(&word.as_str()))
        .collect();
    words.sort();
    words.dedup();
    (!words.is_empty())
        .then(|| words.iter().map(|word| format!("\"{word}\"")).collect::<Vec<_>>().join(" OR "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn question_words_become_a_quoted_or_query() {
        assert_eq!(match_query("Who left the mattress?").as_deref(), Some("\"left\" OR \"mattress\""));
        assert_eq!(match_query("bag BAG bag").as_deref(), Some("\"bag\""));
    }

    #[test]
    fn operators_and_punctuation_cannot_escape_the_quotes() {
        assert_eq!(match_query("\"truck\" AND (NEAR").as_deref(), Some("\"near\" OR \"truck\""));
        assert_eq!(match_query("?? a to !!"), None);
    }
}
