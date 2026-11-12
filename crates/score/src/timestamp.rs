use std::sync::LazyLock;

use regex::Regex;

static STAMP: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(\d{2}/\d{2}/\d{4}) (\d{2}):(\d{2}):(\d{2})").ok());

/// The date text and second of day of the first `DD/MM/YYYY HH:MM:SS` stamp in `text`.
fn parse(text: &str) -> Option<(String, i64)> {
    let found = STAMP.as_ref()?.captures(text)?;
    let number = |index: usize| found[index].parse::<i64>().ok();
    Some((found[1].to_owned(), number(2)? * 3600 + number(3)? * 60 + number(4)?))
}

/// Compares burned-in timestamps, allowing one second of difference.
///
/// A second of video usually shows two consecutive clock values, so either is accepted. Both
/// absent counts as agreement; text without a recognisable `DD/MM/YYYY HH:MM:SS` stamp falls
/// back to comparing the text with case and spacing ignored.
///
/// ```
/// use vit_score::timestamps_agree;
/// assert!(timestamps_agree(Some("28/05/2026 16:03:16 THU"), Some("28/05/2026 16:03:17 THU")));
/// assert!(!timestamps_agree(Some("28/05/2026 16:03:16"), Some("28/05/2026 16:03:19")));
/// ```
#[must_use]
pub fn timestamps_agree(truth: Option<&str>, predicted: Option<&str>) -> bool {
    let (truth, predicted) = (truth.unwrap_or(""), predicted.unwrap_or(""));
    if truth.is_empty() || predicted.is_empty() {
        return truth.is_empty() && predicted.is_empty();
    }
    match (parse(truth), parse(predicted)) {
        (Some((date_a, seconds_a)), Some((date_b, seconds_b))) => {
            date_a == date_b && (seconds_a - seconds_b).abs() <= 1
        }
        _ => crate::normalise(truth) == crate::normalise(predicted),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stamps_agree_within_a_second_on_the_same_date_only() {
        assert!(timestamps_agree(None, None));
        assert!(timestamps_agree(Some(""), None));
        assert!(!timestamps_agree(Some("28/05/2026 16:03:16"), None));
        assert!(timestamps_agree(Some("28/05/2026 16:03:59 THU"), Some("28/05/2026 16:04:00")));
        assert!(!timestamps_agree(Some("28/05/2026 16:03:16"), Some("29/05/2026 16:03:16")));
        assert!(timestamps_agree(Some("Cam  A 12:00"), Some("cam a 12:00")));
        assert!(!timestamps_agree(Some("no stamp"), Some("28/05/2026 16:03:16")));
    }
}
