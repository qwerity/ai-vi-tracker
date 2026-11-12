use std::collections::HashMap;
use std::time::Duration;

use serde_json::{Value, json};

use crate::FindError;

/// Client for a decision model: it answers yes/no questions about a text with a probability.
///
/// Cloudflare Clef and Levanto Sage2 take the same request (the format Jev introduced): a
/// `state` text and named questions of type `noul`. They return no text.
#[derive(Debug, Clone)]
pub struct DecisionClient {
    http: reqwest::Client,
    name: String,
    model: String,
    url: String,
    token: String,
    /// US dollars per million input tokens, where the provider publishes one.
    price_per_million: Option<f64>,
}

/// The yes-probability of each question, and the tokens the call used.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Decisions {
    pub yes: HashMap<String, f64>,
    pub input_tokens: u64,
}

impl DecisionClient {
    fn new(
        name: &str,
        model: &str,
        url: String,
        token: &str,
        price_per_million: Option<f64>,
    ) -> Result<Self, FindError> {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(60))
            .build()
            .map_err(|error| FindError::Request(error.to_string()))?;
        Ok(Self {
            http,
            name: name.to_owned(),
            model: model.to_owned(),
            url,
            token: token.to_owned(),
            price_per_million,
        })
    }

    /// Cloudflare Workers AI `clef-omni`, priced at $0.15 per million input tokens.
    ///
    /// # Errors
    /// Returns [`FindError::Request`] if the HTTP client cannot be built.
    pub fn clef_omni(account_id: &str, token: &str) -> Result<Self, FindError> {
        let url = format!(
            "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/@cf/cloudflare/clef-omni"
        );
        Self::new("clef-omni", "clef-omni", url, token, Some(0.15))
    }

    /// Levanto Sage2 through its Jev-compatible endpoint, priced at $0.05 per million input
    /// tokens. Decisions produce no output tokens, so its $1.00 output rate does not apply.
    ///
    /// # Errors
    /// Returns [`FindError::Request`] if the HTTP client cannot be built.
    pub fn sage2(api_key: &str) -> Result<Self, FindError> {
        Self::new(
            "sage-2",
            "levanto-sage-2",
            "https://sage.levanto.ai/v1/systemone".to_owned(),
            api_key,
            Some(0.05),
        )
    }

    /// Short name shown to the user, e.g. `clef-omni`.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Cost of `input_tokens` in millionths of a dollar, or 0 when no price is known.
    #[must_use]
    pub fn cost_micros(&self, input_tokens: u64) -> u64 {
        let Some(price) = self.price_per_million else { return 0 };
        // Token counts are far below 2^52, and the result is a small positive number.
        #[expect(clippy::cast_precision_loss, clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let micros = (input_tokens as f64 * price).round() as u64;
        micros
    }

    /// Asks yes/no `questions` (name, instructions) about `state`.
    ///
    /// # Errors
    /// Returns [`FindError::Request`] if the call fails, [`FindError::Rejected`] on an HTTP
    /// error and [`FindError::Reply`] if the reply has no answers.
    pub async fn decide(&self, state: &str, questions: &[(String, String)]) -> Result<Decisions, FindError> {
        let asked: serde_json::Map<String, Value> = questions
            .iter()
            .map(|(name, instructions)| (name.clone(), json!({"type": "noul", "instructions": instructions})))
            .collect();
        let response = self
            .http
            .post(&self.url)
            .bearer_auth(&self.token)
            .json(&json!({"model": self.model, "state": state, "questions": asked}))
            .send()
            .await
            .map_err(|error| FindError::Request(error.to_string()))?;
        let status = response.status().as_u16();
        let text = response.text().await.map_err(|error| FindError::Request(error.to_string()))?;
        if status >= 400 {
            return Err(FindError::Rejected { status, body: text.chars().take(300).collect() });
        }
        parse_decisions(&text)
    }
}

/// Reads the answers of a decision reply; Cloudflare wraps them in `result`, Sage does not.
///
/// # Errors
/// Returns [`FindError::Reply`] if the text is not JSON or holds no answers.
pub fn parse_decisions(text: &str) -> Result<Decisions, FindError> {
    let body: Value = serde_json::from_str(text).map_err(|error| FindError::Reply(error.to_string()))?;
    let root = body.get("result").unwrap_or(&body);
    let answers = root["answers"].as_object().ok_or_else(|| FindError::Reply("no answers".to_owned()))?;
    let yes =
        answers.iter().filter_map(|(name, answer)| Some((name.clone(), answer["noul"].as_f64()?))).collect();
    Ok(Decisions { yes, input_tokens: root["usage"]["input_tokens"].as_u64().unwrap_or(0) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answers_are_read_with_and_without_the_result_wrapper() {
        let wrapped = r#"{"result":{"answers":{"e0":{"type":"noul","noul":0.92}},"usage":{"input_tokens":265}},"success":true}"#;
        let bare =
            r#"{"model":"m","answers":{"e0":{"type":"noul","noul":0.92}},"usage":{"input_tokens":265}}"#;
        for text in [wrapped, bare] {
            let decisions = parse_decisions(text).expect("parses");
            assert_eq!(decisions.yes.get("e0"), Some(&0.92));
            assert_eq!(decisions.input_tokens, 265);
        }
        assert!(parse_decisions(r#"{"errors":["nope"]}"#).is_err());
        assert!(parse_decisions("not json").is_err());
    }

    #[test]
    fn cost_uses_each_models_published_input_price() {
        let clef = DecisionClient::clef_omni("account", "token").expect("client");
        assert_eq!(clef.cost_micros(3_501), 525);
        assert_eq!(DecisionClient::sage2("key").expect("client").cost_micros(4_376), 219);
    }
}
