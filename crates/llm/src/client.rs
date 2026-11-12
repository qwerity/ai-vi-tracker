use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use crate::LlmError;

/// Default API root.
pub const OPENROUTER_URL: &str = "https://openrouter.ai/api/v1";
const RETRY_STATUS: [u16; 6] = [408, 429, 500, 502, 503, 504];

/// Settings for [`ChatClient`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatOptions {
    /// Model id as the endpoint names it, e.g. `anthropic/claude-haiku-5.5`.
    pub model: String,
    pub api_key: String,
    pub base_url: String,
    /// False asks the endpoint to skip hidden reasoning; some models reject this.
    pub reasoning: bool,
    /// Tries per request for transient failures and unusable replies.
    pub max_attempts: u32,
    pub timeout: Duration,
}

impl ChatOptions {
    /// Options for `model` on OpenRouter with default retry and timeout settings.
    #[must_use]
    pub fn new(model: impl Into<String>, api_key: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            api_key: api_key.into(),
            base_url: OPENROUTER_URL.to_owned(),
            reasoning: true,
            max_attempts: 3,
            timeout: Duration::from_secs(180),
        }
    }
}

/// Token and time totals for the calls made through one client.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize)]
pub struct Usage {
    pub calls: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub millis: u64,
    /// Cost reported by the endpoint, in millionths of a US dollar; 0 if it reports none.
    pub cost_micros: u64,
}

impl Usage {
    /// The usage added since `earlier`, a previous reading of the same client.
    #[must_use]
    pub fn since(self, earlier: Self) -> Self {
        Self {
            calls: self.calls.saturating_sub(earlier.calls),
            input_tokens: self.input_tokens.saturating_sub(earlier.input_tokens),
            output_tokens: self.output_tokens.saturating_sub(earlier.output_tokens),
            millis: self.millis.saturating_sub(earlier.millis),
            cost_micros: self.cost_micros.saturating_sub(earlier.cost_micros),
        }
    }
}

/// Client for an OpenAI-compatible chat completions endpoint.
///
/// Safe to share between concurrent requests; usage is tracked with atomics.
#[derive(Debug)]
pub struct ChatClient {
    http: reqwest::Client,
    url: String,
    options: ChatOptions,
    calls: AtomicU64,
    input_tokens: AtomicU64,
    output_tokens: AtomicU64,
    millis: AtomicU64,
    cost_micros: AtomicU64,
}

impl ChatClient {
    /// Creates a client.
    ///
    /// # Errors
    /// Returns [`LlmError::Exhausted`] if the HTTP client cannot be built.
    pub fn new(options: ChatOptions) -> Result<Self, LlmError> {
        let http = reqwest::Client::builder().timeout(options.timeout).build().map_err(|error| {
            LlmError::Exhausted { label: "client setup".to_owned(), message: error.to_string() }
        })?;
        Ok(Self {
            http,
            url: format!("{}/chat/completions", options.base_url.trim_end_matches('/')),
            options,
            calls: AtomicU64::new(0),
            input_tokens: AtomicU64::new(0),
            output_tokens: AtomicU64::new(0),
            millis: AtomicU64::new(0),
            cost_micros: AtomicU64::new(0),
        })
    }

    /// A new client for another model on the same endpoint with the same key and settings.
    ///
    /// Its usage starts at zero.
    ///
    /// # Errors
    /// Returns [`LlmError::Exhausted`] if the HTTP client cannot be built.
    pub fn with_model(&self, model: impl Into<String>) -> Result<Self, LlmError> {
        Self::new(ChatOptions { model: model.into(), ..self.options.clone() })
    }

    /// Model id this client sends requests to.
    #[must_use]
    pub fn model(&self) -> &str {
        &self.options.model
    }

    /// Totals for all calls made so far.
    #[must_use]
    pub fn usage(&self) -> Usage {
        Usage {
            calls: self.calls.load(Ordering::Relaxed),
            input_tokens: self.input_tokens.load(Ordering::Relaxed),
            output_tokens: self.output_tokens.load(Ordering::Relaxed),
            millis: self.millis.load(Ordering::Relaxed),
            cost_micros: self.cost_micros.load(Ordering::Relaxed),
        }
    }

    /// Sends messages, asks for JSON matching `schema`, and parses the reply.
    ///
    /// Transient HTTP errors and replies that do not parse are retried with
    /// exponential backoff; other 4xx responses fail immediately.
    ///
    /// # Errors
    /// Returns [`LlmError::Fatal`] for a rejected request and
    /// [`LlmError::Exhausted`] when every attempt fails.
    pub async fn complete_json<T: DeserializeOwned>(
        &self,
        messages: Value,
        schema_name: &str,
        schema: Value,
        label: &str,
    ) -> Result<T, LlmError> {
        let mut payload = json!({
            "model": self.options.model,
            "messages": messages,
            "temperature": 0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": true, "schema": schema},
            },
        });
        if !self.options.reasoning {
            payload["reasoning"] = json!({"enabled": false});
        }
        // Serialised once: an event's frames make the body several megabytes.
        let body = serde_json::to_vec(&payload).map_err(|error| LlmError::Exhausted {
            label: label.to_owned(),
            message: format!("request could not be serialised: {error}"),
        })?;
        drop(payload);
        let mut last_error = String::from("no attempt made");
        for attempt in 0..self.options.max_attempts.max(1) {
            if attempt > 0 {
                tokio::time::sleep(Duration::from_secs(1 << attempt.min(5))).await;
            }
            match self.request(&body, label).await {
                Ok(text) => match extract_json(&text) {
                    Ok(value) => return Ok(value),
                    Err(message) => last_error = message,
                },
                Err(Attempt::Fatal(error)) => return Err(error),
                Err(Attempt::Retry(message)) => last_error = message,
            }
        }
        Err(LlmError::Exhausted { label: label.to_owned(), message: last_error })
    }

    async fn request(&self, body: &[u8], label: &str) -> Result<String, Attempt> {
        let started = Instant::now();
        let response = self
            .http
            .post(&self.url)
            .bearer_auth(&self.options.api_key)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body.to_vec())
            .send()
            .await
            .map_err(|error| Attempt::Retry(error.to_string()))?;
        let status = response.status().as_u16();
        let body = response.text().await.map_err(|error| Attempt::Retry(error.to_string()))?;
        if RETRY_STATUS.contains(&status) {
            return Err(Attempt::Retry(format!("HTTP {status} from model endpoint")));
        }
        if status >= 400 {
            let body = body.chars().take(300).collect();
            return Err(Attempt::Fatal(LlmError::Fatal { label: label.to_owned(), status, body }));
        }
        let parsed: Value = serde_json::from_str(&body)
            .map_err(|error| Attempt::Retry(format!("response is not JSON: {error}")))?;
        self.record_usage(&parsed, started.elapsed());
        parsed["choices"][0]["message"]["content"]
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| Attempt::Retry("model returned no text content".to_owned()))
    }

    fn record_usage(&self, body: &Value, elapsed: Duration) {
        let tokens = |key: &str| body["usage"][key].as_u64().unwrap_or(0);
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.input_tokens.fetch_add(tokens("prompt_tokens"), Ordering::Relaxed);
        self.output_tokens.fetch_add(tokens("completion_tokens"), Ordering::Relaxed);
        let millis = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
        self.millis.fetch_add(millis, Ordering::Relaxed);
        self.cost_micros.fetch_add(cost_micros(body), Ordering::Relaxed);
    }
}

/// Reads `usage.cost` (US dollars, as OpenRouter reports it) as millionths of a dollar.
fn cost_micros(body: &Value) -> u64 {
    let dollars = body["usage"]["cost"].as_f64().unwrap_or(0.0);
    if dollars.is_finite() && dollars > 0.0 {
        // A single call costs far less than the 18 trillion dollars u64 micros can hold.
        #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let micros = (dollars * 1_000_000.0).round() as u64;
        micros
    } else {
        0
    }
}

enum Attempt {
    Fatal(LlmError),
    Retry(String),
}

/// Parses the JSON object in a model reply, tolerating prose or a code fence around it.
///
/// # Errors
/// Returns a description of the problem if no object matching `T` is found.
pub fn extract_json<T: DeserializeOwned>(text: &str) -> Result<T, String> {
    let (Some(start), Some(end)) = (text.find('{'), text.rfind('}')) else {
        return Err(format!(
            "no JSON object in model reply: {:?}",
            text.chars().take(200).collect::<String>()
        ));
    };
    if end <= start {
        return Err("no JSON object in model reply".to_owned());
    }
    serde_json::from_str(&text[start..=end])
        .map_err(|error| format!("model reply does not match schema: {error}"))
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;

    use super::*;

    #[derive(Debug, Deserialize, PartialEq)]
    struct Reply {
        answer: String,
    }

    #[test]
    fn json_is_extracted_from_fenced_or_wrapped_replies() {
        let fenced = "```json\n{\"answer\": \"yes\"}\n```";
        assert_eq!(extract_json::<Reply>(fenced), Ok(Reply { answer: "yes".to_owned() }));
        assert!(extract_json::<Reply>("no json here").is_err());
        assert!(extract_json::<Reply>("{\"other\": 1}").is_err());
        assert!(extract_json::<Reply>("} {").is_err());
    }

    #[test]
    fn options_default_to_openrouter_with_reasoning_on() {
        let options = ChatOptions::new("m", "k");
        assert_eq!(options.base_url, OPENROUTER_URL);
        assert!(options.reasoning);
        let client = ChatClient::new(options).expect("invariant: default client builds");
        assert_eq!(client.model(), "m");
        assert_eq!(client.usage(), Usage::default());
    }
}
