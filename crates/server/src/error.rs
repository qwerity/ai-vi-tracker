use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::json;
use vit_ask::AskError;
use vit_store::StoreError;

/// An API failure, rendered as `{"error": "..."}` with a matching status.
#[derive(Debug)]
pub enum ApiError {
    NotFound(String),
    BadRequest(String),
    Conflict(String),
    Internal(String),
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let (status, message) = match self {
            Self::NotFound(message) => (StatusCode::NOT_FOUND, message),
            Self::BadRequest(message) => (StatusCode::BAD_REQUEST, message),
            Self::Conflict(message) => (StatusCode::CONFLICT, message),
            Self::Internal(message) => {
                tracing::error!(%message, "request failed");
                (StatusCode::INTERNAL_SERVER_ERROR, message)
            }
        };
        (status, Json(json!({ "error": message }))).into_response()
    }
}

impl From<StoreError> for ApiError {
    fn from(error: StoreError) -> Self {
        match error {
            StoreError::NotFound(_) => Self::NotFound(error.to_string()),
            StoreError::Database(_) | StoreError::Json(_) => Self::Internal(error.to_string()),
        }
    }
}

impl From<vit_find::FindError> for ApiError {
    fn from(error: vit_find::FindError) -> Self {
        use vit_find::FindError;
        match error {
            FindError::EmptyQuestion => Self::BadRequest(error.to_string()),
            FindError::NoEvents => Self::Conflict(error.to_string()),
            FindError::Request(_) | FindError::Rejected { .. } | FindError::Reply(_) => {
                Self::Internal(error.to_string())
            }
        }
    }
}

impl From<AskError> for ApiError {
    fn from(error: AskError) -> Self {
        match error {
            AskError::EmptyQuestion => Self::BadRequest(error.to_string()),
            AskError::NoTimeline => Self::Conflict("this video has not finished processing".to_owned()),
            AskError::Store(inner) => inner.into(),
            AskError::Llm(inner) => Self::Internal(inner.to_string()),
        }
    }
}

impl From<tokio::task::JoinError> for ApiError {
    fn from(error: tokio::task::JoinError) -> Self {
        Self::Internal(format!("background task failed: {error}"))
    }
}

impl From<std::io::Error> for ApiError {
    fn from(error: std::io::Error) -> Self {
        Self::Internal(format!("file system error: {error}"))
    }
}
