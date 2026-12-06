use thiserror::Error;

#[derive(Debug, Error)]
pub enum GravelError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Invalid model format: {0}")]
    InvalidFormat(String),

    #[error("Unsupported quantization type: {0}")]
    UnsupportedQuant(String),

    #[error("Unsupported architecture: {0}")]
    UnsupportedArch(String),

    #[error("CUDA driver error ({code}): {message}")]
    Cuda { code: i32, message: String },

    #[error("CUDA unavailable: {0}")]
    CudaUnavailable(String),

    #[error("Memory budget exceeded: {0}")]
    MemoryBudget(String),

    #[error("Shape mismatch: expected {expected}, got {got}")]
    ShapeMismatch { expected: String, got: String },

    #[error("Tokenizer error: {0}")]
    Tokenizer(String),

    #[error("Model not found: {0}")]
    ModelNotFound(String),

    #[error("HTTP / network error: {0}")]
    Network(String),

    #[error("Invalid configuration: {0}")]
    Config(String),
}

pub type Result<T> = std::result::Result<T, GravelError>;
