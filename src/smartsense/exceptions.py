"""Domain-specific exception hierarchy for SmartSense AI."""


class SmartSenseError(Exception):
    """Base exception for all SmartSense AI errors."""


class ConfigurationError(SmartSenseError):
    """Raised when application configuration is missing or invalid."""


class DataGenerationError(SmartSenseError):
    """Raised when synthetic telemetry generation fails or produces invalid output."""


class DataValidationError(SmartSenseError):
    """Raised when telemetry data fails schema or simulation range validation."""


class PreprocessingError(SmartSenseError):
    """Raised when data cleaning, splitting, or imputation fails."""


class FeatureEngineeringError(SmartSenseError):
    """Raised when rolling or baseline feature computation fails."""


class ModelNotReadyError(SmartSenseError):
    """Raised when inference is requested before a valid model is fitted or loaded."""


class ModelPersistenceError(SmartSenseError):
    """Raised when saving or loading a model artifact bundle fails."""


class ModelEvaluationError(SmartSenseError):
    """Raised when model evaluation inputs or metrics computation are invalid."""


class ExplanationError(SmartSenseError):
    """Raised when evidence-grounded explanation generation fails."""
