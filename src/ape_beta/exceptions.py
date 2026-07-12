"""Domain-specific exceptions with actionable error messages."""


class ApeBetaError(Exception):
    """Base exception for the project."""


class ConfigurationError(ApeBetaError):
    """Raised when configuration is incomplete or inconsistent."""


class DataContractError(ApeBetaError):
    """Raised when an input violates the declared data contract."""


class AmbiguousColumnError(DataContractError):
    """Raised when more than one column matches a required field."""


class InsufficientDataError(DataContractError):
    """Raised when a leakage-safe split or fit is not possible."""
