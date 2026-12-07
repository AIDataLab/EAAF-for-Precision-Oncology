"""Framework-specific exceptions."""


class AuditFrameworkError(Exception):
    """Base exception for the audit framework."""


class SchemaValidationError(AuditFrameworkError):
    """Raised when an audit table violates the unified schema."""


class RunStateError(AuditFrameworkError):
    """Raised when a run directory or manifest is in an invalid state."""


class OutputWriteError(AuditFrameworkError):
    """Raised when standardized outputs cannot be written."""
