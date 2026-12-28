"""Custom exceptions for the simlad package."""


class SimladError(Exception):
    """Base exception for all simlad errors."""


class InvalidParameterError(SimladError, ValueError):
    """Raised when a physical or simulation parameter is out of valid bounds."""
