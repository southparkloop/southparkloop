"""
utils/logging.py: Structured logging with correlation IDs.

Sets up structured logging with structlog, includes correlation IDs
for request tracing, and context variables for async operations.
"""

from __future__ import annotations

import contextvars
import logging
from typing import Any, Optional
import uuid

# Context variables for async-safe logging
CORRELATION_ID = contextvars.ContextVar("correlation_id", default="")
REQUEST_ID = contextvars.ContextVar("request_id", default="")
SESSION_ID = contextvars.ContextVar("session_id", default="")


def setup_logging(
    level: str = "INFO",
    format: str = "json",
    output_file: Optional[str] = None,
) -> None:
    """Setup structured logging."""
    try:
        import structlog
        
        structlog.configure(
            processors=[
                structlog.stdlib.filter_by_level,
                structlog.stdlib.add_logger_name,
                structlog.stdlib.add_log_level,
                structlog.stdlib.PositionalArgumentsFormatter(),
                structlog.processors.TimeStamper(fmt="iso"),
                structlog.processors.StackInfoRenderer(),
                structlog.processors.format_exc_info,
                _add_correlation_context,
                structlog.processors.UnicodeDecoder(),
                (
                    structlog.processors.JSONRenderer()
                    if format == "json"
                    else structlog.dev.ConsoleRenderer()
                ),
            ],
            context_class=dict,
            logger_factory=structlog.stdlib.LoggerFactory(),
            cache_logger_on_first_use=True,
        )
        
        # Configure standard logging
        logging.basicConfig(
            format="%(message)s",
            level=getattr(logging, level.upper()),
        )
    
    except ImportError:
        # Fallback to standard logging if structlog not available
        logging.basicConfig(
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            level=getattr(logging, level.upper()),
        )


def get_logger(name: str) -> Any:
    """Get a structured logger."""
    try:
        import structlog
        return structlog.get_logger(name)
    except ImportError:
        return logging.getLogger(name)


def set_correlation_id(correlation_id: Optional[str] = None) -> str:
    """Set correlation ID for request tracing."""
    if correlation_id is None:
        correlation_id = str(uuid.uuid4())
    
    CORRELATION_ID.set(correlation_id)
    return correlation_id


def set_request_id(request_id: Optional[str] = None) -> str:
    """Set request ID."""
    if request_id is None:
        request_id = str(uuid.uuid4())
    
    REQUEST_ID.set(request_id)
    return request_id


def set_session_id(session_id: str) -> None:
    """Set session ID."""
    SESSION_ID.set(session_id)


def get_correlation_id() -> str:
    """Get current correlation ID."""
    return CORRELATION_ID.get()


def get_request_id() -> str:
    """Get current request ID."""
    return REQUEST_ID.get()


def get_session_id() -> str:
    """Get current session ID."""
    return SESSION_ID.get()


def _add_correlation_context(
    logger: Any,
    method_name: str,
    event_dict: dict[str, Any],
) -> dict[str, Any]:
    """Add correlation context to log events."""
    correlation_id = CORRELATION_ID.get()
    request_id = REQUEST_ID.get()
    session_id = SESSION_ID.get()
    
    if correlation_id:
        event_dict["correlation_id"] = correlation_id
    
    if request_id:
        event_dict["request_id"] = request_id
    
    if session_id:
        event_dict["session_id"] = session_id
    
    return event_dict
