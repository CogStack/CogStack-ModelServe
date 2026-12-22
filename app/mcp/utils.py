import os
from typing import Any, Callable, Awaitable, Union
from functools import wraps


def _get_request_headers(ctx: Any) -> Any:
    """
    Retrieves the headers of the request the tool or prompt is called with.

    Args:
        ctx (Any): The application context, if any.

    Returns:
        Any: The request headers, or None when they cannot be determined.
    """
    if ctx is None:
        return None
    try:
        request_context = ctx.request_context
    except Exception:
        return None
    request = getattr(request_context, "request", None)
    return getattr(request, "headers", None)


def require_api_key(tool_fn: Callable[..., Union[Any, Awaitable[Any]]]) -> Callable[..., Union[Any, Awaitable[Any]]]:
    @wraps(tool_fn)
    def wrapper(*args: Any, **kwargs: Any) -> Union[Any, Awaitable[Any]]:
        headers = _get_request_headers(kwargs.get("ctx"))
        api_key = None
        if headers is not None:
            api_key = (
                headers.get("x-api-key", None) or
                headers.get("X-API-Key", None) or
                headers.get("X-Api-Key", None)
            )
        api_keys_env = os.environ.get("CMS_MCP_API_KEYS")   # Use Redis or database for production

        if not api_keys_env:    # No API-key-based authentication required
            return tool_fn(*args, **kwargs)

        allowed_keys = [key.strip() for key in api_keys_env.split(",")]

        if not api_key or api_key not in allowed_keys:
            raise PermissionError("The API key is either invalid or missing")

        return tool_fn(*args, **kwargs)
    return wrapper
