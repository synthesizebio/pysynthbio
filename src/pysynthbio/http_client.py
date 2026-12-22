"""Centralized HTTP client with consistent error handling for the Synthesize Bio API."""

import json as jsonlib
import os
import re
from typing import Any, Optional
from urllib.parse import quote

import requests

from pysynthbio.key_handlers import has_synthesize_token

API_BASE_URL = "https://app.synthesize.bio"
DEFAULT_TIMEOUT = 30

# Self-hosted predictions run synchronously on the partner's GPU box and can
# take minutes for large sample counts, so they use a much longer timeout than
# the (quick) hosted control-plane calls.
SELF_HOSTED_TIMEOUT = 600

ARROW_STREAM_CONTENT_TYPE = "application/vnd.apache.arrow.stream"

# Env vars that let a partner's data scientists point any client call at a
# self-hosted container without code changes.
SELF_HOSTED_ENV = "SYNTHESIZE_SELF_HOSTED"
API_BASE_URL_ENV = "SYNTHESIZE_API_BASE_URL"


def env_flag(name: str) -> bool:
    """Interpret an env var as a boolean (1/true/yes/on, case-insensitive)."""
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


# A model's variant slugs (reference-conditioning, predict-metadata,
# condition-on-sample-ids) are served by the same container as their base
# model, so they resolve to the same host.
_MODEL_ID_SUFFIXES = (
    "_reference-conditioning",
    "_predict-metadata",
    "_condition-on-sample-ids",
)


def _base_model_id(model_id: str) -> str:
    """Reduce a model slug to the base model that backs it (variants share a host)."""
    for suffix in _MODEL_ID_SUFFIXES:
        if model_id.endswith(suffix):
            return model_id[: -len(suffix)]
    return model_id


def per_model_env_var(model_id: str) -> str:
    """Env var holding the self-hosted base URL for a specific model.

    The base model and all its variants map to one variable, e.g. ``gem-1-bulk``,
    ``gem-1-bulk_predict-metadata`` -> ``SYNTHESIZE_API_BASE_URL__GEM_1_BULK``.
    """
    key = re.sub(r"[^A-Z0-9]+", "_", _base_model_id(model_id).upper())
    return f"{API_BASE_URL_ENV}__{key}"


def resolve_base_url(
    api_base_url: Optional[str] = None, model_id: Optional[str] = None
) -> str:
    """Resolve the API base URL for a request.

    Precedence: explicit ``api_base_url`` arg > per-model env var
    (``SYNTHESIZE_API_BASE_URL__<MODEL>``) > global ``SYNTHESIZE_API_BASE_URL`` >
    production default. The per-model variable lets a scientist point each model
    at its own self-hosted container once and never pass a URL on every call.
    """
    if api_base_url and api_base_url != API_BASE_URL:
        return api_base_url
    if model_id:
        per_model = os.environ.get(per_model_env_var(model_id))
        if per_model:
            return per_model
    return os.environ.get(API_BASE_URL_ENV, API_BASE_URL)


def self_hosted_enabled(explicit: Optional[bool] = None) -> bool:
    """Resolve self-hosted mode: explicit arg wins, else the env flag."""
    if explicit is not None:
        return explicit
    return env_flag(SELF_HOSTED_ENV)


def _url_escape(value: str) -> str:
    """Percent-encode a value for use as one URL path segment.

    Every reserved character, ``/`` included, is escaped, so a model ID can
    never change which endpoint a request reaches.

    Raises
    ------
    ValueError
        If ``value`` is ``"."`` or ``".."``. Percent-encoding leaves dots alone,
        so these would still act as path navigation.
    """
    if value in (".", ".."):
        raise ValueError(
            f"{value!r} is not a valid model ID. Use an ID returned by "
            "list_models(), such as 'gem-1-bulk'."
        )
    return quote(value, safe="")


class SynthesizeAPIError(Exception):
    """Base exception for Synthesize API errors.

    Attributes
    ----------
    status_code : int or None
        HTTP status of the failed response, or None when no response arrived
        (for example, a network error).
    response_body : str or None
        Text of the failed response, so callers can inspect what the server
        returned. None when no response arrived.
    model_query_id : str or None
        ID of the model query the failed request was about, set on errors
        raised while polling a prediction's status, so the run can be
        recovered. None for other requests.
    """

    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        *,
        response_body: Optional[str] = None,
        model_query_id: Optional[str] = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.response_body = response_body
        self.model_query_id = model_query_id


class AuthenticationError(SynthesizeAPIError):
    """Raised when API authentication fails (401/403)."""

    pass


class NotFoundError(SynthesizeAPIError):
    """Raised when a resource is not found (404)."""

    pass


class ValidationError(SynthesizeAPIError):
    """Raised when the API returns a validation error (400/422)."""

    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        *,
        response_body: Optional[str] = None,
        response_json: Any = None,
        model_query_id: Optional[str] = None,
    ):
        super().__init__(
            message,
            status_code=status_code,
            response_body=response_body,
            model_query_id=model_query_id,
        )
        self.response_json = response_json


def _with_query_id(message: str, model_query_id: Optional[str]) -> str:
    """End an error message with the model query ID, when there is one."""
    if model_query_id is None:
        return message
    return f"{message}\nModel query ID: {model_query_id}"


def _validation_error(
    status: int, body: str, model_query_id: Optional[str] = None
) -> ValidationError:
    """Render field corrections, retaining the full response for callers."""
    try:
        payload = jsonlib.loads(body)
    except ValueError:
        payload = None
    message = f"Invalid request ({status}): {body}"
    errors = payload.get("errors") if isinstance(payload, dict) else None
    if (
        isinstance(errors, list)
        and errors
        and all(
            isinstance(issue, dict)
            and isinstance(issue.get("path"), str)
            and isinstance(issue.get("message"), str)
            and issue["message"].strip()
            for issue in errors
        )
    ):
        summary = payload.get("error")
        if not isinstance(summary, str) or not summary.strip():
            summary = "Invalid request"
        lines = [f"{summary} ({status}):"]
        lines.extend(
            f"- {issue['path'] or '(request)'}: {issue['message']}" for issue in errors
        )
        message = "\n".join(lines)
    return ValidationError(
        _with_query_id(message, model_query_id),
        status_code=status,
        response_body=body,
        response_json=payload,
        model_query_id=model_query_id,
    )


def api_request(
    method: str,
    endpoint: str,
    api_base_url: str = API_BASE_URL,
    json: Optional[dict] = None,
    timeout: int = DEFAULT_TIMEOUT,
    model_query_id: Optional[str] = None,
) -> Any:
    """
    Make an authenticated request to the Synthesize API.

    Parameters
    ----------
    method : str
        HTTP method (GET, POST, etc.)
    endpoint : str
        API endpoint path (e.g., "/api/models")
    api_base_url : str, optional
        Base URL for the API server. Defaults to the production host.
    json : dict, optional
        JSON body to send with the request.
    timeout : int, optional
        Request timeout in seconds. Defaults to 30.
    model_query_id : str, optional
        ID of the model query this request is about. When given, every
        ``SynthesizeAPIError`` raised here carries it as ``model_query_id``
        and its message ends with ``Model query ID: <id>``, so the run can be
        recovered.

    Returns
    -------
    Any
        Parsed JSON response from the API.

    Raises
    ------
    KeyError
        If no API token is configured.
    AuthenticationError
        If the token is invalid (401/403).
    NotFoundError
        If the resource doesn't exist (404).
    ValidationError
        If the request is invalid (400/422).
    SynthesizeAPIError
        For other HTTP errors.
    """
    if not has_synthesize_token():
        raise KeyError(
            "No API token found. Set the SYNTHESIZE_API_KEY environment variable or "
            "call set_synthesize_token() before making API requests."
        )

    url = f"{api_base_url}{endpoint}"
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {os.environ['SYNTHESIZE_API_KEY']}",
    }
    if json is not None:
        headers["Content-Type"] = "application/json"

    try:
        response = requests.request(
            method=method,
            url=url,
            headers=headers,
            json=json,
            timeout=timeout,
        )
        response.raise_for_status()
        return response.json()

    except requests.exceptions.HTTPError as err:
        status = err.response.status_code
        body = err.response.text

        if status in (401, 403):
            raise AuthenticationError(
                _with_query_id(
                    f"Authentication failed ({status}): {body}. "
                    "Check that your SYNTHESIZE_API_KEY is valid.",
                    model_query_id,
                ),
                status_code=status,
                response_body=body,
                model_query_id=model_query_id,
            ) from err
        elif status == 404:
            raise NotFoundError(
                _with_query_id(f"Resource not found: {endpoint}", model_query_id),
                status_code=status,
                response_body=body,
                model_query_id=model_query_id,
            ) from err
        elif status in (400, 422):
            raise _validation_error(status, body, model_query_id) from err
        else:
            raise SynthesizeAPIError(
                _with_query_id(
                    f"API request failed ({status}): {body}", model_query_id
                ),
                status_code=status,
                response_body=body,
                model_query_id=model_query_id,
            ) from err

    except requests.exceptions.RequestException as err:
        raise SynthesizeAPIError(
            _with_query_id(f"Network error: {err}", model_query_id),
            model_query_id=model_query_id,
        ) from err


def _raise_self_hosted_http_error(err: "requests.exceptions.HTTPError", endpoint: str):
    """Map a self-hosted HTTP error to the appropriate SynthesizeAPIError."""
    status = err.response.status_code
    body = err.response.text
    if status in (401, 403):
        raise AuthenticationError(
            f"Authentication failed ({status}): {body}. "
            "The container has auth enabled; set SYNTHESIZE_API_KEY.",
            status_code=status,
            response_body=body,
        ) from err
    if status == 404:
        raise NotFoundError(
            f"Resource not found: {endpoint}",
            status_code=status,
            response_body=body,
        ) from err
    if status in (400, 422):
        raise ValidationError(
            f"Invalid request ({status}): {body}",
            status_code=status,
            response_body=body,
        ) from err
    raise SynthesizeAPIError(
        f"Self-hosted request failed ({status}): {body}",
        status_code=status,
        response_body=body,
    ) from err


def open_arrow_stream(
    endpoint: str,
    api_base_url: str,
    json: dict,
    timeout: int = SELF_HOSTED_TIMEOUT,
) -> "requests.Response":
    """POST a query to a self-hosted container and return a streaming response.

    The response body is an Apache Arrow IPC stream that the caller reads
    incrementally from ``response.raw`` (``stream=True``), so the full payload
    is never buffered in memory at once -- this is what lets a partner generate
    more samples than would fit in RAM as a single buffer.

    Unlike :func:`api_request`, authentication is optional: a self-hosted
    container in an isolated network typically runs with auth disabled, so a
    token is attached only when ``SYNTHESIZE_API_KEY`` is set. The caller owns
    the returned response and must close it (use it as a context manager).
    """
    url = f"{api_base_url}{endpoint}"
    headers = {
        "Accept": ARROW_STREAM_CONTENT_TYPE,
        "Content-Type": "application/json",
    }
    token = os.environ.get("SYNTHESIZE_API_KEY")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    try:
        response = requests.post(
            url, headers=headers, json=json, timeout=timeout, stream=True
        )
        response.raise_for_status()
    except requests.exceptions.HTTPError as err:
        _raise_self_hosted_http_error(err, endpoint)
    except requests.exceptions.RequestException as err:
        raise SynthesizeAPIError(f"Network error: {err}") from err

    # Decompress transparently if the server ever negotiates content-encoding.
    response.raw.decode_content = True
    return response


def get_self_hosted(
    endpoint: str,
    api_base_url: str,
    timeout: int = DEFAULT_TIMEOUT,
) -> Any:
    """GET a JSON resource from a self-hosted container (auth optional).

    A token is attached only when ``SYNTHESIZE_API_KEY`` is set, so endpoints
    like ``/api/models`` and ``/api/models/{id}/example-query`` work against a
    no-auth container in an isolated network.
    """
    url = f"{api_base_url}{endpoint}"
    headers = {"Accept": "application/json"}
    token = os.environ.get("SYNTHESIZE_API_KEY")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    try:
        response = requests.get(url, headers=headers, timeout=timeout)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.HTTPError as err:
        status = err.response.status_code
        body = err.response.text
        if status in (401, 403):
            raise AuthenticationError(
                f"Authentication failed ({status}): {body}. "
                "The container has auth enabled; set SYNTHESIZE_API_KEY.",
                status_code=status,
                response_body=body,
            ) from err
        if status == 404:
            raise NotFoundError(
                f"Resource not found: {endpoint}",
                status_code=status,
                response_body=body,
            ) from err
        raise SynthesizeAPIError(
            f"Self-hosted request failed ({status}): {body}",
            status_code=status,
            response_body=body,
        ) from err
    except requests.exceptions.RequestException as err:
        raise SynthesizeAPIError(f"Network error: {err}") from err


def get_json(url: str, timeout: int = DEFAULT_TIMEOUT) -> Any:
    """
    Fetch JSON from a URL (e.g., a signed download URL).

    This is for fetching from URLs that don't require authentication,
    such as pre-signed S3 URLs.

    Parameters
    ----------
    url : str
        The URL to fetch.
    timeout : int, optional
        Request timeout in seconds. Defaults to 30.

    Returns
    -------
    Any
        Parsed JSON response.

    Raises
    ------
    SynthesizeAPIError
        If the request fails or response is not valid JSON.
    """
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.HTTPError as err:
        status = err.response.status_code
        body = err.response.text
        raise SynthesizeAPIError(
            f"Download failed ({status}): {body}",
            status_code=status,
            response_body=body,
        ) from err
    except requests.exceptions.RequestException as err:
        raise SynthesizeAPIError(f"Network error: {err}") from err
    except ValueError as err:
        raise SynthesizeAPIError(
            f"Failed to decode JSON from response: {response.text}"
        ) from err
