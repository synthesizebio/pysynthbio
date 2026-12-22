"""
Core API functionality for the Synthesize Bio API
"""

import time
from typing import Any, Dict, Literal, Tuple, overload

import pandas as pd

from pysynthbio.arrow_transformers import transform_arrow_stream
from pysynthbio.gem2_output_transformers import gem2_output_transformer
from pysynthbio.http_client import (
    API_BASE_URL,
    DEFAULT_TIMEOUT,
    SELF_HOSTED_TIMEOUT,
    SynthesizeAPIError,
    _url_escape,
    _with_query_id,
    api_request,
    get_json,
    open_arrow_stream,
    resolve_base_url,
    self_hosted_enabled,
)
from pysynthbio.key_handlers import has_synthesize_token, set_synthesize_token
from pysynthbio.output_transformers import OUTPUT_TRANSFORMERS

# Polling defaults for async model queries
DEFAULT_POLL_INTERVAL_SECONDS = 2
DEFAULT_POLL_TIMEOUT_SECONDS = 15 * 60


def _clean_error_message(message: str) -> str:
    """Strip server-side tracebacks from error messages."""
    if "\nTraceback" in message:
        return message.split("\nTraceback")[0].strip()
    return message


@overload
def predict_query(
    query: dict,
    model_id: str,
    auto_authenticate: bool = ...,
    api_base_url: str = ...,
    poll_interval_seconds: int = ...,
    poll_timeout_seconds: int = ...,
    return_download_url: Literal[True] = ...,
    raw_response: bool = ...,
    **kwargs: Any,
) -> Dict[str, str]: ...


@overload
def predict_query(
    query: dict,
    model_id: str,
    auto_authenticate: bool = ...,
    api_base_url: str = ...,
    poll_interval_seconds: int = ...,
    poll_timeout_seconds: int = ...,
    return_download_url: bool = ...,
    raw_response: Literal[True] = ...,
    **kwargs: Any,
) -> dict: ...


@overload
def predict_query(
    query: dict,
    model_id: str,
    auto_authenticate: bool = ...,
    api_base_url: str = ...,
    poll_interval_seconds: int = ...,
    poll_timeout_seconds: int = ...,
    return_download_url: bool = ...,
    raw_response: bool = ...,
    **kwargs: Any,
) -> Dict[str, pd.DataFrame]: ...


def predict_query(
    query: dict,
    model_id: str,
    auto_authenticate: bool = True,
    api_base_url: str = API_BASE_URL,
    poll_interval_seconds: int = DEFAULT_POLL_INTERVAL_SECONDS,
    poll_timeout_seconds: int = DEFAULT_POLL_TIMEOUT_SECONDS,
    return_download_url: bool = False,
    raw_response: bool = False,
    self_hosted: bool | None = None,
    **kwargs: Any,
) -> Dict[str, pd.DataFrame] | Dict[str, str] | dict:
    """
    Sends a query to the Synthesize Bio API for prediction and retrieves samples.

    Parameters
    ----------
    query : dict
        A dictionary representing the query data to send to the API.
        Use `get_example_query()` to generate an example. The dictionary is
        not modified.

        The query dictionary supports the following optional parameters:

        - **total_count** (int): Library size used when converting predicted log CPM
          back to raw counts. Higher values scale counts up proportionally.
        - **deterministic_latents** (bool): If True, the model uses the mean of each
          latent distribution (p(z|metadata) or q(z|x)) instead of sampling.
          This removes randomness from latent sampling and produces deterministic
          outputs for the same inputs.

    model_id: str
        The model to use for prediction.

    auto_authenticate : bool, optional
        If True and no API token is found, will prompt the user to
        input one (default is True).
    api_base_url : str, optional
        Base URL for the API server. Defaults to the production host.
    poll_interval_seconds : int, optional
        Seconds between polling attempts of the status endpoint.
    poll_timeout_seconds : int, optional
        Maximum total seconds to wait before timing out.
    return_download_url : bool, optional
        If True, returns a dictionary containing the download URL as a string.
        Default False.
    raw_response : bool, optional
        If True, returns the raw (unformatted) response. For the hosted API this
        is the JSON response; for a self-hosted container it is the raw Apache
        Arrow stream bytes. Default False.
    self_hosted : bool, optional
        If True, talk to a self-hosted model container that returns predictions
        synchronously as an Apache Arrow stream (no polling, no download URL).
        Can also be enabled via the ``SYNTHESIZE_SELF_HOSTED`` environment
        variable. The container's base URL is taken from ``api_base_url``, then
        the per-model env var ``SYNTHESIZE_API_BASE_URL__<MODEL>`` (e.g.
        ``SYNTHESIZE_API_BASE_URL__GEM_1_BULK``), then ``SYNTHESIZE_API_BASE_URL``.
        Authentication is optional and only sent when ``SYNTHESIZE_API_KEY`` is
        set. Default False.
    **kwargs : dict, optional
        Additional parameters to include in the query body. These are passed
        directly to the API and validated server-side.

    Returns
    -------
    Dict[str, pd.DataFrame]
        Default. Dictionary with string keys mapping to DataFrames.
        Standard models return ``metadata``, ``expression``, and ``latents``.
        Metadata prediction models return ``metadata``, ``latents``,
        ``classifier_probs``, and ``expression``.
    Dict[str, str]
        When ``return_download_url=True``. Contains a single ``download_url`` key.
    dict
        When ``raw_response=True``. The unprocessed JSON response from the API.

    Raises
    ------
    KeyError
        If the SYNTHESIZE_API_KEY environment variable is not set and
        auto_authenticate is False.
    AuthenticationError
        If the API token is invalid.
    SynthesizeAPIError
        If API fails or response is invalid. Errors raised while polling the
        query's status carry its ID as ``model_query_id``.
    ValueError
        If no output transformer is registered for the given model_id
        and raw_response is False.
    """
    api_base_url = resolve_base_url(api_base_url, model_id=model_id)

    if self_hosted_enabled(self_hosted):
        return _predict_self_hosted(
            query=query,
            model_id=model_id,
            api_base_url=api_base_url,
            return_download_url=return_download_url,
            raw_response=raw_response,
            **kwargs,
        )

    # Check if token is available and prompt if needed
    if not has_synthesize_token():
        if auto_authenticate:
            print("API token not found. Please provide your Synthesize Bio API token.")
            set_synthesize_token(use_keyring=True)
        else:
            raise KeyError(
                "No API token found. "
                "Set the SYNTHESIZE_API_KEY environment variable or "
                "call set_synthesize_token() before making API requests."
            )

    # Build the request body on a copy: add the source field for reporting and
    # merge any additional kwargs (validated server-side). Changing the caller's
    # dict would carry these options into their next call with the same query.
    query = {**query, "source": "pysynthbio", **kwargs}

    model_query_id = _start_model_query(
        api_base_url=api_base_url,
        model_id=model_id,
        query=query,
    )

    # Poll for completion
    status, payload = _poll_model_query(
        api_base_url=api_base_url,
        model_query_id=model_query_id,
        poll_interval=poll_interval_seconds,
        timeout_seconds=poll_timeout_seconds,
    )

    if status == "failed":
        # payload contains message with error details
        error_message = payload.get("message") if isinstance(payload, dict) else None
        if not error_message:
            raise SynthesizeAPIError("Model query failed. No error message in payload.")

        raise SynthesizeAPIError(
            f"Model query failed: {_clean_error_message(error_message)}"
        )

    if status != "ready":
        raise SynthesizeAPIError(
            (
                "Model query did not complete in time ("
                f"status={status}). Consider increasing "
                "poll_timeout_seconds."
            )
        )

    # When ready, payload should contain a signed downloadUrl to the final JSON
    download_url = payload.get("downloadUrl") if isinstance(payload, dict) else None
    if not download_url:
        raise SynthesizeAPIError("Response missing downloadUrl when status=ready")

    if return_download_url:
        return {
            "download_url": download_url,
        }

    # Fetch the final results JSON and transform to DataFrames
    final_json = get_json(download_url)

    if raw_response:
        return final_json

    transformer = gem2_output_transformer(model_id, query) or OUTPUT_TRANSFORMERS.get(
        model_id
    )
    if transformer is None:
        raise ValueError(
            f"No output formatter registered for model_id '{model_id}'. "
            "To receive raw (unformatted) JSON, pass raw_response=True "
            "to predict_query()."
        )

    return transformer(final_json)


def _predict_self_hosted(
    query: dict,
    model_id: str,
    api_base_url: str,
    return_download_url: bool,
    raw_response: bool,
    **kwargs: Any,
) -> Dict[str, pd.DataFrame] | bytes:
    """Synchronous Arrow-stream prediction against a self-hosted container."""
    if return_download_url:
        raise ValueError(
            "return_download_url is not supported in self-hosted mode; the "
            "container returns results synchronously as an Arrow stream."
        )

    query = {**query, "source": "pysynthbio", **kwargs}

    with open_arrow_stream(
        endpoint=f"/api/models/{_url_escape(model_id)}/predict",
        api_base_url=api_base_url,
        json=query,
        timeout=SELF_HOSTED_TIMEOUT,
    ) as response:
        if raw_response:
            return response.content
        # Parse the IPC stream straight off the socket so the raw bytes are
        # never held in memory alongside the assembled table.
        return transform_arrow_stream(response.raw)


def _start_model_query(api_base_url: str, model_id: str, query: dict) -> str:
    """
    Starts an async model query and returns the modelQueryId.
    """
    content = api_request(
        method="POST",
        endpoint=f"/api/models/{_url_escape(model_id)}/predict",
        api_base_url=api_base_url,
        json=query,
        timeout=DEFAULT_TIMEOUT,
    )

    if not isinstance(content, dict) or "modelQueryId" not in content:
        raise SynthesizeAPIError(
            f"Unexpected response from predict endpoint: {content}"
        )

    return str(content["modelQueryId"]).strip()


def _poll_model_query(
    api_base_url: str,
    model_query_id: str,
    poll_interval: int,
    timeout_seconds: int,
) -> Tuple[str, Dict[str, str]]:
    """
    Polls the status endpoint until ready/failed or timeout.

    Returns (status, payload) where payload may include downloadUrl or errorUrl.
    Errors raised here carry ``model_query_id`` and name it in their message,
    so the run can be recovered.
    """
    start = time.monotonic()
    endpoint = f"/api/model-queries/{model_query_id}/status"
    last_payload: Dict[str, str] = {}

    while True:
        payload = api_request(
            method="GET",
            endpoint=endpoint,
            api_base_url=api_base_url,
            timeout=DEFAULT_TIMEOUT,
            model_query_id=model_query_id,
        )

        if not isinstance(payload, dict) or "status" not in payload:
            raise SynthesizeAPIError(
                _with_query_id(
                    f"Unexpected status response: {payload}", model_query_id
                ),
                model_query_id=model_query_id,
            )

        status = str(payload.get("status"))
        last_payload = payload
        if status in ("ready", "failed"):
            return status, payload  # type: ignore[return-value]

        if (time.monotonic() - start) > timeout_seconds:
            return status, last_payload

        time.sleep(max(1, int(poll_interval)))
