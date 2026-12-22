"""
Unit tests for the HTTP client and error handling.
"""

import importlib
import os
import unittest
from unittest.mock import MagicMock, patch

import pytest
import requests

from pysynthbio.call_model_api import (
    _clean_error_message,
    _poll_model_query,
    _predict_self_hosted,
    _start_model_query,
)
from pysynthbio.get_example_query import get_example_query
from pysynthbio.http_client import (
    AuthenticationError,
    NotFoundError,
    SynthesizeAPIError,
    ValidationError,
    _url_escape,
    api_request,
    get_json,
    get_self_hosted,
    open_arrow_stream,
)

# pysynthbio re-exports the get_example_query function under the same name as
# its module, so patch the module object rather than a dotted string.
example_query_module = importlib.import_module("pysynthbio.get_example_query")


class TestCleanErrorMessage(unittest.TestCase):
    """Test cases for the _clean_error_message helper."""

    def test_clean_message_with_traceback(self):
        """Test that server-side tracebacks are stripped."""
        message = (
            'Metadata validation failed: ["Query 1 has bad values."]\n'
            "Traceback (most recent call last):\n"
            '  File "/opt/ml/model/code/inference.py", line 100\n'
            "ValueError: something went wrong"
        )
        cleaned = _clean_error_message(message)
        self.assertEqual(
            cleaned, 'Metadata validation failed: ["Query 1 has bad values."]'
        )

    def test_clean_message_without_traceback(self):
        """Test that messages without tracebacks are unchanged."""
        message = "Simple error message"
        cleaned = _clean_error_message(message)
        self.assertEqual(cleaned, "Simple error message")

    def test_clean_message_with_multiple_tracebacks(self):
        """Test that only content before first traceback is kept."""
        message = (
            "Error occurred\n"
            "Traceback (most recent call last):\n"
            "  first traceback\n"
            "Traceback (most recent call last):\n"
            "  second traceback"
        )
        cleaned = _clean_error_message(message)
        self.assertEqual(cleaned, "Error occurred")


class TestApiRequestErrors(unittest.TestCase):
    """Test cases for API request error handling."""

    def setUp(self):
        """Set up test environment."""
        self.original_api_key = os.environ.get("SYNTHESIZE_API_KEY")
        os.environ["SYNTHESIZE_API_KEY"] = "test-token"

    def tearDown(self):
        """Restore environment after tests."""
        if self.original_api_key is not None:
            os.environ["SYNTHESIZE_API_KEY"] = self.original_api_key
        elif "SYNTHESIZE_API_KEY" in os.environ:
            del os.environ["SYNTHESIZE_API_KEY"]

    @patch("pysynthbio.http_client.requests.request")
    def test_authentication_error_401(self, mock_request):
        """Test that 401 raises AuthenticationError."""
        mock_response = MagicMock()
        mock_response.status_code = 401
        mock_response.text = "Unauthorized"
        mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=mock_response
        )
        mock_request.return_value = mock_response

        with self.assertRaises(AuthenticationError) as context:
            api_request("GET", "/api/models")

        self.assertEqual(context.exception.status_code, 401)
        self.assertIn("Authentication failed", str(context.exception))

    @patch("pysynthbio.http_client.requests.request")
    def test_authentication_error_403(self, mock_request):
        """Test that 403 raises AuthenticationError."""
        mock_response = MagicMock()
        mock_response.status_code = 403
        mock_response.text = "Forbidden"
        mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=mock_response
        )
        mock_request.return_value = mock_response

        with self.assertRaises(AuthenticationError) as context:
            api_request("GET", "/api/models")

        self.assertEqual(context.exception.status_code, 403)

    @patch("pysynthbio.http_client.requests.request")
    def test_not_found_error_404(self, mock_request):
        """Test that 404 raises NotFoundError."""
        mock_response = MagicMock()
        mock_response.status_code = 404
        mock_response.text = "Not Found"
        mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=mock_response
        )
        mock_request.return_value = mock_response

        with self.assertRaises(NotFoundError) as context:
            api_request("GET", "/api/models/nonexistent")

        self.assertEqual(context.exception.status_code, 404)
        self.assertIn("/api/models/nonexistent", str(context.exception))

    @patch("pysynthbio.http_client.requests.request")
    def test_validation_error_400(self, mock_request):
        """Test that 400 raises ValidationError."""
        mock_response = MagicMock()
        mock_response.status_code = 400
        mock_response.text = "Bad Request: invalid query format"
        mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=mock_response
        )
        mock_request.return_value = mock_response

        with self.assertRaises(ValidationError) as context:
            api_request("POST", "/api/models/gem-1-bulk/predict", json={"bad": "data"})

        self.assertEqual(context.exception.status_code, 400)

    @patch("pysynthbio.http_client.requests.request")
    def test_validation_error_422(self, mock_request):
        """Test that 422 raises ValidationError."""
        mock_response = MagicMock()
        mock_response.status_code = 422
        mock_response.text = "Unprocessable Entity"
        mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=mock_response
        )
        mock_request.return_value = mock_response

        with self.assertRaises(ValidationError) as context:
            api_request("POST", "/api/models/gem-1-bulk/predict", json={})

        self.assertEqual(context.exception.status_code, 422)

    @patch("pysynthbio.http_client.requests.request")
    def test_generic_api_error_500(self, mock_request):
        """Test that 500 raises SynthesizeAPIError."""
        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_response.text = "Internal Server Error"
        mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=mock_response
        )
        mock_request.return_value = mock_response

        with self.assertRaises(SynthesizeAPIError) as context:
            api_request("GET", "/api/models")

        self.assertEqual(context.exception.status_code, 500)

    @patch("pysynthbio.http_client.requests.request")
    def test_network_error(self, mock_request):
        """Test that network errors raise SynthesizeAPIError."""
        mock_request.side_effect = requests.exceptions.ConnectionError(
            "Failed to connect"
        )

        with self.assertRaises(SynthesizeAPIError) as context:
            api_request("GET", "/api/models")

        self.assertIn("Network error", str(context.exception))
        self.assertIsNone(context.exception.status_code)

    def test_missing_token_raises_key_error(self):
        """Test that missing token raises KeyError."""
        del os.environ["SYNTHESIZE_API_KEY"]

        with self.assertRaises(KeyError):
            api_request("GET", "/api/models")

    @patch("pysynthbio.http_client.requests.request")
    def test_successful_request(self, mock_request):
        """Test successful API request returns JSON."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"models": ["gem-1-bulk"]}
        mock_response.raise_for_status.return_value = None
        mock_request.return_value = mock_response

        result = api_request("GET", "/api/models")

        self.assertEqual(result, {"models": ["gem-1-bulk"]})


class TestGetJson(unittest.TestCase):
    """Test cases for the get_json helper."""

    @patch("pysynthbio.http_client.requests.get")
    def test_successful_download(self, mock_get):
        """Test successful JSON download."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"data": "test"}
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        result = get_json("https://example.com/data.json")

        self.assertEqual(result, {"data": "test"})

    @patch("pysynthbio.http_client.requests.get")
    def test_download_http_error(self, mock_get):
        """Test HTTP error during download."""
        mock_response = MagicMock()
        mock_response.status_code = 403
        mock_response.text = "Access Denied"
        mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=mock_response
        )
        mock_get.return_value = mock_response

        with self.assertRaises(SynthesizeAPIError) as context:
            get_json("https://example.com/data.json")

        self.assertEqual(context.exception.status_code, 403)


class TestExceptionHierarchy(unittest.TestCase):
    """Test that exception hierarchy is correct."""

    def test_authentication_error_is_synthesize_api_error(self):
        """Test AuthenticationError inherits from SynthesizeAPIError."""
        err = AuthenticationError("test", status_code=401)
        self.assertIsInstance(err, SynthesizeAPIError)

    def test_not_found_error_is_synthesize_api_error(self):
        """Test NotFoundError inherits from SynthesizeAPIError."""
        err = NotFoundError("test", status_code=404)
        self.assertIsInstance(err, SynthesizeAPIError)

    def test_validation_error_is_synthesize_api_error(self):
        """Test ValidationError inherits from SynthesizeAPIError."""
        err = ValidationError("test", status_code=400)
        self.assertIsInstance(err, SynthesizeAPIError)

    def test_can_catch_all_with_base_exception(self):
        """Test that all errors can be caught with SynthesizeAPIError."""
        errors = [
            AuthenticationError("auth", status_code=401),
            NotFoundError("not found", status_code=404),
            ValidationError("validation", status_code=400),
            SynthesizeAPIError("generic", status_code=500),
        ]

        for err in errors:
            try:
                raise err
            except SynthesizeAPIError as caught:
                self.assertIsNotNone(caught.status_code)


if __name__ == "__main__":
    unittest.main()


# --- response_body on every HTTP error, and model IDs escaped in URL paths ---


def _http_error_response(status, text):
    response = MagicMock()
    response.status_code = status
    response.text = text
    response.raise_for_status.side_effect = requests.exceptions.HTTPError(
        response=response
    )
    return response


@pytest.mark.parametrize(
    "status, error_class",
    [
        (401, AuthenticationError),
        (403, AuthenticationError),
        (404, NotFoundError),
        (400, ValidationError),
        (422, ValidationError),
        (500, SynthesizeAPIError),
    ],
)
def test_api_request_error_keeps_response_body(monkeypatch, status, error_class):
    monkeypatch.setenv("SYNTHESIZE_API_KEY", "test-token")
    body = '{"error": "server said no"}'
    with patch(
        "pysynthbio.http_client.requests.request",
        return_value=_http_error_response(status, body),
    ):
        with pytest.raises(error_class) as excinfo:
            api_request("GET", "/api/models")

    assert excinfo.value.status_code == status
    assert excinfo.value.response_body == body


def test_network_error_has_no_response_body(monkeypatch):
    monkeypatch.setenv("SYNTHESIZE_API_KEY", "test-token")
    with patch(
        "pysynthbio.http_client.requests.request",
        side_effect=requests.exceptions.ConnectionError("down"),
    ):
        with pytest.raises(SynthesizeAPIError) as excinfo:
            api_request("GET", "/api/models")

    assert excinfo.value.status_code is None
    assert excinfo.value.response_body is None


def test_get_json_error_keeps_response_body():
    with patch(
        "pysynthbio.http_client.requests.get",
        return_value=_http_error_response(403, "Access Denied"),
    ):
        with pytest.raises(SynthesizeAPIError) as excinfo:
            get_json("https://example.com/data.json")

    assert excinfo.value.response_body == "Access Denied"


@pytest.mark.parametrize(
    "status, error_class",
    [(401, AuthenticationError), (404, NotFoundError), (500, SynthesizeAPIError)],
)
def test_get_self_hosted_error_keeps_response_body(monkeypatch, status, error_class):
    monkeypatch.delenv("SYNTHESIZE_API_KEY", raising=False)
    with patch(
        "pysynthbio.http_client.requests.get",
        return_value=_http_error_response(status, "box says no"),
    ):
        with pytest.raises(error_class) as excinfo:
            get_self_hosted("/api/models", api_base_url="http://box:8080")

    assert excinfo.value.status_code == status
    assert excinfo.value.response_body == "box says no"


@pytest.mark.parametrize(
    "status, error_class",
    [
        (403, AuthenticationError),
        (404, NotFoundError),
        (422, ValidationError),
        (503, SynthesizeAPIError),
    ],
)
def test_open_arrow_stream_error_keeps_response_body(monkeypatch, status, error_class):
    monkeypatch.delenv("SYNTHESIZE_API_KEY", raising=False)
    with patch(
        "pysynthbio.http_client.requests.post",
        return_value=_http_error_response(status, "stream says no"),
    ):
        with pytest.raises(error_class) as excinfo:
            open_arrow_stream("/api/models/x/predict", "http://box:8080", json={})

    assert excinfo.value.status_code == status
    assert excinfo.value.response_body == "stream says no"


def test_synthesize_api_error_response_body_defaults_to_none():
    error = SynthesizeAPIError("boom", status_code=500)
    assert error.response_body is None


def test_url_escape_encodes_reserved_characters():
    assert _url_escape("gem-1-bulk") == "gem-1-bulk"
    assert _url_escape("a/b?c#d e") == "a%2Fb%3Fc%23d%20e"
    assert _url_escape("../admin") == "..%2Fadmin"
    assert _url_escape("...") == "..."


@pytest.mark.parametrize("model_id", [".", ".."])
def test_url_escape_rejects_dot_segments(model_id):
    with pytest.raises(ValueError, match="not a valid model ID"):
        _url_escape(model_id)


def test_start_model_query_rejects_dot_segment_model_id():
    with patch("pysynthbio.call_model_api.api_request") as mock_api_request:
        with pytest.raises(ValueError):
            _start_model_query("https://example.test", "..", {})
    mock_api_request.assert_not_called()


def test_get_example_query_escapes_model_id():
    with patch.object(example_query_module, "api_request") as mock_api_request:
        mock_api_request.return_value = {}
        get_example_query(
            "odd/model id", api_base_url="https://example.test", self_hosted=False
        )

    mock_api_request.assert_called_once_with(
        "GET",
        "/api/models/odd%2Fmodel%20id/example-query",
        api_base_url="https://example.test",
    )


def test_get_example_query_self_hosted_escapes_model_id(monkeypatch):
    monkeypatch.delenv("SYNTHESIZE_API_KEY", raising=False)
    with patch.object(example_query_module, "get_self_hosted") as mock_get:
        mock_get.return_value = {}
        get_example_query("odd/model", api_base_url="http://box:8080", self_hosted=True)

    assert mock_get.call_args.args[0] == "/api/models/odd%2Fmodel/example-query"


def test_start_model_query_escapes_model_id():
    with patch("pysynthbio.call_model_api.api_request") as mock_api_request:
        mock_api_request.return_value = {"modelQueryId": "q1"}
        _start_model_query("https://example.test", "odd/model?x", {})

    assert (
        mock_api_request.call_args.kwargs["endpoint"]
        == "/api/models/odd%2Fmodel%3Fx/predict"
    )


def test_predict_self_hosted_escapes_model_id():
    stream = MagicMock()
    stream.__enter__.return_value.content = b"raw"
    with patch(
        "pysynthbio.call_model_api.open_arrow_stream", return_value=stream
    ) as mock_open:
        result = _predict_self_hosted(
            {},
            "odd/model",
            "http://box:8080",
            return_download_url=False,
            raw_response=True,
        )

    assert result == b"raw"
    assert mock_open.call_args.kwargs["endpoint"] == "/api/models/odd%2Fmodel/predict"


# --- model query ID on errors raised while polling a prediction's status ---


def _poll_once(monkeypatch, response):
    monkeypatch.setenv("SYNTHESIZE_API_KEY", "test-token")
    with patch(
        "pysynthbio.http_client.requests.request", return_value=response
    ) as mock_request:
        try:
            _poll_model_query("https://example.test", "query-123", 1, 1)
        finally:
            assert mock_request.call_args.kwargs["url"] == (
                "https://example.test/api/model-queries/query-123/status"
            )


def test_poll_structured_validation_error_names_model_query(monkeypatch):
    body = '{"errors": [{"path": "id", "message": "Unknown query."}]}'
    with pytest.raises(ValidationError) as excinfo:
        _poll_once(monkeypatch, _http_error_response(422, body))

    error = excinfo.value
    assert str(error) == (
        "Invalid request (422):\n- id: Unknown query.\nModel query ID: query-123"
    )
    assert error.model_query_id == "query-123"
    assert error.status_code == 422
    assert error.response_body == body


def test_poll_server_error_names_model_query(monkeypatch):
    with pytest.raises(SynthesizeAPIError) as excinfo:
        _poll_once(monkeypatch, _http_error_response(500, "boom"))

    error = excinfo.value
    assert str(error) == "API request failed (500): boom\nModel query ID: query-123"
    assert error.model_query_id == "query-123"
    assert error.status_code == 500


def test_poll_unexpected_payload_names_model_query(monkeypatch):
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"nope": 1}
    with pytest.raises(SynthesizeAPIError) as excinfo:
        _poll_once(monkeypatch, response)

    assert excinfo.value.model_query_id == "query-123"
    assert str(excinfo.value).endswith("\nModel query ID: query-123")


def test_errors_from_other_requests_have_no_model_query_id(monkeypatch):
    monkeypatch.setenv("SYNTHESIZE_API_KEY", "test-token")
    body = '{"errors": [{"path": "x", "message": "Bad."}]}'
    with patch(
        "pysynthbio.http_client.requests.request",
        return_value=_http_error_response(422, body),
    ):
        with pytest.raises(ValidationError) as excinfo:
            api_request("POST", "/api/models/gem-1-bulk/predict", json={})

    assert excinfo.value.model_query_id is None
    assert "Model query ID" not in str(excinfo.value)
    assert SynthesizeAPIError("boom", 500).model_query_id is None
