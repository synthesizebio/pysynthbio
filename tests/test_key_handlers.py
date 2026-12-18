"""
Unit tests for the Synthesize Bio API authentication workflow.
"""

import os
import unittest
from unittest.mock import MagicMock, patch

from pysynthbio.key_handlers import (
    KEYRING_AVAILABLE,
    has_synthesize_token,
    set_synthesize_token,
)


class TestTokenManagement(unittest.TestCase):
    """Test cases for token management functions."""

    def setUp(self):
        """Set up test environment."""
        # Save existing API key if it exists
        self.original_api_key = os.environ.get("SYNTHESIZE_API_KEY")
        # Clear any existing token for tests
        if "SYNTHESIZE_API_KEY" in os.environ:
            del os.environ["SYNTHESIZE_API_KEY"]

    def tearDown(self):
        """Restore environment after tests."""
        # Restore original API key if it existed
        if self.original_api_key is not None:
            os.environ["SYNTHESIZE_API_KEY"] = self.original_api_key
        else:
            # Clear the API key if it was added during tests
            if "SYNTHESIZE_API_KEY" in os.environ:
                del os.environ["SYNTHESIZE_API_KEY"]

    def test_has_synthesize_token_when_not_set(self):
        """Test has_synthesize_token when no token is set."""
        # Ensure token is not set
        if "SYNTHESIZE_API_KEY" in os.environ:
            del os.environ["SYNTHESIZE_API_KEY"]

        # Test function returns False when token not set
        self.assertFalse(has_synthesize_token())

    def test_has_synthesize_token_when_set(self):
        """Test has_synthesize_token when token is set."""
        # Set a test token
        os.environ["SYNTHESIZE_API_KEY"] = "test-token-value"

        # Test function returns True when token is set
        self.assertTrue(has_synthesize_token())

    def test_has_synthesize_token_when_empty(self):
        """Test has_synthesize_token when token is empty string."""
        # Set an empty token
        os.environ["SYNTHESIZE_API_KEY"] = ""

        # Test function returns False when token is empty
        self.assertFalse(has_synthesize_token())

    @patch("webbrowser.open")
    @patch("getpass.getpass")
    def test_set_synthesize_token_interactive(self, mock_getpass, mock_browser):
        """Test setting token interactively."""
        # Configure mocks
        mock_getpass.return_value = "test-interactive-token"

        # Call function
        set_synthesize_token()

        # Verify browser was opened
        mock_browser.assert_called_once()

        # Verify getpass was called
        mock_getpass.assert_called_once()

        # Verify token was set
        self.assertEqual(os.environ["SYNTHESIZE_API_KEY"], "test-interactive-token")

    def test_set_synthesize_token_direct(self):
        """Test setting token directly."""
        # Call function with direct token
        set_synthesize_token(token="test-direct-token")

        # Verify token was set
        self.assertEqual(os.environ["SYNTHESIZE_API_KEY"], "test-direct-token")

    @patch("keyring.set_password")
    def test_set_synthesize_token_with_keyring(self, mock_set_password):
        """Test setting token with keyring storage."""
        # Skip if keyring is not available
        if not KEYRING_AVAILABLE:
            self.skipTest("Keyring package not available")

        # Call function with keyring storage
        set_synthesize_token(token="test-keyring-token", use_keyring=True)

        # Verify token was set in environment
        self.assertEqual(os.environ["SYNTHESIZE_API_KEY"], "test-keyring-token")

        # Verify token was stored in keyring
        mock_set_password.assert_called_once_with(
            "pysynthbio", "api_token", "test-keyring-token"
        )


class TestApiWithAuthentication(unittest.TestCase):
    """Test cases for API functions that use authentication."""

    def setUp(self):
        """Set up test environment."""
        # Save existing API key if it exists
        self.original_api_key = os.environ.get("SYNTHESIZE_API_KEY")
        # Clear any existing token for tests
        if "SYNTHESIZE_API_KEY" in os.environ:
            del os.environ["SYNTHESIZE_API_KEY"]

    def tearDown(self):
        """Restore environment after tests."""
        # Restore original API key if it existed
        if self.original_api_key is not None:
            os.environ["SYNTHESIZE_API_KEY"] = self.original_api_key
        else:
            # Clear the API key if it was added during tests
            if "SYNTHESIZE_API_KEY" in os.environ:
                del os.environ["SYNTHESIZE_API_KEY"]

    @patch("pysynthbio.call_model_api.set_synthesize_token")
    @patch("pysynthbio.http_client.requests.get")
    @patch("pysynthbio.http_client.requests.request")
    def test_predict_query_auto_authenticate(
        self, mock_request, mock_get, mock_set_token
    ):
        """Test auto authentication in predict_query."""
        # Import here to avoid circular imports in tests
        from pysynthbio.call_model_api import predict_query

        # Make the mock set_synthesize_token function
        # actually set the environment variable
        def mock_set_token_implementation(use_keyring=False):
            os.environ["SYNTHESIZE_API_KEY"] = "mock-token-for-test"
            return True

        mock_set_token.side_effect = mock_set_token_implementation

        # Mock requests.request for api_request calls (POST /predict, GET /status)
        post_resp = MagicMock()
        post_resp.status_code = 200
        post_resp.json.return_value = {"modelQueryId": "abc123"}
        post_resp.raise_for_status.return_value = None

        get_status_ready = MagicMock()
        get_status_ready.status_code = 200
        get_status_ready.json.return_value = {
            "status": "ready",
            "downloadUrl": "https://example.com/final.json",
        }
        get_status_ready.raise_for_status.return_value = None

        mock_request.side_effect = [post_resp, get_status_ready]

        # Mock requests.get for get_json (download URL)
        get_download = MagicMock()
        get_download.status_code = 200
        get_download.json.return_value = {
            "outputs": [
                {
                    "counts": [1, 2, 3],
                    "metadata": {
                        "sample_id": "test1",
                        "age_years": "25",
                        "sex": "female",
                        "cell_line_ontology_id": "CVCL_0023",
                        "perturbation_ontology_id": "ENSG00000156127",
                        "perturbation_type": "crispr",
                        "sample_type": "cell line",
                    },
                }
            ],
            "gene_order": ["gene1", "gene2", "gene3"],
            "model_version": 2,
        }
        get_download.raise_for_status.return_value = None
        mock_get.return_value = get_download

        # Call function with auto-authentication
        # Query content doesn't matter since HTTP responses are mocked
        query = {"samples": [{"test": "data"}]}
        results = predict_query(query, model_id="gem-1-bulk", auto_authenticate=True)

        # Verify set_token was called
        mock_set_token.assert_called_once_with(use_keyring=True)

        # Verify API was called
        self.assertEqual(mock_request.call_count, 2)  # POST + GET status

        # Verify results structure
        self.assertIn("metadata", results)
        self.assertIn("expression", results)

        # Verify data dimensions match new structure
        self.assertEqual(len(results["metadata"]), 1)  # One sample
        self.assertEqual(len(results["expression"]), 1)  # One row
        self.assertEqual(len(results["expression"].columns), 3)  # Three genes

    @patch("pysynthbio.http_client.requests.request")
    def test_predict_query_without_auto_authenticate(self, mock_request):
        """Test predict_query without auto authentication."""
        # Import here to avoid circular imports in tests
        from pysynthbio.call_model_api import predict_query

        # Call function without auto-authentication and no token
        # Query content doesn't matter since we're testing auth failure
        query = {"samples": [{"test": "data"}]}
        with self.assertRaises(KeyError):
            predict_query(query, model_id="gem-1-bulk", auto_authenticate=False)

        # Verify API was not called
        mock_request.assert_not_called()

    @patch("pysynthbio.http_client.requests.get")
    @patch("pysynthbio.http_client.requests.request")
    def test_predict_query_with_token(self, mock_request, mock_get):
        """Test predict_query with token already set."""
        # Import here to avoid circular imports in tests
        from pysynthbio.call_model_api import predict_query

        # Set a token
        os.environ["SYNTHESIZE_API_KEY"] = "test-api-token"

        # Mock requests.request for api_request calls (POST /predict, GET /status)
        post_resp = MagicMock()
        post_resp.status_code = 200
        post_resp.json.return_value = {"modelQueryId": "bulk-xyz"}
        post_resp.raise_for_status.return_value = None

        get_status_ready = MagicMock()
        get_status_ready.status_code = 200
        get_status_ready.json.return_value = {
            "status": "ready",
            "downloadUrl": "https://example.com/bulk.json",
        }
        get_status_ready.raise_for_status.return_value = None

        mock_request.side_effect = [post_resp, get_status_ready]

        # Mock requests.get for get_json (download URL)
        get_download = MagicMock()
        get_download.status_code = 200
        get_download.json.return_value = {
            "outputs": [
                {"counts": [100, 200, 300], "metadata": {"sample_id": "test1"}},
                {"counts": [150, 250, 350], "metadata": {"sample_id": "test2"}},
            ],
            "gene_order": ["gene1", "gene2", "gene3"],
            "model_version": 2,
        }
        get_download.raise_for_status.return_value = None
        mock_get.return_value = get_download

        # Call function without auto-authentication but with token set
        # Query content doesn't matter since HTTP responses are mocked
        query = {"samples": [{"test": "data"}]}
        results = predict_query(query, model_id="gem-1-bulk", auto_authenticate=False)

        # Verify API was called with correct token
        mock_request.assert_called()
        _, kwargs = mock_request.call_args_list[0]
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer test-api-token")

        # Verify results structure
        self.assertIn("metadata", results)
        self.assertIn("expression", results)

        # Verify data dimensions for two samples
        self.assertEqual(len(results["metadata"]), 2)  # Two samples
        self.assertEqual(len(results["expression"]), 2)  # Two rows
        self.assertEqual(len(results["expression"].columns), 3)  # Three genes

        # Verify actual data values match the mock
        self.assertEqual(list(results["expression"].iloc[0]), [100, 200, 300])
        self.assertEqual(list(results["expression"].iloc[1]), [150, 250, 350])

    @patch("pysynthbio.http_client.requests.get")
    @patch("pysynthbio.http_client.requests.request")
    def test_predict_query_single_vs_multiple_samples(self, mock_request, mock_get):
        """Test that the code correctly handles both single and multiple samples."""
        # Import here to avoid circular imports in tests
        from pysynthbio.call_model_api import predict_query

        # Set a token
        os.environ["SYNTHESIZE_API_KEY"] = "test-api-token"

        # Test with single sample
        post_resp_single = MagicMock()
        post_resp_single.status_code = 200
        post_resp_single.json.return_value = {"modelQueryId": "bulk-1"}
        post_resp_single.raise_for_status.return_value = None

        get_status_ready_1 = MagicMock()
        get_status_ready_1.status_code = 200
        get_status_ready_1.json.return_value = {
            "status": "ready",
            "downloadUrl": "https://example.com/bulk1.json",
        }
        get_status_ready_1.raise_for_status.return_value = None

        mock_request.side_effect = [post_resp_single, get_status_ready_1]

        get_download_1 = MagicMock()
        get_download_1.status_code = 200
        get_download_1.json.return_value = {
            "outputs": [
                {"counts": [10, 20, 30, 40], "metadata": {"sample_id": "single_test"}},
            ],
            "gene_order": ["gene1", "gene2", "gene3", "gene4"],
            "model_version": 2,
        }
        get_download_1.raise_for_status.return_value = None
        mock_get.return_value = get_download_1

        # Query content doesn't matter since HTTP responses are mocked
        query = {"samples": [{"test": "data"}]}
        results_single = predict_query(
            query, model_id="gem-1-bulk", auto_authenticate=False
        )

        # Verify single sample results
        self.assertEqual(len(results_single["metadata"]), 1)
        self.assertEqual(len(results_single["expression"]), 1)
        self.assertEqual(len(results_single["expression"].columns), 4)

        # Reset mocks for multiple samples test
        mock_request.reset_mock()
        mock_get.reset_mock()

        # Test with multiple samples
        post_resp_multi = MagicMock()
        post_resp_multi.status_code = 200
        post_resp_multi.json.return_value = {"modelQueryId": "bulk-2"}
        post_resp_multi.raise_for_status.return_value = None

        get_status_ready_2 = MagicMock()
        get_status_ready_2.status_code = 200
        get_status_ready_2.json.return_value = {
            "status": "ready",
            "downloadUrl": "https://example.com/bulk2.json",
        }
        get_status_ready_2.raise_for_status.return_value = None

        mock_request.side_effect = [post_resp_multi, get_status_ready_2]

        get_download_2 = MagicMock()
        get_download_2.status_code = 200
        get_download_2.json.return_value = {
            "outputs": [
                {"counts": [10, 20], "metadata": {"sample_id": "multi_test_1"}},
                {"counts": [30, 40], "metadata": {"sample_id": "multi_test_2"}},
                {"counts": [50, 60], "metadata": {"sample_id": "multi_test_3"}},
            ],
            "gene_order": ["gene1", "gene2"],
            "model_version": 2,
        }
        get_download_2.raise_for_status.return_value = None
        mock_get.return_value = get_download_2

        results_multiple = predict_query(
            query, model_id="gem-1-bulk", auto_authenticate=False
        )

        # Verify multiple sample results
        self.assertEqual(len(results_multiple["metadata"]), 3)
        self.assertEqual(len(results_multiple["expression"]), 3)
        self.assertEqual(len(results_multiple["expression"].columns), 2)

        # Verify data content
        self.assertEqual(list(results_multiple["expression"].iloc[0]), [10, 20])
        self.assertEqual(list(results_multiple["expression"].iloc[1]), [30, 40])
        self.assertEqual(list(results_multiple["expression"].iloc[2]), [50, 60])

    @patch("pysynthbio.http_client.requests.get")
    @patch("pysynthbio.http_client.requests.request")
    def test_predict_query_does_not_modify_query(self, mock_request, mock_get):
        """predict_query sends source and kwargs without changing the caller's dict."""
        from pysynthbio.call_model_api import predict_query

        os.environ["SYNTHESIZE_API_KEY"] = "test-api-token"

        post_resp = MagicMock()
        post_resp.json.return_value = {"modelQueryId": "bulk-xyz"}
        status_resp = MagicMock()
        status_resp.json.return_value = {
            "status": "ready",
            "downloadUrl": "https://example.com/bulk.json",
        }
        mock_request.side_effect = [post_resp, status_resp]
        download = MagicMock()
        download.json.return_value = {
            "outputs": [{"counts": [1, 2], "metadata": {"sample_id": "s1"}}],
            "gene_order": ["g1", "g2"],
            "model_version": 2,
        }
        mock_get.return_value = download

        query = {"samples": [{"test": "data"}]}
        predict_query(query, model_id="gem-1-bulk", auto_authenticate=False, seed=7)

        self.assertEqual(query, {"samples": [{"test": "data"}]})
        _, kwargs = mock_request.call_args_list[0]
        self.assertEqual(
            kwargs["json"],
            {"samples": [{"test": "data"}], "source": "pysynthbio", "seed": 7},
        )


class TestKeyringUnavailable(unittest.TestCase):
    """Keyring helpers warn (and don't crash) when keyring can't be imported."""

    def setUp(self):
        self.original_api_key = os.environ.pop("SYNTHESIZE_API_KEY", None)

    def tearDown(self):
        os.environ.pop("SYNTHESIZE_API_KEY", None)
        if self.original_api_key is not None:
            os.environ["SYNTHESIZE_API_KEY"] = self.original_api_key

    @patch("pysynthbio.key_handlers.KEYRING_AVAILABLE", False)
    def test_load_from_keyring_warns_and_returns_false(self):
        from pysynthbio.key_handlers import load_synthesize_token_from_keyring

        with self.assertWarnsRegex(UserWarning, "pip install --upgrade keyring"):
            self.assertFalse(load_synthesize_token_from_keyring())

    @patch("pysynthbio.key_handlers.KEYRING_AVAILABLE", False)
    def test_clear_with_keyring_warns(self):
        from pysynthbio.key_handlers import clear_synthesize_token

        with self.assertWarnsRegex(UserWarning, "pip install --upgrade keyring"):
            self.assertTrue(clear_synthesize_token(remove_from_keyring=True))

    @patch("builtins.print")
    def test_clear_without_keyring_prints_no_install_hint(self, mock_print):
        from pysynthbio.key_handlers import clear_synthesize_token

        os.environ["SYNTHESIZE_API_KEY"] = "test-token"
        clear_synthesize_token()

        printed = " ".join(str(c.args[0]) for c in mock_print.call_args_list)
        self.assertNotIn("install", printed)
        self.assertNotIn("SYNTHESIZE_API_KEY", os.environ)


if __name__ == "__main__":
    unittest.main()
