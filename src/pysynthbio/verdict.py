"""VERDICT's versioned JSON API, independent of legacy Platform defaults."""

from __future__ import annotations

import math
import os
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlparse
from uuid import uuid4

import requests

if TYPE_CHECKING:
    from .trial_design import Trial
    from .trials import TrialResult


class VerdictAPIError(RuntimeError):
    """HTTP failure with the server's structured validation details preserved.

    Parameters
    ----------
    status_code : int
        The HTTP status (200 for an error reported in a successful response).
    details : Any
        The server's JSON error body, or ``{"error": "non_json_response",
        "body": ...}`` when the response was not JSON.
    """

    def __init__(self, status_code: int, details: Any):
        self.status_code = status_code
        self.details = details
        super().__init__(f"VERDICT HTTP {status_code}: {details}")


class TrialTimeoutError(TimeoutError):
    """An existing trial is still running; resume with wait_for_trial(run_id).

    Parameters
    ----------
    run_id : str
        The run that is still going.
    """

    def __init__(self, run_id: str):
        self.run_id = run_id
        super().__init__(
            f"Trial {run_id} is still running; use wait_for_trial({run_id!r})"
        )


class TrialRunError(RuntimeError):
    """A terminal trial has no report. The run ID and server state are retained.

    Parameters
    ----------
    run_id : str
        The finished run.
    status : dict
        The run's final status from the server.
    """

    def __init__(self, run_id: str, status: dict[str, Any]):
        self.run_id, self.status = run_id, status
        super().__init__(
            f"Trial {run_id} has no report: {status.get('status')} / "
            f"{status.get('failureCode')}"
        )


class VerdictClient:
    """Run VERDICT models and trial workflows; return scientific JSON unchanged.

    Create a key at https://verdict.synthesize.bio/app/api-keys. Supply it here or
    through VERDICT_API_KEY. Existing Platform functions keep their defaults.

    Parameters
    ----------
    api_key : str, optional
        A VERDICT API key. Defaults to the ``VERDICT_API_KEY`` environment
        variable.
    api_base_url : str, optional
        The VERDICT origin. Defaults to ``VERDICT_API_BASE_URL``, else
        ``https://verdict.synthesize.bio``.
    timeout : float, optional
        Default request timeout in seconds. Defaults to 60.

    Raises
    ------
    ValueError
        If no API key is available, or ``api_base_url`` is not an HTTPS origin
        without credentials, query or fragment.
    """

    def __init__(
        self,
        api_key: str | None = None,
        api_base_url: str | None = None,
        timeout: float = 60,
    ):
        self.api_key = api_key or os.environ.get("VERDICT_API_KEY")
        if not self.api_key:
            raise ValueError("Set VERDICT_API_KEY or supply a VERDICT API key")
        self.api_base_url = (
            api_base_url
            or os.environ.get("VERDICT_API_BASE_URL")
            or "https://verdict.synthesize.bio"
        ).rstrip("/")
        url = urlparse(self.api_base_url)
        if (
            url.scheme != "https"
            or not url.hostname
            or url.username
            or url.password
            or url.query
            or url.fragment
        ):
            raise ValueError("api_base_url must be an HTTPS origin without credentials")
        self.timeout = timeout

    def _request(
        self,
        method: str,
        path: str,
        body: Any = None,
        idempotency_key: str | None = None,
        *,
        form: Any = None,
        files: Any = None,
        timeout: float | None = None,
    ) -> Any:
        """Call ``/api/v1/<path>`` and return its JSON; raise VerdictAPIError."""
        headers = {"Authorization": f"Bearer {self.api_key}"}
        if idempotency_key is not None:
            headers["Idempotency-Key"] = idempotency_key
        response = requests.request(
            method,
            f"{self.api_base_url}/api/v1/{path}",
            headers=headers,
            json=body,
            timeout=self.timeout if timeout is None else timeout,
            **(
                {"data": form, "files": files}
                if form is not None or files is not None
                else {}
            ),
            allow_redirects=False,
        )
        try:
            result = response.json()
        except ValueError:
            raise VerdictAPIError(
                response.status_code,
                {"error": "non_json_response", "body": response.text},
            ) from None
        if not 200 <= response.status_code < 300:
            raise VerdictAPIError(response.status_code, result)
        return result

    @staticmethod
    def _submission_key(value: str | None) -> str:
        """Validate a model/workflow idempotency key, or make a random one."""
        if value is None:
            return str(uuid4())
        if not isinstance(value, str) or not value.strip() or len(value) > 180:
            raise ValueError(
                "idempotency_key must be a nonblank string of at most 180 characters"
            )
        return value

    def import_trial(
        self,
        *,
        nct_id: str | None = None,
        document: str | Path | None = None,
        timeout: float = 210,
    ) -> dict[str, Any]:
        """Import a reviewable trial draft; never submit an analysis.

        Supply exactly one NCT ID or local PDF/DOCX/TXT path (up to 5 MiB).
        Returns draft and metadata, including evidence and fields needing review.
        Extraction errors, including streamed HTTP-200 errors, raise VerdictAPIError.
        A retry performs a fresh extraction; imports have no saved run/idempotency key.

        Parameters
        ----------
        nct_id : str, optional
            A ClinicalTrials.gov ID, such as ``"NCT02993523"``.
        document : str or pathlib.Path, optional
            A local PDF, DOCX or TXT file of up to 5 MiB.
        timeout : float, optional
            Request timeout in seconds. Defaults to 210.

        Returns
        -------
        dict
            The import result, with ``draft`` and ``metadata``. Pass it to
            :meth:`Trial.from_import`.

        Raises
        ------
        ValueError
            If not exactly one of ``nct_id`` and ``document`` is given, either
            is invalid, the file type or size is not allowed, or ``timeout`` is
            not a positive finite number.
        OSError
            If ``document`` cannot be read.
        VerdictAPIError
            If the request fails or the extraction reports an error.
        """
        if (nct_id is None) == (document is None):
            raise ValueError("Supply exactly one of nct_id or document")
        if (
            not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be a positive finite number")
        if nct_id is not None:
            if not isinstance(nct_id, str) or not nct_id.strip():
                raise ValueError("nct_id must be a nonblank string")
            result = self._request(
                "POST", "trials/import", form={"nctId": nct_id}, timeout=timeout
            )
        else:
            path = Path(document)
            if path.suffix.lower() not in {".pdf", ".docx", ".txt"}:
                raise ValueError("document must be a PDF, DOCX, or TXT file")
            with path.open("rb") as source:
                content = source.read(5 * 1024 * 1024 + 1)
            if not content or len(content) > 5 * 1024 * 1024:
                raise ValueError("document must contain between 1 byte and 5 MiB")
            result = self._request(
                "POST",
                "trials/import",
                files={"document": (path.name, content)},
                timeout=timeout,
            )
        if (
            not isinstance(result, dict)
            or "error" in result
            or not isinstance(result.get("result"), dict)
        ):
            raise VerdictAPIError(200, result)
        return result["result"]

    # ---- Trial designs (verdict.clinical-design/v1) ---------------------------------

    _DESIGN_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}$")

    @classmethod
    def _design_key(cls, value: str | None) -> str:
        """Validate a trial-design idempotency key, or make a random one."""
        if value is None:
            return str(uuid4())
        if not isinstance(value, str) or not cls._DESIGN_KEY.match(value):
            raise ValueError(
                "idempotency_key must start with a letter or digit and use only "
                "letters, "
                "digits, '_', '.', ':' or '-' (at most 200 characters)"
            )
        return value

    def trial_catalog(self) -> Any:
        """Endpoint families and release evidence for trial designs (no inference).

        Returns
        -------
        Any
            The catalog JSON.

        Raises
        ------
        VerdictAPIError
            If the request fails.
        """
        return self._request("GET", "trial-designs/catalog")

    def trial_schema(self) -> Any:
        """The trial-design request schema as OpenAPI 3.1 (field types and enums).

        Returns
        -------
        Any
            The OpenAPI document.

        Raises
        ------
        VerdictAPIError
            If the request fails.
        """
        return self._request("GET", "trial-designs/openapi.json")

    def prepare_trial_design(
        self,
        design: dict[str, Any] | Trial,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Resolve names and check every analysis for a design dict. Runs nothing.

        Accepts a dict or a :class:`~pysynthbio.Trial`. Returns issues, resolved and
        unresolved entities, assumptions, per-analysis availability and the
        ``reviewFingerprint`` needed by :meth:`run_trial_design`. Use the same key
        for preparation and execution.

        Parameters
        ----------
        design : dict or Trial
            A ``verdict.clinical-design/v1`` design.
        idempotency_key : str, optional
            Letters, digits, ``_.:-``, at most 200 characters, starting with a
            letter or digit. Defaults to a new random key.

        Returns
        -------
        dict
            The review response.

        Raises
        ------
        ValueError
            If ``idempotency_key`` is malformed.
        VerdictAPIError
            If the request fails.
        """
        design = design.to_dict() if hasattr(design, "to_dict") else design
        return self._request(
            "POST",
            "trial-designs/prepare",
            {"idempotencyKey": self._design_key(idempotency_key), "design": design},
        )

    def run_trial_design(
        self,
        design: dict[str, Any] | Trial,
        review_fingerprint: str | None,
        *,
        idempotency_key: str,
    ) -> dict[str, Any]:
        """Execute a reviewed design; returns the run receipt (``id``, ``status``).

        Send the same design and key used for :meth:`prepare_trial_design`, with its
        fingerprint. A changed design needs a new review (409); requesting an
        unavailable analysis is refused (422). Reuse the key to recover a run.

        Parameters
        ----------
        design : dict or Trial
            The reviewed design.
        review_fingerprint : str
            ``reviewFingerprint`` from :meth:`prepare_trial_design`.
        idempotency_key : str
            The key used for :meth:`prepare_trial_design`.

        Returns
        -------
        dict
            The run receipt, with ``id`` and ``status``.

        Raises
        ------
        ValueError
            If ``idempotency_key`` is None or malformed.
        VerdictAPIError
            If the request fails, e.g. 409 for a changed design.
        """
        design = design.to_dict() if hasattr(design, "to_dict") else design
        if idempotency_key is None:
            raise ValueError("run_trial_design requires an explicit idempotency_key")
        return self._request(
            "POST",
            "trial-designs/run",
            {
                "idempotencyKey": self._design_key(idempotency_key),
                "design": design,
                "reviewFingerprint": review_fingerprint,
            },
        )

    def models(self) -> Any:
        """Discover models, operations, input schemas, releases and limits.

        Returns
        -------
        Any
            The models JSON.

        Raises
        ------
        VerdictAPIError
            If the request fails.
        """
        return self._request("GET", "models")

    def example(self, model: str, operation: str | None = None) -> Any:
        """An example input for a model (and optionally one operation).

        Parameters
        ----------
        model : str
            The model ID.
        operation : str, optional
            The operation to get an example for.

        Returns
        -------
        Any
            The example query JSON.

        Raises
        ------
        VerdictAPIError
            If the request fails.
        """
        path = f"models/{quote(model, safe='')}/example-query"
        if operation:
            path += f"?operation={quote(operation, safe='')}"
        return self._request("GET", path)

    def predict(
        self,
        model: str,
        operation: str,
        input: Any,
        *,
        release: str | None = None,
        idempotency_key: str | None = None,
    ) -> Any:
        """Submit a model call; reuse the key after uncertain transport errors.

        Parameters
        ----------
        model : str
            The model ID.
        operation : str
            The model operation.
        input : Any
            The operation's input, as JSON-serializable data.
        release : str, optional
            A specific model release. Defaults to the server's choice.
        idempotency_key : str, optional
            Nonblank, at most 180 characters. Defaults to a new random key.

        Returns
        -------
        Any
            The submission response JSON.

        Raises
        ------
        ValueError
            If ``idempotency_key`` is invalid.
        VerdictAPIError
            If the request fails.
        """
        body = {"operation": operation, "input": input}
        if release is not None:
            body["release"] = release
        return self._request(
            "POST",
            f"models/{quote(model, safe='')}/predict",
            body,
            idempotency_key=self._submission_key(idempotency_key),
        )

    def run(self, run_id: str) -> dict[str, Any]:
        """The current status of a run.

        Parameters
        ----------
        run_id : str
            The run ID.

        Returns
        -------
        dict
            The run, including ``status``.

        Raises
        ------
        VerdictAPIError
            If the request fails.
        """
        return self._request("GET", f"runs/{quote(run_id, safe='')}")

    def result(self, run_id: str) -> Any:
        """Retrieve saved scientific results without running inference again.

        Parameters
        ----------
        run_id : str
            The run ID.

        Returns
        -------
        Any
            The saved result JSON.

        Raises
        ------
        VerdictAPIError
            If the request fails.
        """
        return self._request("GET", f"runs/{quote(run_id, safe='')}/result")

    def workflows(self) -> dict[str, Any]:
        """Available workflows and the deployment's execution mode.

        Returns
        -------
        dict
            The workflows JSON, including ``execution``.

        Raises
        ------
        VerdictAPIError
            If the request fails.
        """
        return self._request("GET", "workflows")

    def submit_workflow(
        self, input: Any, *, idempotency_key: str | None = None
    ) -> dict[str, Any]:
        """Submit a workflow (such as a trial input) without waiting.

        Parameters
        ----------
        input : Any
            The workflow input, as JSON-serializable data.
        idempotency_key : str, optional
            Nonblank, at most 180 characters. Defaults to a new random key.

        Returns
        -------
        dict
            The submission receipt, including ``id``.

        Raises
        ------
        ValueError
            If ``idempotency_key`` is invalid.
        VerdictAPIError
            If the request fails.
        """
        return self._request(
            "POST",
            "workflows",
            {
                "input": input,
                "idempotencyKey": self._submission_key(idempotency_key),
            },
        )

    def wait(
        self, run_id: str, *, timeout: float = 1800, interval: float = 5
    ) -> dict[str, Any]:
        """Poll an existing run; timeouts retain its ID for later resumption.

        Parameters
        ----------
        run_id : str
            The run ID.
        timeout : float, optional
            Seconds to wait. Defaults to 1800.
        interval : float, optional
            Seconds between status checks. Defaults to 5.

        Returns
        -------
        dict
            The run, once it is no longer queued or running.

        Raises
        ------
        ValueError
            If ``timeout`` or ``interval`` is not positive.
        TimeoutError
            If the run is still going after ``timeout``.
        VerdictAPIError
            If a request fails.
        """
        if timeout <= 0 or interval <= 0:
            raise ValueError("timeout and interval must be positive")
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            run = self.run(run_id)
            if run["status"] not in {"queued", "running"}:
                return run
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(interval, remaining))
        raise TimeoutError(f"VERDICT run {run_id} is still running; resume polling")

    @staticmethod
    def _trial_polling_options(timeout: float, poll_interval: float) -> None:
        """Raise ValueError unless both values are finite and positive."""
        if (
            not math.isfinite(timeout)
            or timeout <= 0
            or not math.isfinite(poll_interval)
            or poll_interval <= 0
        ):
            raise ValueError("timeout and poll_interval must be finite and positive")

    def run_trial(
        self,
        trial_input: dict[str, Any],
        *,
        idempotency_key: str,
        timeout: float = 3600,
        poll_interval: float = 5,
    ) -> TrialResult:
        """Submit a live trial and wait for a TrialResult.

        Reuse idempotency_key for retries of the same input, including after a
        lost response or kernel restart. Use a new key for intentional new
        inference. No local cache or automatic filesystem writes are involved.
        A TrialTimeoutError retains run_id for wait_for_trial. HTTP errors remain
        VerdictAPIError; failed runs without reports raise TrialRunError.

        Parameters
        ----------
        trial_input : dict
            A workflow input, such as :func:`load_trial` returns.
        idempotency_key : str
            Nonblank, at most 180 characters. Required.
        timeout : float, optional
            Seconds to wait. Defaults to 3600.
        poll_interval : float, optional
            Seconds between status checks. Defaults to 5.

        Returns
        -------
        TrialResult
            The validated report.

        Raises
        ------
        ValueError
            If ``idempotency_key`` is missing or invalid, ``timeout`` or
            ``poll_interval`` is not finite and positive, or the report does not
            match the run and input.
        RuntimeError
            If the deployment is not in live mode (nothing is submitted).
        VerdictAPIError
            If a request fails.
        TrialTimeoutError
            If the run is still going after ``timeout``.
        TrialRunError
            If the run ends without a report.
        """
        from .trials import _validate_report

        self._trial_polling_options(timeout, poll_interval)
        if idempotency_key is None:
            raise ValueError("run_trial requires an explicit idempotency_key")
        key = self._submission_key(idempotency_key)
        execution = self.workflows()["execution"]
        if execution.get("mode") != "live":
            raise RuntimeError("Deployment is not in live mode; no trial was submitted")
        submitted = self.submit_workflow(trial_input, idempotency_key=key)
        result = self.wait_for_trial(
            submitted["id"], timeout=timeout, poll_interval=poll_interval
        )
        _validate_report(result.raw, submitted["id"], trial_input)
        result.provenance["execution"] = execution
        return result

    def wait_for_trial(
        self, run_id: str, *, timeout: float = 3600, poll_interval: float = 5
    ) -> TrialResult:
        """Wait for an existing trial and return its report; never submit inference.

        Parameters
        ----------
        run_id : str
            The run ID.
        timeout : float, optional
            Seconds to wait. Defaults to 3600.
        poll_interval : float, optional
            Seconds between status checks. Defaults to 5.

        Returns
        -------
        TrialResult
            The report.

        Raises
        ------
        ValueError
            If ``timeout`` or ``poll_interval`` is not finite and positive, or
            the report is not a valid trial report for this run.
        TrialTimeoutError
            If the run is still going after ``timeout``.
        TrialRunError
            If the run ends without a report.
        VerdictAPIError
            If a request fails.
        """
        self._trial_polling_options(timeout, poll_interval)
        try:
            status = self.wait(run_id, timeout=timeout, interval=poll_interval)
        except TimeoutError as exc:
            raise TrialTimeoutError(run_id) from exc
        if status.get("result") is None:
            raise TrialRunError(run_id, status)
        return self.get_trial_result(run_id)

    def get_trial_result(self, run_id: str) -> TrialResult:
        """Fetch a completed TrialResult once. No submission or polling.

        Parameters
        ----------
        run_id : str
            The run ID.

        Returns
        -------
        TrialResult
            The report.

        Raises
        ------
        ValueError
            If the response is not a valid trial report for this run.
        VerdictAPIError
            If the request fails.
        """
        from .trials import TrialResult, _validate_report

        report = self.result(run_id)
        _validate_report(report, run_id)
        return TrialResult(report, self.api_base_url, "Retrieved from the VERDICT API")
