# pysynthbio

Python client for Synthesize Bio's API: GEM models (`predict_query`,
`list_models`, `get_example_query`), auth helpers, and the VERDICT client and
Trial API. Published to PyPI. Users are scientists, often in notebooks, so
error messages and docs matter as much as the code.

There is an R twin, [rsynthbio](https://github.com/synthesizebio/rsynthbio).
The two packages should expose the same features with the same names.

## Commands

```bash
uv sync --locked --all-extras --dev   # install; fails if uv.lock is stale
uv run pytest --ignore=tests/test_local_integration.py   # unit tests, no network
uv run ruff check .
uv run black --check .
uv run mypy src                       # not clean yet: add no new errors
```

Run all of these before opening a PR. CI runs pytest on Python 3.10, 3.11 and
3.12, plus ruff and black. CI does not run mypy yet, so check it yourself.

The integration tests in `tests/test_local_integration.py` call the real API
and submit real predictions. They skip unless `SYNTHESIZE_API_KEY` and
`API_BASE_URL` are set, so a plain `uv run pytest` runs them whenever those
are in your environment. Run them on purpose, with
`uv run pytest tests/test_local_integration.py`, when you change request or
response handling.

## Layout

| Path | What it holds |
|---|---|
| `src/pysynthbio/__init__.py` | The public API. Anything not exported here is private. |
| `http_client.py` | The HTTP layer for the GEM/Platform API: `api_request`, base-URL resolution, the `SynthesizeAPIError` family, and the self-hosted (Arrow) helpers |
| `key_handlers.py` | Token handling: the `SYNTHESIZE_API_KEY` environment variable, plus optional keyring |
| `call_model_api.py` | `predict_query` and polling |
| `output_transformers.py`, `gem2_output_transformers.py`, `arrow_transformers.py` | API responses to pandas |
| `verdict.py`, `trials.py`, `trial_design.py` | VERDICT client (its own HTTP layer: `VerdictClient._request`, `VerdictAPIError`, `VERDICT_API_KEY`), trial results, and the Trial design API |
| `_verdict_charts.py`, `_report_tables.py` | Private display helpers (need the `verdict` extra) |
| `_tissue_names.py` | Generated data. Do not edit by hand. |
| `docs-external/` | User docs, built by Mintlify and served at docs.synthesize.bio |
| `tests/` | One `test_<module>.py` per module. Fixtures go in `tests/data/`. |

## Code conventions

- **Reuse the existing layer for the API you're calling; don't add a
  parallel one.** There are two, and they use different credentials:
  - GEM/Platform calls go through `http_client.api_request`, raise
    `SynthesizeAPIError` subclasses, and get the token from `key_handlers`
    (`SYNTHESIZE_API_KEY`).
  - VERDICT calls go through `VerdictClient._request`, raise
    `VerdictAPIError` subclasses, and use `VERDICT_API_KEY`.

  Don't route one API through the other's layer. If a new feature seems to
  need a third requests wrapper, error base class or credential lookup, stop
  and say so in the PR, rather than adding one.
- **Public functions get type hints and NumPy-style docstrings**
  (`Parameters`, `Returns`, `Raises`), like `http_client.py` and
  `call_model_api.py`. Private helpers need at least a one-line docstring.
- **Export public names in `__init__.py`** using the `from .x import Name as
  Name` form already there. Prefix private modules and helpers with `_`.
- **Don't mutate arguments.** Copy a caller's dict or DataFrame before
  changing it.
- **Every network call has a timeout.** Polling loops use `time.monotonic()`
  for elapsed time and have a maximum wait.
- **Library code doesn't `print`.** Use `warnings.warn(message, Category,
  stacklevel=2)` for warnings, and exceptions for errors. The exception is the
  interactive token prompt in `key_handlers`.
- **Error messages say what to do next.** Example: "Set SYNTHESIZE_API_KEY or
  call set_synthesize_token()", not "Unauthorized".
- **Optional dependencies stay optional.** Import them inside the function
  that needs them. If one is missing, raise an error that names the right
  extra: matplotlib and IPython come from `pip install pysynthbio[verdict]`,
  pyarrow from `pip install pysynthbio[self_hosted]` (see
  `arrow_transformers._require_pyarrow()`).
- **Keep modules small.** Before adding to a module that is already over
  about 800 lines (`trial_design.py`), consider splitting it. Before copying
  a helper (`_escape`, collection methods), check whether one already exists.

## Tests

- Unit tests never touch the network. Mock HTTP with `unittest.mock.patch` or
  `responses`, and use `monkeypatch` for environment variables. Follow the
  patterns in `tests/test_http_client.py`.
- A bug fix comes with a test that fails without the fix.
- New public functions get tests for the success path and for each error they
  document.

## Docs

- `README.md` is a short quickstart that links to docs.synthesize.bio. Don't
  grow it into a manual.
- New or changed public behavior is documented in `docs-external/`. Add new
  pages to the navigation in `docs-external/docs.json`.
- Docstrings, `docs-external/` and the README must agree. Update all three in
  the same PR.

## Matching rsynthbio

A user-facing change here (new function, parameter, default or error) needs
the same change in rsynthbio. If it lands separately, say so in the PR and
link the rsynthbio PR or issue. Use the same names and defaults in both,
adjusted for language style (`snake_case` in both).

## Dependencies, CI and security

- `pyproject.toml`, `uv.lock`, `.python-version` and `.github/workflows/*` are
  security-sensitive. Call out any change to them in the PR description.
- Change dependencies with `uv add` or `uv lock`, then commit `uv.lock`. Never
  use `pip install` or `uv pip install` in workflows.
- Pin GitHub Actions to a full commit SHA with a version comment, and set
  `permissions:` explicitly.
- Never commit API keys, tokens or real credentials, including in tests,
  docs, notebooks and examples.
- Commit no generated output: plots, `.ipynb` outputs, `dist/`, coverage
  files.

## Versioning and release

- Follow semver. Bump `version` in `pyproject.toml` in the PR that changes
  behavior. The GitHub release notes are generated from PR titles, so make
  the title describe what changed for users.
- The release process is in `RELEASE_PROCESS.md`. Pushing a `v*` tag
  publishes the release, so never push tags.

## Pull requests

- Title: `type(APP-1234): summary`, for example
  `fix(APP-3412): stop key_handlers raising TypeError`. Types: `feat`, `fix`,
  `docs`, `chore`, `refactor`, `test`. Include the Linear ticket.
- One concern per PR. Split refactors from features. Over about 800 changed
  lines, split the PR or explain why it can't be split.
- Fill in `.github/pull_request_template.md`. Under "How has this been
  tested?", say exactly what you ran.
- Someone other than the person who requested the change must review it.
- Never merge your own PR.
