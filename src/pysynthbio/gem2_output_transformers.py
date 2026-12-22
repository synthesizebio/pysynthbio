"""Format the four hosted GEM-2 operations without dropping result fields."""

import re
from typing import Callable

import pandas as pd

from pysynthbio.output_transformers import (
    _add_sample_id,
    transform_standard_model_output,
)

_OPERATIONS = {
    "baseline": "predict-expression",
    "reference-conditioning": "predict-expression-from-reference",
    "metadata": "predict-metadata",
    "predict-metadata": "predict-metadata",
    "autoencode": "autoencode",
}
_ALIAS = re.compile(
    r"^gem-2(?:-(bulk|sc))?(?:_(baseline|reference-conditioning|predict-metadata|metadata|autoencode))?(?:-ensemble)?$"
)
_MEMBER = re.compile(
    r"^gem-2-(bulk|sc)_reference-conditioning-(4w6l3p61|p3rz5xv7|x4s7hdmu)$"
)


def transform_gem2_metadata(content: dict) -> dict:
    """Format a GEM-2 ``predict-metadata`` response.

    Parameters
    ----------
    content : dict
        The API response, with one ``outputs`` row per sample.

    Returns
    -------
    dict
        ``metadata``, ``latents`` and ``classifier_probs`` DataFrames (one row
        per sample), and an empty ``expression`` DataFrame with the same rows,
        since metadata prediction makes no counts. ``metadata`` has
        ``sample_id`` as its first column.

    Raises
    ------
    KeyError
        If ``outputs`` or a row's ``predicted_metadata``, ``latents`` or
        ``classifier_probabilities`` is missing.
    """
    outputs = content["outputs"]
    return {
        "metadata": _add_sample_id(
            pd.DataFrame([row["predicted_metadata"] for row in outputs])
        ),
        "latents": pd.DataFrame([row["latents"] for row in outputs]),
        "classifier_probs": pd.DataFrame(
            [row["classifier_probabilities"] for row in outputs]
        ),
        # GEM-2 metadata prediction does not generate expression counts.
        "expression": pd.DataFrame(index=range(len(outputs))),
    }


def transform_gem2_expression(content: dict) -> dict:
    """Format a GEM-2 expression response (baseline or reference-conditioning).

    Rows with missing or null ``metadata`` or ``latents`` keep their position as
    empty records, then the standard expression transformer is applied.

    Parameters
    ----------
    content : dict
        The API response, with one ``outputs`` row per sample.

    Returns
    -------
    dict
        ``metadata``, ``expression`` and ``latents`` DataFrames, as
        :func:`transform_standard_model_output` returns.

    Raises
    ------
    KeyError
        If ``outputs`` is missing.
    ValueError
        If the response reports an error or has an unexpected structure.
    """
    # Preserve positions for absent/null metadata or optional embedding rows.
    rows = [
        {
            **row,
            "metadata": {} if row.get("metadata") is None else row["metadata"],
            "latents": {} if row.get("latents") is None else row["latents"],
        }
        for row in content["outputs"]
    ]
    return transform_standard_model_output({**content, "outputs": rows})


def transform_gem2_autoencode(content: dict) -> dict:
    """Format a GEM-2 ``autoencode`` response.

    Parameters
    ----------
    content : dict
        The API response, with one ``outputs`` row per sample.

    Returns
    -------
    dict
        The :func:`transform_gem2_expression` result plus a ``provenance``
        DataFrame of each row's ``model_release_id`` and ``vae_run_id``.

    Raises
    ------
    KeyError
        If ``outputs``, ``model_release_id`` or ``vae_run_id`` is missing.
    ValueError
        As for :func:`transform_gem2_expression`.
    """
    result = transform_gem2_expression(content)
    result["provenance"] = pd.DataFrame(
        [
            {key: row[key] for key in ("model_release_id", "vae_run_id")}
            for row in content["outputs"]
        ]
    )
    return result


def gem2_output_transformer(model_id: str, query: dict) -> Callable | None:
    """Pick the transformer for a hosted GEM-2 model, or None if it isn't one.

    Parameters
    ----------
    model_id : str
        The model slug, e.g. ``"gem-2"``, ``"gem-2-bulk_predict-metadata"`` or a
        reference-conditioning ensemble member.
    query : dict
        The query; for plain ``"gem-2"`` its ``operation`` picks the transformer.

    Returns
    -------
    callable or None
        The function that formats this model's responses, or None when the model
        is not a hosted GEM-2 model or its operation is unknown.
    """
    operation: str | None
    match = _ALIAS.fullmatch(model_id)
    if model_id == "gem-2":
        operation = query.get("operation")
    elif match and (match[1] or match[2]):
        operation = _OPERATIONS.get(match[2], "predict-expression")
    elif _MEMBER.fullmatch(model_id):
        operation = "predict-expression-from-reference"
    else:
        return None
    transformers: dict[str | None, Callable] = {
        "predict-expression": transform_gem2_expression,
        "predict-expression-from-reference": transform_gem2_expression,
        "predict-metadata": transform_gem2_metadata,
        "autoencode": transform_gem2_autoencode,
    }
    return transformers.get(operation)
