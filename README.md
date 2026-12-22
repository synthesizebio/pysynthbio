# <img src="https://assets.synthesize.bio/logomark.png" style="width: 30px; height: 30px;" alt="Logomark">&nbsp;pysynthbio

`pysynthbio` is a Python package that provides a convenient interface to the [Synthesize Bio](https://www.synthesize.bio/) API, allowing users to generate realistic gene expression data based on specified biological conditions. This package enables researchers to easily access AI-generated transcriptomic data for various modalities including bulk RNA-seq and single-cell RNA-seq.

If you'd prefer 1-click dataset generation and analysis, try our [web platform](https://app.synthesize.bio/datasets/).

## Prerequisites

Create a [Synthesize Bio](https://app.synthesize.bio/) account and generate an [API Key](https://app.synthesize.bio/account/api-keys).

VERDICT models and trials need an approved VERDICT account and a separate [VERDICT API key](https://verdict.synthesize.bio/app/api-keys).

## Installation

```
pip install pysynthbio
```

Optional extras:

```
pip install "pysynthbio[verdict]"      # notebook displays and charts for VERDICT trial results
pip install "pysynthbio[self_hosted]"  # self-hosted model containers (Apache Arrow)
```

## Quickstart

```python
import pysynthbio

# Set your API token (or use environment variable SYNTHESIZE_API_KEY)
pysynthbio.set_synthesize_token(use_keyring=True)

# Get an example query for the bulk RNA-seq baseline model
query = pysynthbio.get_example_query(model_id="gem-1-bulk")["example_query"]

# Generate synthetic expression data
result = pysynthbio.predict_query(query, model_id="gem-1-bulk")

# Access the results
metadata = result["metadata"]
expression = result["expression"]
```

### VERDICT trials

```python
from pysynthbio import VerdictClient, load_trial

client = VerdictClient()  # reads VERDICT_API_KEY
trial_input = load_trial("my_trial.json")
result = client.run_trial(trial_input, idempotency_key="my-trial-v1")
result.efficacy.table
```

## Documentation

The canonical pysynthbio docs live at [docs.synthesize.bio/pysynthbio](https://docs.synthesize.bio/pysynthbio).

- [Get started](https://docs.synthesize.bio/pysynthbio/getting-started)
- [Installation](https://docs.synthesize.bio/pysynthbio/installation)
- [Models](https://docs.synthesize.bio/pysynthbio/models/baseline), including [hosted GEM-2](https://docs.synthesize.bio/pysynthbio/models/gem-2)
- [VERDICT client](https://docs.synthesize.bio/pysynthbio/verdict/client): models, trials and Trial Import
- [Trial designs](https://docs.synthesize.bio/pysynthbio/verdict/trial-design): build, review and vary trials in Python
- [Trial results](https://docs.synthesize.bio/pysynthbio/verdict/trial-results): tables, charts and saved reports
- [Self-hosted models](https://docs.synthesize.bio/pysynthbio/self-hosted)

The legacy GitHub Pages site at `synthesizebio.github.io/pysynthbio` redirects to the new URLs and is no longer updated. The MDX source for the customer-facing docs lives in [`docs-external/`](./docs-external) and is aggregated into [`docs-external`](https://github.com/synthesizebio/docs-external) by the Mintlify multirepo workflow.

## Questions? Suggestions? Support?

Email us at [support@synthesize.bio](mailto:support@synthesize.bio). We'd love to hear from you!
