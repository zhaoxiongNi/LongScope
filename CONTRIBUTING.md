# Contributing to LongScope

## Local checks

Start in a clean Python 3.12 virtual environment at the repository root. The test suite uses CPU tensors. Model weights and credentials are unnecessary.

```bash
python -m pip install -e ".[test,media,http,hybrid]"
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
ruff check longscope tests examples results
python -m unittest discover -s tests -v
longscope calibrate examples/development.json --budget 0.5
python examples/search.py --help
python results/verify.py
```

[Media, HTTP and retrieval](docs/USAGE.md) dependencies are optional for core CLI use. Check the test summary for skipped modules when running a partial environment.

## Changes

- Describe the behavior you changed and include a focused test. For a bug report, include the exact command, package versions and a minimal input that you can share.
- For retrieval changes, compare on the same gallery and query sources. Report temporal IoU, reranker calls and the timing boundary.
- Keep private inputs, generated traces and checkpoints out of Git. Attribute third-party assets and document their redistribution terms.
- Leave the [reference measurements](docs/RESULTS.md) intact when adding new results. Include the data split, baseline and command for each new comparison.
