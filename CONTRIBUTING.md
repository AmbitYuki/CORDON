# Contributing to CORDON

The goal of a change is to make a result easier to reproduce, inspect or falsify. Start from the [documentation index](docs/README.md) and locate the smallest unit that determines the observed behavior.

## Set up a development environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[all,docs]"
python -m pytest -q
```

On Windows use `.venv\Scripts\Activate.ps1`. CPU tests build small temporary models and require no Hub login. An installation with `.[test]` runs the numerical, scheduling, simulation and reporting checks while skipping tests that require optional model packages.

## Prepare a change

- **Numerical behavior.** Include a deterministic failing example, units, the tolerance used, and any effect on fallback or feasibility flags. For geometry, check both the planner input and the independent filter input.
- **Models.** Keep checkpoint acquisition explicit. Add a parser or decoding test for new fields and describe the response when a payload is invalid. Omit weights, credentials, local machine paths and private prompts.
- **Experiments.** Keep comparison seeds paired and document changes to denominators. Use a fresh output directory when the configuration changes. Record the run profile, exact command, checkpoint revision, and hardware for timing claims.
- **Results.** Preserve the distinction between manuscript summaries, newly measured quantities, and illustrative examples. Regenerate derived tables and figures from the corresponding inputs. A change to a transcribed value should identify the manuscript table, row, column and original units.
- **Documentation.** Write in English. Use repository-relative links, descriptive image alternatives and working commands. Describe the assumption behind each reconstruction choice.

## Check the artifact

```bash
python -m ruff format --check cordon scripts tests reproduce.py
python -m ruff check cordon scripts tests reproduce.py
python -m pytest -q
python scripts/verify_docs.py
python scripts/verify_bundle.py
python scripts/verify_artifacts.py
python reproduce.py --profile paper --dry-run
```

For changes affecting the publication output, run `python reproduce.py --reported` and inspect `runs/reported/index.html`. For changes to the control or training path, start with `python reproduce.py --profile smoke --out runs/review`. A successful short run establishes that the interfaces work. It cannot establish that one method outperforms another.

## Report a problem

Include the command, OS and Python version, relevant dependency versions, configuration, seed, and the smallest record that demonstrates the issue. For failed jobs, provide a sanitized traceback. For replay divergence, include the first differing tick and vehicle ID. For a numerical comparison, specify which quantity you expected, the value you obtained, and how the expectation was derived.
