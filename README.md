# flwrCrate

[![PyPI](https://img.shields.io/pypi/v/flwrcrate)](https://pypi.org/project/flwrcrate/)
[![Python versions](https://img.shields.io/pypi/pyversions/flwrcrate)](https://pypi.org/project/flwrcrate/)
[![tests](https://github.com/eScienceLab/flwrCrate/actions/workflows/tests.yml/badge.svg)](https://github.com/eScienceLab/flwrCrate/actions/workflows/tests.yml)
[![real-app e2e](https://github.com/eScienceLab/flwrCrate/actions/workflows/realapps.yml/badge.svg)](https://github.com/eScienceLab/flwrCrate/actions/workflows/realapps.yml)

Capture a [Flower](https://flower.ai/) federated learning run and emit an
[RO-Crate](https://www.researchobject.org/ro-crate/) describing it — a
machine-readable, FAIR provenance record of *who* ran *what*, with *which
software, configuration, and data flow*, and *what came out*.

The run is modelled as a [Process Run
Crate](https://www.researchobject.org/workflow-run-crate/profiles/process_run_crate/)-style
`CreateAction`, following the [Federated Learning RO-Crate
profile](https://esciencelab.org.uk/federated-learning-ro-crate-profile/federated-learning-profile.html):

- **instrument** — the software that did the work: Flower, the ML framework(s)
  (with declared *and* installed versions), and the aggregation strategy
  (FedAvg, FedProx, …) with its hyperparameters
- **object** — the run configuration as `PropertyValue` inputs
- **result** — the final aggregated model and a per-round metrics / federation
  log file
- **agent / author / license** — provenance: a `Person` entity (ORCID used as
  its `@id` when provided), a root license, and the agent on the action

Final performance metrics are attached to the output model as schema.org
`PropertyValue`s, optionally with semantic identifiers via a user-declared
metric→URI mapping.

## Requirements

> **⚠️ flwrCrate supports Flower's message-based ServerApp API only**
> (Flower **≥ 1.29**: `flwr.serverapp`, `@app.main()`, and
> `strategy.start(...)` returning a `Result`).
>
> Apps written against the classic API (`server_fn`,
> `ServerAppComponents`, `flwr.server.strategy`) are **not supported**.

Check an app's compatibility in seconds:

```bash
grep -rn "flwr.serverapp\|strategy.start\|server_fn\|ServerAppComponents" <app>/<pkg>/server_app.py
```

- `flwr.serverapp` **and** `strategy.start` → ✅ compatible
- `server_fn` or `ServerAppComponents` → ❌ classic API, not supported (yet)

Other requirements: Python ≥ 3.11, `rocrate ≥ 0.15`, and optionally
`roc-validator ≥ 0.14` to validate each crate (see [Validation](#validation)).

## Install

Add `flwrcrate` to the `dependencies` of your Flower app's `pyproject.toml`:

```toml
[project]
name = "my-flower-app"
version = "1.0.0"
dependencies = [
    "flwr[simulation]>=1.29.0",
    # ... your other dependencies ...
    "flwrcrate>=0.4.0",
]
```

Then (re)install your app so the dependency is picked up:

```bash
pip install -e .
```

Declaring it as a dependency guarantees flwrcrate lands in the same
environment as your app, and it is reinstalled automatically whenever you
set the project up in a new environment or on another machine.

To also check each crate with
[rocrate-validator](https://github.com/crs4/rocrate-validator) after the run,
depend on `"flwrcrate[validate]>=0.5.0"` instead (see [Validation](#validation)).

For a quick experiment in a scratch environment you can install it
directly instead:

```bash
pip install flwrcrate
```

If you go this route, make sure you install it into the **same environment
that runs your Flower app** (the one `flwr run` uses).

To work from source:

```bash
git clone https://github.com/eScienceLab/flwrCrate.git
pip install -e flwrCrate
```

## Usage

Integration is three touchpoints in your `server_app.py`: a context manager,
one `wrap_evaluate(...)`, and one `record_result(...)`.

### Before — a stock `flwr new` PyTorch app

```python
@app.main()
def main(grid: Grid, context: Context) -> None:
    ...
    strategy = FedAvg(fraction_evaluate=fraction_evaluate)

    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"lr": lr}),
        num_rounds=num_rounds,
        evaluate_fn=global_evaluate,
    )

    if context.run_config["save-model"]:
        torch.save(result.arrays.to_torch_state_dict(), "final_model.pt")
```

### After — with flwrCrate

```python
from flwrcrate import FLCrateTracker

@app.main()
def main(grid: Grid, context: Context) -> None:
    ...
    strategy = FedAvg(fraction_evaluate=fraction_evaluate)

    with FLCrateTracker(
        context, strategy,
        output_dir="/absolute/path/to/your-app/flwrcrate-ro-crate",  # absolute!
        pyproject_path="/absolute/path/to/your-app/pyproject.toml",  # absolute!
        app_name="My federated run",
        author={"name": "Your Name", "orcid": "https://orcid.org/0000-0000-0000-0000"},
        license="http://spdx.org/licenses/MIT",
    ) as tracker:
        result = strategy.start(
            grid=grid,
            initial_arrays=arrays,
            train_config=ConfigRecord({"lr": lr}),
            num_rounds=num_rounds,
            evaluate_fn=tracker.wrap_evaluate(global_evaluate),  # or None
        )
        torch.save(result.arrays.to_torch_state_dict(), "final_model.pt")
        tracker.record_result(result, model_path="final_model.pt")
    # On clean exit, <output_dir> is the RO-Crate
```

That is the whole integration. On exit — **including on failure** — the crate
is built; a failed run is recorded with `FailedActionStatus` and the error
message, so partial runs are still documented.

### Apps without a server-side evaluate function

If your app passes no `evaluate_fn` to `strategy.start(...)` (common for
client-side-only evaluation), skip `wrap_evaluate` entirely. Per-round metrics
are then read from the `Result` object's client-side aggregates
(`train_metrics_clientapp` / `evaluate_metrics_clientapp`) by
`record_result(...)`:

```python
    with FLCrateTracker(context, strategy, ...) as tracker:
        result = strategy.start(grid=grid, initial_arrays=arrays,
                                train_config=..., num_rounds=...)
        tracker.record_result(result)   # don't forget this line!
```

> **Don't forget `record_result(result)`.** Without it the crate is still
> written, but it will contain **no performance metrics, no end time, and no
> model** — only the static capture from the start of the run.

### Why absolute paths?

`flwr run` installs your app to `~/.flwr/apps/<hash>/` and executes the
ServerApp from there (in simulation, inside a Ray worker that does not inherit
your shell environment). Relative paths therefore resolve against the
installed copy, not your project: a relative `output_dir` "loses" the crate in
`~/.flwr/apps/...`, and a relative `pyproject_path` fails to find your
config — silently dropping the framework/dependency capture. Always pass both
as absolute paths.

## Configuration

### `FLCrateTracker(...)` parameters

| Parameter | Required | Description |
|---|---|---|
| `context` | yes | The Flower `Context` (gives access to `run_config`) |
| `strategy` | yes | Your strategy instance (FedAvg, FedProx, …) — class, module, and hyperparameters are captured |
| `output_dir` | recommended | Where to write outputs. **Use an absolute path.** Default: `./flwrcrate-ro-crate` |
| `pyproject_path` | recommended | Path to your app's `pyproject.toml`. **Use an absolute path.** Default: `"pyproject.toml"` |
| `app_name` | no | Human-readable name for the crate's root dataset |
| `author` | no | `"Name"` or `{"name": ..., "orcid": ..., "affiliation": ...}` — becomes a `Person` entity (ORCID as `@id`) |
| `license` | no | License for the crate root, e.g. an SPDX URL `"http://spdx.org/licenses/MIT"` |
| `agent` | no | Who executed the run, same format as `author`. Defaults to the author |
| `validation` | no | `"required"` (default) checks the crate after it is written, if the `validate` extra is installed; `"recommended"` also lists suggestions; `None` turns it off. See [Validation](#validation) |

### Semantic metric identifiers

Metric names are taken verbatim from your `MetricRecord`s, so any analysis
(classification, regression, anomaly detection, …) works without hardcoded
names. To attach semantic identifiers, declare a mapping in **your app's**
`pyproject.toml`:

```toml
[tool.flwrcrate.metric-uris]
accuracy = "https://schema.org/Accuracy"
rmse     = "http://www.wikidata.org/entity/Q1374913"
```

Mapped metrics get a `propertyID`; unmapped metrics still emit a plain
`PropertyValue` and log a warning.

## Output

The output folder is the RO-Crate itself:

```
<output_dir>/                  # default: ./flwrcrate-ro-crate
├── ro-crate-metadata.json
├── metrics_log.json           # per-round metrics + federation details
└── final_model.pt             # if a model_path was given
```

During the run, flwrCrate also keeps `captured_metadata.json` there, a record of
everything captured so far. It is deleted once the crate is written, and kept if
writing the crate fails. If the folder contains files flwrCrate didn't write, it
logs a warning: they aren't described in the crate, but would travel with it if
the folder is shared. Hidden files such as `.env` count too; only clutter the
operating system adds, such as `.DS_Store`, is ignored.

### What's inside `ro-crate-metadata.json`

The crate's `@graph` contains, linked together:

| Entity | Type | Content |
|---|---|---|
| `./` | `Dataset` | Root: name, author, license, `conformsTo` the FL profile, `mentions` the run |
| `#fl-run` | `CreateAction` | The run: `agent`, `startTime`/`endTime`, `actionStatus`, instrument/object/result |
| `#flower` | `SoftwareApplication` | Flower with its installed version |
| `#framework-*` | `SoftwareApplication` | Every declared dependency (minus an infrastructure deny-list): `softwareRequirements` = the declared version spec, `version` = the actually-installed version |
| `#fl-strategy` | `SoftwareApplication` | The aggregation strategy with its hyperparameters as `PropertyValue`s |
| `#param-*` | `PropertyValue` | Run configuration inputs (the action's `object`) |
| `#metric-*` | `PropertyValue` | Final-round metrics, attached to the output model (with `propertyID` when mapped) |
| `final_model.pt`, `metrics_log.json` | `File` | The run's outputs (the action's `result`) |

Per-round metric history and federation details (participant counts,
federation options) live in `metrics_log.json`, which the crate references as
a run output — keeping the metadata file lean while preserving the full time
series.

### Validation

With the `validate` extra installed (`flwrcrate[validate]`), flwrCrate checks
each crate right after writing it, using
[`rocrate-validator`](https://github.com/crs4/rocrate-validator) at the
REQUIRED level, against the `ro-crate-1.2` and `process-run-crate-0.6`
profiles. Problems are logged as warnings, with a hint where your settings can
fix them, such as a missing `license`. Validation never stops a run: the crate
has already been written.

Pass `validation="recommended"` to also see the profiles' suggestions while
developing (many are about how flwrCrate itself writes the crate), or
`validation=None` to skip validation.

The validator needs a few files from the web, such as the RO-Crate JSON-LD
context, and caches them. flwrCrate lets it go online when it can, and
otherwise validates from that cache. On a machine without internet access,
fill the cache once while it is online:

```bash
rocrate-validator cache warm -p ro-crate-1.2 -p process-run-crate-0.6
```

Crates declare and validate against **RO-Crate 1.2**: flwrCrate sets the
version explicitly, so the output does not depend on which `ro-crate-py` is
installed. Process Run Crate 0.6 also inherits the RO-Crate 1.3 checks, which
a 1.2 crate can't meet, so its inherited checks are not reported; the RO-Crate
1.2 check covers the base rules. The validator's opt-in extra checks are
enabled too; they flag likely mistakes, such as a plain string where a link to
another entity was meant. The test suite and the end-to-end workflow run the
same checks on generated crates.

## Tested with

| App | Strategy | Stack | Notes |
|---|---|---|---|
| `@flwrlabs/quickstart-pytorch` | FedAvg | PyTorch, TorchVision | server- and client-side metrics |
| `@flwrlabs/quickstart-sklearn` | FedAvg | scikit-learn | no server-side evaluate fn |
| `@chongshenng/fed-engines` | FedProx | PyTorch, HF datasets | anomaly-detection metrics (balanced accuracy, per-class recall), client-side only |

👉 **See a real generated crate before you run anything:**
[`examples/quickstart-pytorch/`](examples/quickstart-pytorch/) contains the
integrated `server_app.py` and the
[`ro-crate-metadata.json`](examples/quickstart-pytorch/ro-crate-metadata.json)
it produced.

## Known limitations / roadmap

- **Classic API not supported.** Apps on `server_fn`/`ServerAppComponents`
  (still common in published Flower apps) need porting to the message API
  first. Supporting the classic API is an open design question.
- **Participant count under recent Flower.** `num-supernodes` moved from the
  app's `pyproject.toml` to `~/.flwr/config.toml` (the SuperLink connection
  config), so participant-count capture from pyproject returns only
  run-config-derived hints. Reading the active Flower config is a planned
  enhancement.
- **Dataset identifiers, ethics/governance lineage** are not reachable from
  Flower and must be supplied by the user (e.g. via config) — relevant for
  regulated domains.
- **Per-client metadata is out of scope by design.** Flower exposes only
  per-round aggregates, which aligns with FL's privacy premise.

## Changelog

- **0.4.0** — renamed to **flwrCrate** (dist/import `flwrcrate`); config key
  is now `[tool.flwrcrate.metric-uris]` (the legacy `[tool.fedacrate.*]` key
  is still read).
- **0.3.0** — run discoverable from the crate root (`mentions`); aggregation
  strategy emitted as a `SoftwareApplication` with hyperparameters; per-round
  metrics + federation details in `metrics_log.json`; all declared
  dependencies captured (deny-list instead of allow-list);
  author/license/agent provenance scaffolding.
- **0.2.0** — initial working version.

## Development

```bash
pip install -e ".[dev]"                      # installs pytest + pytest-cov and roc-validator
rocrate-validator cache warm -p ro-crate-1.2 -p process-run-crate-0.6   # once, for the validation tests
pytest                                        # run the full unit + integration suite
pytest --cov=flwrcrate --cov-report=term-missing   # with a coverage report
```

Testing has two tiers:

- **`tests` workflow (every push)** — fast **unit** tests + **integration**
  tests that drive the whole `FLCrateTracker` lifecycle, plus **real-data tests**
  that feed the *actual* captured output of the Tested-with apps
  (`tests/fixtures/<app>/`) through the crate builder. None of these need
  Flower, Ray, or an ML framework installed, so they run in seconds on Python
  3.11–3.14 and enforce ≥85% coverage (currently ~92%).
- **`real-app e2e` workflow (nightly + on demand)** — actually fetches a real
  Flower Hub app with `flwr new`, runs the federation end to end, and validates
  the produced crate (`.github/workflows/realapps.yml`). This is the only tier
  that exercises live capture from a running Flower simulation; it's heavier and
  network-dependent, hence separate from the per-push suite.

## License

[MIT](LICENSE)

## Acknowledgements

Developed within the ELIXIR **Fed-A-Crate** project (WP6) toward milestone
M6.7, building on the [Federated Learning RO-Crate
profile](https://esciencelab.org.uk/federated-learning-ro-crate-profile/federated-learning-profile.html)
by the [eScienceLab](https://esciencelab.org.uk/) (The University of
Manchester).
