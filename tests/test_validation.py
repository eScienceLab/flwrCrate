"""
Checks that the crates flwrCrate writes are valid RO-Crate 1.2 and satisfy the
Process Run Crate profile, and that FLCrateTracker checks each crate it writes.
Validation runs offline and reads only rocrate-validator's cache, so fill it
once before running the tests:
rocrate-validator cache warm -p ro-crate-1.2 -p process-run-crate-0.6
"""

import logging
import sys

import pytest
from rocrate_validator import errors

from flwrcrate import FLCrateTracker, validation
from flwrcrate.crate_builder import build_crate
from flwrcrate.validation import report, validate
from tests.test_crate_builder import _minimal_capture

AUTHOR = {"name": "john", "orcid": "https://orcid.org/0000-0000-0000-0001"}
LICENSE = "http://spdx.org/licenses/MIT"


def test_crate_is_valid_ro_crate_1_2(tmp_path):
    crate_dir = build_crate(_minimal_capture(), crate_dir=tmp_path / "ro-crate",
                            author=AUTHOR, license=LICENSE)
    result = validate(crate_dir, "ro-crate-1.2")
    assert result.passed(), report(result)
    assert not result.extra_checks, report(result)


def test_crate_satisfies_process_run_crate(tmp_path):
    crate_dir = build_crate(_minimal_capture(), crate_dir=tmp_path / "ro-crate",
                            author=AUTHOR, license=LICENSE)
    # Process Run Crate 0.6 also inherits the RO-Crate 1.3 checks, which a 1.2
    # crate can't meet. The test above already covers the base RO-Crate rules,
    # so only report the profile's own checks.
    result = validate(crate_dir, "process-run-crate-0.6",
                      disable_inherited_profiles_issue_reporting=True)
    assert result.passed(), report(result)
    assert not result.extra_checks, report(result)


def test_missing_license_is_reported(tmp_path):
    crate_dir = build_crate(_minimal_capture(), crate_dir=tmp_path / "ro-crate",
                            author=AUTHOR)
    result = validate(crate_dir, "ro-crate-1.2")
    assert not result.passed()
    assert any(i.violatingProperty == "http://schema.org/license"
               for i in result.get_issues()), report(result)
    assert "ro-crate-1.2_13.3" in report(result)


# --- Checking a crate after a run --------------------------------------------

@pytest.fixture
def offline(monkeypatch):
    """Keep check_crate off the network: it then reads the validator's cache."""
    monkeypatch.setattr(validation, "_online", lambda: False)


def test_check_crate_logs_a_valid_crate(tmp_path, caplog, offline):
    crate_dir = build_crate(_minimal_capture(), crate_dir=tmp_path / "ro-crate",
                            author=AUTHOR, license=LICENSE)
    with caplog.at_level(logging.INFO, logger="flwrcrate"):
        validation.check_crate(crate_dir)
    assert "found no problems" in caplog.text


def test_check_crate_says_how_to_fix_a_missing_license(tmp_path, caplog, offline):
    crate_dir = build_crate(_minimal_capture(), crate_dir=tmp_path / "ro-crate",
                            author=AUTHOR)
    caplog.clear()  # build_crate already warned about the licence
    validation.check_crate(crate_dir)
    assert "ro-crate-1.2_13.3" in caplog.text
    assert "To fix: Pass license=" in caplog.text


def test_recommended_level_also_lists_suggestions(tmp_path, caplog, offline):
    crate_dir = build_crate(_minimal_capture(), crate_dir=tmp_path / "ro-crate",
                            author=AUTHOR, license=LICENSE)
    validation.check_crate(crate_dir, "recommended")
    assert "ro-crate-1.2_80.2" in caplog.text  # the author has no affiliation


def test_check_crate_falls_back_to_the_cache(tmp_path, caplog, monkeypatch):
    """Online first; if validation can't finish online, validate from the cache."""
    real_validate = validation.validate
    tried = []

    def network_drops(crate_dir, profile, level="required", offline=True, **settings):
        tried.append(offline)
        if not offline:
            raise errors.ValidationExecutionError("the network went away")
        return real_validate(crate_dir, profile, level, offline=offline, **settings)

    monkeypatch.setattr(validation, "_online", lambda: True)
    monkeypatch.setattr(validation, "validate", network_drops)
    crate_dir = build_crate(_minimal_capture(), crate_dir=tmp_path / "ro-crate",
                            author=AUTHOR, license=LICENSE)
    with caplog.at_level(logging.INFO, logger="flwrcrate"):
        validation.check_crate(crate_dir)
    assert tried[0] is False and tried[-1] is True
    assert "found no problems" in caplog.text


def test_empty_cache_offline_is_not_reported_as_invalid(tmp_path, caplog, monkeypatch, offline):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "empty-cache"))
    crate_dir = build_crate(_minimal_capture(), crate_dir=tmp_path / "ro-crate",
                            author=AUTHOR, license=LICENSE)
    validation.check_crate(crate_dir)
    assert "Could not validate" in caplog.text
    assert validation.CACHE_WARM_COMMAND in caplog.text
    assert "problem(s)" not in caplog.text


def test_tracker_checks_the_crate_it_writes(
    tmp_path, fake_context, fake_strategy, app_pyproject, monkeypatch
):
    checked = []
    monkeypatch.setattr(validation, "check_crate",
                        lambda crate_dir, level: checked.append((crate_dir, level)))
    out = tmp_path / "out"
    with FLCrateTracker(fake_context, fake_strategy, output_dir=str(out),
                        pyproject_path=str(app_pyproject)):
        pass
    with FLCrateTracker(fake_context, fake_strategy, output_dir=str(tmp_path / "off"),
                        pyproject_path=str(app_pyproject), validation=None):
        pass
    assert checked == [(out, "required")]


def test_validation_problems_never_break_a_run(
    tmp_path, fake_context, fake_strategy, app_pyproject, monkeypatch, caplog
):
    def crashes(crate_dir, level):
        raise RuntimeError("validator crashed")

    monkeypatch.setattr(validation, "check_crate", crashes)
    out = tmp_path / "out"
    with FLCrateTracker(fake_context, fake_strategy, output_dir=str(out),
                        pyproject_path=str(app_pyproject)):
        pass
    assert (out / "ro-crate-metadata.json").exists()
    assert "validator crashed" in caplog.text


def test_without_the_validate_extra_nothing_changes(
    tmp_path, fake_context, fake_strategy, app_pyproject, monkeypatch, caplog
):
    monkeypatch.setitem(sys.modules, "flwrcrate.validation", None)  # makes the import fail
    out = tmp_path / "out"
    with caplog.at_level(logging.INFO, logger="flwrcrate"):
        with FLCrateTracker(fake_context, fake_strategy, output_dir=str(out),
                            pyproject_path=str(app_pyproject)):
            pass
    assert (out / "ro-crate-metadata.json").exists()
    assert "flwrcrate[validate]" in caplog.text


def test_unknown_validation_level_is_rejected(tmp_path, fake_context, fake_strategy):
    with pytest.raises(ValueError, match="validation must be"):
        FLCrateTracker(fake_context, fake_strategy, output_dir=str(tmp_path / "out"),
                       validation="strict")
