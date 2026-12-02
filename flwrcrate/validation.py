"""Validate RO-Crates with rocrate-validator.

Used by FLCrateTracker to check each crate after a run (when the `validate`
extra is installed), and shared by the test suite and the end-to-end check.
"""

import logging
import urllib.request
from io import StringIO

from rocrate_validator import errors, models, services
from rocrate_validator.utils.io_helpers.output.console import Console
from rocrate_validator.utils.io_helpers.output.text import TextOutputFormatter

logger = logging.getLogger("flwrcrate")

LEVELS = {
    "required": models.Severity.REQUIRED,
    "recommended": models.Severity.RECOMMENDED,
}

# The profiles a crate is checked against, with their extra settings. Process
# Run Crate 0.6 also inherits the RO-Crate 1.3 checks, which a 1.2 crate can't
# meet; the RO-Crate 1.2 profile already covers the base rules, so only the
# Process Run Crate profile's own checks are reported.
PROFILES = {
    "ro-crate-1.2": {},
    "process-run-crate-0.6": {"disable_inherited_profiles_issue_reporting": True},
}

# How to fix the problems that come from FLCrateTracker's settings, by check.
_NOT_INSTALLED = ("flwrCrate couldn't find this package where the ServerApp runs, "
                  "so it couldn't record its version: install it there.")
HINTS = {
    "ro-crate-1.2_13.3": 'Pass license=... to FLCrateTracker, e.g. license="http://spdx.org/licenses/MIT".',
    "ro-crate-1.2_32.3": _NOT_INSTALLED,
    "process-run-crate-0.6_4.1": _NOT_INSTALLED,
    "process-run-crate-0.6_8.6": "Pass author=... (or agent=...) to FLCrateTracker.",
    "ro-crate-1.2_80.1": 'Give the author a name, e.g. author={"name": "Your Name", ...}.',
    "ro-crate-1.2_80.2": 'Add the author\'s affiliation, e.g. author={..., "affiliation": "Your University"}.',
    "ro-crate-1.2_91.0": 'Use the author\'s ORCID, e.g. author={..., "orcid": "https://orcid.org/0000-0000-0000-0000"}.',
}

# The command that fills the validator's cache, so it can validate offline.
CACHE_WARM_COMMAND = "rocrate-validator cache warm " + " ".join(f"-p {p}" for p in PROFILES)

# What the validator needs first; fetched to see whether it can go online.
_CONTEXT_URL = "https://w3id.org/ro/crate/1.2/context"


def validate(crate_dir, profile, level="required", offline=True, **settings):
    """Validate a crate folder against one profile, with extra checks on.

    Offline by default: then only the validator's cache is read.
    """
    return services.validate(services.ValidationSettings(
        rocrate_uri=str(crate_dir),
        profile_identifier=profile,
        requirement_severity=LEVELS[level],
        offline=offline,
        extra_checks=True,
        **settings,
    ))


def report(result):
    """The validator's full text report, which names the entity behind each issue."""
    out = StringIO()
    console = Console(file=out, width=120)
    console.register_formatter(TextOutputFormatter())
    console.print(result)
    return out.getvalue()


def check_crate(crate_dir, level="required"):
    """Validate a crate after a run and log what to fix.

    Goes online when it can, so the validator can fetch anything missing from its
    cache; otherwise validates offline, from the cache alone.
    """
    offline = not _online()
    try:
        results = _validate_all(crate_dir, level, offline)
    except (errors.ValidationExecutionError, OSError) as e:  # e.g. the network went away
        if offline:
            raise
        logger.debug("Online validation failed (%s); validating from the cache instead", e)
        offline = True
        results = _validate_all(crate_dir, level, offline)

    problems = list(dict.fromkeys(p for result in results for p in _problems(result)))
    if offline and any("Unable to retrieve the JSON-LD context" in p for p in problems):
        logger.warning(
            "Could not validate the RO-Crate: there is no internet connection, and "
            "rocrate-validator has no cached copy of the files it needs. To validate "
            "offline, run this once while online: %s", CACHE_WARM_COMMAND
        )
        return
    if not problems:
        logger.info("rocrate-validator found no problems with the RO-Crate (%s level).", level)
        return
    logger.warning(
        "rocrate-validator found %d problem(s) with the RO-Crate in %s (%s level):\n%s\n"
        "Set the flwrcrate logger to DEBUG for the validator's full report.",
        len(problems), crate_dir, level, "\n".join(problems),
    )
    if logger.isEnabledFor(logging.DEBUG):
        for result in results:
            logger.debug("rocrate-validator report:\n%s", report(result))


def _online(timeout=5):
    """Whether the validator can fetch what it needs.

    Checked with a short timeout because the validator sets none: on a network
    that silently drops connections, it would hang for minutes.
    """
    try:
        urllib.request.urlopen(_CONTEXT_URL, timeout=timeout).close()
    except OSError:  # no network, refused, timed out, or an HTTP error
        return False
    return True


def _validate_all(crate_dir, level, offline):
    return [validate(crate_dir, profile, level, offline=offline, **settings)
            for profile, settings in PROFILES.items()]


def _problems(result):
    """One line per issue, plus a hint when the user's settings can fix it."""
    found = [(i.check.identifier, i.violatingEntity, i.message) for i in result.get_issues()]
    found += [(e.identifier, e.violating_entity, e.message) for e in result.extra_checks]
    for check, entity, message in found:
        line = f"  - {message} [{check}" + (f", on {entity}]" if entity else "]")
        if check in HINTS:
            line += f"\n    To fix: {HINTS[check]}"
        yield line
