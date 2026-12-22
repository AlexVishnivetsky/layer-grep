from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from detect_secrets import SecretsCollection
from detect_secrets.settings import default_settings

# A real secret found anywhere in a file drops the WHOLE file from the index (not just the
# matched line/chunk) - deliberately conservative: the matched string could otherwise still
# end up embedded as a vector (if it sits in a chunk) or stored verbatim in json_entries,
# and a near-miss redaction (just the matched span) risks leaving an adjacent fragment of
# the same secret behind. Reindexed automatically once the secret is gone - see indexer.py.

# Not a credential - a bare public IP address in a comment/test fixture/config would
# otherwise drop a whole file from the index for containing something as mundane as
# "8.8.8.8".
#
# Base64HighEntropyString/HexHighEntropyString are disabled too - measured on a real
# ~8500-file production codebase, these two accounted for 190 of 200 flagged files and
# EVERY one was a false positive (alembic migration revision hashes, base64-ish constant
# names, vendored JS libs/data-URIs) - on source code specifically, a high-entropy string
# is far more often a hash/id/encoded-constant than a secret, unlike in a plain-text
# config or .env file. Every other plugin in detect-secrets' default set is left as
# configured and already covers provider-prefixed secrets (AWS/GitHub/Slack/Stripe/JWT/
# private keys/etc.) and KeywordDetector covers generic `password = "..."` assignments -
# the whole point of reaching for this library over hand-rolled regex is trusting that
# part of its calibrated, maintained ruleset.
_DISABLED_PLUGINS = ("IPPublicDetector", "Base64HighEntropyString", "HexHighEntropyString")

# Bumped whenever the detection ruleset changes meaningfully (a plugin added/removed/
# reconfigured) - forces one full reindex via db_schema.py's existing version-migration
# mechanism (same mechanism as CHUNKER_VERSION), so a secret already sitting in an
# already-indexed project gets caught retroactively instead of only on its next content
# change. v2: disabled the two entropy plugins above.
SECRETS_VERSION = 2


@contextmanager
def secret_scan_session() -> Iterator[None]:
    """Scopes detect-secrets' plugin configuration for one indexing run. Loading/configuring
    plugins is the expensive part relative to a single scan_file call (measured ~35ms/file
    with plugins already loaded vs. reloading them per file) - callers should enter this
    once per indexer.py run and call detected_secret_type() for every file inside it, not
    open a session per file."""
    with default_settings() as settings:
        settings.disable_plugins(*_DISABLED_PLUGINS)
        yield


def detected_secret_type(path: Path) -> str | None:
    """None if no secret-shaped content was found - otherwise the first match's
    human-readable detect-secrets plugin name (e.g. "AWS Access Key"), for logging/stats.
    Must be called from inside secret_scan_session() - relies on detect-secrets' ambient
    global Settings (configured by that context manager) rather than taking one explicitly,
    matching the library's own documented usage pattern.

    Scans the file's actual on-disk content, not already-extracted Chunk text - a secret can
    sit in a region chunk_file would never carve out as its own node (a bare module-level
    string literal with no assignment target chunk_file tracks, a comment)."""
    secrets = SecretsCollection()
    secrets.scan_file(str(path))
    for results in secrets.data.values():
        for secret in results:
            return secret.type
    return None
