"""Explicit Docker CI test. No private inputs or published artifacts."""
from hashlib import md5, sha256

import catboost  # Required here even though lightweight unit tests may skip it.
from scripts import check_candidate_integration as integration
from test_operational_catboost import artifact
from test_manual_registry import native_bundle, panel, exercise_registry


def test_native_exchange(artifact, native_bundle, panel, monkeypatch):
    """Substitute only the test input pins inside this isolated pytest process."""
    raw = artifact.read_bytes()
    assert sha256(raw).hexdigest() != integration.CBM_DIGEST
    monkeypatch.setattr(integration, "CBM_DIGEST", sha256(raw).hexdigest())
    monkeypatch.setattr(integration, "CBM_MD5", md5(raw, usedforsecurity=False).hexdigest())
    integration.main(artifact, after_native_registry=lambda uri, root:
                     exercise_registry(uri, native_bundle, panel, root, monkeypatch))
