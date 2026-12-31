"""Explicit Docker CI test. No private inputs or published artifacts."""
from hashlib import md5, sha256

import catboost  # Required here even though lightweight unit tests may skip it.
from scripts import check_candidate_integration as integration
from test_operational_catboost import artifact


def test_native_exchange(artifact, monkeypatch):
    """Substitute only the test input pins inside this isolated pytest process."""
    raw = artifact.read_bytes()
    assert sha256(raw).hexdigest() != integration.CBM_DIGEST
    monkeypatch.setattr(integration, "CBM_DIGEST", sha256(raw).hexdigest())
    monkeypatch.setattr(integration, "CBM_MD5", md5(raw, usedforsecurity=False).hexdigest())
    integration.main(artifact)
