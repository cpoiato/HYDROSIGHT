"""The approved research pin is independent and fails closed until available."""
import pytest

from hydrosight.eda import notebook_checkout as checkout


def test_data_snapshot_frozen_and_modeling_pin_separate(monkeypatch):
    assert checkout.NOTEBOOK_REVISIONS[14] == checkout.NOTEBOOK_REVISIONS[13] == checkout.V3
    for notebook in range(1, 14):
        assert checkout.modeling_revision(notebook) == "40628c0c36dddd133bd45b6ea0c5fda54c16ab76"
    monkeypatch.setitem(checkout.NOTEBOOK_MODELING_REVISIONS, 14, None)
    with pytest.raises(RuntimeError, match="not approved"):
        checkout.modeling_revision(14)
    monkeypatch.setitem(checkout.NOTEBOOK_MODELING_REVISIONS, 14, "main")
    with pytest.raises(ValueError, match="full modeling commit SHA"):
        checkout.modeling_revision(14)
    monkeypatch.setitem(checkout.NOTEBOOK_MODELING_REVISIONS, 14, "a" * 40)
    assert checkout.modeling_revision(14) == "a" * 40
    assert checkout.modeling_revision(13) == checkout.MODELING_REVISION
    monkeypatch.setitem(checkout.NOTEBOOK_REVISIONS, 15, checkout.V3)
    with pytest.raises(RuntimeError, match="not approved"):
        checkout.modeling_revision(15)
