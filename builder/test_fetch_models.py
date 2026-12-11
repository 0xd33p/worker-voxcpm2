import pytest

from fetch_models import SUPPORTED_MODELS, selected_models


def test_defaults_to_the_supported_model():
    assert selected_models(None) == SUPPORTED_MODELS
    assert selected_models("") == SUPPORTED_MODELS
    assert selected_models("   ") == SUPPORTED_MODELS


def test_selects_voxcpm2():
    assert selected_models("openbmb/VoxCPM2") == ["openbmb/VoxCPM2"]


def test_rejects_models_that_are_not_supported():
    with pytest.raises(ValueError, match="openbmb/VoxCPM1.5"):
        selected_models("openbmb/VoxCPM2 openbmb/VoxCPM1.5")
