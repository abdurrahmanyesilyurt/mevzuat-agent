import json

import pytest
from conftest import ROOT
from pydantic import ValidationError

from mevzuat_agent.fakes import load_fixture_articles
from mevzuat_agent.profile import CompanyProfile, HazardClass, load_profile


@pytest.mark.parametrize("name", ["metal-atolyesi.json", "yazilim-ofisi.json", "gida-fabrikasi.json"])
def test_profiles_load(name):
    profile = load_profile(ROOT / "profiles" / name)
    assert profile.employees > 0 and profile.current_practices
    assert json.loads(profile.to_prompt())["hazard_class"] == profile.hazard_class.value


def test_profile_facts_match_the_spec():
    metal = load_profile(ROOT / "profiles" / "metal-atolyesi.json")
    office = load_profile(ROOT / "profiles" / "yazilim-ofisi.json")
    food = load_profile(ROOT / "profiles" / "gida-fabrikasi.json")
    assert (metal.employees, metal.hazard_class, len(metal.shifts)) == (60, HazardClass.COK_TEHLIKELI, 2)
    assert (office.employees, office.hazard_class) == (25, HazardClass.AZ_TEHLIKELI)
    assert office.remote_employees > 0 and office.personal_data.transfers_abroad
    assert (food.employees, food.hazard_class) == (120, HazardClass.TEHLIKELI)
    assert any("atıksu" in w for w in food.waste) and any("ambalaj" in w for w in food.waste)


def _base(**changes):
    data = json.loads((ROOT / "profiles" / "metal-atolyesi.json").read_text(encoding="utf-8"))
    data.update(changes)
    return data


@pytest.mark.parametrize(
    "changes",
    [
        {"hazard_class": "orta tehlikeli"},
        {"shifts": ["8-16"]},
        {"employees": 0},
        {"remote_employees": 100},
        {"current_practices": []},
        {"unknown_field": 1},
        {"personal_data": {"processes": False, "kinds": ["bordro"]}},
        {"personal_data": {"processes": True, "kinds": []}},
    ],
)
def test_invalid_profiles_are_rejected(changes):
    with pytest.raises(ValidationError):
        CompanyProfile.model_validate(_base(**changes))


def test_expected_obligations_are_real_articles():
    """Every key in eval/expected.json is an article that mevzuat-rag serves (the fixtures are copies)."""
    expected = json.loads((ROOT / "eval" / "expected.json").read_text(encoding="utf-8"))
    known = {a["key"] for a in load_fixture_articles()}
    for name, entry in expected["profiles"].items():
        assert (ROOT / "profiles" / name).exists()
        keys = [o["key"] for o in entry["obligations"]]
        assert len(keys) == len(set(keys))
        assert set(keys) <= known, set(keys) - known
        assert all(o["why"] for o in entry["obligations"])
