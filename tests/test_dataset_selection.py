import json
from pathlib import Path

from dataset import load_dataset, normalize_dataset_name, resolve_problems

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_IDS_PATH = ROOT / "data" / "problems_full.json"
ADDITIONS_PATH = ROOT / "data" / "problems_extended_additions.json"

NEW_IDS = [
    "euler_sum_of_powers_k6",
    "bpsw_pseudoprime",
    "selfridge_fibonacci",
    "grantham_challenge",
    "bfw_enhanced",
    "wall_sun_sun",
    "cocyclic_hadamard_188",
    "steiner_3_5_41",
    "steiner_3_6_46",
    "costas_array_order_32",
    "pte_ideal_size_11",
    "conway_99_graph",
    "renyi_parking_constant",
    "blasius_constant",
    "artin_constant",
    "gauss_kuzmin_wirsing_constant",
    "kepler_bouwkamp_closed_form",
    "golomb_dickman_closed_form",
]


def test_original_file_still_has_113_problems():
    problems = json.loads(ORIGINAL_IDS_PATH.read_text())
    assert len(problems) == 113
    assert len({p["id"] for p in problems}) == 113


def test_additions_file_has_the_18_new_problems():
    additions = json.loads(ADDITIONS_PATH.read_text())
    assert [p["id"] for p in additions] == NEW_IDS


def test_default_dataset_loads_exactly_113():
    problems = load_dataset("original")
    assert len(problems) == 113
    assert [p["id"] for p in problems] == [p["id"] for p in json.loads(ORIGINAL_IDS_PATH.read_text())]


def test_extended_dataset_loads_exactly_131_without_duplicates():
    original = load_dataset("original")
    extended = load_dataset("extended")
    assert len(extended) == 131
    ids = [p["id"] for p in extended]
    assert len(ids) == len(set(ids))
    assert ids[:113] == [p["id"] for p in original]
    assert ids[113:] == NEW_IDS


def test_dataset_aliases():
    assert normalize_dataset_name("113") == "original"
    assert normalize_dataset_name("default") == "original"
    assert normalize_dataset_name("131") == "extended"
    assert normalize_dataset_name("v2") == "extended"
    assert len(load_dataset("113")) == 113
    assert len(load_dataset("131")) == 131


def test_custom_data_file_overrides_dataset(tmp_path):
    custom = tmp_path / "custom.json"
    custom.write_text(json.dumps([{"id": "only_one"}]))
    problems, source = resolve_problems(tmp_path, dataset="extended", data_file="custom.json")
    assert source == custom.resolve()
    assert problems == [{"id": "only_one"}]


def test_all_extended_validators_import_and_register():
    from validator_registry import get_validator, has_validator

    construction_ids = NEW_IDS[:12]
    for problem_id in construction_ids:
        assert has_validator(problem_id), problem_id
        validator = get_validator(problem_id)
        assert callable(validator)
        result = validator(None)
        assert result.valid is False
