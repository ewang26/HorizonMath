from tests._dataset import problem

CONSTRUCTIONS = [
    "costas_array_order_32",
    "pte_ideal_size_11",
    "conway_99_graph",
]


def test_new_construction_schema():
    expected_keys = {
        "id", "prompt", "output_type", "domain", "evaluation_mode",
        "solvability", "source_url", "source_note",
    }
    for slug in CONSTRUCTIONS:
        p = problem(slug)
        assert set(p.keys()) == expected_keys
        assert p["id"] == slug
        assert p["output_type"] == "construction"
        assert p["evaluation_mode"] == "new_construction"
        assert p["solvability"] >= 1
