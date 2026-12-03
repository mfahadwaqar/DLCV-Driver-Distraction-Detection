import ast

import pytest

from scripts.prepare_existing_data_review import choose_examples, review_notebook


def test_selection_uses_only_validation_and_different_drivers_deterministically():
    rows = [
        dict(subject_id=f"source:{s}", path=f"{s}/{i}.png", target=c)
        for c in (0, 1)
        for s in ("b", "a", "c")
        for i in (2, 1)
    ]
    parts = {"train": [{"target": 100}], "val": rows, "test": [{"target": 200}]}
    selected = choose_examples(parts, "target", [0, 1])
    assert len(selected) == 4
    assert all(
        r["subject_id"] in {"source:a", "source:b"} and r["path"].endswith("1.png")
        for r in selected
    )
    assert selected == choose_examples({**parts, "val": list(reversed(rows))}, "target", [0, 1])
    with pytest.raises(ValueError, match="Missing"):
        choose_examples(parts, "target", [10])


def test_viewer_has_no_training_flags_or_model_execution():
    nb = review_notebook()
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            ast.parse(c["source"])
            assert "run_review(" not in c["source"]
            assert "RUN_REVIEW" not in c["source"]
    assert "No files to collect" in nb["cells"][0]["source"]
