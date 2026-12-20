import pytest

from darpan.stage import Pipeline, Stage, StageContext


class Double:
    name = "double"
    version = "1"

    def run(self, inp: int, ctx: StageContext) -> int:
        return inp * 2


class ToText:
    name = "to_text"
    version = "1"

    def run(self, inp: int, ctx: StageContext) -> str:
        ctx.model_ids[self.name] = "demo-model"
        return f"value={inp}"


def test_stage_protocol_is_structural() -> None:
    assert isinstance(Double(), Stage)


def test_pipeline_chains_stages_and_records_timings() -> None:
    result, ctx = Pipeline([Double(), ToText()]).run(21)
    assert result == "value=42"
    assert set(ctx.timings_ms) == {"double", "to_text"}
    assert all(t >= 0 for t in ctx.timings_ms.values())
    assert ctx.model_ids == {"to_text": "demo-model"}


def test_pipeline_rejects_duplicate_names() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        Pipeline([Double(), Double()])
