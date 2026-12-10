"""Kedro pipeline registration."""
from kedro.pipeline import Pipeline, node
from .stages import score_agreement, make_report


def register_pipelines():
    workflow = Pipeline([
        node(score_agreement, "params:example", "scores", name="score"),
        node(make_report, "scores", "report", name="report"),
    ])
    return {"__default__": workflow}
