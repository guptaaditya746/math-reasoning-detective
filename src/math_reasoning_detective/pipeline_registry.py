"""Register analysis pipelines for the published answer-agreement rule."""
from kedro.pipeline import Pipeline, node
from .stages_h22 import score_records, summarize_scores


def register_pipelines():
    workflow = Pipeline([
        node(score_records, "params:examples", "scores", name="score_problem_families"),
        node(summarize_scores, "scores", "report", name="summarize"),
    ])
    return {"__default__": workflow, "h22_rule": workflow}
