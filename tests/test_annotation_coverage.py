from unittest.mock import MagicMock

import pandas as pd
import pytest

from alpaca_eval import main, metrics
from alpaca_eval.annotators import PairwiseAnnotator


def evaluate(preferences, **overrides):
    outputs = [{"instruction": str(i), "output": "text"} for i in range(4)]
    annotator = MagicMock()
    annotator.return_value.annotate_head2head.return_value = [
        {"preference": value, "generator_1": "base", "generator_2": "candidate"} for value in preferences
    ]
    options = dict(
        model_outputs=outputs,
        reference_outputs=outputs,
        Annotator=annotator,
        name="candidate",
        fn_metric="get_winrate",
        sort_by="win_rate",
        precomputed_leaderboard=None,
        output_path=None,
        is_return_instead_of_print=True,
    )
    return main.evaluate(**{**options, **overrides})[0].loc["candidate"]


@pytest.mark.parametrize("preferences", [[2, None, None, None], [2], [2, 0, 1, 3]])
def test_incomplete_evaluation_is_opt_in(preferences, tmp_path):
    output_path = tmp_path / "results"
    with pytest.raises(ValueError, match="is_allow_missing_annotations"):
        evaluate(preferences, output_path=output_path)
    assert not output_path.exists()


def test_partial_results_count_missing_preferences():
    row = evaluate([2, None], is_allow_missing_annotations=True)
    assert row["win_rate"] == 100
    assert row["n_total"] == 1
    assert row["n_missing"] == 3
    assert metrics.get_winrate([{"preference": 1}, {"preference": None}])["n_missing"] == 1


def test_no_valid_judgments():
    with pytest.raises(ValueError, match="valid preferences"):
        evaluate([None] * 4, is_allow_missing_annotations=True)


def test_draws_and_subsampling():
    row = evaluate([2, 0, 1.5], max_instances=3)
    assert row["n_total"] == 3
    assert row["n_missing"] == 0
    assert row["n_draws"] == 2


@pytest.mark.skipif(not hasattr(metrics, "get_length_controlled_winrate"), reason="Requires GLM dependencies")
def test_reject_before_fitting_length_controlled_model():
    with pytest.raises(ValueError, match="is_allow_missing_annotations"):
        evaluate([2, None, None, None], fn_metric="get_length_controlled_winrate")


@pytest.mark.skipif(not hasattr(metrics, "get_length_controlled_winrate"), reason="Requires GLM dependencies")
def test_length_controlled_fit_ignores_invalid_preferences(monkeypatch, tmp_path):
    from alpaca_eval.metrics import glm_winrate

    gamed = tmp_path / "df_gamed.csv"
    pd.DataFrame({"model": "base", "index": range(5), "instruction_difficulty": 0.0}).to_csv(gamed, index=False)
    monkeypatch.setattr(glm_winrate, "hf_hub_download", lambda **kwargs: gamed)
    annotations = pd.DataFrame(
        {"preference": [1, 3, 0, None, 2], "output_1": "a", "output_2": ["b", "bb", "b", "bb", "b"]}
    )
    train, test, _ = glm_winrate._get_featurized_data(
        annotations, formula="std_delta_len", regularize_to_baseline_lambda=None
    )
    assert train["preference"].dropna().to_dict() == {0: 0.0, 2: 0.5, 4: 1.0}
    assert len(test) == len(annotations)


def test_cached_partial_row_requires_explicit_choice(tmp_path):
    cache = tmp_path / "leaderboard.csv"
    pd.DataFrame({"n_total": [1], "win_rate": [100.0], "standard_error": [0.0]}, index=["candidate"]).to_csv(cache)
    with pytest.raises(ValueError, match="is_allow_missing_annotations"):
        evaluate([], precomputed_leaderboard=cache)


def test_custom_metric_without_preferences():
    row = evaluate([], fn_metric=lambda data: {"win_rate": 17.0, "standard_error": 0.0})
    assert row["win_rate"] == 17.0


def test_discrete_metric_does_not_round_invalid_preferences_into_wins():
    scores = metrics.get_winrate([{"preference": 1}, {"preference": 2.1}])
    assert scores["win_rate"] == scores["discrete_win_rate"] == 0


def test_weighted_and_multiple_preferences():
    row = evaluate([1, 2, 1.25, 1.75, 2, 1], fn_metric=metrics.get_winrate)
    assert row["n_total"] == 6
    assert row["win_rate"] == 50
    assert row["n_missing"] == 0


def test_recompute_partial_annotations(tmp_path):
    cache = tmp_path / "leaderboard.csv"
    pd.DataFrame({"n_total": [4], "win_rate": [50], "standard_error": [1]}, index=["candidate"]).to_csv(cache)
    (tmp_path / "test").mkdir()
    pd.DataFrame({"preference": [2, None, None, None]}).to_json(
        tmp_path / "test" / "annotations.json", orient="records"
    )
    with pytest.raises(ValueError, match="is_allow_missing_annotations"):
        evaluate(
            [],
            annotators_config="test",
            output_path=tmp_path,
            precomputed_leaderboard=cache,
            is_recompute_metrics_only=True,
        )
    assert pd.read_csv(cache)["n_total"].item() == 4


def test_missing_parser_results():
    judge = PairwiseAnnotator(annotators_config="test", caching_path=None, is_randomize_output_order=False)
    decoder = MagicMock(return_value={"completions": ["Output (b)", "invalid", "invalid", "invalid"]})
    judge.annotators["test"].fn_completions = decoder
    references = [{"instruction": str(i), "output": "reference"} for i in range(4)]
    with pytest.raises(ValueError, match="1 of 4"):
        evaluate([], reference_outputs=references, Annotator=MagicMock(return_value=judge))
    decoder.assert_called_once()
