import math
from unittest.mock import patch

import pandas as pd
import pytest

from alpaca_eval.metrics.glm_winrate import get_length_controlled_winrate


@pytest.mark.parametrize("baseline", [None, "candidate", "alternate"])
def test_alternate_baseline_uses_percent_scale(tmp_path, baseline):
    annotations = [
        {"generator_1": "candidate", "generator_2": "candidate", "preference": 1.5},
        {"generator_1": "candidate", "generator_2": "candidate", "preference": 1.5},
    ]
    weights_dir = tmp_path / "length_controlled_v1"
    weights_dir.mkdir()
    (weights_dir / "baseline_candidate.csv").write_text(
        ',np.tanh(std_delta_len),instruction_difficulty,not_gamed_baseline.astype(float)\n'
        'alternate,0,0,-1\n',
        encoding="utf-8",
    )
    difficulties = tmp_path / "instruction_difficulty.csv"
    difficulties.write_text("index,instruction_difficulty\n0,-0.5\n1,1.5\n", encoding="utf-8")

    with patch("alpaca_eval.metrics.glm_winrate.hf_hub_download", return_value=difficulties):
        result = get_length_controlled_winrate(
            pd.DataFrame(annotations), baseline=baseline, save_weights_dir=tmp_path
        )

    assert result["win_rate"] == 50.0
    expected = 100 / (1 + math.exp(-1)) if baseline == "alternate" else 50.0
    assert result["length_controlled_winrate"] == pytest.approx(expected)
