from pathlib import Path

import numpy as np

from hd_tilag.cli.make_demo_data import main as make_demo_main
from hd_tilag.data.preprocess import preprocess_dataset
from hd_tilag.utils.config import load_config


def test_preprocess_demo_shapes(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    source_config = Path(__file__).resolve().parents[1] / "configs" / "demo.yaml"
    default_config = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    (tmp_path / "configs" / "demo.yaml").write_text(source_config.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "configs" / "default.yaml").write_text(
        default_config.read_text(encoding="utf-8"), encoding="utf-8"
    )

    monkeypatch.setattr(
        "sys.argv",
        ["make_demo_data", "--output-dir", "data/raw/DEMO", "--stocks", "5", "--days", "40"],
    )
    make_demo_main()
    config = load_config(tmp_path / "configs" / "demo.yaml")
    config["features"]["selected_time_series_features"] = 8
    output = preprocess_dataset(config, project_root=tmp_path)

    data = np.load(output, allow_pickle=True)
    assert data["time_features"].shape == (40, 5, 8)
    assert data["sentiment_features"].shape == (40, 5, 3)
    assert data["industry_adj"].shape == (5, 5)

    from hd_tilag.training.dataset import WindowDataset, load_processed

    processed = load_processed(output)
    windows = WindowDataset(processed, 8, "test")
    t = processed.val_end
    assert windows[0]["target_index"] == t
    np.testing.assert_array_equal(windows[0]["time_features"], processed.time_features[t-8:t])
    np.testing.assert_array_equal(windows[0]["sentiment_features"], processed.sentiment_features[t-8:t])
    assert windows[-1]["target_index"] == processed.num_dates - 1


def test_paper_counts_and_strict_universe():
    import pytest
    from types import SimpleNamespace
    from hd_tilag.training.trainer import _check_universe

    for name, count in (("acl18", 87), ("bigdata22", 50), ("cmin", 111)):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / f"{name}.yaml")
        assert config["model"]["num_stocks"] == count
        config["data"]["strict_universe"] = True
        with pytest.raises(ValueError, match="stock count"):
            _check_universe(config, SimpleNamespace(num_stocks=count - 1))
