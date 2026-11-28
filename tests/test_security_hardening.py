"""Security hardening and public-library safety tests."""

from __future__ import annotations

import datetime as dt
import json
import ssl
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.error import URLError

import numpy as np
import pandas as pd
import pytest
import typer
from pydantic import ValidationError

from regimelab.backtest.engine import simulate_weights
from regimelab.backtest.metrics import compute_metrics
from regimelab.backtest.walkforward import refit_schedule
from regimelab.cli import _load_settings
from regimelab.data.fetcher import PanelFetcher, load_aligned_panel
from regimelab.data.providers import ProviderError, official
from regimelab.data.providers.official import OfficialVolatilityProvider
from regimelab.data.providers.parquet import ParquetProvider, symbol_to_filename, write_snapshot
from regimelab.data.providers.synthetic import SyntheticProvider
from regimelab.features import build_feature_matrix
from regimelab.models.base import FittedRegime
from regimelab.models.filters import forward_filter
from regimelab.models.registry import build_classifier
from regimelab.pipeline import PipelineResult, run_single_asof
from regimelab.report.html import HTMLReport
from regimelab.settings import (
    BacktestSettings,
    DataSettings,
    FeatureSettings,
    ModelSettings,
    Settings,
)
from regimelab.store import RunManifest, RunStore


def test_cli_settings_rejects_missing_config_and_kwarg_injection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing ``--config``, ``_env_file`` injection and unknown keys fail closed."""
    with pytest.raises(typer.BadParameter, match="config file not found"):
        _load_settings(tmp_path / "does_not_exist.toml")

    injected_env = tmp_path / "evil.env"
    injected_env.write_text("REGIMELAB_MODEL__N_STATES=2\n", encoding="utf-8")
    injected_toml = tmp_path / "inject.toml"
    injected_toml.write_text(f'_env_file = "{injected_env.as_posix()}"\n', encoding="utf-8")
    with pytest.raises(typer.BadParameter, match="disallowed"):
        _load_settings(injected_toml)

    typo_toml = tmp_path / "typo.toml"
    typo_toml.write_text('provider = "synthetic"\n', encoding="utf-8")
    with pytest.raises(typer.BadParameter, match="unknown"):
        _load_settings(typo_toml)

    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text("[model\nn_states = 3\n", encoding="utf-8")
    with pytest.raises(typer.BadParameter, match="could not load settings"):
        _load_settings(bad_toml)

    valid_toml = tmp_path / "valid.toml"
    valid_toml.write_text("[model]\nn_states = 3\n", encoding="utf-8")
    monkeypatch.setenv("REGIMELAB_MODEL__N_STATES", "2")
    resolved = _load_settings(valid_toml)
    assert resolved.model.n_states == 2


@pytest.mark.parametrize("bad_symbol", ["", " SPY", "D:evil", "SPY:stream", "..", "CON", "a..b"])
def test_parquet_provider_blocks_unsafe_symbols(bad_symbol: str, tmp_path: Path) -> None:
    """Unsafe or traversal-capable ticker symbols are rejected."""
    with pytest.raises(ValueError, match=r"invalid|unsafe"):
        symbol_to_filename(bad_symbol)

    provider = ParquetProvider(tmp_path)
    with pytest.raises(ValueError, match=r"invalid|unsafe"):
        provider.fetch([bad_symbol], dt.date(2024, 1, 1), dt.date(2024, 1, 10))


def test_parquet_provider_strict_false_dtype_and_opaque_name(tmp_path: Path) -> None:
    """``strict=False`` preserves float64 dtype and ``name`` avoids full local paths."""
    raw = SyntheticProvider().fetch(["SPY"], dt.date(2020, 1, 1), dt.date(2020, 1, 15))
    write_snapshot(raw, tmp_path)
    provider = ParquetProvider(tmp_path, strict=False)
    assert str(tmp_path.name) not in provider.name
    panel = provider.fetch(["SPY", "MISSING"], dt.date(2020, 1, 1), dt.date(2020, 1, 15))
    assert panel[("MISSING", "close")].dtype == "float64"


def test_run_store_blocks_traversal_and_redacts_home_paths(tmp_path: Path) -> None:
    """RunStore rejects traversal names and RunManifest redacts home directory paths."""
    bad_manifest = RunManifest(run_id="x/../../escape", command="test", seed=1, settings={})
    with pytest.raises(ValueError, match="unsafe run_id"):
        RunStore(tmp_path, bad_manifest)

    good_manifest = RunManifest(run_id="safe123", command="test", seed=1, settings={})
    store = RunStore(tmp_path, good_manifest)
    with pytest.raises(ValueError, match="unsafe filename"):
        store.write_text("oops", "../../pwn.txt")
    with pytest.raises(ValueError, match="unsafe frame name"):
        store.write_frame(pd.DataFrame({"a": [1.0]}), "../escape")

    home_cache = Path.home() / ".regimelab_cache"
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        data=DataSettings(provider="synthetic", cache_dir=home_cache),
        artifacts_dir=Path.home() / "regimelab_artifacts",
    )
    captured = RunManifest.capture(command="test", settings=settings)
    assert str(Path.home()) not in json.dumps(captured.model_dump(mode="json"))


def test_html_report_escapes_xss_and_inlines_plotly_once(pipeline_result: PipelineResult) -> None:
    """HTMLReport escapes untrusted text, avoids duplicate Plotly JS and uses inline <style>."""
    dirty_manifest = pipeline_result.manifest.model_copy(
        update={"run_id": "<img src=x onerror=alert(1)>"}
    )
    dirty_result = PipelineResult(
        settings=pipeline_result.settings,
        panel=pipeline_result.panel,
        features=pipeline_result.features,
        walkforward=pipeline_result.walkforward,
        manifest=dirty_manifest,
        store=pipeline_result.store,
    )
    rendered = HTMLReport(dirty_result).render()
    assert "<img src=x onerror=alert(1)>" not in rendered
    assert "&lt;img src=x onerror=alert(1)&gt;" in rendered
    assert 'src="https://cdn.plot.ly/' not in rendered
    assert "data:text/css;base64" not in rendered
    assert "<style>" in rendered
    assert rendered.count("Plotly.newPlot") >= 1

    cdn_rendered = HTMLReport(dirty_result, include_plotlyjs="cdn").render()
    assert cdn_rendered.count('src="https://cdn.plot.ly/') == 1


def test_simulate_weights_rejects_descending_and_duplicate_prices() -> None:
    """Legacy backtester rejects non-monotonic or duplicate price calendars."""
    dates = pd.bdate_range("2024-01-02", periods=4)
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        data=DataSettings(provider="synthetic", risk_assets=("SPY",)),
        backtest=BacktestSettings(regime_weights={}, transaction_cost_bps=0.0, risk_free_rate=0.0),
    )
    targets = pd.DataFrame({"SPY": [1.0]}, index=[dates[-1]])

    descending = pd.DataFrame({"SPY": [100.0, 110.0, 120.0, 130.0]}, index=dates[::-1])
    with pytest.raises(ValueError, match="ascending"):
        simulate_weights(descending, targets, settings)

    dup_idx = pd.DatetimeIndex([dates[0], dates[0], dates[2], dates[3]])
    duplicated = pd.DataFrame({"SPY": [100.0, 100.0, 120.0, 130.0]}, index=dup_idx)
    with pytest.raises(ValueError, match="unique"):
        simulate_weights(duplicated, pd.DataFrame({"SPY": [1.0]}, index=[dates[0]]), settings)


def test_fitted_regime_load_closes_handle_and_rejects_tampered_bundles(
    pipeline_result: PipelineResult,
    tmp_path: Path,
) -> None:
    """Bundle loading validates arrays/shapes, blocks pickle and closes file handles."""
    settings = pipeline_result.settings
    model_features = list(settings.model.features)
    usable = pipeline_result.features.loc[:, model_features].dropna(how="any")
    returns = pipeline_result.panel.log_returns([settings.data.benchmark])[settings.data.benchmark]
    fit = build_classifier(settings.model).fit(usable, returns, train_end=usable.index[-1])

    bundle_dir = tmp_path / "valid_bundle"
    fit.save(bundle_dir)
    loaded = FittedRegime.load(bundle_dir)
    assert loaded.n_states == fit.n_states
    # On Windows an open file handle would raise PermissionError on unlink.
    (bundle_dir / "arrays.npz").unlink()

    obj_dir = tmp_path / "obj_bundle"
    obj_dir.mkdir()
    np.savez_compressed(obj_dir / "arrays.npz", emission_means=np.array([{"x": 1}], dtype=object))
    (obj_dir / "metadata.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="allow_pickle=False"):
        FittedRegime.load(obj_dir)

    tampered = fit.to_bundle()
    tampered["arrays"] = dict(tampered["arrays"])
    tampered["arrays"]["standardiser_scale"] = np.zeros_like(
        tampered["arrays"]["standardiser_scale"]
    )
    with pytest.raises(ValueError, match="strictly positive"):
        FittedRegime.from_bundle(tampered)

    bad_shape = fit.to_bundle()
    bad_shape["arrays"] = dict(bad_shape["arrays"])
    bad_shape["arrays"]["emission_means"] = np.zeros((1, len(model_features)))
    with pytest.raises(ValueError, match="emission_means shape"):
        FittedRegime.from_bundle(bad_shape)

    zip_bomb_dir = tmp_path / "corrupt_zip"
    zip_bomb_dir.mkdir()
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("dummy", b"x")
    (zip_bomb_dir / "arrays.npz").write_bytes(b"not-a-zip")
    (zip_bomb_dir / "metadata.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match=r"invalid arrays\.npz"):
        FittedRegime.load(zip_bomb_dir)


def test_panel_fetcher_ttl_zero_and_corrupt_cache_recovery(tmp_path: Path) -> None:
    """``ttl_hours=0`` disables reads even on closed ranges, and corrupt caches are discarded."""
    calls = 0

    class CountingSynthetic(SyntheticProvider):
        def fetch(
            self,
            symbols: Any,
            start: dt.date,
            end: dt.date | None = None,
        ) -> pd.DataFrame:
            nonlocal calls
            calls += 1
            return super().fetch(symbols, start, end)

    fetcher = PanelFetcher(CountingSynthetic(), cache_dir=tmp_path, ttl_hours=0.0)
    fetcher.fetch(["SPY"], dt.date(2020, 1, 1), dt.date(2020, 2, 1))
    fetcher.fetch(["SPY"], dt.date(2020, 1, 1), dt.date(2020, 2, 1))
    assert calls == 2

    tolerant = PanelFetcher(CountingSynthetic(), cache_dir=tmp_path, ttl_hours=12.0)
    entry = tolerant._entry_for(("SPY",), dt.date(2020, 1, 1), dt.date(2020, 2, 1))

    entry.meta_path.write_text('["not-an-object"]', encoding="utf-8")
    assert tolerant._read_cache(entry, closed=True) is None

    entry.meta_path.write_text('{"fetched_at": "2020-01-01T00:00:00"}', encoding="utf-8")
    assert tolerant._read_cache(entry, closed=True) is None

    entry.meta_path.write_text('{"fetched_at": "2099-01-01T00:00:00+00:00"}', encoding="utf-8")
    pd.DataFrame({"badcol": [1.0]}, index=pd.DatetimeIndex(["2020-01-02"])).to_parquet(
        entry.panel_path
    )
    assert tolerant._read_cache(entry, closed=True) is None


def test_official_provider_https_size_and_tls_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Official CSV reader enforces HTTPS, byte limits and propagates TLS errors."""
    with pytest.raises(ValueError, match="non-HTTPS"):
        official._read_csv("http://cdn.cboe.com/test.csv")

    with pytest.raises(ValueError, match="non-HTTPS"):
        official._read_csv("file:///etc/passwd")

    class _OversizedResponse:
        def __enter__(self) -> _OversizedResponse:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def read(self, size: int = -1) -> bytes:
            return b"x" * size

    class _FakeOpener:
        def open(self, *_args: object, **_kwargs: object) -> _OversizedResponse:
            return _OversizedResponse()

    monkeypatch.setattr(official, "build_opener", lambda *_args: _FakeOpener())
    with pytest.raises(ProviderError, match="exceeded"):
        official._read_csv("https://cdn.cboe.com/huge.csv")

    def _raise_ssl(_url: str) -> pd.DataFrame:
        raise URLError(ssl.SSLError("certificate verify failed"))

    monkeypatch.setattr(official, "_read_csv", _raise_ssl)
    provider = OfficialVolatilityProvider(fallback=SyntheticProvider())
    with pytest.raises(ProviderError, match="TLS verification failed"):
        provider.fetch(["^VIX"], dt.date(2024, 1, 1), dt.date(2024, 1, 10))


def test_numeric_guards_walkforward_correlation_and_no_manifest_write(tmp_path: Path) -> None:
    """Inf rejection, complex CAGR guard, prior guard, walkforward correlation and no-disk asof."""
    with pytest.raises(ValidationError):
        BacktestSettings(transaction_cost_bps=float("inf"))

    dates = pd.bdate_range("2024-01-02", periods=5)
    metrics = compute_metrics(pd.Series([-1.5, 0.0, 0.0, 0.0, 0.0], index=dates))
    assert metrics.cagr == -1.0

    with pytest.raises(ValueError, match="strictly positive"):
        forward_filter(
            np.array([[0.0, 0.0]]),
            np.array([[0.9, 0.1], [0.1, 0.9]]),
            initial=np.array([0.0, 0.0]),
        )

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        data=DataSettings(
            provider="synthetic",
            correlation_assets=("TLT", "GLD"),
            start=dt.date(2018, 1, 1),
            end=dt.date(2020, 1, 1),
            cache_dir=tmp_path / "cache",
        ),
        features=FeatureSettings(
            absorption_window=60,
            absorption_delta_long=30,
            breadth_sma=30,
            breadth_momentum_window=10,
            correlation_window=20,
            volatility_window=10,
            trailing_return_window=10,
        ),
        model=ModelSettings(min_train_observations=252, n_states=3, n_init=2, max_iter=100),
        artifacts_dir=tmp_path / "artifacts",
    )
    panel = load_aligned_panel(settings)
    feats = build_feature_matrix(panel, settings)
    assert feats["defensive_correlation"].isna().all()
    assert len(refit_schedule(feats, settings)) >= 1

    payload = run_single_asof(settings, dt.date(2019, 12, 31), persist_manifest=False)
    assert payload.asof == dt.date(2019, 12, 31)
    assert not (tmp_path / "artifacts").exists()
