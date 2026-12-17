"""Offline unit and subprocess tests for `agent-skill/currency-intelligence-agent/scripts/currency_cli.py`."""

from __future__ import annotations

import importlib.util
import io
import json
import shutil
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

from src.api.frankfurter import (
    FrankfurterAPIError,
    FrankfurterClient,
    FrankfurterConnectionError,
    FrankfurterResponseError,
    InvalidCurrencyError,
    UnsupportedCurrencyError,
)
from src.core.converter import CurrencyConverter
from src.core.forecasting import ForecastingService
from src.core.history import HistoricalRateService
from src.core.intelligence import CurrencyDashboardService

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
CLI_PATH: Path = REPO_ROOT / "agent-skill" / "currency-intelligence-agent" / "scripts" / "currency_cli.py"
EXAMPLES_PATH: Path = (
    REPO_ROOT / "agent-skill" / "currency-intelligence-agent" / "assets" / "example_responses.json"
)


def _load_cli_module() -> Any:
    """Import currency_cli module cleanly via file path."""
    spec = importlib.util.spec_from_file_location("currency_cli_under_test", CLI_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


currency_cli = _load_cli_module()


def _make_dated_rates(
    start: date,
    end: date,
    values: tuple[float, ...],
) -> dict[str, float]:
    """Build deterministic weekday-only {YYYY-MM-DD: rate} API payload within [start, end]."""
    weekdays: list[date] = []
    cur = start
    while cur <= end:
        if cur.weekday() < 5:
            weekdays.append(cur)
        cur += timedelta(days=1)

    if len(weekdays) < len(values):
        raise ValueError("Date interval shorter than supplied values.")

    # Use the trailing weekdays within [start, end] to mirror latest observations cleanly.
    selected_dates = weekdays[-len(values) :]
    return {dt.isoformat(): float(rate) for dt, rate in zip(selected_dates, values, strict=True)}


class _OfflineFakeClient(FrankfurterClient):
    """Offline FrankfurterClient stub preserving validation while avoiding network IO."""

    SUPPORTED: frozenset[str] = frozenset({"AUD", "CAD", "CHF", "EUR", "GBP", "INR", "JPY", "USD"})

    def __init__(
        self,
        rates_by_pair: dict[tuple[str, str], tuple[float, ...]] | None = None,
        failing_pairs: dict[tuple[str, str], Exception] | None = None,
        empty_pairs: set[tuple[str, str]] | None = None,
    ) -> None:
        super().__init__()
        self._rates_by_pair = rates_by_pair or {}
        self._failing_pairs = failing_pairs or {}
        self._empty_pairs = empty_pairs or set()

    def _validate_pair(self, source_currency: str, target_currency: str) -> tuple[str, str]:
        if not isinstance(source_currency, str) or len(source_currency.strip()) != 3 or not source_currency.strip().isalpha():
            raise InvalidCurrencyError(f"Invalid source currency '{source_currency}'.")
        if not isinstance(target_currency, str) or len(target_currency.strip()) != 3 or not target_currency.strip().isalpha():
            raise InvalidCurrencyError(f"Invalid target currency '{target_currency}'.")
        src = source_currency.strip().upper()
        tgt = target_currency.strip().upper()
        if src not in self.SUPPORTED:
            raise UnsupportedCurrencyError(f"Unsupported currency '{src}'.")
        if tgt not in self.SUPPORTED:
            raise UnsupportedCurrencyError(f"Unsupported currency '{tgt}'.")
        return src, tgt

    def get_supported_currencies(self) -> dict[str, str]:
        return {code: code for code in sorted(self.SUPPORTED)}

    def get_latest_rate(self, source_currency: str, target_currency: str) -> float:
        src, tgt = self._validate_pair(source_currency, target_currency)
        if (src, tgt) in self._failing_pairs:
            raise self._failing_pairs[(src, tgt)]
        if src == tgt:
            return 1.0
        default_series = (1.0950,)
        return float(self._rates_by_pair.get((src, tgt), default_series)[-1])

    def get_historical_rates(
        self,
        source_currency: str,
        target_currency: str,
        start_date: str | date,
        end_date: str | date,
    ) -> dict[str, float]:
        src, tgt = self._validate_pair(source_currency, target_currency)
        if (src, tgt) in self._failing_pairs:
            raise self._failing_pairs[(src, tgt)]
        if (src, tgt) in self._empty_pairs:
            return {}

        start_dt = date.fromisoformat(start_date) if isinstance(start_date, str) else start_date
        end_dt = date.fromisoformat(end_date) if isinstance(end_date, str) else end_date
        default_series = tuple(1.0500 + 0.0020 * idx for idx in range(25))
        values = self._rates_by_pair.get((src, tgt), default_series)
        return _make_dated_rates(start_dt, end_dt, values)


def _build_offline_service(client: _OfflineFakeClient) -> CurrencyDashboardService:
    """Build full CurrencyDashboardService stack with offline client stub."""
    converter = CurrencyConverter(client=client)
    history = HistoricalRateService(client=client)
    forecasting = ForecastingService(history_service=history)
    return CurrencyDashboardService(
        client=client,
        converter=converter,
        history_service=history,
        forecasting_service=forecasting,
    )


def _invoke_cli(
    argv: list[str],
    *,
    service: CurrencyDashboardService | None = None,
    experiments_dir: Path | None = None,
) -> tuple[int, dict[str, Any], str]:
    """Run currency_cli.run_cli capturing stdout and decoding strict JSON."""
    buf = io.StringIO()
    exit_code = currency_cli.run_cli(
        argv,
        service=service,
        experiments_dir=experiments_dir,
        stdout=buf,
    )
    raw_output = buf.getvalue()
    parsed = json.loads(raw_output)
    return exit_code, parsed, raw_output


def test_convert_command_success_and_envelope() -> None:
    """`convert` returns exact conversion figures, inverse rate, and `model_generated=null`."""
    client = _OfflineFakeClient(rates_by_pair={("EUR", "USD"): (1.1000,)})
    service = _build_offline_service(client)

    code, payload, _ = _invoke_cli(
        ["convert", "--amount", "250", "--base", "eur", "--target", "usd"],
        service=service,
    )
    assert code == 0
    assert payload["ok"] is True
    assert payload["schema_version"] == "1.0"
    assert payload["command"] == "convert"
    assert payload["data_source"] == "Frankfurter API (ECB daily reference rates)"
    assert payload["rate_type"] == "ECB daily reference rate (non-executable)"
    assert payload["model_generated"] is None

    obs = payload["observed"]
    assert obs["pair"] == "EUR/USD"
    assert obs["convention"] == "1 EUR in USD"
    assert obs["original_amount"] == pytest.approx(250.0)
    assert obs["exchange_rate"] == pytest.approx(1.1000)
    assert obs["inverse_rate"] == pytest.approx(1.0 / 1.1000)
    assert obs["converted_amount"] == pytest.approx(275.0)
    assert obs["is_identity_pair"] is False


def test_history_command_with_and_without_series() -> None:
    """`history` computes stats, trend, volatility, and respects `--include-series`."""
    client = _OfflineFakeClient(
        rates_by_pair={("EUR", "USD"): (1.0500, 1.0600, 1.0550, 1.0700, 1.0800)}
    )
    service = _build_offline_service(client)

    code, payload, _ = _invoke_cli(
        [
            "history",
            "--base",
            "EUR",
            "--target",
            "USD",
            "--start",
            "2026-01-02",
            "--end",
            "2026-01-15",
        ],
        service=service,
    )
    assert code == 0
    assert payload["model_generated"] is None
    obs = payload["observed"]
    assert obs["observations_count"] == 5
    assert obs["min_rate"] == pytest.approx(1.0500)
    assert obs["max_rate"] == pytest.approx(1.0800)
    assert obs["period_change"] == pytest.approx(0.0300)
    assert obs["trend_direction"] == "Upward"
    assert obs["daily_volatility_pct"] > 0.0
    assert obs["include_series"] is False
    assert obs["series"] == []

    code_series, payload_series, _ = _invoke_cli(
        [
            "history",
            "--base",
            "EUR",
            "--target",
            "USD",
            "--days",
            "30",
            "--end",
            "2026-02-01",
            "--include-series",
        ],
        service=service,
    )
    assert code_series == 0
    assert payload_series["observed"]["include_series"] is True
    assert len(payload_series["observed"]["series"]) == 5
    assert set(payload_series["observed"]["series"][0]) == {"date", "rate"}


def test_compare_summary_and_watchlist_modes() -> None:
    """`compare` returns normalized summary data in `summary` mode and snapshot items in `watchlist`."""
    client = _OfflineFakeClient(
        rates_by_pair={
            ("EUR", "USD"): (1.0800, 1.0850, 1.0900, 1.0950),
            ("USD", "INR"): (85.0000, 85.2500, 85.5000, 85.7500),
        },
        failing_pairs={("GBP", "USD"): FrankfurterConnectionError("GBP outage")},
    )
    service = _build_offline_service(client)

    code_sum, payload_sum, _ = _invoke_cli(
        [
            "compare",
            "--pairs",
            "EUR/USD",
            "USD/INR",
            "GBP/USD",
            "--mode",
            "summary",
            "--start",
            "2026-01-02",
            "--end",
            "2026-01-20",
        ],
        service=service,
    )
    assert code_sum == 0
    assert payload_sum["model_generated"] is None
    obs_sum = payload_sum["observed"]
    assert obs_sum["mode"] == "summary"
    assert len(obs_sum["pair_summaries"]) == 2
    assert "EUR/USD" in obs_sum["normalized_comparison"]
    assert obs_sum["normalized_comparison"]["EUR/USD"]["base_index"] == pytest.approx(100.0)
    assert obs_sum["normalized_comparison"]["EUR/USD"]["points"][0]["indexed_rate"] == pytest.approx(100.0)
    assert len(obs_sum["latest_reference_rates"]) == 2
    assert "GBP/USD" in obs_sum["errors"]

    code_watch, payload_watch, _ = _invoke_cli(
        [
            "compare",
            "--pairs",
            "EUR/USD,USD/INR,GBP/USD",
            "--mode",
            "watchlist",
            "--end",
            "2026-01-20",
        ],
        service=service,
    )
    assert code_watch == 0
    assert payload_watch["model_generated"] is None
    obs_watch = payload_watch["observed"]
    assert obs_watch["mode"] == "watchlist"
    assert obs_watch["normalized_comparison"] is None
    assert len(obs_watch["latest_reference_rates"]) == 3
    assert "GBP/USD" in obs_watch["errors"]


def test_forecast_defaults_to_persistence_and_preserves_target_date_none() -> None:
    """`forecast` uses PersistenceForecaster by default and preserves `target_date=None`."""
    linear_rates = tuple(1.1000 + 0.0050 * idx for idx in range(25))
    client = _OfflineFakeClient(rates_by_pair={("EUR", "USD"): linear_rates})
    service = _build_offline_service(client)

    code, payload, _ = _invoke_cli(
        ["forecast", "--base", "EUR", "--target", "USD", "--days", "60", "--end", "2026-03-01", "--horizon", "2"],
        service=service,
    )
    assert code == 0
    assert payload["ok"] is True

    obs = payload["observed"]
    mg = payload["model_generated"]
    assert obs["last_observed_rate"] == pytest.approx(linear_rates[-1])
    assert "forecast_rate" not in obs

    assert mg is not None
    assert mg["production_default_model"] == "PersistenceForecaster"
    assert mg["selected_model"] == "PersistenceForecaster"
    assert mg["experimental_override_active"] is False
    assert mg["benchmark_best_model"] != "PersistenceForecaster"
    assert mg["target_date"] is None
    assert mg["forecast_rate"] == pytest.approx(linear_rates[-1])
    assert len(mg["model_comparison"]) == 4
    assert len(mg["forecast_steps"]) == 2
    assert all(step["target_date"] is None for step in mg["forecast_steps"])
    assert all(step["model_name"] == "PersistenceForecaster" for step in mg["forecast_steps"])


def test_forecast_experimental_best_override_and_multi_step() -> None:
    """`forecast --experimental-best` selects lowest MAE model and keeps `target_date=None`."""
    linear_rates = tuple(1.1000 + 0.0050 * idx for idx in range(25))
    client = _OfflineFakeClient(rates_by_pair={("EUR", "USD"): linear_rates})
    service = _build_offline_service(client)

    code, payload, _ = _invoke_cli(
        [
            "forecast",
            "--base",
            "EUR",
            "--target",
            "USD",
            "--days",
            "60",
            "--end",
            "2026-03-01",
            "--horizon",
            "2",
            "--experimental-best",
        ],
        service=service,
    )
    assert code == 0
    mg = payload["model_generated"]
    assert mg["experimental_override_active"] is True
    assert mg["selected_model"] == mg["benchmark_best_model"]
    assert mg["selected_model"] != "PersistenceForecaster"
    assert mg["target_date"] is None
    assert len(mg["forecast_steps"]) == 2
    assert all(step["target_date"] is None for step in mg["forecast_steps"])
    assert mg["forecast_steps"][0]["model_name"] == mg["selected_model"]
    assert mg["forecast_steps"][1]["model_name"] == "PersistenceForecaster"


@pytest.mark.parametrize("phase", ["2g", "2i", "2k", "all"])
def test_research_command_phase_and_pair_filtering(phase: str) -> None:
    """`research` reads saved CSVs cleanly across phases and respects `--pair`."""
    code, payload, _ = _invoke_cli(["research", "--phase", phase, "--pair", "eur/usd"])
    assert code == 0
    assert payload["ok"] is True
    assert payload["model_generated"] is None

    obs = payload["observed"]
    assert obs["requested_phase"] == phase
    assert obs["pair_filter"] == "EUR/USD"
    assert obs["production_default_model"] == "PersistenceForecaster"
    assert "PersistenceForecaster remains the production default" in obs["production_default_rationale"]

    expected_count = 3 if phase == "all" else 1
    assert len(obs["phases"]) == expected_count
    for phase_entry in obs["phases"]:
        assert all(rec["currency_pair"] == "EUR/USD" for rec in phase_entry["records"])
        assert len(phase_entry["candidate_models"]) >= 4


def test_research_missing_artifacts_returns_exit_code_4(tmp_path: Path) -> None:
    """Missing research CSVs fail cleanly with structured JSON exit code 4."""
    code, payload, _ = _invoke_cli(
        ["research", "--phase", "all"],
        experiments_dir=tmp_path / "missing_experiments",
    )
    assert code == 4
    assert payload["ok"] is False
    assert payload["error"]["code"] == "INSUFFICIENT_DATA"


@pytest.mark.parametrize(
    "bad_argv",
    [
        ["convert", "--amount", "-10", "--base", "EUR", "--target", "USD"],
        ["convert", "--amount", "nan", "--base", "EUR", "--target", "USD"],
        ["convert", "--base", "EUR", "--target", "USD"],
        ["history", "--base", "EUR", "--target", "EUR", "--days", "30"],
        ["history", "--base", "EUR", "--target", "USD", "--days", "30", "--start", "2026-01-01"],
        ["history", "--base", "EUR", "--target", "USD", "--start", "2026-02-01", "--end", "2026-01-01"],
        ["history", "--base", "EUR", "--target", "USD", "--start", "20260101"],
        ["compare", "--mode", "watchlist", "--days", "30"],
        ["forecast", "--base", "EUR", "--target", "USD", "--horizon", "6"],
        ["forecast", "--base", "EUR", "--target", "USD", "--min-train-size", "3"],
        ["research", "--phase", "2g", "--pair", "CHF/NOK"],
    ],
)
def test_invalid_arguments_return_json_exit_code_2(bad_argv: list[str]) -> None:
    """Invalid flags, bad ranges, and argument conflicts emit JSON with exit code 2."""
    service = _build_offline_service(_OfflineFakeClient())
    code, payload, raw = _invoke_cli(bad_argv, service=service)
    assert code == 2
    assert payload["ok"] is False
    assert payload["error"]["exit_code"] == 2
    assert "Traceback" not in raw


@pytest.mark.parametrize(
    "argv",
    [
        ["convert", "--amount", "10", "--base", "E1", "--target", "USD"],
        ["convert", "--amount", "10", "--base", "ZZZ", "--target", "USD"],
        ["history", "--base", "US", "--target", "EUR", "--days", "30"],
        ["compare", "--pairs", "EUR/ZZZ"],
    ],
)
def test_invalid_and_unsupported_currencies_return_exit_code_3(argv: list[str]) -> None:
    """Malformed or unsupported currency codes fail cleanly with exit code 3."""
    service = _build_offline_service(_OfflineFakeClient())
    code, payload, raw = _invoke_cli(argv, service=service)
    assert code == 3
    assert payload["ok"] is False
    assert payload["error"]["code"] in {"INVALID_CURRENCY", "UNSUPPORTED_CURRENCY"}
    assert "Traceback" not in raw


@pytest.mark.parametrize(
    "exc",
    [
        FrankfurterConnectionError("Network unreachable"),
        FrankfurterAPIError("Upstream HTTP 503", status_code=503),
        FrankfurterResponseError("Invalid provider JSON"),
    ],
)
def test_api_errors_return_exit_code_5_without_traceback(exc: Exception) -> None:
    """Upstream API errors return deterministic exit code 5 and clean JSON."""
    client = _OfflineFakeClient(failing_pairs={("EUR", "USD"): exc})
    service = _build_offline_service(client)

    code, payload, raw = _invoke_cli(
        ["convert", "--amount", "100", "--base", "EUR", "--target", "USD"],
        service=service,
    )
    assert code == 5
    assert payload["ok"] is False
    assert payload["error"]["exit_code"] == 5
    assert "Traceback" not in raw


def test_empty_and_insufficient_historical_data_return_exit_code_4() -> None:
    """Empty API history and insufficient forecast observations exit cleanly with code 4."""
    empty_client = _OfflineFakeClient(empty_pairs={("EUR", "USD")})
    empty_service = _build_offline_service(empty_client)
    code_empty, payload_empty, _ = _invoke_cli(
        ["history", "--base", "EUR", "--target", "USD", "--days", "30"],
        service=empty_service,
    )
    assert code_empty == 4
    assert payload_empty["ok"] is False
    assert payload_empty["error"]["code"] == "INSUFFICIENT_DATA"

    short_client = _OfflineFakeClient(rates_by_pair={("EUR", "USD"): (1.10, 1.11, 1.12, 1.13)})
    short_service = _build_offline_service(short_client)
    code_short, payload_short, _ = _invoke_cli(
        ["forecast", "--base", "EUR", "--target", "USD", "--days", "30", "--end", "2026-03-01"],
        service=short_service,
    )
    assert code_short == 4
    assert payload_short["ok"] is False
    assert payload_short["error"]["code"] == "INSUFFICIENT_DATA"


def test_example_responses_asset_is_valid_json_matching_envelope() -> None:
    """Saved example_responses.json asset parses cleanly and follows CLI schema 1.0."""
    doc = json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))
    assert doc["schema_version"] == "1.0"
    examples = doc["examples"]
    assert set(examples) == {"convert", "history", "compare_summary", "forecast", "research", "error"}
    assert examples["forecast"]["model_generated"]["target_date"] is None
    assert examples["forecast"]["model_generated"]["forecast_steps"][0]["target_date"] is None
    assert examples["convert"]["model_generated"] is None
    assert examples["history"]["model_generated"] is None
    assert examples["compare_summary"]["model_generated"] is None
    assert examples["research"]["model_generated"] is None
    assert examples["error"]["ok"] is False


def test_unexpected_exception_returns_exit_code_1_without_traceback() -> None:
    """Unexpected internal errors trap cleanly into JSON exit code 1 with zero traceback."""
    service = _build_offline_service(_OfflineFakeClient(failing_pairs={("EUR", "USD"): RuntimeError("boom")}))
    code, payload, raw = _invoke_cli(
        ["convert", "--amount", "100", "--base", "EUR", "--target", "USD"],
        service=service,
    )
    assert code == 1
    assert payload["ok"] is False
    assert payload["error"]["code"] == "UNEXPECTED_ERROR"
    assert payload["error"]["exit_code"] == 1
    assert "Traceback" not in raw


def test_cli_subprocess_help_and_headless_research_from_repo_root() -> None:
    """CLI executes cleanly from repository root without loading Streamlit."""
    help_proc = subprocess.run(
        [sys.executable, str(CLI_PATH), "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "convert" in help_proc.stdout
    assert "forecast" in help_proc.stdout
    assert help_proc.stderr == ""

    probe = (
        "import io, json, runpy, sys\n"
        "buf = io.StringIO()\n"
        "old_stdout, sys.stdout = sys.stdout, buf\n"
        "sys.argv = ['currency_cli.py', 'research', '--phase', '2g', '--pair', 'EUR/USD']\n"
        "try:\n"
        "    runpy.run_path('agent-skill/currency-intelligence-agent/scripts/currency_cli.py', run_name='__main__')\n"
        "except SystemExit as exc:\n"
        "    code = exc.code\n"
        "finally:\n"
        "    sys.stdout = old_stdout\n"
        "assert code == 0\n"
        "assert 'streamlit' not in sys.modules\n"
        "data = json.loads(buf.getvalue())\n"
        "assert data['ok'] is True and data['command'] == 'research'\n"
    )
    headless_proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert headless_proc.returncode == 0, f"STDERR:\n{headless_proc.stderr}"


def test_currency_cli_backward_compatibility_exports() -> None:
    """Compatibility attributes and handlers resolve identically after modular split."""
    scripts_dir = str(CLI_PATH.parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    cli_common = importlib.import_module("cli_common")
    cli_market = importlib.import_module("cli_market_handlers")
    cli_forecast = importlib.import_module("cli_forecast_research")

    assert currency_cli.SCHEMA_VERSION == cli_common.SCHEMA_VERSION
    assert currency_cli.EXIT_SUCCESS == cli_common.EXIT_SUCCESS
    assert currency_cli.EXIT_INVALID_ARGUMENT == cli_common.EXIT_INVALID_ARGUMENT
    assert currency_cli.CliArgumentError is cli_common.CliArgumentError
    assert currency_cli._JsonArgumentParser is cli_common._JsonArgumentParser
    assert currency_cli._bootstrap_project_root is cli_common._bootstrap_project_root
    assert currency_cli._classify_exception is cli_common._classify_exception
    assert currency_cli._handle_convert is cli_market._handle_convert
    assert currency_cli._handle_history is cli_market._handle_history
    assert currency_cli._handle_compare is cli_market._handle_compare
    assert currency_cli._handle_forecast is cli_forecast._handle_forecast
    assert currency_cli._handle_research is cli_forecast._handle_research
    assert "build_parser" in dir(currency_cli)

    with pytest.raises(AttributeError):
        _ = currency_cli.nonexistent_cli_attribute


def test_bundle_backend_bootstrap_and_standalone_execution(tmp_path: Path) -> None:
    """Bootstrap prioritizes `scripts/_backend/src/` and runs standalone outside repo root."""
    outer_repo = tmp_path / "outer_repo"
    (outer_repo / "src" / "core").mkdir(parents=True)
    (outer_repo / "src" / "core" / "intelligence.py").write_text("# outer sentinel\n", encoding="utf-8")

    bundle_dir = outer_repo / "extracted_skill"
    scripts_dir = bundle_dir / "scripts"
    scripts_dir.mkdir(parents=True)
    for py_name in ("currency_cli.py", "cli_common.py", "cli_market_handlers.py", "cli_forecast_research.py"):
        shutil.copy2(CLI_PATH.parent / py_name, scripts_dir / py_name)

    backend_dir = scripts_dir / "_backend"
    for pkg in ("api", "core", "ml"):
        shutil.copytree(REPO_ROOT / "src" / pkg, backend_dir / "src" / pkg)
    (backend_dir / "src" / "__init__.py").write_text('"""Bundled src."""\n', encoding="utf-8")
    (backend_dir / "experiments").mkdir(parents=True)
    for csv_name in (
        "phase_2g_model_comparison.csv",
        "phase_2i_model_comparison.csv",
        "phase_2k_model_comparison.csv",
    ):
        shutil.copy2(REPO_ROOT / "experiments" / csv_name, backend_dir / "experiments" / csv_name)

    cli_common = importlib.import_module("cli_common")
    resolved_bundle = cli_common._resolve_backend_root(scripts_dir=scripts_dir)
    assert resolved_bundle == backend_dir.resolve()

    repo_only_scripts = outer_repo / "repo_nested" / "scripts"
    repo_only_scripts.mkdir(parents=True)
    assert cli_common._resolve_backend_root(scripts_dir=repo_only_scripts) == outer_repo.resolve()

    proc = subprocess.run(
        [sys.executable, "scripts/currency_cli.py", "research", "--phase", "2k", "--pair", "GBP/USD"],
        cwd=bundle_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    data = json.loads(proc.stdout)
    assert data["ok"] is True
    assert data["command"] == "research"
    assert data["model_generated"] is None
    assert data["observed"]["phases"][0]["experiment_phase"] == "phase_2k"
