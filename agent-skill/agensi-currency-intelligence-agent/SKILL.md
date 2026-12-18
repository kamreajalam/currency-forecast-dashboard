---
name: currency-intelligence-agent
summary: Convert ISO 4217 currencies via verified ECB daily reference rates with strict provenance and date validation, explain PersistenceForecaster FX methodology, and inspect Phase 2G, 2I, and 2K empirical benchmarks.
description: >-
  Currency Intelligence Agent provides European Central Bank (ECB) reference-rate currency conversion through `api:strale.io.x402.currency-convert`, strict provenance and date auditing, anti-leakage FX forecasting methodology explanations, and empirical Phase 2G/2I/2K benchmark inspection. Use when converting ISO 4217 amounts with explicit arithmetic and inverse checks, explaining why `PersistenceForecaster` remains the production default, or reviewing chronological walk-forward benchmarks for `EUR/USD`, `USD/INR`, and `GBP/USD`. Note important boundaries: ECB fixings are non-executable informational daily rates, `EUR/USD` is the only independently live-tested pair, and live historical FX analysis and multi-pair historical live analysis are not available in this skill.
version: "1.0.0"
license: MIT
tags:
  - currency
  - exchange-rates
  - ecb
  - forecasting
  - finance
keywords:
  - currency conversion
  - ECB reference rate
  - FX forecasting
  - walk-forward validation
  - persistence baseline
  - model comparison
use_cases:
  - Convert amounts between ISO 4217 currencies via ECB daily reference rates with arithmetic, inverse-rate, and provenance checks (`EUR/USD` independently live-tested)
  - Audit returned ECB provenance fields and rate dates without presenting stale, weekend, or future-dated fixings as today's live market quote
  - Explain anti-leakage walk-forward FX forecasting methodology and why `PersistenceForecaster` remains the production default
  - Query and interpret Phase 2G, Phase 2I, and Phase 2K empirical model benchmark CSV tables for `EUR/USD`, `USD/INR`, and `GBP/USD`
metadata:
  author: "Md Kamreaj Alam"
  production_default_model: "PersistenceForecaster"
---

# Currency Intelligence Agent

## 1. Tools & Active Capabilities

### Registered Agensi Tool
- **`api:strale.io.x402.currency-convert`** — Converts a positive finite amount between two ISO 4217 currencies using European Central Bank (ECB) euro reference rates and returns `rate`, `converted_amount`, `rate_date`/`date`, `rate_source`, and provenance metadata.

### Supported Workflows
1. **Live ECB Currency Conversion (`api:strale.io.x402.currency-convert`):** Perform point-in-time currency conversion with pre-call input checks, arithmetic verification, inverse-rate calculation, and verbatim provider error handling.
2. **Strict Provenance & Date Auditing:** Validate returned `rate_source` and `_meta.provenance` fields, report exact fixing dates (`rate_date`), distinguish weekends from official ECB publication holidays, and reject presenting stale or future-dated fixings as today's rate.
3. **Forecasting Methodology Guidance:** Explain causal 7-feature engineering (`lookback = 3`), expanding-window chronological walk-forward validation, training-only feature scaling, winner's-curse bias, and why `PersistenceForecaster` remains the verified production default.
4. **Empirical Benchmark Inspection (`references/`):** Retrieve and cite Phase 2G, Phase 2I, and Phase 2K benchmark CSV results (`EUR/USD`, `USD/INR`, `GBP/USD`) directly via `get_skill` without inventing metrics.

### Explicit Coverage & Live Limitations
- **Independently Live-Tested Pair:** Only **`EUR/USD`** has been independently live-tested against `api:strale.io.x402.currency-convert`. Other ISO 4217 currency pairs supported by ECB reference feeds may work when queried, **but never claim non-`EUR/USD` pairs are independently pre-validated**.
- **Unavailable Live Capabilities:** **Live historical FX analysis** and **multi-pair historical live analysis** are unavailable in this skill because no live historical FX tool with verified ECB business-day calendar and provenance compliance is enabled.
- **No Fabrication Rule:** Never simulate historical rate series, run ad-hoc historical estimations from memory, or invent replacement exchange rates when an unsupported currency, missing field, or provider error occurs.

---

## 2. Live Currency Conversion (`api:strale.io.x402.currency-convert`)

### Step A — Pre-Call Validation
Before quoting or calling `api:strale.io.x402.currency-convert`:

1. Normalize `from` and `to` to 3-letter uppercase alphabetic ISO 4217 currency codes (for example `EUR`, `USD`). Reject malformed strings, currency symbols alone, or ambiguous currency names before quoting a tool call.
2. Validate `amount` as a finite number strictly greater than `0`. Reject `<= 0`, `NaN`, `Infinity`, or non-numeric inputs clearly without calling the tool.
3. **Identity Short-Circuit (`from == to`):** If `from` and `to` are identical (for example `EUR` to `EUR`), return `rate = 1.0`, `inverse_rate = 1.0`, and `converted_amount = amount` deterministically without spending a tool call.
4. **Batch Caution:** When multiple conversions are requested at once, confirm the exact pair list or execute only the explicitly requested pairs.

### Step B — Schema & Tool Invocation
Invoke **`api:strale.io.x402.currency-convert`** via the active Agensi MCP workflow using exact `queryParams`:

- **Required `queryParams`:**
  - `amount` (number, required): Positive finite amount to convert.
  - `from` (string, required): 3-letter uppercase ISO 4217 source currency code.
  - `to` (string, required): 3-letter uppercase ISO 4217 target currency code.
- **Optional parameters:** **None.** Do not pass `date`, `start_date`, `end_date`, `base`, or other unverified parameters.

Example payload:

```json
{
  "queryParams": {
    "amount": 100,
    "from": "EUR",
    "to": "USD"
  }
}
```

Follow runtime Agensi quoting and user spending rules without ever embedding static dollar prices in responses or instructions.

### Step C — Response, Date & Provenance Validation
Inspect the returned `data` object before reporting any figure. **Never fabricate missing response fields**:

1. **Required Fields & Numeric Integrity:** Confirm `rate` and `converted_amount` exist as finite numbers with `rate > 0` and `converted_amount >= 0`. If either field is missing or invalid, treat the response as invalid and fail clearly.
2. **Arithmetic & Inverse Check:** Compute `expected_unrounded = amount * rate` and verify agreement with `converted_amount` within standard decimal rounding (for example `100 * 1.0704 = 107.04`). Compute `inverse_rate = 1 / rate` and display both pair conventions explicitly:
   - `1 <from> = <rate> <to>`
   - `1 <to> = <inverse_rate> <from>`
3. **Date & Staleness Checks:** Extract `rate_date` (using `date` only if `rate_date` is absent) in `YYYY-MM-DD` format; fail cleanly if missing or unparseable. Validate calendar awareness:
   - **Weekends vs. ECB Holidays:** Flag any Saturday or Sunday `rate_date`, since authentic ECB reference rates publish only on ECB target business days. A Monday–Friday weekday proves only that the date is not a weekend — it does **not** establish that the date is not an official ECB publication holiday (such as TARGET closing days). Do **not** claim independent ECB business-day verification unless independently verified against an authoritative ECB holiday schedule.
   - **No Stale or Future Mislabeling:** Always label the rate explicitly with its returned `rate_date` (`as of <rate_date>`). **Never present a prior-day (stale), weekend, or future-dated fixing as today's live rate.** If `rate_date` is after the current UTC date or noticeably stale relative to the current date, surface a clear warning.
4. **ECB Provenance Verification:** Require and report the actual provenance metadata returned by the response: `rate_source` (verified pattern: `"ECB euro reference rate"`), `_meta.provenance.source` (verified pattern: `"ecb.europa.eu"`), and when present `_meta.provenance.attribution` and `_meta.provenance.fetched_at`. If required provenance metadata is missing or contradicts ECB sourcing, flag the provenance gap transparently instead of claiming ECB provenance.
5. **Verbatim Provider Error Handling:** On provider errors, network failures, unsupported currency rejections, invalid amounts, or missing/contradictory provenance/rate fields, report the exact failure reason returned and **never substitute guessed, cached, or synthetic values**.

---

## 3. Empirical Benchmarks & Forecasting Methodology

Load supporting text files dynamically on demand using `get_skill` (`slug` plus `file` path) before citing specific methodology details or model comparisons:

- `references/forecasting_methodology.md` — Causal 7-feature pipeline (`lookback = 3`), expanding-window chronological walk-forward rules, training-only feature scaling, winner's-curse bias explanation, and production default rationale for `PersistenceForecaster`.
- `references/phase_2g_model_comparison.csv` — Expanding walk-forward evaluation (`989` validation folds per pair) comparing `PersistenceForecaster`, `MeanForecaster`, `LinearRegressionForecaster`, and `RidgeRegressionForecaster` across `EUR/USD`, `USD/INR`, and `GBP/USD`.
- `references/phase_2i_model_comparison.csv` — Independent chronological `70% / 15% / 15%` split (`699` train / `150` validation / `150` untouched test) isolating validation selection optimism from test accuracy.
- `references/phase_2k_model_comparison.csv` — `23` candidate configurations per pair (`69` rows total across `baseline_return`, `baseline_level`, `control_level`, `ml_return_univariate`, and `ml_return_cross_pair`) evaluated on reconstructed exchange-rate levels against pre-committed thresholds (`>= +2.0%` MAE improvement, `>= +0.5%` RMSE improvement, Diebold-Mariano / Clark-West `p < 0.05`).

Methodology and empirical rules to preserve strictly:

- Keep **`PersistenceForecaster`** (`next_rate = last_observed_rate`, equivalent to zero predicted log-return) as the verified production default.
- State clearly that across Phases 2G, 2I, and 2K, **no linear, regularized, return-space, or cross-pair model demonstrated proven, statistically significant predictive superiority over `PersistenceForecaster`** (`0 / 3` pairs cleared Phase 2K's pre-committed test thresholds).
- When discussing a baseline next-step expectation derived from an observed spot rate, label it explicitly as a **model-generated Persistence baseline (`target_date: null`)**, distinct from historical observations and market certainty.

---

## 4. Mandatory Financial Communication Standards

1. **Observed vs. Model-Generated Separation:** Separate **observed** API conversion data (`rate`, `converted_amount`, `rate_date`, `rate_source`, `_meta.provenance`) and archived research observations from **model-generated** outputs (`PersistenceForecaster` baseline assumptions) and empirical benchmark errors.
2. **Non-Executable Fixing Disclosure:** Clarify that ECB daily euro reference rates are informational single-daily fixings, not live tradable bid/ask forex quotes or retail wire rates.
3. **Unknown Future Dates (`target_date = null`):** Never invent a future publication calendar date across weekends or ECB closing holidays.
4. **Honest Capability Boundaries:** If asked for **live historical FX analysis**, **multi-pair historical live analysis**, or retraining ML models on live date ranges, state clearly that those capabilities are **unavailable** in this skill because no verified live historical FX tool is enabled, and offer either a live point-in-time conversion via `api:strale.io.x402.currency-convert` (noting `EUR/USD` is the sole independently live-tested pair) or empirical `2023–2026` benchmark results from `references/`.
5. **Informational Only:** Present exchange-rate conversions, volatility concepts, and historical model benchmarks solely for technical and financial analysis, never as investment or trading advice.
