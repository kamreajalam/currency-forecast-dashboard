---
name: currency-intelligence-agent
description: Daily reference-rate currency conversion, historical trend analysis, and evaluated machine learning exchange rate forecasting agent.
version: 0.1.0
status: in-development
author: Md Kamreaj Alam
tags:
  - finance
  - forex
  - currency-conversion
  - forecasting
  - machine-learning
---

# Currency Intelligence Agent

## Overview
Currency Intelligence Agent is an in-development skill specification designed to provide automated foreign exchange (Forex) reference data, conversion calculations, and next-day rate forecasting tools for AI agents and LLM orchestration workflows.

## Intended Purpose
When implemented, this skill is planned to enable autonomous agents to:
1. Retrieve official daily reference exchange rates across major global currencies using authoritative central bank reference data (European Central Bank via Frankfurter).
2. Calculate currency conversions based on daily reference rates without relying on private third-party API keys.
3. Access historical exchange rate trajectories and summary metrics.
4. Generate machine learning-based next-day rate forecasts accompanied by transparent historical evaluation metrics (MAE and RMSE).

## Planned Capabilities (Under Active Development)
> [!IMPORTANT]
> **Implementation Status: In Development**  
> All listed tool interfaces are specifications under active development. No agent tools are currently operational.

The following capabilities are planned for implementation:
- **`get_exchange_rate(base, target)`**: Retrieve the latest daily reference exchange rate for a given currency pair.
- **`convert_currency(amount, base, target)`**: Calculate currency conversion based on the latest available reference rate.
- **`get_historical_rates(base, target, days)`**: Fetch historical time-series reference data for trend visualization and technical analysis.
- **`forecast_next_day_rate(base, target)`**: Run an evaluated machine learning pipeline to estimate the next-day exchange rate alongside historical model evaluation metrics (MAE and RMSE).
