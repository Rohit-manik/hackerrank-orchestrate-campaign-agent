# Orchestrate Dec-2026 - Campaign Allocation Agent

## Setup
pip install pandas numpy

## Run
python code\main.py
python code\evaluator.py

## Approach
- Loads all SQLite tables via schema introspection
- Per case: pulls eligible scopes, campaign ads, deliveries/outcomes/secondary visible at as_of
- Ranks (ad, scope) pairs by cost per qualifying outcome
- Greedy allocation under ad remaining_capacity, scope max_spend_usd, and total budget
- Emits decision_metrics, comparisons (from ab_tests), evidence_refs

## Reproducibility
Deterministic. Same dataset -> identical output.csv.
