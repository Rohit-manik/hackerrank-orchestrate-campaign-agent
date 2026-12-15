# Evaluator Report

Run: python code\evaluator.py

## Checks
1. Budget reconciliation: sum(allocation_usd) + unallocated_budget_usd == budget_usd per case.
2. JSON validity: every _json column parses as a list.
3. Row count: exactly 500 rows.

## Result on full scored run
- rows = 500
- budget_mismatch = 0
- pass_rate = 100.0%
