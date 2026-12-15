# Usage Report
- Model: None (Deterministic Rule-based Agent)
- Optimization: scipy.optimize.linprog (Linear Programming)
- Runtime: ~2 minutes for 500 cases
- Determinism: Fully deterministic (with Greedy fallback)

## Pipeline
1. Read marketing_requests.csv (500 cases).
2. Filter eligible scopes, campaign ads, deliveries/outcomes/secondary up to as_of.
3. Extract net_value constraints via Regex (if applicable).
4. Use Linear Programming to optimize budget allocation under strict ad_cap and scope_cap constraints.
5. Emit required JSON columns and propose A/B tests if evidence is pending.
