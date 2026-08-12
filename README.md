# One-sample proportion test — Male share of employment in Colombia

**Question:** Is the proportion of men among employed workers in Colombia greater than 50%?

Each employed person is a binary outcome (`Woman = 0`, `Man = 1`), so the male
share of employment is a population proportion `p`. We test it with a
**one-sample proportion z-test**.

```
H0: p = 0.50      (men are at most half of employed workers)
Ha: p > 0.50      (men are the majority)              one-sided, alpha = 0.05
```

Test statistic:

```
z = (p_hat - p0) / sqrt( p0 (1 - p0) / n ) ,   p0 = 0.50
```

Reject `H0` when the one-sided p-value `P(Z >= z) < alpha`. An exact binomial
test is reported as a cross-check.

## Data

DANE GEIH "Total nacional" employed population by sex (`Población ocupada`),
moving-quarter series, quarter-ends **Mar-2007 .. Apr-2026** (230 quarters).
The original file is `colombia_labor_market_by_sex.numbers`; the men/women
employed series were exported to `colombia_employed_by_sex.csv` (values in
**thousands of persons**) so the analysis is reproducible without Apple Numbers.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python proportion_test.py
```

## Result

| Test                 | p_hat  | z        | p-value | Decision   |
|----------------------|--------|----------|---------|------------|
| Latest (Apr-2026)    | 57.94% | 781.5    | ~0      | Reject H0  |
| Pooled (all quarters)| 59.10% | 12,469.6 | ~0      | Reject H0  |

The male share is above 50% in **all 230 quarters** (min 57.63%, mean 59.17%,
max 62.12%). We reject `H0`: the proportion of men among employed workers in
Colombia is **significantly greater than 50%**.

> Caveat: these are population-level estimates (n in the millions), so the
> z-test is extremely powerful and flags any true departure from 50%. The
> substantive takeaway is that men are consistently the majority of employed
> workers in Colombia.

See `male_share.png` for the quarterly male share vs the 50% threshold.
