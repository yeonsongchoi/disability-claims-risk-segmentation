# Data Directory

This directory stores the anonymized, cleaned datasets generated for reproducible analysis and dashboarding.

## Files (`data/processed/`)

- **`claims_clean.csv`** — 5,370 cleaned claim-level disability records (1984–2017) with engineered demographic, duration, disability intensity, channel, and financial exposure features.
- **`customers_segmented.csv`** — 4,760 contract-level customer records aggregated from `claims_clean.csv`, enriched with both K-Means (`k=4`) and Ward Hierarchical (`k=4`) customer segment assignments.

See [`docs/data_dictionary.md`](../docs/data_dictionary.md) for complete column definitions, units, and business rules.
