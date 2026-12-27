# UNSW-NB15 Dataset Documentation

## Source & Schema
- **Source**: Public UNSW-NB15 partitioned CSVs (`Mireu-Lab/UNSW-NB15`: `train.csv` = 82,332 rows, `test.csv` = 175,341 rows; combined = **257,673 rows**, 45 columns).
- **Columns Dropped Before Modeling**:
  - `id` (sequential row index — dropped to prevent index leakage)
  - `attack_cat` (multi-class attack family text — dropped from features because `"Normal"` directly encodes the target `label`)
- **Target Label Mapping**:
  - `label = 0`: `Normal` (93,000 raw rows)
  - `label = 1`: `Attack` (164,673 raw rows across 9 families: `Generic` 58,871, `Exploits` 44,525, `Fuzzers` 24,246, `DoS` 16,353, `Reconnaissance` 13,987, `Analysis` 2,677, `Backdoor` 2,329, `Shellcode` 1,511, `Worms` 174).

## Missing Values, Conflicting Labels & 12-Feature Deduplication
- **Explicit `NaN` nulls**: `0` in both raw CSVs.
- **Placeholder strings**: `service == '-'` appears in **141,321** out of 257,673 raw rows (54.8%) for unidentified services (normalized to `'UNKNOWN'` during preprocessing).
- **Conflicting Labels on 12 Model Features**: Grouping all `257,673` raw rows by the 12 model features (`UNSW_REDUCED_COLS`) yields `140,180` unique groups, of which **`634` groups (`5,931` rows: `189` exact 50/50 ties, `445` majority-skewed)** have both `label=0` and `label=1`. All `634` conflicting groups are dropped before splitting.
- **Deduplication on 12 Model Features**: Dropping remaining duplicates on `UNSW_REDUCED_COLS` removes `112,196` non-conflicting duplicate rows, leaving **`139,546` clean unique 12-feature rows**.

## Reproducible Splits & Subsampling
- `scripts/prepare_unsw_nb15.py` takes a **stratified subsample of 40,000 clean rows** (`random_state=42`) and performs a **stratified 70 / 15 / 15 split** with zero 12-feature overlap across splits:
  - `data/unsw_nb15/splits/train.csv`: **28,000 rows** (`16,112` Normal / `11,888` Attack, 42.46% positive)
  - `data/unsw_nb15/splits/val.csv`: **6,000 rows** (`3,452` Normal / `2,548` Attack, 42.47% positive)
  - `data/unsw_nb15/splits/test.csv`: **6,000 rows** (`3,453` Normal / `2,547` Attack, 42.45% positive)

## 12 Model Features (UNSW_REDUCED_COLS)
`sttl`, `ct_state_ttl`, `tcprtt`, `dttl`, `ct_srv_dst`, `ackdat`, `dload`, `ct_dst_src_ltm`, `synack`, `dinpkt`, `sbytes`, `rate`.

## Limitations
- **Lab-captured benchmark**: UNSW-NB15 was generated in a 2015 cyber-range testbed (IXIA PerfectStorm) and does not reflect modern encrypted enterprise traffic.
- **Conflict Exclusion**: Dropping the `634` conflicting 12-feature groups (`5,931` rows) removes genuinely ambiguous flows whose 12-feature projection does not uniquely determine attack vs. normal.
