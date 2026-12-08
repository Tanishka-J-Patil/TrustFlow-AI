# UNSW-NB15 Dataset Documentation

## Source & Schema
- **Source**: Public UNSW-NB15 partitioned CSVs (`Mireu-Lab/UNSW-NB15`: `train.csv` = 82,332 rows, `test.csv` = 175,341 rows; combined = **257,673 rows**, 45 columns).
- **Columns Dropped Before Modeling**:
  - `id` (sequential row index — dropped to prevent index leakage)
  - `attack_cat` (multi-class attack family text — dropped from features because `"Normal"` directly encodes the target `label`)
- **Target Label Mapping**:
  - `label = 0`: `Normal` (93,000 raw rows)
  - `label = 1`: `Attack` (164,673 raw rows across 9 families: `Generic` 58,871, `Exploits` 44,525, `Fuzzers` 24,246, `DoS` 16,353, `Reconnaissance` 13,987, `Analysis` 2,677, `Backdoor` 2,329, `Shellcode` 1,511, `Worms` 174).

## Missing Values & Deduplication
- **Explicit `NaN` nulls**: `0` in both raw CSVs.
- **Placeholder strings**: `service == '-'` appears in **141,321** out of 257,673 raw rows (54.8%) for unidentified services (normalized to `'UNKNOWN'` during preprocessing).
- **Cross-Split Duplicate Leakage Removal**: Ignoring `id`, `attack_cat`, and `label`, the combined dataset contains **103,989 duplicate feature vectors**. Dropping duplicates (`keep='first'`) leaves **153,684 unique rows**.

## Reproducible Splits & Subsampling
- Because 153,684 rows × 100+ model fits is heavy for local iteration, `scripts/prepare_unsw_nb15.py` takes a **stratified subsample of 40,000 deduplicated rows** (`random_state=42`) and performs a **stratified 70 / 15 / 15 split**:
  - `data/unsw_nb15/splits/train.csv`: **28,000 rows** (`15,604` Normal / `12,396` Attack, 44.27% positive)
  - `data/unsw_nb15/splits/val.csv`: **6,000 rows** (`3,343` Normal / `2,657` Attack, 44.28% positive)
  - `data/unsw_nb15/splits/test.csv`: **6,000 rows** (`3,344` Normal / `2,656` Attack, 44.27% positive)

## TRAIN-Only Feature Selection (Reduced 12-Feature Schema)
All preprocessing statistics (medians, `[0.5%, 99.5%]` clip bounds, top-K categories, StandardScaler mean/std) and feature importance rankings are fit **exclusively on the 28,000-row TRAIN split**:
1. `sttl` (0.0902)
2. `ct_state_ttl` (0.0730)
3. `tcprtt` (0.0518)
4. `dttl` (0.0505)
5. `ct_srv_dst` (0.0455)
6. `ackdat` (0.0452)
7. `dload` (0.0441)
8. `ct_dst_src_ltm` (0.0440)
9. `synack` (0.0422)
10. `dinpkt` (0.0353)
11. `sbytes` (0.0337)
12. `rate` (0.0318)

## Limitations
- **Synthetic/lab-captured benchmark**: UNSW-NB15 was generated in a 2015 cyber range testbed (IXIA PerfectStorm) and does not reflect modern encrypted enterprise traffic or zero-day protocols.
- **Subsampling & Deduplication**: Deduplicating removes repeated flow bursts (e.g., `Generic` DNS floods), shifting class balance from 63.9% Attack (raw) to 44.3% Attack (deduplicated).
- **Schema Separation**: UNSW-NB15 features are completely distinct from the 12-feature synthetic Demo schema (`trustflow_cybersecurity_event_dataset_2000_full.csv`), so the two pipelines are never mixed or mapped onto each other.
