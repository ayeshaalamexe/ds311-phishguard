# Train / Validation / Test Split

- Seed: **42**
- Method: stratified 70/15/15 via two sklearn train_test_split calls on the derived is_phishing target; duplicate URLs removed before splitting
- Duplicate URLs were removed before splitting; no URL or index appears in two partitions.

| Partition | Rows | Legitimate | Phishing | Legitimate % | Phishing % |
|---|---:|---:|---:|---:|---:|
| Total | 235,370 | 134,850 | 100,520 | 57.2928 | 42.7072 |
| Train (70%) | 164,759 | 94,395 | 70,364 | 57.2928 | 42.7072 |
| Validation (15%) | 35,305 | 20,227 | 15,078 | 57.2922 | 42.7078 |
| Test (15%) | 35,306 | 20,228 | 15,078 | 57.2934 | 42.7066 |

## Leakage checks

- Index overlap: `{'train_val': 0, 'train_test': 0, 'val_test': 0}`
- Duplicate-URL overlap: `{'train_val': 0, 'train_test': 0, 'val_test': 0}`
- Test domains: 27,312; seen in training:
  2,364
  (8.656%).
- Test rows whose registered domain also occurs in training:
  10,270.

The random split is the primary evaluation protocol.  A separate domain-grouped
split (below) tests generalisation to unseen registered domains.

## Files

- `data\splits\split_indices.csv`
- `data\splits\train.parquet`
- `data\splits\val.parquet`
- `data\splits\test.parquet`
