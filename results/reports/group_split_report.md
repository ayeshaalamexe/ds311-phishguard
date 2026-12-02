# Domain-grouped split

```json
{
  "seed": 42,
  "method": "GroupShuffleSplit twice on registered_domain; no domain is shared by partitions",
  "train": {
    "rows": 166442,
    "legitimate": 94592,
    "phishing": 71850,
    "legitimate_pct": 56.8318,
    "phishing_pct": 43.1682
  },
  "val": {
    "rows": 32169,
    "legitimate": 19920,
    "phishing": 12249,
    "legitimate_pct": 61.923,
    "phishing_pct": 38.077
  },
  "test": {
    "rows": 36759,
    "legitimate": 20338,
    "phishing": 16421,
    "legitimate_pct": 55.3279,
    "phishing_pct": 44.6721
  },
  "index_overlap": {
    "train_val": 0,
    "train_test": 0,
    "val_test": 0
  },
  "domain_overlap": {
    "train_unique": 119327,
    "test_unique": 25571,
    "test_domains_seen_in_train": 0
  }
}
```
