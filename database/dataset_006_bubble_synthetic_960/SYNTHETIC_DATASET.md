# dataset_006_bubble_synthetic_960

Derived from dataset_005_960_augmented. The base dataset was copied, and QA-approved real-bubble composites were appended only to train.

- valid and test are byte-for-byte copies of dataset_005
- synthetic images must not be augmented again in Roboflow
- stale Ultralytics labels.cache files were removed
- see synthetic_manifest.csv and build_summary.json for provenance
