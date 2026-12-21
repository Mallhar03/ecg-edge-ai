# Project Label Mapping & AAMI EC57 Review

> **This project is not clinically validated and must not be used to guide patient care.** The descriptions on this page are a software-validation checklist, not clinical advice.

The project uses five internal output labels (`Normal`, `Supraventricular`, `Ventricular`, `Bundle_Branch_Block`, `Paced_Other`). The implementation and historical descriptions have **not** been independently verified as an AAMI EC57-compliant taxonomy. Do not describe the model as EC57-compliant, or interpret its output labels as diagnoses, until the mapping has been reviewed against the applicable standard and source annotations.

## Required label-map review

Before reporting results:

1. Define the intended task and whether each example is a beat, rhythm, or recording.
2. Record the exact annotation symbols included in each output class, excluded symbols, and how ambiguous or multiple annotations are handled.
3. Check that mapping against an authoritative copy of the applicable AAMI EC57 requirements and the dataset's annotation documentation.
4. Add tests for every included, excluded, and unmapped symbol. Unmapped annotations must not silently become a normal label.
5. Report class support and exclusions by patient/record, including classes absent from a split.

## Patient independence and leakage checks

Do not assume that a split is patient-disjoint because a configuration or document names it so. For each experiment, save and review the exact record/subject IDs assigned to training, validation, and test. Confirm that:

- no patient appears in more than one partition;
- preprocessing statistics are fitted on training data only;
- augmentation is applied only to training data;
- thresholds and model choices are selected using training/validation data, never the final test set; and
- the final test partition is evaluated once after the protocol is fixed.

Historical split descriptions, metrics, and numeric claims in older project materials are not evidence of these checks having passed. Reproduce the protocol and preserve machine-readable split manifests before relying on them.
