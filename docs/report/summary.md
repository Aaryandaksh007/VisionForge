# VisionForge QA — evaluation summary

- Tasks evaluated: 72
- Models: glm-4.6v, glm-5.3-flash
- Best answer accuracy: glm-4.6v (0.750)

## Per model

- **glm-4.6v** — reward 0.781, answer accuracy 0.750, schema compliance 1.000
- **glm-5.3-flash** — reward 0.731, answer accuracy 0.736, schema compliance 1.000

## Failure taxonomy

- glm-4.6v: reference_comparison 9 (36%), abstention_false_positive 5 (20%), defect_classification 4 (16%), defect_detection_miss 2 (8%), spatial_topological 2 (8%), orientation_reasoning 2 (8%), counting 1 (4%)
- glm-5.3-flash: reference_comparison 7 (23%), abstention_false_positive 5 (17%), bbox_localization 5 (17%), defect_detection_miss 4 (13%), spatial_topological 4 (13%), defect_classification 3 (10%), counting 1 (3%), orientation_reasoning 1 (3%)

## Hallucination on defect-free boards

- glm-4.6v: 1.00 false-positive rate (n=5)
- glm-5.3-flash: 1.00 false-positive rate (n=5)

## Defect identification: clean vs defective boards

- glm-4.6v: clean-board false positives 1.00 (n=5), defective-board accuracy 0.50 (n=4)
- glm-5.3-flash: clean-board false positives 1.00 (n=5), defective-board accuracy 0.00 (n=4)
