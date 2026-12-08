# Choosing Metrics for the YOLOv8n-P2 App

## Recommendation

Use **mAP@0.50:0.95 (mAP50-95)** as the primary metric for comparing detection accuracy. Treat the app's **5-second response-time target as a separate performance requirement**, not as an accuracy metric.

For a traffic-sign app, also report:

- **Recall**: how many real signs the model finds. Low recall means signs are missed.
- **Precision**: how many of the model's detections are correct. Low precision means more false alarms.
- **End-to-end latency**: how long the user waits for a result.
- **Per-class recall**: whether the model misses particular sign types, especially rare ones.

No single metric proves that a model is reliable for every user or situation. The recommended decision rule is: select for strong validation mAP50-95, check that recall and precision are acceptable for the app, and require the latency target to be met on the hardware where the app will run.

## What mAP50-95 measures

For each sign class, average precision (AP) summarizes the precision-recall trade-off as the detection confidence threshold changes. A predicted box counts as a correct match only if it overlaps the labeled box enough, measured using intersection over union (IoU).

mAP50-95 averages AP across IoU thresholds from 0.50 to 0.95 in steps of 0.05, then averages across classes. This makes it a stricter overall detection score than mAP@0.50 alone: a model needs to find objects and localize their boxes reasonably well, not merely overlap them loosely.

In plain language, **mAP50-95 is a standard summary of how well the detector finds and locates signs across classes and levels of box-matching strictness**. A higher score is better, but it does not tell us how fast the app responds or whether every rare class performs well.

## Why the 5-second target is separate

The 5-second limit measures **latency**: the time between a user submitting an image and the app showing its result. It does not measure detection accuracy. A model can be accurate but too slow, or fast but inaccurate.

For single-image requests, measure end-to-end latency with batch size 1 on the intended deployment hardware. Include image loading/preprocessing, inference, postprocessing, and the time needed to return or display the result. Run many requests after a warm-up and report:

- **p95 latency**: 95% of requests finish within this time.
- **Percentage completed within 5 seconds**: directly shows how often the app meets its target.

If the requirement is that nearly every request must finish within 5 seconds, report the observed maximum and any timeouts as well; p95 alone does not guarantee that. Benchmarking on a Kaggle GPU does not establish latency on a user's computer or phone—the deployment hardware matters.

For video or webcam use, measure processing time per frame or frames per second on the target device. A 5-second-per-image result is not a real-time video guarantee.

## Interpreting the current P2 test results

The current evaluation logs report these results on the test set:

| Training run | Precision | Recall | mAP@0.50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Training batch 8, GPU 0 | 0.9323 | 0.8851 | 0.9609 | 0.7633 |
| Training batch 16, GPUs 0 and 1 | 0.9188 | 0.9019 | 0.9583 | **0.7700** |

By the chosen primary metric, the batch-16-trained run is ahead by 0.0067 (0.67 percentage points) in mAP50-95. It also has higher recall, while the batch-8-trained run has higher precision and mAP@0.50. This is a small difference from one run per configuration, not enough to conclude that batch 16 is generally better. The training batch and device setup both differ, so this is not a controlled comparison of batch size alone.

See the [batch-8 test log](../results/logs/eval_yolov8n_p2_batch8_1_log.txt) and [batch-16 test log](../results/logs/eval_yolov8n_p2_batch16_2_log.txt). Use the validation split to choose a model; keep the test split for final reporting rather than repeatedly tuning against it.

## Simple explanation for a teacher

> I use mAP@0.50:0.95 as the main accuracy metric because it measures both whether the model detects traffic signs and how accurately it places the bounding boxes, across ten IoU thresholds and the sign classes. I report precision and recall as supporting metrics: precision describes false detections, while recall describes missed signs. The app's 5-second response target is measured separately using end-to-end latency on the target hardware; it is not part of mAP. I would select a model using validation results, check its class-level recall, and report its final test results only after selection.

## How to make the comparison more reliable

1. Keep the train/validation/test split and evaluation settings fixed across models.
2. Select checkpoints using validation results, not test results.
3. Measure latency on the intended deployment device with batch size 1 for single-image use.
4. Inspect per-class precision and recall, not only the overall average; rare classes can be hidden by aggregate scores.
5. If resources allow, repeat each training configuration with multiple seeds and report the mean and standard deviation. This helps show whether a small score difference is consistent or may be due to training randomness.
