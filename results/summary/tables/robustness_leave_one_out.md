| regime | protocol | BQR strict | BQR fixed 25% | worst-model rate | selected |
|---|---|---|---|---|---|
| h20_high | naive_kfold | 0.00 | 1.00 | 0.00 | gbm_deep_all:30 |
| h20_high | walk_forward | 0.00 | 0.03 | 0.00 | ridge_fast_a1:22, gbm_deep_all:1, ridge_all_a1e6:5, ridge_all_a1e4:1, ridge_all_a100:1 |
| h20_high | purged_kfold | 0.00 | 0.03 | 0.00 | ridge_fast_a1:20, gbm_deep_all:1, ridge_all_a100:3, ridge_all_a1e6:3, ridge_all_a1e4:2, gbm_shallow_all:1 |
| h20_high | cpcv | 0.00 | 0.03 | 0.00 | ridge_fast_a1:21, gbm_deep_all:1, ridge_all_a1e6:4, gbm_shallow_all:2, ridge_all_a1e4:2 |
| h20_low | naive_kfold | 0.00 | 0.00 | 0.00 | ridge_fast_a1:24, ridge_all_a1e4:1, ridge_all_a100:5 |
| h20_low | walk_forward | 0.00 | 0.00 | 0.00 | ridge_fast_a1:29, ridge_all_a100:1 |
| h20_low | purged_kfold | 0.00 | 0.00 | 0.00 | ridge_fast_a1:28, ridge_all_a1e6:1, ridge_all_a100:1 |
| h20_low | cpcv | 0.00 | 0.00 | 0.00 | ridge_fast_a1:28, ridge_all_a1e4:1, ridge_all_a1e6:1 |
| h5_high | naive_kfold | 0.00 | 1.00 | 0.00 | gbm_deep_all:30 |
| h5_high | walk_forward | 0.00 | 0.00 | 0.00 | ridge_fast_a1:23, ridge_all_a100:3, ridge_all_a1e6:3, ridge_all_a1e4:1 |
| h5_high | purged_kfold | 0.00 | 0.00 | 0.00 | ridge_fast_a1:25, ridge_all_a1e4:2, ridge_all_a1e6:3 |
| h5_high | cpcv | 0.00 | 0.00 | 0.00 | ridge_fast_a1:28, ridge_all_a1e6:2 |
| h5_low | naive_kfold | 0.00 | 0.00 | 0.00 | ridge_fast_a1:25, ridge_all_a100:4, ridge_all_a1e4:1 |
| h5_low | walk_forward | 0.00 | 0.00 | 0.00 | ridge_fast_a1:27, ridge_all_a100:2, ridge_all_a1e6:1 |
| h5_low | purged_kfold | 0.00 | 0.00 | 0.00 | ridge_fast_a1:27, ridge_all_a100:2, ridge_all_a1e6:1 |
| h5_low | cpcv | 0.00 | 0.00 | 0.00 | ridge_fast_a1:27, ridge_all_a1e6:2, ridge_all_a1e4:1 |
