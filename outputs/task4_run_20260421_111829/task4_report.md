# Task 4 Report

- Runtime (minutes): 9.7
- Implemented models: `CustomCNN`, `CustomTransformer`

## Techniques imported from Task 3c
- CNN source: `exp02_resnet18_aug_strong` (aug=strong, scheduler=False, weighted_loss=False, weighted_sampler=False, tta=False)
- Transformer source: `exp06_vit_b16_control` (aug=none, scheduler=False, weighted_loss=False, weighted_sampler=False, tta=False)

## Base custom models
- custom_cnn: test_f1=0.8000, result_f1=0.7301, test_acc=0.8006, result_acc=0.7341
- custom_transformer: test_f1=0.6443, result_f1=0.6092, test_acc=0.6503, result_acc=0.6243

## Improved custom models
- custom_cnn: test_f1=0.6907, result_f1=0.6058, test_acc=0.6936, result_acc=0.6098
- custom_transformer: test_f1=0.5766, result_f1=0.5938, test_acc=0.5780, result_acc=0.6040

## Comparison vs Task 2
- custom_cnn vs resnet18: delta_test_f1=-0.1567, delta_result_f1=-0.2121
- custom_transformer vs vit_b_16: delta_test_f1=-0.3268, delta_result_f1=-0.3268

## Comparison vs Task 3
- custom_cnn vs resnet18 (exp02_resnet18_aug_strong): delta_test_f1=-0.2747, delta_result_f1=-0.3480
- custom_transformer vs vit_b_16 (exp06_vit_b16_control): delta_test_f1=-0.4031, delta_result_f1=-0.3802
