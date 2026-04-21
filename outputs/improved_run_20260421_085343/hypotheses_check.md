# Проверка гипотез (Task 3)

| Hypothesis | Experiment | Model | Family | Delta test F1 | Delta result F1 | Status |
|---|---|---|---|---:|---:|---|
| H0 | exp01_resnet18_control | resnet18 | cnn | 0.0000 | 0.0000 | not_confirmed |
| H1 | exp02_resnet18_aug_strong | resnet18 | cnn | 0.0087 | 0.0115 | confirmed |
| H2 | exp03_resnet18_lr_scheduler | resnet18 | cnn | -0.0058 | -0.0173 | not_confirmed |
| H3 | exp04_resnet18_weighted | resnet18 | cnn | -0.0087 | -0.0117 | not_confirmed |
| H4 | exp05_efficientnet_b0 | efficientnet_b0 | cnn | -0.0173 | -0.0231 | not_confirmed |
| H0 | exp06_vit_b16_control | vit_b_16 | transformer | 0.0087 | 0.0380 | confirmed |
| H5 | exp07_vit_b16_scheduler | vit_b_16 | transformer | -0.0058 | 0.0031 | not_confirmed |
| H6 | exp08_swin_t | swin_t | transformer | 0.0087 | 0.0062 | confirmed |
| H7 | exp09_resnet18_tta | resnet18 | cnn | 0.0057 | -0.0176 | not_confirmed |
| H7 | exp10_swin_t_tta | swin_t | transformer | -0.0029 | 0.0120 | not_confirmed |
