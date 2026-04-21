# MAI-CYB-PHI-SYS

Установка датасета:

```bash
curl -L -o ./dataset.zip https://www.kaggle.com/api/v1/datasets/download/gmlmrinalini/manwomandetection && unzip dataset.zip
```

## Baseline:

Установка зависимостей:

```bash
python3 -m venv .venv
./venv/bin/python -m pip install -r requirements.txt
```

Скрипт обучения и оценки:

```bash
./venv/bin/python scripts/train_torchvision_baselines.py \
  --data-dir dataset \
  --output-dir outputs
```

По умолчанию запускаются 2 модели:
- `resnet18` (CNN)
- `vit_b_16` (Transformer)

Метрики считаются на:
- `test` (подбор лучшего чекпоинта по `F1-macro`)
- `result` (финальная однократная оценка)

## Improved Baseline

Полный запуск всех экспериментов:

```bash
./venv/bin/python scripts/run_improved_baseline.py \
  --data-dir dataset \
  --output-dir outputs \
  --baseline-summary outputs/baseline_run_20260421_080418/summary.csv
```

Быстрый sanity-запуск:

```bash
./venv/bin/python scripts/run_improved_baseline.py --fast
```

Запуск выбранных экспериментов:

```bash
./venv/bin/python scripts/run_improved_baseline.py \
  --experiment-ids exp03_resnet18_lr_scheduler,exp08_swin_t
```

## Implementation

Полный запуск:

```bash
./venv/bin/python scripts/run_task4_custom_models.py \
  --data-dir dataset \
  --output-dir outputs \
  --task2-summary outputs/baseline_run_20260421_080418/summary.csv \
  --task3-baseline-vs-improved outputs/improved_run_20260421_085343/baseline_vs_improved.csv \
  --task3-experiments-summary outputs/improved_run_20260421_085343/experiments_summary.csv
```

Быстрый sanity-запуск:

```bash
./venv/bin/python scripts/run_task4_custom_models.py --fast
```

## Общий отчет по результатам

### 1) Результаты пункта 2 (Baseline)

| Модель | test F1-macro | result F1-macro | test Acc | result Acc |
|---|---:|---:|---:|---:|
| `resnet18` | 0.9566 | 0.9422 | 0.9566 | 0.9422 |
| `vit_b_16` | 0.9711 | 0.9360 | 0.9711 | 0.9364 |

Кратко:
- На `test` лучше `vit_b_16`.
- На `result` лучше `resnet18` по F1/Accuracy.

### 2) Результаты пункта 3 (Improved Baseline)

Лучшие конфигурации по семействам:
- CNN: `exp02_resnet18_aug_strong` (`resnet18` + `strong` аугментации).
- Transformer: `exp06_vit_b16_control` (контрольный `vit_b_16`).

Сравнение с baseline из пункта 2:

| Family | Baseline model | Improved model | Δ test F1 | Δ result F1 | Δ test Acc | Δ result Acc |
|---|---|---|---:|---:|---:|---:|
| CNN | `resnet18` | `resnet18` (`exp02`) | +0.0087 | +0.0115 | +0.0087 | +0.0116 |
| Transformer | `vit_b_16` | `vit_b_16` (`exp06`) | +0.0087 | +0.0380 | +0.0087 | +0.0376 |

Проверка гипотез (`hypotheses_check.csv`):
- Подтвердилась: сильная аугментация для `resnet18` (H1).
- Подтвердились: `vit_b_16` контрольный запуск и `swin_t` как альтернатива (H0/H6).
- Не подтвердились в этом прогоне: LR/scheduler для `resnet18`, балансировка классов, `efficientnet_b0`, TTA в используемой конфигурации.

### 3) Результаты пункта 4 (Самостоятельные модели)

#### 3.1 Custom base

| Модель | test F1-macro | result F1-macro | test Acc | result Acc |
|---|---:|---:|---:|---:|
| `custom_cnn` | 0.8000 | 0.7301 | 0.8006 | 0.7341 |
| `custom_transformer` | 0.6443 | 0.6092 | 0.6503 | 0.6243 |

Сравнение с пунктом 2 (`task4_vs_task2.csv`):
- `custom_cnn` vs `resnet18`: `Δ result F1 = -0.2121`, `Δ result Acc = -0.2081`.
- `custom_transformer` vs `vit_b_16`: `Δ result F1 = -0.3268`, `Δ result Acc = -0.3121`.

#### 3.2 Custom improved

Импортированные техники:
- Для CNN взята конфигурация `exp02`: `strong` аугментации.
- Для Transformer взята конфигурация `exp06`: фактически контрольный режим без дополнительных техник.

Результаты:

| Модель | test F1-macro | result F1-macro | test Acc | result Acc |
|---|---:|---:|---:|---:|
| `custom_cnn` (improved) | 0.6907 | 0.6058 | 0.6936 | 0.6098 |
| `custom_transformer` (improved) | 0.5766 | 0.5938 | 0.5780 | 0.6040 |

Сравнение с пунктом 3 (`task4_vs_task3.csv`):
- `custom_cnn` vs improved CNN (`resnet18`, `exp02`): `Δ result F1 = -0.3480`, `Δ result Acc = -0.3439`.
- `custom_transformer` vs improved Transformer (`vit_b_16`, `exp06`): `Δ result F1 = -0.3802`, `Δ result Acc = -0.3699`.

### 4) Итоговые выводы

1. Лучшие итоговые результаты в проекте получены в пункте 3 (improved baseline на `torchvision`), а не в custom-реализациях.
2. На данном наборе данных наиболее устойчивое улучшение дало усиление аугментаций для CNN (`resnet18`).
3. Самостоятельные модели из пункта 4 заметно уступают baseline/improved (особенно `custom_transformer`), что указывает на недостаточную мощность архитектуры и/или режим обучения для уровня предобученных моделей.
4. Перенос техник из п.3 в текущем виде не привел к улучшению custom-моделей; техники, эффективные для предобученных `torchvision`-моделей, не гарантируют прирост для моделей, обучаемых с нуля.
5. Практически оптимальным решением по качеству в рамках выполненной работы является improved baseline из пункта 3.
