# 🧠 Навчання та оцінювання моделі (Данило — ML Engineer)

Ноутбук: `notebooks/02_model_training.ipynb` (виконаний у Google Colab на Tesla T4, з усіма виводами й графіками).

## Дані

- Датасет: `road-sign-dataset.zip` із `01_data_analysis.ipynb` — 877 зображень, train / val / test = 613 / 176 / 88, seed 42.
- Перед навчанням ноутбук звіряє SHA-256 відбитки кожного розбиття з архівом. Навчання проходило на побайтово тому самому датасеті.
- 4 класи: `0 trafficlight`, `1 stop`, `2 speedlimit`, `3 crosswalk`.

## Експерименти

Однакові налаштування для обох моделей: `imgsz=640`, `epochs=100`, `patience=20`, `batch=16`, `seed=42`, аугментації з `01_data_analysis.ipynb`, ваги, попередньо навчені на COCO.

| Модель | Параметри | Val Precision | Val Recall | Val mAP@0.5 | Val mAP@0.5:0.95 | Епох | Інференс (T4) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **YOLOv8n** ✅ | 3.1 M | 0.943 | 0.914 | 0.940 | **0.780** | 100 | ~4 мс/фото |
| YOLOv8s | 11.1 M | 0.949 | 0.890 | 0.927 | 0.723 | 63 (early stop) | ~7 мс/фото |

Більша YOLOv8s не дала виграшу на 613 тренувальних фото, тому обрано YOLOv8n: вона точніша і швидша.

## Фінальний результат на test (88 фото, 133 об'єкти)

| Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 |
|---:|---:|---:|---:|---:|
| **0.976** | **0.884** | 0.927 | **0.902** | **0.751** |

| Клас | Об'єктів у test | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|
| trafficlight | 18 | 0.993 | 0.667 | 0.721 | 0.485 |
| stop | 9 | 0.968 | 1.000 | 0.995 | 0.905 |
| speedlimit | 81 | 0.997 | 0.988 | 0.995 | 0.905 |
| crosswalk | 25 | 0.945 | 0.880 | 0.899 | 0.711 |

**Confusion matrix (поріг 0.25):** між класами модель не плутається. Усі помилки належать до типу «знак ↔ фон»: 10 пропущених знаків (6 trafficlight, 3 crosswalk, 1 speedlimit) і 3 хибні спрацювання.

**Найслабший клас — світлофори.** Причина не в розмірі (медіанна площа рамки 1.85% кадру, це більше, ніж у speedlimit). Причини такі: мало прикладів (129 у train проти 545 у speedlimit) і великий візуальний різновид.

## Поріг впевненості (задача #12)

Поріг підбирали лише на validation, а test використали один раз для перевірки (ноутбук, розділ 13).

| Варіант | Val F1 | Test: знайдено | Test: пропущено | Test: хибних | Test F1 |
|---|---:|---:|---:|---:|---:|
| 0.25 (стандартний) | 0.959 | 123 / 133 | 10 | 2 | 0.953 |
| **0.37 (найкращий на val)** ✅ | **0.963** | 123 / 133 | 10 | **1** | **0.957** |
| Окремий для кожного класу | 0.963 | 123 / 133 | 10 | 3 | 0.950 |

- F1 майже не змінюється між 0.15 і 0.80, тобто модель стійка до вибору порогу.
- Рекомендований поріг **0.37**: на тесті він знаходить стільки ж знаків, скільки 0.25, але дає менше хибних спрацювань.
- Окремі пороги для класів не допомагають: на тесті з ними на одне хибне спрацювання більше.
- Пропуски світлофорів не залежать від порогу: за будь-якого варіанта знайдено 12 з 18. Зниження порогу до 0.05 майже не додає recall (0.921 → 0.929), але сильно знижує precision (0.921 → 0.833). Тут допоможуть лише додаткові приклади світлофорів у даних.

## Файли

- `models/best.pt`: фінальна модель YOLOv8n, 6.3 МБ, 4 класи.
- `results/confusion_matrix.png`, `results/confusion_matrix_normalized.png`: матриці на test при порозі 0.25.
- `results/training_results.png`: стандартні криві навчання Ultralytics.
- `results/training_curves_comparison.png`, `results/model_comparison.png`, `results/per_class_metrics.png`, `results/test_predictions.png`.
- `results/confidence_threshold_analysis.png`: залежність F1, precision і recall від порогу.
- `results/threshold_comparison.csv`, `results/threshold_sweep.csv`, `results/class_thresholds.csv`, `results/recommended_thresholds.json`: підбір порогу.
- `results/*.csv`: метрики в таблицях.

## Для Streamlit-застосунку (Назарій)

```python
from ultralytics import YOLO
from PIL import Image

model = YOLO("models/best.pt")           # model.names → {0: 'trafficlight', 1: 'stop', 2: 'speedlimit', 3: 'crosswalk'}
image = Image.open(uploaded_file).convert("RGB")
result = model.predict(image, imgsz=640, conf=0.37, verbose=False)[0]

for box in result.boxes:
    name = model.names[int(box.cls[0])]
    confidence = float(box.conf[0])       # 0.94 → показати як 94%
    x1, y1, x2, y2 = box.xyxy[0].tolist()

annotated = result.plot()[:, :, ::-1]     # BGR → RGB, можна передати в st.image
```

Поріг `conf=0.37` підібрано на validation (див. вище). Confusion matrix у `results/` побудована при порозі 0.25. Різниця між ними на тесті становить лише одне хибне спрацювання. Повзунок для порогу можна додати як зручність, але пропущені світлофори зниження порогу не поверне.

`requirements.txt`: додати `ultralytics` (навчено на версії 8.4.216).
