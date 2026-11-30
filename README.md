# SolarGuard-EdgeRUL

Edge-ready LSTM-Autoencoder battery RUL predictor with TensorFlow Lite quantization and C-header export.

## Overview
- **Pipeline:** Synthetic microgrid battery telemetry (`BAT_01`–`BAT_08`) with zero external downloads, rolling/SoH delta feature engineering, and `battery_id` train/test split.
- **Models & Evaluation:** LSTM-Autoencoder reconstruction error + unrolled LSTM RUL predictor evaluated with MAE and RMSE (`rul_evaluation.png`).
- **Edge Export:** Quantized `.tflite` (`battery_rul_quant.tflite`) using `unroll=True` and `TFLITE_BUILTINS` to avoid `FlexTensorListReserve` runtime errors, plus C-export (`model_data.h`).

## Repository Files
- `SolarGuard_EdgeRUL.ipynb` — End-to-end Google Colab notebook.
- `requirements.txt` — Python dependencies.
- `edge_battery_rul_model.keras` — Saved Keras RUL model.
- `battery_rul_quant.tflite` — Quantized TensorFlow Lite model.
- `rul_evaluation.png` — Training loss and test RUL evaluation plot.
