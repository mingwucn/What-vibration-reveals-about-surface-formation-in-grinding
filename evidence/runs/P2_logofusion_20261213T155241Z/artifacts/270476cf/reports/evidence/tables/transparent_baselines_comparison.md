| Input config                   | Model             | MAE (µm)   | Std (µm)   | R² mean   | Folds   |
|:-------------------------------|:------------------|:-----------|:-----------|:----------|:--------|
| Vibration spectrogram          | Linear (Ridge)    | 0.0276     | 0.0362     | -23.77    | 16      |
| Vibration spectrogram          | Shallow MLP       | 0.0716     | 0.1037     | -1099.14  | 16      |
| Vibration spectrogram          | LightGBM          | 0.0277     | 0.0536     | -23.17    | 16      |
| Vibration spectrogram          | Random Forest     | 0.0221     | 0.0442     | -15.93    | 16      |
| Vibration spectrogram          | ResNetVibCNN (DL) | 0.0268     | 0.0443     | -23.03    | 16      |
| AE spectrogram                 | Linear (Ridge)    | 0.0246     | 0.0362     | -15.55    | 16      |
| AE spectrogram                 | Shallow MLP       | —          | —          | —         | —       |
| AE spectrogram                 | LightGBM          | 0.0384     | 0.0627     | -89.85    | 16      |
| AE spectrogram                 | Random Forest     | 0.0403     | 0.0519     | -65.54    | 16      |
| AE spectrogram                 | ResNetVibCNN (DL) | —          | —          | —         | —       |
| AE + vibration spectrograms    | Linear (Ridge)    | 0.0248     | 0.0316     | -15.08    | 16      |
| AE + vibration spectrograms    | Shallow MLP       | —          | —          | —         | —       |
| AE + vibration spectrograms    | LightGBM          | 0.0288     | 0.0528     | -23.39    | 16      |
| AE + vibration spectrograms    | Random Forest     | 0.0210     | 0.0425     | -14.64    | 16      |
| AE + vibration spectrograms    | ResNetVibCNN (DL) | —          | —          | —         | —       |
| Hand-crafted features + params | Linear (Ridge)    | 0.0501     | 0.0459     | -60.91    | 16      |
| Hand-crafted features + params | Shallow MLP       | 0.0495     | 0.0584     | -65.86    | 16      |
| Hand-crafted features + params | LightGBM          | 0.0662     | 0.0716     | -139.31   | 16      |
| Hand-crafted features + params | Random Forest     | 0.0537     | 0.0642     | -93.85    | 16      |
| Hand-crafted features + params | ResNetVibCNN (DL) | —          | —          | —         | —       |
| Process parameters only        | Linear (Ridge)    | 0.0591     | 0.0684     | -87.11    | 16      |
| Process parameters only        | Shallow MLP       | 0.0715     | 0.0865     | -135.63   | 16      |
| Process parameters only        | LightGBM          | 0.0733     | 0.0885     | -173.78   | 16      |
| Process parameters only        | Random Forest     | 0.0638     | 0.0826     | -123.94   | 16      |
| Process parameters only        | ResNetVibCNN (DL) | —          | —          | —         | —       |
