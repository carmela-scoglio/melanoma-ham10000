# Melanoma classification on HAM10000

A PyTorch classifier that separates melanoma from other skin lesions in dermoscopy images. It uses a MobileNetV2 pretrained on ImageNet and fine-tuned on HAM10000.

Many lesions in this dataset were photographed more than once, so I split the data by lesion and not by image. Otherwise the model could be tested on lesions it has already seen.

## Results

Test set: 1,454 images of 1,067 lesions, 12.2% melanoma.

| AUC (95% CI) | Threshold | Sensitivity | Specificity |
|---|---|---|---|
| 0.881 (0.848–0.912) | 0.310 | 0.881 (156/177) | 0.691 (882/1,277) |

The threshold was chosen on the validation set. The confidence interval is a bootstrap over lesions. An earlier run with the same settings gave almost the same AUC (0.882) but a threshold of 0.280 and a specificity of 0.665.

| ROC curve | Calibration |
|---|---|
| ![ROC curve on the test set](figures/roc_internal.png) | ![Calibration on the test set](figures/calibration_internal.png) |

The raw probabilities are too high because melanomas have a larger weight in the loss (8.06). Correcting for the weight lowers the Brier score from 0.154 to 0.084, but the highest predictions are still too high.

## Training

1. Split by lesion, stratified by label: about 5/7 training, 1/7 validation, 1/7 test.
2. Train only the new output layer, with the rest of the network frozen.
3. Fine-tune the last four blocks with a learning rate 10 times lower.

Both phases use early stopping on the validation AUC.

## Limitations

- The test images come from the same collections as the training images, so I don't know yet how the model performs in another hospital.
- I used one split and one seed.
- HAM10000 has no patient ID, so two lesions of the same patient can be in different sets.
- The threshold gives the same weight to missed melanomas and false alarms, which is not what a clinic would want.

The next step is to test the same model, with the same threshold, on BCN20000 (Hospital Clínic, Barcelona).

## How to run

- `notebooks/01_train_mobilenetv2.ipynb`: training and test. Runs on Google Colab with a GPU and needs the two HAM10000 image archives on Google Drive.
- `notebooks/02_evaluation.ipynb`: figures. Runs on a CPU and needs `predictions_internal.csv`, saved by the first notebook, in `data/`.

The images are not included. They can be downloaded from the [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T) (Tschandl et al., 2018).
