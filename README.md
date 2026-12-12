# DenseNet-121 for skin lesion classification (HAM10000)

A DenseNet-121 classifier for the 7 diagnostic classes in the HAM10000 dermatoscopy dataset, trained in
PyTorch on a Kaggle GPU. The main point of the notebook is an honest evaluation: train, validation and test
sets are split by lesion, not by image, so the test score is not inflated by near-duplicate photos.

The full pipeline is in [`densenet121-ham10000.ipynb`](densenet121-ham10000.ipynb).

## Problem

HAM10000 has 10,015 images of 7,470 lesions. Many lesions were photographed more than once (2,501 lesions
have 2 to 6 images). If images are split at random, photos of the same lesion end up in both train and test,
and the model gets scored on lesions it has already seen.

The classes are also very imbalanced: `nv` (melanocytic nevi) is 67% of the data, while `df` and `vasc` each
have fewer than 150 images.

## Approach

- **Split by lesion.** `StratifiedGroupKFold` grouped on `lesion_id` gives 7,145 / 1,429 / 1,441 images for
  train / validation / test, with class ratios kept close across splits. The notebook asserts that no lesion
  appears in more than one split.
- **Handle imbalance.** Class-weighted cross-entropy (weights from the training split). A weighted sampler is
  in the code as an option but was off for the reported run.
- **Model.** ImageNet-pretrained DenseNet-121 with a new dropout + linear head.
- **Two-stage training.**
  1. Backbone frozen, head trained for 8 epochs (Adam, lr 1e-3).
  2. Whole network fine-tuned for up to 25 epochs (Adam, lr 1e-4, ReduceLROnPlateau, early stopping with
     patience 6).
- **Model selection on macro-F1**, not accuracy, because accuracy can look good by predicting `nv` for
  everything.
- 224x224 inputs, flips, rotation and light colour jitter for augmentation, mixed precision on GPU, fixed
  seed (42).

## Results

On the held-out test set (1,441 images, lesions never seen in training):

| Metric | Test |
|---|---|
| Accuracy | 0.831 |
| Balanced accuracy | 0.772 |
| Macro F1 | 0.739 |
| Macro one-vs-rest ROC-AUC | 0.960 |
| Melanoma recall | 0.582 |

Best validation macro-F1 was 0.798.

Per class (test):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| akiec | 0.415 | 0.647 | 0.506 | 34 |
| bcc | 0.745 | 0.787 | 0.765 | 89 |
| bkl | 0.710 | 0.714 | 0.712 | 168 |
| df | 0.778 | 0.778 | 0.778 | 9 |
| mel | 0.500 | 0.582 | 0.538 | 146 |
| nv | 0.946 | 0.896 | 0.920 | 974 |
| vasc | 0.913 | 1.000 | 0.955 | 21 |

**What these numbers say.** The model is strong on `nv`, `vasc` and `bcc`, but melanoma recall is only 0.58,
and melanoma is the class that matters most clinically. Most melanoma errors are confusions with `nv` and
`bkl`. The `df` and `vasc` scores come from very small test counts (9 and 21 images), so they are not
reliable. This is a single run on one split, not cross-validated.

## How to run

1. Open the notebook on Kaggle and add the
   [Skin Cancer MNIST: HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) dataset.
   The notebook finds the metadata CSV and images under `/kaggle/input` by itself.
2. Turn on a GPU accelerator and run all cells. Each fine-tuning epoch took about 55 seconds on Kaggle's GPU.
3. The trained weights are saved to `/kaggle/working/densenet121_ham.pt`, and the splits and class weights to
   `/kaggle/working/splits/`.

To run it elsewhere, install `torch`, `torchvision`, `scikit-learn`, `pandas`, `matplotlib`, `seaborn` and
`pillow`, and change `INPUT_ROOT` in the third cell to the folder with the dataset.

## Next steps

- Raise melanoma recall: tune the decision threshold for `mel`, try the weighted sampler, focal loss, or
  higher-resolution inputs.
- Report mean and spread over several grouped folds instead of one split.
- Compare with other backbones (EfficientNet, ViT) on the same lesion-level split.

## Dataset

Tschandl, P., Rosendahl, C. and Kittler, H. *The HAM10000 dataset, a large collection of multi-source
dermatoscopic images of common pigmented skin lesions.* Scientific Data 5, 180161 (2018).
