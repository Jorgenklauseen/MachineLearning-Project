# The animal or the background? Pet-breed classification on Oxford-IIIT Pet

Final project in IKT466 Introduction to Machine Learning, University of Agder.

The project asks to what extent pet-breed classifiers rely on the background rather than the animal itself,
and how this differs between a baseline with hand-crafted features, CNNs trained from scratch and a
pretrained CNN. All models are trained on the original images of the Oxford-IIIT Pet dataset (37 cat and
dog breeds) and then tested, without retraining, on three versions of the test set: the original images,
images with only the animal (background replaced by grey), and images with only the background (a box
around the animal replaced by grey). Grad-CAM is used to measure how much of each CNN's attention lies on
the animal.

## Results at a glance

| Model | Test accuracy | Animal only | Background only |
|---|---|---|---|
| HOG + SVM | 11.5 % | 6.0 % | 2.9 % |
| HOG + colour histogram + SVM | 13.9 % | 6.5 % | 2.5 % |
| PetCNN (from scratch) | 33.7 ± 0.7 % | 25.6 % | 3.1 % |
| PetCNN v2 (from scratch) | 67.6 ± 0.8 % | 62.9 % | 3.2 % |
| ResNet-50 (pretrained on ImageNet) | 93.4 ± 0.3 % | 91.2 % | 3.2 % |

CNN results are means (± standard deviation) over three training seeds. Test accuracy is on all 3,669
official test images; the animal-only and background-only columns use the 3,662 test images whose trimap
contains the animal. Chance level is 1/37 = 2.7 %. Full results, with 95 % bootstrap confidence intervals,
are in `results/`.

## Models

| Model | Input | Architecture | Training |
|---|---|---|---|
| HOG + SVM | 128 × 128 greyscale | HOG features (9 orientations, 2 × 2 blocks), standardisation, SVM | Grid search with 5-fold cross-validation on the training split over cell size, kernel, C and γ. Selected: 32-pixel cells, RBF kernel, C = 10 |
| HOG + colour histogram + SVM | 128 × 128 RGB | As above, plus a 16-bin histogram per HSV channel | Same grid search. Selected: 32-pixel cells, RBF kernel, C = 10 |
| PetCNN | 224 × 224 RGB | 4 blocks (3 × 3 convolution, batch normalisation, ReLU, max pooling; 32 to 256 channels), global average pooling, dropout 0.3, linear layer. 0.4 M parameters | From random weights. 50 epochs, AdamW, learning rate 1e-3 with cosine decay. Augmentation: resize to 256, random 224 crop, horizontal flip |
| PetCNN v2 | 224 × 224 RGB | 5 blocks with two convolutions each (32 to 256 channels), global average pooling, dropout 0.2, linear layer. 2.4 M parameters | From random weights. 80 epochs, learning rate 1e-3 with 3 warm-up epochs and cosine decay, label smoothing 0.1. Stronger augmentation: random resized crop (35–100 % of the image), horizontal flip, brightness, contrast and saturation changes |
| ResNet-50 | 224 × 224 RGB | torchvision ResNet-50 with ImageNet weights (`IMAGENET1K_V2`), last layer replaced by a 37-class layer. 23.6 M parameters | All layers fine-tuned. 10 epochs, AdamW, learning rate 1e-4 with cosine decay. Same augmentation as PetCNN |

Each CNN is trained with seeds 0, 1 and 2. The checkpoint kept for each run is the epoch with the highest
validation accuracy.

## Data and splits

- Oxford-IIIT Pet: 7,349 images of 37 breeds, each with a pixel-level trimap (animal, background, border).
- Training and validation: the official trainval set (3,680 images), split 80/20 into 2,944 training and
  736 validation images, stratified by breed with seed 42 (`load_trainval` in `src/data.py`).
- Test: the official test set (3,669 images), used only to evaluate the finished models.

## Repository structure

```
src/
  data.py                         paths, and the train/validation/test split
  models/
    svm.py                        HOG and colour-histogram features, and the SVM pipeline
    cnn.py                        PetCNN, PetCNN v2 and ResNet-50
  train/
    train_svm.py                  grid search and training of the two SVMs
    train_cnn.py                  training of the CNNs: augmentation, training loop, checkpoints, training log
  tools/
    check_data.py                 checks that the dataset is in place
    make_background_test.py       makes the original, animal-only and background-only test images
  experiments/
    common_evaluation.py          shared code: loading any model, predicting, bootstrap confidence intervals
    experiment1_errors.py         experiment 1: test accuracy, per-breed results and error examples
    experiment2_background.py     experiment 2: every model on the three versions of the test set
    gradcam.py                    Grad-CAM example figures
    gradcam_share.py              share of each Grad-CAM heatmap that lies on the animal
    learning_curves.py            training and validation curves
    report_figures.py             the figures used in the report
checkpoints/                      trained models (SVMs and every CNN seed)
results/
  svm/, pet_cnn/, pet_cnn_v2/, resnet50/   per model: test summary, per-breed results, training logs, figures
  comparison/                     experiment 2 and Grad-CAM results for all models
  report_figures/                 the figures used in the report
```

## Setup

Requires Python 3.13 and Git. On Windows, use Git Bash.

```bash
# 1. Clone the project
git clone https://github.com/Jorgenklauseen/MachineLearning-Project.git
cd MachineLearning-Project

# 2. Create and activate a virtual environment
py -3.13 -m venv .venv            # Mac/Linux: python3.13 -m venv .venv
source .venv/Scripts/activate     # Mac/Linux: source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the dataset (~770 MB, not stored in this repo)
git clone https://github.com/ml4py/dataset-iiit-pet.git data/oxford-iiit-pet
git -C data/oxford-iiit-pet checkout ebb5f9e

# 5. Verify the setup
python -m src.tools.check_data
```

The first line of output should be `3680 3669 37`. Activate the virtual environment again in each new terminal.

## Reproducing the results

Run all commands from the repository root. The trained models are in `checkpoints/`, so every experiment can
be rerun without training. Training the CNNs needs a GPU; the CNNs in `checkpoints/` were trained on Google
Colab with an NVIDIA T4 GPU.

### Training

```bash
python -m src.train.train_svm            # HOG + SVM
python -m src.train.train_svm --color    # HOG + colour histogram + SVM
python -m src.train.train_cnn --model resnet50 --seeds 0 1 2 --epochs 10 --lr 1e-4
python -m src.train.train_cnn --model pet_cnn --seeds 0 1 2 --epochs 50 --lr 1e-3
python -m src.train.train_cnn --model pet_cnn_v2 --seeds 0 1 2 --epochs 80 --lr 1e-3 --warmup 3 --label-smoothing 0.1
```

### Experiments

```bash
# Experiment 1: accuracy, per-breed results and error examples on the official test set
python -m src.experiments.experiment1_errors --model svm_hog
python -m src.experiments.experiment1_errors --model svm_hog_color
python -m src.experiments.experiment1_errors --model resnet50 --seeds 0 1 2
python -m src.experiments.experiment1_errors --model pet_cnn --seeds 0 1 2
python -m src.experiments.experiment1_errors --model pet_cnn_v2 --seeds 0 1 2

# Experiment 2: the same models on animal-only and background-only test images
python -m src.tools.make_background_test --preview results/comparison/figures/background_test_preview.png
python -m src.experiments.experiment2_background --seeds 0 1 2

# Grad-CAM: share of each heatmap on the animal, and example figures
python -m src.experiments.gradcam_share
python -m src.experiments.gradcam --model resnet50 --seed 1          # also --wrong, --variant pet_only / bg_only
python -m src.experiments.gradcam --model pet_cnn --seed 2
python -m src.experiments.gradcam --model pet_cnn_v2 --seed 2

# Learning curves
python -m src.experiments.learning_curves --models resnet50 pet_cnn pet_cnn_v2 --seeds 0 1 2

# Figures in the report (after experiment 2 and gradcam_share)
python -m src.experiments.report_figures
```

The Grad-CAM scripts use one seed per CNN: the seed with the median test accuracy. The Grad-CAM figure in the
report shows three test images chosen at random with a fixed seed, and prints the share on the animal next to
the value saved by `gradcam_share.py` as a check. Loading ResNet-50 first fetches the ImageNet weights from
torchvision (once, then cached), which the checkpoint then overwrites.

### Where the results are

- `results/<model>/<model>_test_summary.csv`: test accuracy and macro-F1 per seed, with mean, standard
  deviation and median
- `results/<model>/<model>_per_class.csv`: recall and precision per breed
- `results/<model>/training/`: loss and accuracy per epoch for every training run
- `results/<model>/figures/`: learning curves, error examples and Grad-CAM figures
- `results/svm/svm_gridsearch*.csv`: every setting in the SVM grid searches, sorted by cross-validation accuracy
- `results/comparison/experiment2_summary.csv` and `experiment2_predictions.csv`: experiment 2, summary
  and one row per image
- `results/comparison/gradcam_share_summary.csv` and `gradcam_share_per_image.csv`: Grad-CAM share on the animal
- `results/report_figures/`: the three figures in the report (`variants_example.png`, `exp2_accuracy.png`,
  `gradcam_examples.png`). The flowchart of the data split is drawn in LaTeX.