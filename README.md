# Plant disease classifier

A small convolutional network that names the crop and disease in a leaf photo, across 38 labels. It was my first full
image-classification project (UC San Diego, 2025).

## Approach

- **Data:** the public [New Plant Diseases Dataset](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset/data), 87,867 images resized to 128 × 128.
- **Masking:** keep only green pixels, so the model looks at the leaf and not the background.
- **Model:** five convolutional layers with batch normalization, then three dense layers with dropout. A three-layer version had
  overfitted and missed subtle patterns.
- **Tuning:** the learning rate and dropout adjust themselves from the recent trend in validation accuracy.

## Design trade-offs

- **Depth.** A three-layer network missed subtle patterns, so I went to five and used batch normalization and dropout to keep the larger
  model from overfitting.
- **Masking.** A green filter removes busy backgrounds cheaply, but disease is often brown or yellow. The mask should follow the leaf's
  shape, not its color.
- **Starting point.** Building the network from scratch taught me more. For a real tool I would start from a pretrained one, because field
  photos are scarce.

## What I would do now

Start from a pretrained network, replace the color rule with a learned leaf outline, and evaluate on photos taken in the field, where
lighting and backgrounds vary.

## Run it

Put images in `data/Data_Used/<label>/`, then:

```bash
pip install -r requirements.txt
cd src
python main.py --preprocess
python main.py --detect
```

The wavelet, clustering and texture steps in `ContouringDisease.py` were experiments and are not part of the final model.
