# DDPM from scratch, and ViT vs Swin features

Coursework for Advanced Topics in Generative AI.

- **Part A:** a small DDPM written in PyTorch and trained on three Fashion-MNIST classes (Dress, Shirt, Ankle boot), comparing linear and cosine noise schedules.
- **Part B:** frozen ViT-B/16 and Swin-T features compared with a linear probe on a self-collected photo dataset.
- **Part C:** Swin output sizes and attention cost, worked by hand (in the report only).

## Results

| Part A | Linear | Cosine |
|---|---|---|
| Epochs | 18 | 18 |
| Final epoch loss | 0.0317 | 0.0575 |

The two losses are not directly comparable, because the schedules weight noise levels differently.

| Part B (30 test photos) | ViT-B/16 | Swin-T |
|---|---|---|
| Accuracy / macro-F1 | 1.000 / 1.000 | 1.000 / 1.000 |
| Accuracy with 1 training photo per class | 0.816 | 0.644 |

The classes are visually very distinct and the dataset is small, so read these numbers with that in mind. See `report.pdf` for details.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook ddpm_vit_swin.ipynb
```

A GPU is needed (developed on a Colab T4). Part A downloads Fashion-MNIST automatically. Each of the two training runs takes about 15 minutes.

## Dataset (Part B)

The photos are private and **not included**. To run Part B, use your own images:

```
data/
├── Books/
├── Lotions/
├── Nail polish/
└── Quality street/
```

The original set had 25 phone photos per class (100 in total). Any class names work. Set the `DATA_DIR` environment variable if your folder is elsewhere. Results on your photos will differ from the ones above.
