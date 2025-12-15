# Generative Dog Images - DCGAN Project

A PyTorch implementation of a Deep Convolutional Generative Adversarial Network (DCGAN) for the [Kaggle Generative Dog Images](https://www.kaggle.com/competitions/generative-dog-images) competition.

## Project Overview

This project trains a GAN to generate realistic 256×256 dog images. The model is evaluated using the Modified Fréchet Inception Distance (MiFID) metric.

## Requirements

- Python 3.8+
- PyTorch 2.0+
- torchvision
- NumPy
- Pandas
- Matplotlib
- Pillow

Install dependencies:
```bash
pip install torch torchvision numpy pandas matplotlib pillow
```

## Dataset

The dataset contains:
- **20,579 dog images** across 120 breeds
- **Bounding box annotations** in XML format

Place the following files in `generative-dog-images/`:
- `all-dogs.zip` - Dog images
- `Annotation.zip` - Bounding box annotations

## Project Structure

```
kaggle-gan-dog-images/
├── report.ipynb              # Main notebook with full analysis
├── generative-dog-images/    # Raw data
│   ├── all-dogs.zip
│   └── Annotation.zip
├── extracted_data/           # Extracted images (created at runtime)
├── checkpoints/              # Model checkpoints
├── samples/                  # Generated samples during training
├── submission_images/        # 10,000 images for Kaggle submission
└── README.md
```

## Running the Project

1. Open `report.ipynb` in Jupyter Notebook or JupyterLab
2. Run all cells sequentially
3. The notebook will:
   - Extract and analyze the dataset (EDA)
   - Train a DCGAN for 100 epochs
   - Generate visualizations and loss plots
   - Create 10,000 images for Kaggle submission

## Model Architecture

### Generator
- Input: 128-dimensional latent vector
- 7 transposed convolutional layers
- BatchNorm + ReLU activations
- Tanh output (256×256×3)

### Discriminator
- Input: 256×256×3 image
- 7 convolutional layers with stride 2
- BatchNorm + LeakyReLU activations
- Sigmoid output

## Hyperparameters

| Parameter | Value |
|-----------|-------|
| Image Size | 256×256 |
| Batch Size | 32 |
| Latent Dim | 128 |
| Learning Rate | 0.0002 |
| Adam β1 | 0.5 |
| Epochs | 100 |

## Results

After training, the model generates dog images with recognizable features. Sample outputs are saved to the `samples/` directory during training.

## Kaggle Submission

After training, a `submission.zip` file is created containing 10,000 generated images ready for upload to Kaggle.

## References

1. Radford, A., Metz, L., & Chintala, S. (2015). *Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks*. arXiv:1511.06434.

2. Goodfellow, I., et al. (2014). *Generative Adversarial Nets*. NeurIPS.
