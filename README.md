# 🐝 Bee Hive Classification Project

## Overview
This project uses machine learning to automatically classify bee hive sounds into three categories:
- **Queen Present** - Hive with active queen
- **Queen Absent** - Queenless hive (distress signals)
- **Normal** - Regular healthy hive activity

## Dataset
Using the "To Bee or Not to Bee" dataset (Nolasco & Benetos, 2018) containing:
- 56 audio files (.wav/.mp3)
- 78 annotation files (.lab)
- 679 extracted bee sound segments

## Model Performance
| Model | Accuracy |
|-------|----------|
| K-Nearest Neighbors | **95.65%** |
| SVM | **95.65%** |
| Random Forest | 94.20% |
| Gradient Boosting | 92.75% |
| Logistic Regression | 85.51% |
| Decision Tree | 79.71% |

## Features Extracted
- **52 audio features** per 10-second segment:
  - MFCC (26 features)
  - Chroma (24 features)
  - Spectral (2 features)

## Project Structure  [200~Bee_Classification/
├── data/ # Dataset (gitignored)
├── models/ # Trained models (gitignored)
├── results/ # Results and figures
├── src/ # Source code
│ ├── data_loader.py # Load and parse audio
│ ├── feature_extractor.py # Extract features
│ ├── augment.py # Data augmentation
│ └── models.py # ML models
├── config.py # Configuration
├── train.py # Training script
├── predict.py # Prediction script
└── requirements.txt # Dependencies
text


## Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/bee-hive-classification.git
cd bee-hive-classification

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

Usage
Train the model
bash

python train.py

Predict on new audio
bash

python predict.py

Results

    Test Accuracy: 95.65%

    Precision: 88-100% across classes

    Recall: 87-100% across classes

Author

Your Name
License

MIT
Citation

If you use this code, please cite:
Nolasco, I., & Benetos, E. (2018). "To bee or not to bee: An annotated dataset for beehive sound recognition."
