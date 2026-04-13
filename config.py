# Configuration file for Bee Classification Project

# Paths
RAW_DATA_PATH = "data/raw/to-bee-or-not-to-bee"
PROCESSED_DATA_PATH = "data/processed"
FEATURES_PATH = "data/features"
MODELS_PATH = "models"
RESULTS_PATH = "results"
FIGURES_PATH = "results/figures"

# Audio parameters
SAMPLE_RATE = 22050
DURATION = 10  # seconds
N_SAMPLES = SAMPLE_RATE * DURATION  # 220500

# Feature parameters
N_MFCC = 13
N_CHROMA = 12
FEATURE_DIM = 52  # 13+13 MFCC + 12+12 Chroma + 2 spectral

# Classes (3-class version - no swarming)
CLASSES = {
    'queen_present': 0,
    'queen_absent': 1,
    'normal': 2
}
CLASS_NAMES = ['Queen Present', 'Queen Absent', 'Normal']

# Training parameters
TEST_SIZE = 0.2
VAL_SIZE = 0.2
RANDOM_STATE = 42
BATCH_SIZE = 32
EPOCHS = 50

# Data augmentation parameters
AUGMENT_NOISE_LEVEL = 0.01
AUGMENT_TIME_STRETCH_RATES = [0.9, 1.1]
AUGMENT_PITCH_SHIFT_STEPS = [2, -2]
AUGMENT_TIME_SHIFT_SECONDS = [0.5, -0.5]