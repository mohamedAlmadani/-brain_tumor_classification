# config.py

# Image and sequence settings
IMAGE_SIZE = 128
SEQUENCE_LENGTH = 15

# Training hyperparameters
EPOCHS = 50
BATCH_SIZE = 2
NUM_CLASSES = 4

# Directory paths
TRAIN_DIR = "data/processed/train_sequences"
VAL_DIR = "data/processed/test_sequences"
MODEL_PATH = "outputs/crnn_gru_model.h5"
