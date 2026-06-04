import os


# Local defaults; override via env on RunPod:
#   DATASET_DIR=/workspace/data/carvana
#   OUTPUT_DIR=/workspace/data/carvana/output
#   CHECKPOINT_DIR=/workspace/dl-pet/runs
DATATASET_DIR = os.environ.get("DATASET_DIR", "/home/ptf/dl-pet-data/carvana/")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/home/ptf/dl-pet-data/carvana/output")
IMAGE_SIZE = (64, 64)#(959, 640)
BATCH_SIZE = 2
NUM_WORKERS = 4

SCHEDULER="cosine"
LR_MIN= 1e-6

LR = 1e-3
NUM_EPOCHS = 50
WEIGHT_DECAY = 1e-4
SEED = 42

CHECKPOINT_DIR = os.environ.get("CHECKPOINT_DIR", "/home/ptf/dl-pet/runs/")
BEST_CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "best.pt")

