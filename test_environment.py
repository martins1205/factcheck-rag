
import os

# Tell Transformers to use PyTorch, not TensorFlow
os.environ["USE_TF"] = "0"

import numpy as np
import pandas as pd
import sklearn
import torch
import faiss
import transformers
import sentence_transformers
import datasets
import pyarrow

print("=== RAG ENVIRONMENT CHECK ===")
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Scikit-learn:", sklearn.__version__)
print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("Sentence Transformers:", sentence_transformers.__version__)
print("FAISS:", faiss.__version__)
print("Datasets:", datasets.__version__)
print("PyArrow:", pyarrow.__version__)

print("\nCUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("\nALL IMPORTS SUCCESSFUL")
