# MFD-STG
This is the code repository for MFD-STG, the method proposed in the paper "A Multi-Frequency Decoupled Spatio-temporal Graph Neural Network for RUL Prediction of Turbofan Engines".
This package implements the multi-frequency decoupled spatio-temporal graph
neural network (MFD-STG) for remaining useful life (RUL) prediction on the
NASA C-MAPSS dataset. The four subsets FD001, FD002, FD003, and FD004 are
supported.

1. Software and hardware
------------------------
The experiments reported in the paper were conducted on Windows with one
NVIDIA RTX 4060 GPU. A CUDA-enabled PyTorch environment is recommended.

Required Python packages:
  - Python 3.10 or later
  - torch
  - torch-geometric
  - numpy
  - pandas
  - scipy
  - scikit-learn
  - networkx
  - matplotlib
  - tqdm

Example environment setup:
  conda create -n mfdstg python=3.10 -y
  conda activate mfdstg
  pip install torch torchvision torchaudio
  pip install torch-geometric numpy pandas scipy scikit-learn networkx matplotlib tqdm

The PyTorch command should be selected from the official PyTorch installation
page according to the local CUDA version. PyTorch Geometric must be compatible
with the installed PyTorch version.

2. Directory structure
----------------------
cmapss/
  train_graph_prognosis.py       Main training entry
  models/PSDA_Network.py         TFD-TE, PSDA, fusion, and RUL regressor
  datasets/dataloader.py         Sliding-window graph dataset construction
  data/CMAPSS/CMAPSS.py          Raw-data conversion and preprocessing
  utils/Evolution.py             Similarity and shortest-path graph learning
  utils/loss.py                  Node-level frequency contrastive loss
  utils/train_utils_graph.py     Training, validation, logging, and checkpoints
  datasets/raw/                  Preprocessed CSV files
  datasets/processed/            Cached PyTorch Geometric graph files
  checkpoint/                    Training logs and model checkpoints

3. Dataset preparation
----------------------
Download the C-MAPSS dataset and place the following files in data/CMAPSS/:
  train_FD001.txt ... train_FD004.txt
  test_FD001.txt  ... test_FD004.txt
  RUL_FD001.txt   ... RUL_FD004.txt

The preprocessing procedure is implemented in data/CMAPSS/CMAPSS.py:
  1) convert the NASA text files to CSV;
  2) retain sensors 2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, and 21;
  3) cluster operating settings with K-means (six clusters);
  4) normalize sensor and operating variables within each operating cluster;
  5) construct piecewise-linear RUL labels with RUL_max = 125;
  6) use a temporal window of 50 cycles and retain the last window for each
     test engine when performing the standard C-MAPSS evaluation.

Before running the preprocessing script, set data_directory, output_directory,
and data_paths at the bottom of data/CMAPSS/CMAPSS.py to local paths. The
preprocessed files required by the graph dataset are:
  datasets/raw/train_FD001.csv ... train_FD004.csv
  datasets/raw/test_FD001.csv  ... test_FD004.csv

4. Dynamic graph construction
-----------------------------
Each temporal window is converted into a graph with 14 sensor nodes. Node
features have size 14 x 50 x 1. For every window:
  1) calculate pairwise cosine similarity between sensor sequences;
  2) retain positive similarity relations;
  3) calculate unweighted shortest-path distances on the candidate graph;
  4) convert path distance d to the reconstruction score 1/d;
  5) retain the Top-k reconstructed neighbors and add self-loops.

Graph samples are cached in datasets/processed/. If Top-k or graph construction
settings are changed, remove only the corresponding cached processed graph
files before rerunning so that the graphs are regenerated with the new setting.

5. Model settings
-----------------
Input window length:                         50
Number of sensor nodes:                      14
Shared GRU hidden dimension:                 64
High-/mid-/low-frequency dimensions:         32 / 64 / 128
High-/mid-frequency tail windows:            15 / 30
PSDA embedding dimension:                    128
Local/global attention heads:                16 / 16
Prediction MLP:                              128 -> 32 -> 1
Batch size:                                  128
Optimizer:                                   Adam
Initial learning rate:                       0.001
Weight decay:                                1e-5
Training epochs:                             40
Frequency contrastive coefficient lambda:    0.1
Random seed:                                 2025
RUL truncation threshold:                    125

Top-k settings:
  FD001: 4
  FD002: 5
  FD003: 5
  FD004: 5

6. Training
-----------
Run all commands from the cmapss directory. Set --root to the directory that
contains the raw/ and processed/ subdirectories.

FD001:
  python train_graph_prognosis.py --data_file FD001 --root ./datasets --top_k 4 --cuda_device 0

FD002:
  python train_graph_prognosis.py --data_file FD002 --root ./datasets --top_k 5 --cuda_device 0

FD003:
  python train_graph_prognosis.py --data_file FD003 --root ./datasets --top_k 5 --cuda_device 0

FD004:
  python train_graph_prognosis.py --data_file FD004 --root ./datasets --top_k 5 --cuda_device 0

The default model is PSDA_Network. During training, each experiment creates a
timestamped directory under checkpoint/. The directory contains train.log,
epoch checkpoints, the best model parameters, and the training metric figures.

7. Evaluation and reported metrics
----------------------------------
The test split is loaded as the validation/evaluation phase without shuffling.
The model checkpoint with the lowest evaluation RMSE is retained. The reported
metrics are RMSE and the asymmetric C-MAPSS Score. MAE and R2 are additionally
recorded in the training log for diagnostic analysis.

For each test engine, the standard evaluation uses the prediction associated
with its last available window. Saved prediction and label arrays can be found
under RUL/FD00X/best/ and can be used to reproduce the prediction curves and
error-distribution figures.

8. Main execution flow
----------------------
  train_graph_prognosis.py
    -> train_utils.setup()
    -> MyOwnDataset.process()
    -> PSDA_Network.forward()
    -> MSE + 0.1 * node-level frequency contrastive loss
    -> validation metrics and checkpoint selection

For questions or problems with reproduction, please open an issue at the
repository URL shown above.
