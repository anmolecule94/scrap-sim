🗑️ Scrap Simulation – Real-Time Material Classification

📌 Project Overview

This project implements an end-to-end ML pipeline for classifying scrap materials (cardboard, glass, metal, paper, plastic, trash) in real-time. It includes:

Dataset preprocessing & augmentation

CNN-based model training (ResNet18 with transfer learning)

Lightweight deployment via PyTorch

Real-time simulation mimicking a conveyor belt

Logging of predictions and confidence scores

The goal is to demonstrate data handling, modeling, deployment, and simulation skills, similar to a production scenario at AlfaStack.

📂 Project Structure
scrap-sim/
│
├── data/
│   ├── dataset-resized/          # Preprocessed dataset
│   └── simulation-frames/        # Frames/images for real-time simulation
│
├── models/
│   └── best_resnet18.pth         # Trained ResNet18 model
│
├── results/
│   ├── output.csv                # Simulation predictions
│   └── inference_results.csv    # Optional detailed inference log
│
├── src/                          # Source code
│   ├── convert_to_onnx.py        # Convert model to ONNX
│   ├── data_preprocessing.py     # Dataset preparation
│   ├── infer_onnx.py             # ONNX inference script
│   ├── inference_simulation.py   # Real-time simulation script
│   ├── model_utils.py            # Model helper functions
│   ├── simulate_loop.py          # Simulation loop helper
│   ├── train_model.py            # Model training script
│   └── utils.py                  # General utility functions
│
├── trashnet/                     # Original dataset scripts & utilities
├── performance_report.md         # Detailed model metrics & simulation results
├── README_LINKS.md               # Additional references
├── requirements.txt              # Python dependencies
├── LICENSE
└── .gitignore

⚙️ Setup Instructions

Clone the repository

git clone <repo_url>
cd scrap-sim


Install dependencies

pip install -r requirements.txt


Prepare data

Extract dataset to data/dataset-resized/

Place simulation frames in data/simulation-frames/

Train the model

python src/train_model.py


Trained model will be saved at models/best_resnet18.pth

Run real-time simulation

python src/inference_simulation.py


Outputs predictions for each frame in data/simulation-frames/

Results logged in results/output.csv

Optional: Convert model to ONNX

python src/convert_to_onnx.py


Use src/infer_onnx.py for inference with ONNX runtime

📊 Performance Summary

See performance_report.md
 for:

Training loss & accuracy per epoch

Precision, recall, confusion matrix

Sample real-time simulation outputs

✅ Key Features

End-to-end pipeline: preprocessing → training → deployment → simulation

Lightweight deployment & inference

Real-time simulation mimicking conveyor belt frame capture

Logging of predictions & low-confidence alerts

🔧 Optional Enhancements

Edge deployment (Jetson Nano/Xavier)

Manual override for misclassified frames

Active learning loop for retraining

📚 References / Dataset Links

TrashNet Dataset - https://github.com/garythung/trashnet

TACO – Trash Annotations in Context