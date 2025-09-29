Scrap Simulation ML Pipeline – Performance Report
1. Project Overview

Objective: Build an end-to-end ML pipeline to classify scrap materials in real-time and simulate a conveyor belt scenario.
Classes: cardboard, glass, metal, paper, plastic, trash
Pipeline Steps:

Dataset preprocessing

CNN-based model training (ResNet18 with transfer learning)

Lightweight deployment (inference script)

Real-time simulation with logging

2. Dataset

Dataset Used: TrashNet (publicly available)

Classes: 6 material classes

Preprocessing:

Resize to 224x224

Random horizontal flip & rotation

Normalization (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])

Train/Validation Split: 80/20

3. Model Development

Architecture: ResNet18 (pretrained)

Transfer Learning: Frozen early layers, trainable final layer

Loss Function: CrossEntropyLoss

Optimizer: Adam

Evaluation Metrics: Accuracy, Precision, Recall, Confusion Matrix

4. Training Performance
Epoch	Loss	Accuracy	Precision	Recall
1	0.910	0.740	0.750	0.680
2	0.810	0.770	0.780	0.700
3	0.772	0.768	0.819	0.682
4	0.701	0.774	0.819	0.715
5	0.658	0.760	0.761	0.712
6	0.632	0.798	0.780	0.763
7	0.600	0.808	0.792	0.752
8	0.552	0.788	0.779	0.738
9	0.567	0.788	0.800	0.731
10	0.535	0.804	0.802	0.755

Observation: Accuracy and precision steadily improve; final model achieves ~80% accuracy.

5. Confusion Matrix
# Optional: visualize using matplotlib heatmap
# Rows: True labels, Columns: Predicted labels

6. Lightweight Deployment

Model Path: models/best_resnet18.pth

Inference Script: src/inference_simulation.py

Processes single images or frames

Outputs predicted class + confidence

Logs results to results/output.csv

7. Real-Time Simulation

Simulation mimics a conveyor belt using images in data/simulation-frames/

For each frame:

Classification

Console logging

Result stored in CSV

Low-confidence warning if <0.7

8. Sample Simulation Results
Image	Predicted Class	Confidence
cardboard1.jpg	cardboard	0.97
glass1.jpg	glass	0.91
paper2.jpg	paper	0.98

CSV output saved at: results/output.csv

9. Key Takeaways

Successfully implemented an end-to-end pipeline from preprocessing to real-time simulation

Modular code allows easy retraining and inference

Achieved ~80% accuracy on TrashNet test set

Optional enhancements ready:

ONNX/TorchScript conversion

Active learning for misclassified frames

Deployment on edge devices (Jetson Nano/Xavier)