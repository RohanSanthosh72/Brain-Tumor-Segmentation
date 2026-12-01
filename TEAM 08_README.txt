Brain-Tumor-Segmentation-Team08

Computer Vision Project # Brain Tumor Segmentation Using
Attention-Enhanced U-Net

Course: BITS F459 – Computer Vision
Team: 08
Institution: BITS Pilani, Dubai Campus Team Member:
Rohan,Joanna,Owais,Vishal

Project Overview

This project explores brain tumor segmentation from MRI images using
U-Net and Attention-Enhanced U-Net architectures. It investigates six
loss functions to compare their impact on segmentation performance.

Team Members

-   Joanna Aldrin – Dataset Preparation and Attention U-Net
-   Rohan Santhosh – Dataset Preparation and Attention U-Net
-   Vishal – U-Net Implementation and Evaluation
-   Owais – U-Net Implementation and Evaluation

Repository Contents

-   Computer_Vision_Project_Team08_RESULTS_ARCHITECTURE.ipynb – Main
    implementation notebook.
-   requirements.txt – Required Python libraries.
-   results/ – Architecture diagram and preliminary result
    visualizations.

Dataset

The experiments are designed for the BraTS 2021 dataset. The notebook
also supports synthetic demo data for pipeline verification.

The actual BraTS dataset is not included in this repository. Users must
obtain the dataset separately and configure the data path before running
real-data experiments.

How to Run

1.  Open the notebook in Google Colab.
2.  Select a GPU runtime, if available.
3.  Install the required dependencies.
4.  Configure the dataset path.
5.  Set use_synthetic_demo to False for actual BraTS experiments.
6.  Run the notebook cells sequentially.

Implementation

The project includes: - MRI preprocessing and dataset preparation. -
Standard U-Net implementation. - Attention U-Net implementation. - Six
loss functions. - Model training and evaluation. - DSC and HD95
metrics. - Results visualization.

Reproducibility

The notebook uses fixed random seeds and a consistent experimental
configuration to support reproducibility.
