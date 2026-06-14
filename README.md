# tensorflow-100-days-16-cnn-mnist

This repository implements a Convolutional Neural Network (CNN) in TensorFlow 2 to classify handwritten digits from the MNIST dataset. It is Project 16 of a 100-day TensorFlow coding challenge.

## Description
Handwritten digit recognition is a benchmark computer vision problem. While standard fully connected Multilayer Perceptrons (MLPs) can solve this, they ignore spatial hierarchies in images. Convolutional Neural Networks (CNNs) use shared weights and receptive fields to extract local features, achieving higher accuracy with fewer parameters.

This project implements a classic CNN architecture using Keras. It normalizes pixel values, reshapes data to include channel inputs, applies Early Stopping based on validation loss, and evaluates performance on a test partition.

## Model Architecture
The network has the following layer structure:
1. **Input Layer**: Grayscale image tensor of shape $(28, 28, 1)$.
2. **Convolutional Layer 1**: 32 filters of size $3 \times 3$, ReLU activation. Outputs tensor of shape $(26, 26, 32)$.
3. **Max Pooling 1**: Downsamples by a factor of 2. Outputs shape $(13, 13, 32)$.
4. **Convolutional Layer 2**: 64 filters of size $3 \times 3$, ReLU activation. Outputs tensor of shape $(11, 11, 64)$.
5. **Max Pooling 2**: Downsamples by a factor of 2. Outputs shape $(5, 5, 64)$.
6. **Flatten Layer**: Flattens input to a 1D vector of size $1600$.
7. **Dense Layer**: 64 fully connected hidden nodes, ReLU activation.
8. **Output Layer**: 10 fully connected nodes (representing digits 0-9), Softmax activation.

## How to Run
1. Ensure dependencies are installed:
   ```bash
   pip install tensorflow matplotlib numpy
   ```
2. Execute the training script:
   ```bash
   python main.py
   ```

## Results and Visualizations
Running the training script outputs `cnn_mnist_results.png` which shows:
- **Loss Curves**: The training and validation loss curves showing convergence.
- **Accuracy Curves**: The training and validation accuracy curves (validation accuracy typically exceeds 98.8%+).
- **CNN Predictions Showcase**: A grid of 12 random test digits displaying their predicted (P) and true (T) classes, color-coded (green for correct, red for incorrect).

![MNIST CNN Results](cnn_mnist_results.png)

## Tags
`tensorflow2` `cnn` `mnist` `digit-recognition` `computer-vision` `keras` `early-stopping` `100-days-of-code` `python`
