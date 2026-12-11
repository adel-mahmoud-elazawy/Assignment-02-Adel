# MNIST Fully Connected Neural Network from Scratch Using NumPy

## Project Overview

This project builds a **Fully Connected Neural Network (FCNN) from
scratch using NumPy** to classify handwritten digits from the MNIST
dataset (0--9).

The purpose is to understand how a neural network works without using
deep learning frameworks to build or train it. TensorFlow/Keras is used
**only to download and load MNIST**.

The notebook is designed for beginners. It explains the implementation
step by step, including array shapes, forward propagation, loss
calculation, backpropagation, and gradient descent.

## Project Objectives

-   Understand the basic components of a neural network.
-   Prepare handwritten digit images for a fully connected network.
-   Implement activation functions using NumPy.
-   Perform forward propagation manually.
-   Calculate Cross-Entropy Loss.
-   Implement backpropagation and gradient descent.
-   Train the network using mini-batches.
-   Evaluate the model on unseen test images.

## Dataset: MNIST

MNIST is a dataset of grayscale handwritten digit images representing
numbers 0 through 9.

-   Image size: `28 × 28` pixels.
-   Input features after flattening: `784`.
-   Number of classes: `10`.
-   Training images: `60,000`.
-   Test images: `10,000`.

The dataset is loaded using:

``` python
from tensorflow.keras.datasets import mnist

(X_train, y_train), (X_test, y_test) = mnist.load_data()
```

TensorFlow/Keras is not used to create, train, or evaluate the neural
network.

## Neural Network Architecture

  Layer              Neurons Description
  ---------------- --------- ----------------------------------------------
  Input Layer            784 Receives the flattened image pixels
  Hidden Layer 1         128 Learns patterns from the input
  Hidden Layer 2          64 Learns combinations of patterns
  Output Layer            10 Produces a probability for each digit (0--9)

``` text
       MNIST Image
        28 x 28
           |
           v
     Flatten to 784
           |
           v
      Input Layer
       784 neurons
           |
           v
     Hidden Layer 1
       128 neurons
          ReLU
           |
           v
     Hidden Layer 2
        64 neurons
          ReLU
           |
           v
      Output Layer
        10 neurons
         Softmax
           |
           v
    Predicted Digit
         0–9
```

## Technologies and Libraries

-   **Python** --- programming language.
-   **NumPy** --- matrix operations and neural network calculations.
-   **Matplotlib** --- displaying images and plotting training loss.
-   **TensorFlow/Keras** --- loading the MNIST dataset only.
-   **Jupyter Notebook** --- interactive environment for running the
    project.

No TensorFlow/Keras, PyTorch, or Scikit-learn model is used to train the
neural network.

## Project Structure

``` text
MNIST-Neural-Network/
├── MNIST_Fully_Connected_Neural_Network.ipynb
└── README.md
```

## Installation and Setup

### 1. Install the required libraries

Run this command in your terminal:

``` bash
pip install numpy matplotlib tensorflow notebook
```

TensorFlow is required only for downloading and loading MNIST.

### 2. Open Jupyter Notebook

``` bash
jupyter notebook
```

Open `MNIST_Fully_Connected_Neural_Network.ipynb`.

You can also upload the notebook to **Google Colab** and run it there.

### 3. Run the notebook

Run all cells in order, from the beginning to the end. The first
dataset-loading run may need an internet connection to download MNIST.

## Notebook Sections

The notebook contains these 15 sections:

1.  **Introduction** --- neural networks, fully connected layers, MNIST,
    and the project objective.
2.  **Import Libraries** --- import NumPy, Matplotlib, and the MNIST
    loader.
3.  **Load the MNIST Dataset** --- load and inspect the training and
    test data.
4.  **Data Preprocessing** --- flatten each image into 784 values and
    normalize pixels to 0--1.
5.  **Understanding Neural Network Components** --- neurons, weights,
    biases, layers, and activation functions.
6.  **Define the Neural Network Architecture** --- set the number of
    neurons in each layer.
7.  **Initialize Weights and Biases** --- create the trainable
    parameters.
8.  **Activation Functions** --- implement ReLU and numerically stable
    Softmax.
9.  **Forward Propagation** --- calculate output probabilities.
10. **Loss Function** --- calculate Cross-Entropy Loss.
11. **Backpropagation** --- calculate gradients for weights and biases.
12. **Training the Neural Network** --- train using mini-batches and
    gradient descent.
13. **Model Evaluation** --- calculate test accuracy and
    correct/incorrect predictions.
14. **Test Individual Images** --- display images, actual labels,
    predicted labels, and probabilities.
15. **Conclusion** --- summarize the implementation and learning
    outcomes.

## Training Configuration

  Parameter                          Value
  --------------------- ------------------
  Hidden Layer 1               128 neurons
  Hidden Layer 2                64 neurons
  Learning Rate                        0.1
  Batch Size                           128
  Epochs                                10
  Random Seed                           42
  Hidden Activation                   ReLU
  Output Activation                Softmax
  Loss Function              Cross-Entropy
  Optimization Method     Gradient Descent

Weights use He initialization, which is suitable for layers that use
ReLU. Biases start at zero.

## How the Network Works

### 1. Forward Propagation

The input image passes through the network. Each hidden layer calculates
weighted sums and applies ReLU. The output layer applies Softmax to
produce probabilities for the ten digit classes.

### 2. Loss Calculation

Cross-Entropy Loss measures how much probability the model assigns to
the correct digit. A lower loss indicates better predictions on the
examples being evaluated.

### 3. Backpropagation

Backpropagation calculates gradients that describe how the trainable
parameters affect the loss. Gradients are calculated for all three
weight matrices and all three bias arrays.

### 4. Gradient Descent

The network updates its weights and biases using:

``` text
new_parameter = old_parameter - learning_rate * gradient
```

This process repeats over mini-batches and epochs so the network can
gradually improve its predictions.

## Evaluation

After training, the notebook evaluates the model on the MNIST test
dataset and reports:

-   Number of correct predictions.
-   Number of incorrect predictions.
-   Test accuracy.

It also displays several test images with their actual labels, predicted
labels, and output probabilities.

**Note:** The final loss and accuracy values are produced when the
notebook is run. They are not fixed in this README because they depend
on the training run and environment.

## Important Notes

-   Run notebook cells in order.
-   The neural network is built and trained using NumPy.
-   TensorFlow/Keras is used only to load MNIST.
-   No pre-trained model is used.
-   This is an educational implementation intended to make the
    calculations understandable.
-   Training time depends on the computer or runtime.

## Learning Outcomes

By completing this project, you will gain practical experience with:

-   Representing image data as NumPy arrays.
-   Matrix multiplication and array dimensions.
-   Weights and biases.
-   ReLU and Softmax activation functions.
-   Forward propagation.
-   Cross-Entropy Loss.
-   Backpropagation and gradients.
-   Gradient descent and mini-batch training.
-   Evaluating a classification model.

------------------------------------------------------------------------

**Project:** MNIST Handwritten Digit Classification\
**Approach:** Fully Connected Neural Network from Scratch\
**Main Library:** NumPy
