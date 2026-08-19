# Binary Classification from Scratch in Python

A custom Logistic Regression algorithm built from scratch using NumPy to predict binary outcomes (predicting the likelihood of police calls based on pizzeria noise, reservations, weather, and tourist count)

## Project Overview

This project implements binary logistic regression using pure matrix operations in NumPy. It demonstrates the underlying mathematical mechanics of gradient descent, binary cross-entropy loss, and activation functions used in fundamental classification models

## Mathematical Implementation

The classifier is built using fundamental vector operations:

- **Sigmoid Activation Function:** Maps weighted inputs to a probability value between 0 and 1:
  $$\sigma(z) = \frac{1}{1 + e^{-z}}$$
- **Binary Cross-Entropy Loss (Log Loss):** Measures classification performance by penalizing incorrect high-confidence predictions:
  $$J(w) = -\frac{1}{m} \sum_{i=1}^{m} \left[ y^{(i)} \log(\hat{y}^{(i)}) + (1 - y^{(i)}) \log(1 - \hat{y}^{(i)}) \right]$$
- **Gradient Descent:** Iteratively updates feature weights $w$ by computing gradients of the loss function:
  $$w := w - \alpha \cdot \frac{1}{m} X^T (\hat{Y} - Y)$$

## Data Features

The model trains on daily restaurant/pizzeria activity data (`police.txt`):
- `Reservations`: Number of daily table reservations
- `Temperature`: Daily mean temperature (°C)
- `Tourists`: Number of visiting tourist groups
- `Police`: Target binary label (`1` = police called due to noise, `0` = no call)

## Tech Stack

- **Language:** Python 3
- **Data Processing & Math:** `NumPy`

## Result

<img width="390" height="527" alt="Снимок экрана — 2026-08-19 в 20 38 56" src="https://github.com/user-attachments/assets/14cb27ae-2959-425f-9529-3611a058d614" />

## Repository Structure

```text
.
├── binaryClassifier/
│   ├── main.py    #Logistic regression built from scratch in NumPy
│   └── police.txt        #Tab-separated training dataset
└── README.md            #Project documentation
