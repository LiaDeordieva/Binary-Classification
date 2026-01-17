import numpy as np

#probability of police call
def sigmoid(z):
    return 1 / (1 + np.exp(-z))     #near 0 or near 1
def forward(X, w):
    weighted_sum = np.matmul(X, w)
    return sigmoid(weighted_sum)    #returns probability

#classify to yes or no (1 or 0)
def classify(X, w):
    return np.round(forward(X, w))

#logarithmic loss (mistakes)
def loss(X, Y, w):
    y_hat = forward(X, w)   #probability
    first_term = Y * np.log(y_hat)  #if Y = 1
    second_term = (1 - Y) * np.log(1 - y_hat)   #if Y = 0
    return -np.average(first_term + second_term)    #small number - good model, huge number - bad model

#gradient descent
def gradient(X, Y, w):
    return np.matmul(X.T, (forward(X, w) - Y)) / X.shape[0]     #mean

#training
def train(X, Y, iterations, lr):
    w = np.zeros((X.shape[1], 1))   #start
    for i in range(iterations):
        print("Iteration %4d => Loss: %.20f" % (i, loss(X, Y, w)))  #current loss
        w -= gradient(X, Y, w) * lr     #changing the weight, lr - learning rate
    return w

#test how good is the model
def test(X, Y, w):
    total_examples = X.shape[0]     #number of data points
    correct_results = np.sum(classify(X, w) == Y)   #prediction (yes or no)
    success_percent = correct_results * 100 / total_examples    #accuracy in percent
    print("\nSuccess: %d/%d (%.2f%%)" %
          (correct_results, total_examples, success_percent))

#prepare data
x1, x2, x3, y = np.loadtxt("police.txt", skiprows=1, unpack=True)
X = np.column_stack((np.ones(x1.size), x1, x2, x3))
Y = y.reshape(-1, 1)
w = train(X, Y, iterations=10000, lr=0.001)     #training start

#test it
test(X, Y, w)

