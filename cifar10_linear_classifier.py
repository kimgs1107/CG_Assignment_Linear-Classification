import argparse  # Parse command-line options
import os  # Handle file paths
import pickle  # Read CIFAR-10 batch files
import numpy as np  # Matrix and vector operations


# CIFAR-10 dataset directory name
CIFAR10_DIR = "cifar-10-batches-py"


class LinearClassifier:
    """CIFAR-10 linear classifier: score = XW + B."""

    def __init__(self, input_dim, num_classes, weight_scale=0.001, seed=0):
        # Create a random number generator
        rng = np.random.default_rng(seed)

        # Initialize weight matrix W randomly
        self.W = rng.normal(0.0, weight_scale, size=(input_dim, num_classes))

        # Initialize bias vector B with zeros
        self.B = np.zeros(num_classes)

    def scores(self, X):
        # Compute score matrix: XW + B
        return X @ self.W + self.B

    def loss_and_gradient(self, X, y, reg=1e-4, delta=1.0):
        # Number of input images
        num_train = X.shape[0]

        # Compute class scores
        scores = self.scores(X)

        # Get scores of the correct classes
        correct_scores = scores[np.arange(num_train), y].reshape(-1, 1)

        # Compute margins for SVM loss
        margins = scores - correct_scores + delta

        # Correct class margin is not used
        margins[np.arange(num_train), y] = 0.0

        # Keep only positive margins
        margins = np.maximum(0.0, margins)

        # Average SVM loss
        loss = np.sum(margins) / num_train

        # Add L2 regularization
        loss += reg * np.sum(self.W * self.W)

        # Build gradient indicator matrix
        binary = np.zeros_like(margins)
        binary[margins > 0] = 1.0

        # Count positive margins per image
        row_sum = np.sum(binary, axis=1)

        # Set correct class gradient
        binary[np.arange(num_train), y] = -row_sum

        # Compute gradient for W
        dW = X.T @ binary / num_train + 2.0 * reg * self.W

        # Compute gradient for B
        dB = np.sum(binary, axis=0) / num_train

        # Return loss, gradients, and margins
        return loss, dW, dB, margins

    def train(self, X, y, learning_rate=1e-7, reg=1e-4, num_iters=1000, batch_size=200):
        # Random generator for mini-batches
        rng = np.random.default_rng(0)

        # Number of training images
        num_train = X.shape[0]

        for it in range(num_iters):
            # Pick a random mini-batch
            batch_idx = rng.choice(num_train, batch_size, replace=True)
            X_batch = X[batch_idx]
            y_batch = y[batch_idx]

            # Compute loss and gradients
            loss, dW, dB, _ = self.loss_and_gradient(X_batch, y_batch, reg=reg)

            # Update W and B by gradient descent
            self.W -= learning_rate * dW
            self.B -= learning_rate * dB

            # Print training progress
            if it == 0 or (it + 1) % 100 == 0:
                print(f"iter {it + 1:4d}/{num_iters}: loss = {loss:.4f}")

    def predict(self, X):
        # Choose the class with the highest score
        return np.argmax(self.scores(X), axis=1)

    def accuracy(self, X, y):
        # Compare predictions with true labels
        pred = self.predict(X)
        return np.mean(pred == y)


def load_pickle(path):
    # Load one CIFAR-10 pickle file
    with open(path, "rb") as f:
        return pickle.load(f, encoding="latin1")


def load_cifar10(data_dir):
    # Build CIFAR-10 folder path
    cifar_dir = os.path.join(data_dir, CIFAR10_DIR)

    # Check if CIFAR-10 folder exists
    if not os.path.isdir(cifar_dir):
        raise FileNotFoundError(
            f"CIFAR-10 folder not found: {cifar_dir}\n"
            f"Place {CIFAR10_DIR} inside {data_dir}."
        )

    # Store training batches
    X_train_parts = []
    y_train_parts = []

    # Load five training batches
    for i in range(1, 6):
        batch = load_pickle(os.path.join(cifar_dir, f"data_batch_{i}"))
        X_train_parts.append(batch["data"])
        y_train_parts.extend(batch["labels"])

    # Load test batch
    test_batch = load_pickle(os.path.join(cifar_dir, "test_batch"))

    # Combine training data and labels
    X_train = np.vstack(X_train_parts).astype(np.float64)
    y_train = np.array(y_train_parts, dtype=np.int64)

    # Convert test data and labels
    X_test = test_batch["data"].astype(np.float64)
    y_test = np.array(test_batch["labels"], dtype=np.int64)

    # Return train and test sets
    return X_train, y_train, X_test, y_test


def preprocess(X_train, X_test):
    # Compute mean image from training data
    mean_image = np.mean(X_train, axis=0)

    # Subtract mean image
    X_train = X_train - mean_image
    X_test = X_test - mean_image

    # Scale pixel values for stable training
    X_train = X_train / 255.0
    X_test = X_test / 255.0

    # Return preprocessed data
    return X_train, X_test


def main():
    # Create command-line argument parser
    parser = argparse.ArgumentParser(description="CIFAR-10 linear classification assignment")

    # Add program options
    parser.add_argument("--data-dir", default=".", help="Directory containing cifar-10-batches-py")
    parser.add_argument("--num-iters", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--reg", type=float, default=1e-4)
    args = parser.parse_args()

    # Load CIFAR-10 data
    X_train, y_train, X_test, y_test = load_cifar10(args.data_dir)

    # Preprocess image data
    X_train, X_test = preprocess(X_train, X_test)

    # CIFAR-10 has 10 classes
    num_classes = 10

    # Create linear classifier
    classifier = LinearClassifier(input_dim=X_train.shape[1], num_classes=num_classes)

    # Print W and B shapes
    print("W shape:", classifier.W.shape)
    print("B shape:", classifier.B.shape)
    print()

    # Compute scores for first 5 training images
    initial_scores = classifier.scores(X_train[:5])

    # Compute margins for first 5 training images
    _, _, _, initial_margins = classifier.loss_and_gradient(X_train[:5], y_train[:5], reg=args.reg)

    # Print score matrix before training
    print("Score matrix for 5 images before training:")
    print(np.round(initial_scores, 4))
    print()

    # Print margin matrix before training
    print("Margin matrix for 5 images before training:")
    print(np.round(initial_margins, 4))
    print()

    # Train the classifier
    classifier.train(
        X_train,
        y_train,
        learning_rate=args.learning_rate,
        reg=args.reg,
        num_iters=args.num_iters,
        batch_size=args.batch_size,
    )

    # Compute scores for first 5 test images
    trained_scores = classifier.scores(X_test[:5])

    # Print score matrix after training
    print()
    print("Score matrix for 5 test images after training:")
    print(np.round(trained_scores, 4))
    print()

    # Compute final accuracies
    train_acc = classifier.accuracy(X_train, y_train)
    test_acc = classifier.accuracy(X_test, y_test)

    # Print accuracy results
    print(f"Train Accuracy: {train_acc * 100:.2f}%")
    print(f"Test Accuracy:  {test_acc * 100:.2f}%")


if __name__ == "__main__":
    # Run main function
    main()
