import numpy as np
import matplotlib.pyplot as plt
import gzip
import struct
from sklearn.model_selection import train_test_split


class FVSBN:
    def __init__(self, input_dim, learning_rate=0.1):
        self.input_dim = input_dim
        self.learning_rate = learning_rate

        # Initialize weights and biases
        # For each pixel, its probability depends on all previous pixels
        self.weights = np.random.normal(0, 0.1, (input_dim, input_dim))
        self.bias = np.zeros(input_dim)

        # Ensure weight matrix is lower triangular (each pixel depends only on previous pixels)
        self.weights = np.tril(self.weights, -1)

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -250, 250)))

    def forward(self, x):
        """Forward pass to calculate conditional probabilities"""
        batch_size = x.shape[0]
        probabilities = np.zeros((batch_size, self.input_dim))

        for i in range(self.input_dim):
            if i == 0:
                # First pixel depends only on bias
                probabilities[:, i] = self.sigmoid(self.bias[i])
            else:
                # Subsequent pixels depend on previous pixels and bias
                linear_combination = np.dot(x[:, :i], self.weights[i, :i]) + self.bias[i]
                probabilities[:, i] = self.sigmoid(linear_combination)

        return probabilities

    def compute_loss(self, x, probabilities):
        """Calculate negative log-likelihood loss"""
        epsilon = 1e-8
        probabilities = np.clip(probabilities, epsilon, 1 - epsilon)
        loss = -np.mean(x * np.log(probabilities) + (1 - x) * np.log(1 - probabilities))
        return loss

    def backward(self, x, probabilities):
        """Backward pass to calculate gradients"""
        batch_size = x.shape[0]

        # Calculate errors
        error = probabilities - x

        # Calculate weight gradients
        grad_weights = np.zeros_like(self.weights)
        grad_bias = np.zeros_like(self.bias)

        for i in range(self.input_dim):
            if i > 0:
                grad_weights[i, :i] = np.mean(error[:, i:i + 1] * x[:, :i], axis=0)
            grad_bias[i] = np.mean(error[:, i])

        return grad_weights, grad_bias

    def update_parameters(self, grad_weights, grad_bias):
        """Update parameters"""
        self.weights -= self.learning_rate * grad_weights
        self.bias -= self.learning_rate * grad_bias

        # Ensure weight matrix remains lower triangular
        self.weights = np.tril(self.weights, -1)

    def train(self, x_train, epochs=100, batch_size=32):
        """Train the model"""
        losses = []

        for epoch in range(epochs):
            # Randomly select batches
            indices = np.random.permutation(len(x_train))
            epoch_loss = 0

            for i in range(0, len(x_train), batch_size):
                batch_indices = indices[i:i + batch_size]
                batch_x = x_train[batch_indices]

                # Forward pass
                probabilities = self.forward(batch_x)

                # Calculate loss
                batch_loss = self.compute_loss(batch_x, probabilities)
                epoch_loss += batch_loss

                # Backward pass
                grad_weights, grad_bias = self.backward(batch_x, probabilities)

                # Update parameters
                self.update_parameters(grad_weights, grad_bias)

            avg_loss = epoch_loss / (len(x_train) // batch_size)
            losses.append(avg_loss)

            if epoch % 10 == 0:
                print(f"Epoch {epoch}, Loss: {avg_loss:.4f}")

        return losses

    def generate_sample(self):
        """Generate a new sample"""
        sample = np.zeros(self.input_dim)

        for i in range(self.input_dim):
            if i == 0:
                prob = self.sigmoid(self.bias[i])
            else:
                linear_combination = np.dot(sample[:i], self.weights[i, :i]) + self.bias[i]
                prob = self.sigmoid(linear_combination)

            sample[i] = 1 if np.random.random() < prob else 0

        return sample


def load_mnist_images(filename):
    """Load MNIST image data"""
    with gzip.open(filename, 'rb') as f:
        # Read file header
        magic, num_images, rows, cols = struct.unpack('>IIII', f.read(16))

        # Read image data
        buffer = f.read(rows * cols * num_images)
        data = np.frombuffer(buffer, dtype=np.uint8).astype(np.float32)
        data = data.reshape(num_images, rows, cols)

        return data


def load_mnist_labels(filename):
    """Load MNIST label data"""
    with gzip.open(filename, 'rb') as f:
        # Read file header
        magic, num_labels = struct.unpack('>II', f.read(8))

        # Read label data
        buffer = f.read(num_labels)
        labels = np.frombuffer(buffer, dtype=np.uint8)

        return labels


def preprocess_data(images, labels, target_digit=3):
    """Preprocess data: select specific digit and binarize"""
    # Select images of specific digit
    digit_indices = np.where(labels == target_digit)[0]
    digit_images = images[digit_indices]

    # Flatten and binarize images
    flattened = digit_images.reshape(len(digit_images), -1)
    binary_images = (flattened > 127).astype(np.float32)

    return binary_images


def visualize_results(original_images, generated_images, num_samples=5):
    """Visualize original and generated images"""
    fig, axes = plt.subplots(2, num_samples, figsize=(12, 5))

    for i in range(num_samples):
        # Display original image
        axes[0, i].imshow(original_images[i].reshape(28, 28), cmap='gray')
        axes[0, i].set_title(f'Original {i + 1}')
        axes[0, i].axis('off')

        # Display generated image
        axes[1, i].imshow(generated_images[i].reshape(28, 28), cmap='gray')
        axes[1, i].set_title(f'Generated {i + 1}')
        axes[1, i].axis('off')

    plt.tight_layout()
    plt.show()


def main():
    # Set random seed for reproducibility
    np.random.seed(42)

    # Load data
    print("Loading MNIST data...")
    images = load_mnist_images('train-images-idx3-ubyte.gz')
    labels = load_mnist_labels('train-labels-idx1-ubyte.gz')

    # Select digit 3 for training (you can change to other digits)
    target_digit = 3
    print(f"Preprocessing data for digit {target_digit}...")
    binary_data = preprocess_data(images, labels, target_digit)

    print(f"Number of {target_digit}'s: {len(binary_data)}")

    # Split into training and testing sets
    x_train, x_test = train_test_split(binary_data, test_size=0.2, random_state=42)

    # Create and train model
    input_dim = 28 * 28  # MNIST image size
    model = FVSBN(input_dim=input_dim, learning_rate=0.1)

    print("Training FVSBN model...")
    losses = model.train(x_train, epochs=50, batch_size=64)

    # Plot training loss
    plt.figure(figsize=(10, 6))
    plt.plot(losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Negative Log Likelihood')
    plt.grid(True)
    plt.show()

    # Generate new samples
    print("Generating new samples...")
    generated_samples = []
    for _ in range(10):
        sample = model.generate_sample()
        generated_samples.append(sample)

    generated_samples = np.array(generated_samples)

    # Visualize results
    print("Visualizing results...")
    visualize_results(x_train[:5], generated_samples[:5])

    # Calculate loss on test set
    test_probabilities = model.forward(x_test[:100])  # Use part of test data
    test_loss = model.compute_loss(x_test[:100], test_probabilities)
    print(f"Test loss: {test_loss:.4f}")


if __name__ == "__main__":
    main()