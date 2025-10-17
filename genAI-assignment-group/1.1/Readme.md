# FVSBN for MNIST Digit Generation

### Prerequisites

####　 dependencies need to be installed. They can be installed via pip with a single command.

- Required Libraries:
  numpy
  matplotlib
  scikit-learn
  gzip/struct
- Installation Command
  Run the following command to install all required libraries:

pip install numpy matplotlib scikit-learn

#### Dataset Preparation

the MNIST dataset. You need to download the required binary files and place them in the same folder.

1. Download MNIST Files

Download the following 2 files(in the package):

- Training images: train-images-idx3-ubyte.gz
- Training labels: train-labels-idx1-ubyte.gz

2. Verify File Placement

After downloading, your folder structure should look like this:
your_folder/
├─ fvsbn_mnist.py
├─ train-images-idx3-ubyte.gz
└─ train-labels-idx1-ubyte.gz

3. Code Configuration (Optional)

You can adjust key parameters in the main() function.

Common Adjustments
Target Digit: Change the digit the model learns to generate.Find target_digit = 3 in main() and replace 3 with any digit from 0 to 9.
Training Epochs: Adjust how many times the model iterates over the dataset.Find losses = model.train(x_train, epochs=50, batch_size=64) and modify epochs=50.
Batch Size: Change the number of samples processed per training step.Modify batch_size=64 in losses = model.train(x_train, epochs=50, batch_size=64).

4. Run the Code

python fvsbn_mnist.py

5. What to Expect During Execution

The code will run in 5 main stages, with clear print messages to track progress:
Data Loading:
Data Preprocessing
Training
Loss Visualization
Sample Generation & Visualization
Test Loss 6. Troubleshooting

"FileNotFoundError": The MNIST files are missing or in the wrong folder.

Slow Training: Reduce epochs or increase batch_size.
