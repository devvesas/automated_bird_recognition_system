"""
CNN demo: vertical line detection
- class 0: vertical line present
- class 1: no vertical line

"""

import numpy as np


# "label": "Vertical line present - centered clean"
# A single clean vertical line in the middle column (col index = 2)
input_grid_01 = np.array([
    [0,  0,  3,  0,  0,  0],
    [0,  0,  3,  0,  0,  0],
    [0,  0,  3,  0,  0,  0],
    [0,  0,  3,  0,  0,  0],
    [0,  0,  3,  0,  0,  0],
    [0,  0,  3,  0,  0,  0]
])
label_01 = "Vertical line present - centered clean"
expected_outcome_01 = 0


# "label": "Vertical line present - left-ish column"
input_grid_02 = np.array([
    [0,  3,  0,  0,  0,  0],
    [0,  3,  0,  0,  0,  0],
    [0,  3,  0,  0,  0,  0],
    [0,  3,  0,  0,  0,  0],
    [0,  3,  0,  0,  0,  0],
    [0,  3,  0,  0,  1,  0]
])
label_02 = "Vertical line present - left-ish column"
expected_outcome_02 = 0


# "label": "Vertical line present - noisy background"
input_grid_03 = np.array([
    [1,  0,  3,  2,  0,  0],
    [0,  1,  3,  0,  0,  0],
    [0,  0,  3,  0,  0,  3],
    [0,  1,  3,  0,  0,  0],
    [0,  0,  3,  0,  2,  0],
    [2,  0,  3,  0,  1,  0]
])
label_03 = "Vertical line present - noisy background"
expected_outcome_03 = 0

# "label": "No vertical line - mostly zeros"
input_grid_04 = np.array([
    [0,  0,  0,  0,  0,  3],
    [0,  1,  0,  0,  0,  0],
    [0,  0,  0,  0,  0,  0],
    [0,  0,  0,  0,  0,  0],
    [0,  0,  0,  0,  0,  0],
    [0,  0,  2,  0,  0,  0]
])
label_04 = "No vertical line - mostly zeros"
expected_outcome_04 = 1

# "label": "No vertical line - noisy background"
input_grid_05 = np.array([
    [1,  0,  0,  0,  0,  0],
    [1,  0,  0,  1,  0,  0],
    [0,  1,  0,  0,  1,  0],
    [0,  0,  3,  0,  2,  1],
    [0,  2,  0,  0,  0,  0],
    [0,  0,  1,  3,  0,  1]
])
label_05 = "No vertical line - noisy background"
expected_outcome_05 = 1

# "label": "Vertical line present - multiple columns"
input_grid_06 = np.array([
    [0,  2,  0,  2,  0,  3],
    [0,  2,  0,  2,  0,  3],
    [0,  2,  0,  3,  0,  3],
    [0,  2,  0,  2,  0,  3],
    [0,  2,  0,  2,  0,  3],
    [0,  2,  0,  2,  0,  3]
])
label_06 = "Vertical line present - multiple columns"
expected_outcome_06 = 0

#  "label": "No vertical line - diagonal only"
input_grid_07 = np.array([
    [3,  0,  0,  0,  0,  0],
    [0,  3,  0,  0,  0,  0],
    [0,  0,  3,  0,  0,  0],
    [0,  0,  0,  3,  0,  0],
    [0,  0,  0,  0,  3,  0],
    [0,  0,  0,  0,  0,  3]
])
label_07 = "No vertical line - diagonal only"
expected_outcome_07 = 1

#  "label": "Dim vertical line"
input_grid_08 = np.array([
    [0,  0,  1,  0,  0,  0],
    [0,  0,  1,  0,  0,  0],
    [0,  0,  1,  0,  0,  0],
    [0,  0,  1,  0,  0,  0],
    [0,  0,  1,  0,  0,  0],
    [0,  0,  1,  0,  0,  0]
])
label_08 = "Dim vertical line"
expected_outcome_08 = 0

# 3x3 vertical-line detection filter (manually defined)
# Sum only the center column to avoid side-value interference (especially negatives)
conv_filter = np.array([
    [-1, 2, -1],
    [-1, 2, -1],
    [-1, 2, -1]
])

# Function to perform 2D convolution
# This function takes an input image and a convolution kernel, and returns the convolved output
def convolve2d(img, kernel):

    image_height, image_width = img.shape
    kernel_height, kernel_width = kernel.shape
    output_height = image_height - kernel_height + 1
    output_width = image_width - kernel_width + 1
    output = np.zeros((output_height, output_width))

    for row in range(output.shape[0]):
        for col in range(output.shape[1]):
            image_region = img[row:row+kernel_height, col:col+kernel_width]
            output[row, col] = np.sum(image_region * kernel)
            #print(f"Convolving region at row {row}, col {col}:\n{image_region}\nwith kernel:\n{kernel}\nMultiplication:\n{image_region * kernel} \n Result: {output[row, col]}\n")
    #exit (0)        
    return output

def relu(feature_map):
    # Apply the ReLU activation function, which sets all negative values to zero
    # This is a common activation function in neural networks
    return np.maximum(0, feature_map)

# Define the max pooling function with parameters: input image and pooling size (default 2x2)
def max_pooling0(img, size=2):

    image_height, image_width = img.shape
    output_height = image_height // size
    output_width = image_width // size
    pooled = np.zeros((output_height, output_width))

    for i in range(output_height):
        for j in range(output_width):
            region = img[i*size:(i+1)*size, j*size:(j+1)*size]
            pooled[i, j] = np.max(region)
    
    return pooled


def max_pooling(ReLU_out):
    # Max pooling with pool size 2x2 and stride 2. 
    pool_size = 2
    stride = 2
    rows = []
    input_image_height, input_image_width = ReLU_out.shape
    i = 0
    while (i + pool_size) <= input_image_height:
        j = 0
        row = []
        while (j + pool_size) <= input_image_width:
            region = ReLU_out[i:i+pool_size, j:j+pool_size]
            pooled_value = np.max(region)
            print(f"Pooling region at ({i}:{i+pool_size}, {j}:{j+pool_size}):\n{region}\nMax value: {pooled_value}\n")
            row.append(pooled_value)
            j += stride
        i += stride
        rows.append(row)
        pooled_array = np.array(rows)
    return pooled_array

# Function to flatten the pooled image into a 1D array
def flatten(pooled_output):
    return pooled_output.flatten()

def fully_connected(flat, weights, bias):
    # Perform a dot product between the flattened input and the weights, then add the bias
    # The weights should be shaped (input_features, output_features)
    return np.dot(flat, weights) + bias

# Function to apply softmax to the output of the dense layer
def softmax(logits):
    # Subtract max value from each element for numerical stability (prevents overflow)
    exp = np.exp(logits - np.max(logits))  
    # Divide each exponentiated value by the sum of all exponentiated values to get probabilities
    return exp / np.sum(exp)

def detect_pattern(input_grid, label, expected_outcome):

    # Step 1: Convolution
    feature_map = convolve2d(input_grid, conv_filter)

    # Step 2: Max Pooling
    pooled = max_pooling(feature_map)
    
    # Step 3: ReLU
    relu_out = relu(pooled)

    # Step 4: Flatten to 1D array
    flat = flatten(relu_out)
   
    # Step 5: Fully Connected Layer
    weights = np.array([
        [0.0, -2.99887767],   # feature 0 weight for class0, class1
        [0.0, -1.42979536],
        [0.0,  0.61792643],
        [0.0,  2.45679079],
    ])
    bias = np.array([0.0, 8.67542649])

    output = fully_connected(flat, weights, bias)

    # Step 6: Softmax Prediction
    probs = softmax(output)
    predicted_class = np.argmax(probs)

    # Print results
    print("Input grid:\n", input_grid)
    print("Kernel:\n", conv_filter)
    print("Convolution output:\n", feature_map)
    print("Pooled output:\n", pooled)
    print("ReLU output:\n", relu_out)
    print("Flattened:\n", flat)
    print("FC output:\n", output)
    print("Softmax probabilities:\n", probs)
    print("Predicted class:", predicted_class, "(0 = vertical line present, 1 = no vertical line)")
    print("Label:", label)
    print("-------------------------------------\n")
    print(expected_outcome == predicted_class)
    print("\n=====================================\n")


# Example calls to the function with different input grids and labels
detect_pattern(input_grid_01, label_01, expected_outcome_01)
#detect_pattern(input_grid_02, label_02, expected_outcome_02)
#detect_pattern(input_grid_03, label_03, expected_outcome_03)
#detect_pattern(input_grid_04, label_04, expected_outcome_04)
#detect_pattern(input_grid_05, label_05, expected_outcome_05)
#detect_pattern(input_grid_06, label_06, expected_outcome_06)
#detect_pattern(input_grid_07, label_07, expected_outcome_07)
#detect_pattern(input_grid_08, label_08, expected_outcome_08)