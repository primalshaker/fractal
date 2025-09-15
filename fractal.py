import numpy as np
from PIL import Image, ImageDraw
# To visualize the log-log plot for verification, you can uncomment the following line
import matplotlib.pyplot as plt
import os
import csv

def preprocess_image(image_path, threshold=128):
    """
    Loads an image and converts it into a binary numpy array.

    The box-counting method requires a binary image where the fractal
    object is represented by 1s and the background by 0s.

    Args:
        image_path (str): The path to the image file.
        threshold (int): The pixel value (0-255) to distinguish the object
                         from the background. Pixels with values less than
                         the threshold are considered part of the object.

    Returns:
        np.ndarray: A 2D numpy array representing the binary image.
    """
    print(f"Step 1: Preprocessing the image from '{image_path}'...")

    # Open the image using Pillow and convert it to grayscale
    try:
        image = Image.open(image_path).convert('L')
    except FileNotFoundError:
        print(f"Error: The file '{image_path}' was not found.")
        return None
    
    # Convert the Pillow image to a numpy array
    image_array = np.array(image)

    # Create a binary image by applying the threshold.
    # Pixels corresponding to the fractal object will be 1, background will be 0.
    binary_image = (image_array < threshold).astype(int)

    print("Image preprocessed successfully.")
    return binary_image


def generate_sierpinski_carpet(size=243, iterations=4):
    """
    Generates a Sierpiński carpet as a binary numpy array for testing.
    The theoretical fractal dimension is log(8)/log(3) ≈ 1.8928.

    Args:
        size (int): The width and height of the image. Should be a power of 3.
        iterations (int): The number of recursive steps to create the fractal.

    Returns:
        np.ndarray: A 2D numpy array representing the Sierpiński carpet.
    """
    print(f"Generating a Sierpiński carpet of size {size}x{size} for testing...")
    
    # Start with a solid white square
    carpet = np.ones((size, size), dtype=int)
    
    # Recursively remove the center part
    for i in range(iterations):
        step_size = 3**(iterations - i - 1)
        for r in range(0, size, step_size * 3):
            for c in range(0, size, step_size * 3):
                # Define the center square to be removed
                center_r_start = r + step_size
                center_r_end = r + 2 * step_size
                center_c_start = c + step_size
                center_c_end = c + 2 * step_size
                # Set the center square to black (0)
                carpet[center_r_start:center_r_end, center_c_start:center_c_end] = 0
                
    print("Sierpiński carpet generated.")
    return carpet

def generate_koch_snowflake(size=800, iterations=4):
    """
    Generates a Koch snowflake as a binary numpy array for testing.
    The theoretical fractal dimension is log(4)/log(3) ≈ 1.2619.

    This works by starting with an equilateral triangle and then recursively
    replacing the middle third of every line segment with a triangular bump.

    Args:
        size (int): The width and height of the output image.
        iterations (int): The number of recursive steps.

    Returns:
        np.ndarray: A 2D numpy array representing the Koch snowflake.
    """
    print(f"\nGenerating a Koch snowflake of size {size}x{size} for testing...")

    # Create a blank, black image using Pillow
    image = Image.new('L', (size, size), 0)  # 0 is black
    draw = ImageDraw.Draw(image)

    # Define the initial equilateral triangle, positioning it in the canvas
    height = size * np.sqrt(3) / 2
    margin_v = size * 0.15
    margin_h = size * 0.05
    p1 = (size / 2, margin_v)
    p2 = (margin_h, size - margin_v)
    p3 = (size - margin_h, size - margin_v)
    
    lines = [(p1, p2), (p2, p3), (p3, p1)]

    for _ in range(iterations):
        new_lines = []
        for p_start, p_end in lines:
            x1, y1 = p_start
            x2, y2 = p_end

            # Divide the line into three segments
            p_a = (x1 + (x2 - x1) / 3, y1 + (y2 - y1) / 3)
            p_b = (x1 + 2 * (x2 - x1) / 3, y1 + 2 * (y2 - y1) / 3)

            # Calculate the tip of the new triangle using rotation
            dx = p_b[0] - p_a[0]
            dy = p_b[1] - p_a[1]
            
            # Rotate the segment p_a -> p_b by -60 degrees to get the outward tip
            angle = -np.pi / 3
            x_tip = p_a[0] + (dx * np.cos(angle) - dy * np.sin(angle))
            y_tip = p_a[1] + (dx * np.sin(angle) + dy * np.cos(angle))
            p_tip = (x_tip, y_tip)
            
            # Add the four new, smaller line segments
            new_lines.append((p_start, p_a))
            new_lines.append((p_a, p_tip))
            new_lines.append((p_tip, p_b))
            new_lines.append((p_b, p_end))
        lines = new_lines

    # Draw the final set of lines onto the image
    for line in lines:
        draw.line(line, fill=255, width=1)  # 255 is white

    # Convert the Pillow image to a numpy array
    image_array = np.array(image)
    
    # The fractal is white (pixel value 255), so we find where pixels are > 128
    # and set those to 1 for our binary representation.
    binary_image = (image_array > 128).astype(int)

    print("Koch snowflake generated.")
    return binary_image


def box_counting(binary_image):
    """
    Performs the box-counting algorithm on a binary image.

    This function iterates through different box sizes (scales) and, for each size,
    counts the number of boxes that contain at least one pixel of the fractal object.

    Args:
        binary_image (np.ndarray): The binary image to analyze.

    Returns:
        tuple: A tuple containing two lists:
               - scales (list of ints): The box sizes used.
               - counts (list of ints): The corresponding number of boxes counted for each scale.
    """
    print("\nStep 2: Performing box-counting...")
    
    # Find the smallest dimension of the image to set the max box size
    min_dim = min(binary_image.shape)
    
    # Generate a list of box sizes to use. We use powers of 2 for efficiency and
    # to cover a range of scales. The largest box size is half the smallest
    # dimension of the image.
    n = int(np.floor(np.log2(min_dim)))
    scales = 2**np.arange(0, n)
    
    print(f"Using box sizes (scales): {scales}")

    counts = []
    # Iterate over each box size
    for scale in scales:
        box_count = 0
        # Iterate over the grid defined by the current box size
        for r in range(0, binary_image.shape[0], scale):
            for c in range(0, binary_image.shape[1], scale):
                # Extract the current box from the image
                box = binary_image[r:r+scale, c:c+scale]
                # Check if the box contains any part of the fractal (any non-zero pixels)
                if np.any(box):
                    box_count += 1
        counts.append(box_count)

    print(f"Box counts for each scale: {counts}")
    return scales, counts


def calculate_fractal_dimension(scales, counts):
    """
    Calculates the fractal dimension from the box-counting data.

    The fractal dimension 'D' is the negative of the slope of the line
    fitted to the log-log plot of box count vs. box size.

    Args:
        scales (list): List of box sizes.
        counts (list): List of box counts corresponding to the scales.

    Returns:
        float: The calculated fractal dimension.
    """
    print("\nStep 3: Calculating the fractal dimension...")
    
    # Filter out zero counts to avoid issues with log(0)
    valid_indices = np.where(np.array(counts) > 0)
    if len(valid_indices[0]) < 2:
        print("Not enough data points to calculate a slope. Fractal dimension cannot be determined.")
        return None
        
    filtered_scales = np.array(scales)[valid_indices]
    filtered_counts = np.array(counts)[valid_indices]

    # Calculate the logarithm of scales and counts
    log_scales = np.log(filtered_scales)
    log_counts = np.log(filtered_counts)

    # Use numpy's polyfit to perform a linear regression (degree 1)
    # This finds the slope and intercept of the best-fit line.
    coeffs = np.polyfit(log_scales, log_counts, 1)
    
    # The fractal dimension is the negative of the slope
    fractal_dimension = -coeffs[0]
    
    print(f"Slope of the log-log plot: {coeffs[0]:.4f}")
    
    # --- Optional: Visualization ---
    # Uncomment the following lines to see the log-log plot and the fitted line.
    # This is a great way to verify that the relationship is indeed linear.
    #
    plt.figure(figsize=(8, 6))
    plt.scatter(log_scales, log_counts, label='Data points', color='blue')
    fit_line = coeffs[0] * log_scales + coeffs[1]
    plt.plot(log_scales, fit_line, label=f'Fitted Line (Slope={coeffs[0]:.2f})', color='red')
    plt.title('Log-Log Plot of Box Count vs. Box Size')
    plt.xlabel('log(Box Size)')
    plt.ylabel('log(Box Count)')
    plt.legend()
    plt.grid(True)
    plt.show()
    
    return fractal_dimension

def save_image_from_array(binary_array, filename="fractal.png"):
    """
    Saves a binary numpy array as a PNG image file.

    Args:
        binary_array (np.ndarray): The binary array (0s and 1s) to save.
        filename (str): The name of the file to save the image as.
    """
    # In the binary array, the fractal is 1s and background is 0s.
    # To save as a visible image, we map 1 -> 0 (black) and 0 -> 255 (white)
    # for a more conventional fractal visualization (black object on white background).
    image_array = ((1 - binary_array) * 255).astype(np.uint8)
    image = Image.fromarray(image_array)
    image.save(filename)
    print(f"Visualization saved as '{filename}'")

def analyze_folder(folder_path, output_csv="output.csv"):
    """
    Analyzes all PNG images in a given folder, calculates their fractal dimension,
    and saves the results to a CSV file.

    Args:
        folder_path (str): The path to the folder containing the images.
        output_csv (str): The name of the output CSV file.
    """
    print(f"\nAnalyzing all PNG images in folder: '{folder_path}'...")

    if not os.path.isdir(folder_path):
        print(f"Error: Folder '{folder_path}' not found.")
        return

    results = []
    # List all files in the directory
    for filename in sorted(os.listdir(folder_path)): # sorted() for consistent order
        # Check if the file is a PNG image
        if filename.lower().endswith(".png"):
            image_path = os.path.join(folder_path, filename)
            print(f"\n--- Processing '{filename}' ---")
            
            # Step 1: Preprocess the image
            binary_image = preprocess_image(image_path)
            
            if binary_image is not None:           
                scales, counts = box_counting(binary_image) # Step 2: Perform box counting
                dimension = calculate_fractal_dimension(scales, counts) # Step 3: Calculate dimension
                
                if dimension is not None:
                    print(f"---> Estimated fractal dimension for '{filename}': {dimension:.4f}")
                    results.append([filename, f"{dimension:.4f}"])
                else:
                    print(f"Could not calculate dimension for '{filename}'.")
                    results.append([filename, "N/A"])
            else:
                results.append([filename, "Error processing"])

    # Write the results to a CSV file
    try:
        with open(output_csv, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            # Write header
            writer.writerow(['image_name', 'dimension'])
            # Write data rows
            writer.writerows(results)
        print(f"\nAnalysis complete. Results saved to '{output_csv}'.")
    except IOError:
        print(f"Error: Could not write to file '{output_csv}'.")

if __name__ == "__main__":
    # --- Option 1: Use a test fractal generated by the script ---
    test_image_array = generate_sierpinski_carpet(size=729, iterations=5)       # Generate Sierpiński carpet (theoretical D ≈ 1.893)
    save_image_from_array(test_image_array, "sierpinski_carpet.png")            # save it as an image
    scales, counts = box_counting(test_image_array)                             # box count the fractal
    dimension = calculate_fractal_dimension(scales, counts)                     # Calculate the fractal dimension  
    if dimension is not None:
        print(f"\n---> The estimated fractal dimension is: {dimension:.4f}")
    print("\n" + "="*50 + "\n")
    # # --- Option 2: Use Koch Snowflake generated by the script ---
    # snowflake_array = generate_koch_snowflake(size=800, iterations=5)    # Generate a Koch snowflake (theoretical D ≈ 1.262)
    # save_image_from_array(snowflake_array, "koch_snowflake.png")        # Visualize the generated fractal by saving it as an image
    # scales, counts = box_counting(snowflake_array)                      # Perform box counting on the generated image
    # dimension = calculate_fractal_dimension(scales, counts)             # Calculate and print the fractal dimension

    # if dimension is not None:
    #     print(f"\n---> The estimated fractal dimension for the snowflake is: {dimension:.4f}")

    # print("\n" + "="*50 + "\n")

    
    # if binary_image is not None:
    #     scales, counts = box_counting(binary_image)
    #     dimension = calculate_fractal_dimension(scales, counts)
    #     if dimension is not None:
    #         print(f"\n---> The estimated fractal dimension of '{image_path}' is: {dimension:.4f}")

    # --- Option 3: Use your own image file ---
    # Replace 'fractal_image.png' with the path to your image.
    # Ensure the object of interest is darker than the background.
    # image_path = 'fractal_image.png' 
    # binary_image = preprocess_image(image_path)
    
    # if binary_image is not None:
    #     scales, counts = box_counting(binary_image)
    #     dimension = calculate_fractal_dimension(scales, counts)
    #     if dimension is not None:
    #         print(f"\n---> The estimated fractal dimension of '{image_path}' is: {dimension:.4f}")

    # --- Option 4: Analyze all PNG images in a folder ---
    # To use this:
    # 1. Create a folder (e.g., 'my_fractal_images') in the same directory as this script.
    # 2. Place your PNG images inside that folder.
    # 3. Uncomment the two lines below and change 'my_fractal_images' to your folder's name.
    
    # folder_to_analyze = '/Users/primalshaker/code/pihu/breast-histopathology-images/Benign_Samples'   
    # folder_to_analyze = '/Users/primalshaker/code/pihu/breast-histopathology-images/Malignant_Samples'   
    # analyze_folder(folder_to_analyze)