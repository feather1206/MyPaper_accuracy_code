import os
import numpy as np
import cv2
from sklearn.metrics import precision_score, recall_score
import matplotlib.pyplot as plt

# select your folders and filename
predicted_folder = r"Your_code_here"
ground_truth_folder = r"your_code_here"
filename = "image.png"

predicted_path = os.path.join(predicted_folder, filename)
ground_truth_path = os.path.join(ground_truth_folder, filename)

# image reading
predicted_image = cv2.imread(predicted_path, cv2.IMREAD_GRAYSCALE)
ground_truth_image = cv2.imread(ground_truth_path, cv2.IMREAD_GRAYSCALE)

if predicted_image is None or ground_truth_image is None:
    raise FileNotFoundError(f"The image could not be loaded.\nPred: {predicted_path}\nGT: {ground_truth_path}")

# resize predicted image to match ground truth size
gt_height, gt_width = ground_truth_image.shape[:2]
predicted_image_resized = cv2.resize(predicted_image, (gt_width, gt_height), interpolation=cv2.INTER_NEAREST)

predicted_binary = (predicted_image_resized == 255).astype(np.uint8)
ground_truth_binary = (ground_truth_image == 255).astype(np.uint8)

precision = precision_score(ground_truth_binary.flatten(), predicted_binary.flatten())
recall = recall_score(ground_truth_binary.flatten(), predicted_binary.flatten())

intersection = np.logical_and(predicted_binary, ground_truth_binary).sum()
union = np.logical_or(predicted_binary, ground_truth_binary).sum()
iou = intersection / union if union > 0 else 0

print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"IoU: {iou:.4f}")

color_map = np.zeros((gt_height, gt_width, 3), dtype=np.uint8)

# True Positive 
color_map[(predicted_binary == 1) & (ground_truth_binary == 1)] = [0, 255, 0]
# False Negative 
color_map[(predicted_binary == 0) & (ground_truth_binary == 1)] = [255, 0, 0]
# False Positive 
color_map[(predicted_binary == 1) & (ground_truth_binary == 0)] = [0, 0, 255]


plt.figure(figsize=(15, 6))

plt.subplot(1, 4, 1)
plt.title("Predicted (Binary)")
plt.imshow(predicted_binary, cmap='gray')

plt.subplot(1, 4, 2)
plt.title("Ground Truth (Binary)")
plt.imshow(ground_truth_binary, cmap='gray')

plt.subplot(1, 4, 3)
plt.title("Overlap Visualization")
plt.imshow(color_map[..., ::-1])  # BGR→RGB conversion

plt.subplot(1, 4, 4)
plt.title("Color Legend")
legend = np.zeros((100, 300, 3), dtype=np.uint8)
legend[10:40, 10:60] = [0, 255, 0]
legend[10:40, 110:160] = [255, 0, 0]
legend[10:40, 210:260] = [0, 0, 255]
plt.imshow(legend)
plt.text(70, 30, "TP (correct)", color='green', fontsize=10, va='center')
plt.text(170, 30, "FN (missed)", color='red', fontsize=10, va='center')
plt.text(270, 30, "FP (false detect)", color='blue', fontsize=10, va='center')
plt.axis('off')

plt.tight_layout()
plt.show()
