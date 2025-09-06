# Import necessary libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras

# Scikit-learn for data processing and model evaluation
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from sklearn.datasets import load_breast_cancer

# SHAP for model explainability
import shap

# Set style for plots
sns.set(style="whitegrid")
print("Libraries imported successfully!")

# Load the dataset
cancer_data = load_breast_cancer()
X = pd.DataFrame(cancer_data.data, columns=cancer_data.feature_names)
# The paper uses 0 for malignant and 1 for benign[cite: 62], but scikit-learn's dataset does the opposite.
# We will invert the target to match the paper's convention for clarity in plots.
y = pd.Series(1 - cancer_data.target, name='target')

# Data Standardization
# Features are scaled to have a mean of 0 and a standard deviation of 1.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Stratified Train-Test Split
# The data is split into 80% for training and 20% for testing.
# Stratification ensures that the proportion of benign to malignant samples is the same in both sets.
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print("Dataset Information:")
print(f"Shape of training data: {X_train.shape}")
print(f"Shape of testing data: {X_test.shape}")
print(f"Benign (1) vs. Malignant (0) distribution in training set:\n{y_train.value_counts()}")

#Figure 2: Hexbin plot for Mean Area vs. Mean Perimeter
sns.jointplot(x=X['mean area'], y=X['mean perimeter'], kind="hex", color="#4682B4")
plt.suptitle("Hexbin Plot: Mean Area vs. Mean Perimeter", y=1.02)
plt.show()

plt.figure(figsize=(12, 6))
plt.plot(X['worst texture'], color='b', alpha=0.8)
plt.title('Figure 3: Worst Texture Across Samples')
plt.xlabel('Sample Index')
plt.ylabel('Worst Texture')
plt.show()

plt.figure(figsize=(10, 6))
sns.scatterplot(x=X['mean radius'], y=X['mean texture'], hue=y, palette='coolwarm', alpha=0.8)
plt.title('Mean Radius vs Mean Texture by Diagnosis')
plt.xlabel('Mean Radius')
plt.ylabel('Mean Texture')
plt.legend(title='Target (0=Malignant, 1=Benign)')
plt.show()

# Build the model using Keras Sequential API [cite: 133, 167]
model = keras.Sequential([
    # Input Layer: Accepts 30 features [cite: 137]
    keras.layers.Input(shape=(X_train.shape[1],)),

    # Hidden Layer 1: 128 neurons, ReLU activation [cite: 137]
    keras.layers.Dense(128, activation='relu'),
    # Dropout 1: Rate of 0.2 [cite: 137]
    keras.layers.Dropout(0.2),

    # Hidden Layer 2: 128 neurons, ReLU activation [cite: 137]
    keras.layers.Dense(128, activation='relu'),
    # Dropout 2: Rate of 0.2 [cite: 137]
    keras.layers.Dropout(0.2),

    # Hidden Layer 3: 128 neurons, ReLU activation [cite: 137]
    keras.layers.Dense(128, activation='relu'),
    # Dropout 3: Rate of 0.2 [cite: 137]
    keras.layers.Dropout(0.2),

    # Output Layer: 1 neuron, Sigmoid activation for binary probability [cite: 137]
    keras.layers.Dense(1, activation='sigmoid')
])

# Compile the model with Adam optimizer and binary cross-entropy loss [cite: 145, 146, 148, 149]
model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
              loss='binary_crossentropy',
              metrics=['accuracy'])

# Display the model summary
model.summary()

# Train the model [cite: 150, 151, 152]
history = model.fit(X_train, y_train,
                    epochs=100,
                    batch_size=20,
                    validation_split=0.2, # Using 20% of training data for validation
                    verbose=1)

# Plotting training & validation accuracy and loss
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Plot accuracy
ax1.plot(history.history['accuracy'], label='Train Accuracy')
ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
ax1.set_title('Model Accuracy')
ax1.set_xlabel('Epochs')
ax1.set_ylabel('Accuracy')
ax1.legend()

# Plot loss
ax2.plot(history.history['loss'], label='Train Loss')
ax2.plot(history.history['val_loss'], label='Validation Loss')
ax2.set_title('Model Loss')
ax2.set_xlabel('Epochs')
ax2.set_ylabel('Loss')
ax2.legend()

plt.show()

# Make predictions on the test set
y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int).flatten() # Thresholding at 0.5 [cite: 141]

# Calculate evaluation metrics [cite: 193-195]
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

print(f"Test Accuracy: {accuracy:.2f}")
print(f"Test Precision: {precision:.2f}")
print(f"Test Recall: {recall:.2f}")

# Generate and display the confusion matrix [cite: 178]
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Predicted Malignant', 'Predicted Benign'],
            yticklabels=['Actual Malignant', 'Actual Benign'])
plt.title('Confusion Matrix')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.show()

# Use SHAP to explain the model's predictions
# We use KernelExplainer, a model-agnostic explainer.
# A sample of the training data is used as the background distribution.
explainer = shap.KernelExplainer(model.predict, shap.sample(X_train, 100))
shap_values = explainer.shap_values(X_test)

# SHAP Summary Plot for global feature importance
print("\n--- SHAP Analysis: Global Interpretability ---")
shap.summary_plot(shap_values[0], feature_names=cancer_data.feature_names)

print("\n--- SHAP Analysis (using DeepExplainer) ---")

# 1. Create a DeepExplainer
explainer = shap.DeepExplainer(model, X_train)

# 2. Calculate SHAP values for the test set
shap_values = explainer.shap_values(X_test)

# 3. Correct the shape of the SHAP values array
# The output is a list with one array. We select it.
sv = shap_values[0]

# Check for and remove an unnecessary trailing dimension (e.g., shape from (114, 30, 1) to (114, 30))
if sv.ndim == 3:
    sv = np.squeeze(sv, axis=2)

# 4. Global Interpretability: SHAP Summary Plot
print("   - Generating Global Feature Importance (Summary Plot)...")
# Use the corrected 'sv' array and the feature names from the dataset
shap.summary_plot(sv, features=X_test, feature_names=cancer_data.feature_names)

# 5. Local Interpretability: SHAP Force Plot
print("   - Generating Local Explanation for one prediction (Force Plot)...")
shap.initjs()
shap.force_plot(explainer.expected_value[0],
                sv[0,:], # Use the first row of the corrected 'sv' array
                feature_names=cancer_data.feature_names) # Use feature names here too