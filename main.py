import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Generate synthetic data
np.random.seed(42)
n_samples = 100
features = np.random.rand(n_samples, 5) # 5 microhabitat features
labels = np.random.randint(0, 3, n_samples) # 3 bird species

# Create Pandas DataFrame for better data handling
data = pd.DataFrame(features, columns=['feature1', 'feature2', 'feature3', 'feature4', 'feature5'])
data['species'] = labels

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    data.drop('species', axis=1), data['species'], test_size=0.2, random_state=42
)

# Scale features using StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Build a simple neural network model
model = Sequential([
    Dense(128, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    Dense(64, activation='relu'),
    Dense(3, activation='softmax') # 3 output classes (bird species)
])

# Compile the model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Train the model
model.fit(X_train_scaled, y_train, epochs=100, batch_size=32, verbose=0)

# Evaluate the model
loss, accuracy = model.evaluate(X_test_scaled, y_test, verbose=0)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")

#Error Handling for potential issues during model training and evaluation.
try:
    model.fit(X_train_scaled, y_train, epochs=100, batch_size=32, verbose=0)
    loss, accuracy = model.evaluate(X_test_scaled, y_test, verbose=0)
    print(f"Test Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")
except ValueError as e:
    print(f"An error occurred during model training or evaluation: {e}")
except tf.errors.InvalidArgumentError as e:
    print(f"TensorFlow InvalidArgumentError: {e}")
except Exception as e:
    print(f"An unexpected error occurred: {e}")