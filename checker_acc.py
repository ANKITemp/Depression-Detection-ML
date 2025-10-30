import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

# Load the model
model_path = 'text_emotion.pkl'
pipe_lr = joblib.load(open(model_path, 'rb'))

# Load the dataset
data_path = 'emotion_dataset_raw.csv'
data = pd.read_csv(data_path)

# Display columns in the dataset
st.write("Columns in the dataset:", data.columns)


X = data['Text']
y = data['Emotion']

# Make predictions
y_pred = pipe_lr.predict(X)

# Calculate accuracy
accuracy = accuracy_score(y, y_pred)

# Generate classification report
class_report = classification_report(y, y_pred, target_names=pipe_lr.classes_, output_dict=True)

# Confusion matrix
conf_matrix = confusion_matrix(y, y_pred, labels=pipe_lr.classes_)

# Display results
st.title("Model Evaluation Report")

st.subheader("Overall Accuracy")
st.write(f"Accuracy: {accuracy:.2f}")

st.subheader("Classification Report")
st.write(pd.DataFrame(class_report).transpose())

st.subheader("Confusion Matrix")
fig, ax = plt.subplots(figsize=(10, 7))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=pipe_lr.classes_, yticklabels=pipe_lr.classes_)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
st.pyplot(fig)

# Optional: Add code to calculate additional metrics and display them
# For example, you can calculate precision, recall, F1-score for each class
metrics_df = pd.DataFrame(class_report).transpose()
metrics_df = metrics_df[['precision', 'recall', 'f1-score', 'support']]
metrics_df['precision'] = metrics_df['precision'] * 100
metrics_df['recall'] = metrics_df['recall'] * 100
metrics_df['f1-score'] = metrics_df['f1-score'] * 100

st.subheader("Detailed Metrics")
st.write(metrics_df)
