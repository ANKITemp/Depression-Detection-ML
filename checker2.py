import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, 
                             roc_curve, roc_auc_score, precision_recall_curve, average_precision_score)
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st


model_path = 'text_emotion.pkl'
pipe_lr = joblib.load(open(model_path, 'rb'))


data_path = 'emotion_dataset_raw.csv'
data = pd.read_csv(data_path)


st.write("Columns in the dataset:", data.columns)


X = data['Text']
y = data['Emotion']


y_pred = pipe_lr.predict(X)
y_prob = pipe_lr.predict_proba(X) 

accuracy = accuracy_score(y, y_pred)


class_report = classification_report(y, y_pred, target_names=pipe_lr.classes_, output_dict=True)

conf_matrix = confusion_matrix(y, y_pred, labels=pipe_lr.classes_)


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
metrics_df = pd.DataFrame(class_report).transpose()
metrics_df = metrics_df[['precision', 'recall', 'f1-score', 'support']]
metrics_df['precision'] = metrics_df['precision'] * 100
metrics_df['recall'] = metrics_df['recall'] * 100
metrics_df['f1-score'] = metrics_df['f1-score'] * 100

st.subheader("Detailed Metrics")
st.write(metrics_df)

# ROC Curve and AUC
if len(pipe_lr.classes_) > 2:  # Multiclass classification
    st.subheader("ROC Curves")
    fig, ax = plt.subplots(figsize=(10, 7))
    for i, class_name in enumerate(pipe_lr.classes_):
        fpr, tpr, _ = roc_curve(y == class_name, y_prob[:, i])
        roc_auc = roc_auc_score(y == class_name, y_prob[:, i])
        ax.plot(fpr, tpr, lw=2, label=f'{class_name} (AUC = {roc_auc:.2f})')
    ax.plot([0, 1], [0, 1], color='gray', linestyle='--')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('Receiver Operating Characteristic Curve')
    ax.legend(loc='lower right')
    st.pyplot(fig)

# Precision-Recall Curves
st.subheader("Precision-Recall Curves")
fig, ax = plt.subplots(figsize=(10, 7))
for i, class_name in enumerate(pipe_lr.classes_):
    precision, recall, _ = precision_recall_curve(y == class_name, y_prob[:, i])
    ax.plot(recall, precision, lw=2, label=f'{class_name}')
ax.set_xlabel('Recall')
ax.set_ylabel('Precision')
ax.set_title('Precision-Recall Curves')
ax.legend(loc='best')
st.pyplot(fig)

# Optional: Calculate and display Average Precision Score for each class
avg_precision_scores = {class_name: average_precision_score(y == class_name, y_prob[:, i]) for i, class_name in enumerate(pipe_lr.classes_)}
avg_precision_df = pd.DataFrame(list(avg_precision_scores.items()), columns=['Class', 'Average Precision Score'])
avg_precision_df['Average Precision Score'] = avg_precision_df['Average Precision Score'] * 100

st.subheader("Average Precision Scores")
st.write(avg_precision_df)
