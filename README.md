🎭 Text Emotion Detection using Machine Learning

Welcome to the Text Emotion Detection project — an end-to-end machine learning application that predicts human emotions from text using NLP and classification algorithms. This project integrates data preprocessing, model training, and an interactive Streamlit web interface for real-time emotion analysis.

🚀 Project Overview

This project analyzes text input and classifies it into emotions such as:
😠 Anger | 🤮 Disgust | 😨 Fear | 🤗 Happy | 😔 Sadness | 😳 Shame | 😮 Surprise | 😐 Neutral

It combines NLP techniques and ML models like Logistic Regression, Random Forest, and SVM for training and prediction, with an elegant Streamlit UI for real-time emotion detection.

🧠 Features

🧹 Text Preprocessing: Cleans raw text using tokenization, stopword removal, and lemmatization.

🤖 Machine Learning Models: Logistic Regression, Random Forest, and SVM pipelines with CountVectorizer.

📊 Interactive Dashboard: Built using Streamlit with charts (Altair) and animations (Lottie).

📁 Custom Input or File Upload: Analyze text typed manually or uploaded via .txt file.

💾 Model Serialization: Trained model stored as text_emotion.pkl using Joblib.

📂 Project Structure
📁 Emotion Detection Project
│
├── emotion_dataset_raw.csv          # Dataset containing text and emotion labels
├── text_emotion.pkl                 # Trained model file (Logistic Regression pipeline)
├── app.py                           # Streamlit main application
├── requirements.txt                 # Python dependencies
└── README.md                        # Project documentation

⚙️ Installation

1️⃣ Clone this repository

git clone https://github.com/ANKITemp/Depression-Detection-ML.git
cd Depression-Detection-ML


2️⃣ Install dependencies

pip install -r requirements.txt


or manually install:

pip install streamlit pandas numpy altair joblib requests streamlit-lottie seaborn neattext scikit-learn

🧩 Model Training Steps
1. Load Dataset
import pandas as pd
df = pd.read_csv("emotion_dataset_raw.csv")

2. Preprocess Text
import neattext.functions as nfx
df['Clean_Text'] = df['Text'].apply(nfx.remove_userhandles)
df['Clean_Text'] = df['Clean_Text'].apply(nfx.remove_stopwords)

3. Split Data
from sklearn.model_selection import train_test_split
x = df['Clean_Text']
y = df['Emotion']
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)

4. Train Models
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import joblib

# Logistic Regression
pipe_lr = Pipeline([('cv', CountVectorizer()), ('lr', LogisticRegression())])
pipe_lr.fit(x_train, y_train)
print(pipe_lr.score(x_test, y_test))

# Random Forest
pipe_rf = Pipeline([('cv', CountVectorizer()), ('rf', RandomForestClassifier(n_estimators=10))])
pipe_rf.fit(x_train, y_train)
print(pipe_rf.score(x_test, y_test))

# SVM
pipe_svm = Pipeline([('cv', CountVectorizer()), ('svc', SVC(kernel='rbf', C=10, probability=True))])
pipe_svm.fit(x_train, y_train)
print(pipe_svm.score(x_test, y_test))

5. Save Best Model
joblib.dump(pipe_lr, open("text_emotion.pkl", "wb"))

🌐 Run the Web Application

Start the Streamlit app:

streamlit run app.py


Your browser will open automatically with a UI to:
✅ Enter text manually
✅ Choose from example texts
✅ Upload a .txt file
✅ View predicted emotion and probability bar chart

📈 Visualization Example
Emotion	Probability
Happy 😊	0.82
Sad 😔	0.12
Fear 😨	0.06
🧾 Example Prediction

Input:

"I am extremely angry right now."

Output:

😠 Anger (Probability: 0.98)

📊 Preprocessing Pipeline

Lowercasing

Tokenization

Stopword Removal

Punctuation Removal

Lemmatization

💡 Future Enhancements

Integrate deep learning models (LSTM/BERT) for higher accuracy.

Expand emotion classes with more complex datasets.

Add voice emotion recognition using speech analysis.

🧑‍💻 Author

👨‍💻 Ankit Raj
🎓 B.Tech CSE, IIITDM Jabalpur
💬 Focused on AI/ML, NLP, and Competitive Programming
🌐 GitHub: ANKITemp

🏁 License

This project is licensed under the MIT License — free for personal and academic use.

✅ Built with ❤️ using Python, Streamlit, and Machine Learning.
