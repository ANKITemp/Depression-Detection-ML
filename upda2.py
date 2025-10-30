import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import joblib
from streamlit_lottie import st_lottie
import requests

# Load the model
pipe_lr = joblib.load(open("text_emotion.pkl", "rb"))

# Emoji dictionary
emotions_emoji_dict = {
    "anger": "😠", "disgust": "🤮", "fear": "😨😱", "happy": "🤗", "joy": "😂",
    "neutral": "😐", "sad": "😔", "sadness": "😔", "shame": "😳", "surprise": "😮"
}

# Functions for predictions
def predict_emotions(docx):
    results = pipe_lr.predict([docx])
    return results[0]

def get_prediction_proba(docx):
    results = pipe_lr.predict_proba([docx])
    return results

# Function to load Lottie animations
def load_lottieurl(url: str):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

# Streamlit App
def main():
    st.set_page_config(page_title="Text Emotion Detection", page_icon="😊", layout="wide")

    st.title("Text Emotion Detection")
    st.markdown("### Detect emotions in text with a machine learning model.")
    
    # Load animation
    lottie_url = "https://assets9.lottiefiles.com/packages/lf20_tfb3estd.json"
    lottie_json = load_lottieurl(lottie_url)
    
    if lottie_json:
        st_lottie(lottie_json, height=200, key="animation")

    st.sidebar.title("Options")
    st.sidebar.markdown("Select example text or enter your own.")

    example_texts = [
        "I am very happy today!",
        "I feel so sad and depressed.",
        "I am extremely angry right now.",
        "This is a wonderful surprise!",
        "I am scared of the dark."
    ]

    selected_example = st.sidebar.selectbox("Choose an example text", example_texts)
    custom_text = st.sidebar.text_area("Enter custom text", value="")

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Help")
    st.sidebar.markdown("""
        - **Type or select text**: Enter text manually or choose from example texts.
        - **Submit**: Click the submit button to analyze the emotion.
        - **View Results**: See the predicted emotion and its probability.
    """)

    st.markdown("#### Enter Text for Emotion Detection")

    # Use custom text or example text based on user input
    raw_text = st.text_area("Type Here", value=selected_example if selected_example else custom_text)

    submit_text = st.button("Submit")

    if submit_text and raw_text:
        col1, col2 = st.columns(2)

        # Get predictions
        prediction = predict_emotions(raw_text)
        probability = get_prediction_proba(raw_text)

        # Convert probabilities to DataFrame
        proba_df = pd.DataFrame(probability, columns=pipe_lr.classes_).T.reset_index()
        proba_df.columns = ["Emotion", "Probability"]
        proba_df = proba_df.sort_values(by="Probability", ascending=False)
        
        # Highest probability
        highest_prob_emotion = proba_df.iloc[0]["Emotion"]
        highest_prob_value = proba_df.iloc[0]["Probability"]

        with col1:
            st.markdown("#### Original Text")
            st.write(raw_text)

            st.markdown("#### Prediction")
            emoji_icon = emotions_emoji_dict.get(highest_prob_emotion, "🤔")  # Default emoji for unknown emotions
            st.write(f"**{highest_prob_emotion.capitalize()} {emoji_icon}**")
            st.write(f"**Probability:** {highest_prob_value:.2f}")

        with col2:
            st.markdown("#### Prediction Probability")
            st.write(proba_df)

            fig = alt.Chart(proba_df).mark_bar().encode(
                x='Emotion',
                y='Probability',
                color='Emotion'
            ).properties(
                width=600,
                height=400
            ).configure_axis(
                grid=False
            ).configure_view(
                strokeWidth=0
            )
            st.altair_chart(fig, use_container_width=True)

    st.sidebar.markdown("### Preprocessing Steps")
    st.sidebar.markdown("""
        1. **Lowercasing**: Convert all characters to lowercase.
        2. **Tokenization**: Split text into individual words.
        3. **Removing Punctuation**: Remove punctuation marks.
        4. **Stop Words Removal**: Remove common stop words.
        5. **Stemming/Lemmatization**: Reduce words to their root form.
    """)

if __name__ == '__main__':
    main()
