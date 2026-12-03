import streamlit as st
import pandas as pd
from transformers import pipeline
from datasets import load_dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(
    page_title="Sentiment Analyzer",
    page_icon="🎞️",
    layout="centered"
)

# Load a pre-trained sentiment analysis model

@st.cache_resource
def load_model():
    print("Loading...")
    return pipeline(
    task="sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english")

classifier = load_model()

# Analyze 
st.title("Sentiment Analysis")
st.write("Enter a movie feedback below to analyze its sentiment")
def analyse_custom_text():
    user_input = st.text_area("**Write your feedback:**", height=150)

    if st.button("Submit", type="primary"):
        if user_input.strip():
            result=classifier(user_input)
            if result[0]['label'] == 'POSITIVE':
                st.success(f"**Sentiment:** {result[0]['label']} 🙂")
            else:
                st.error(f"**Sentiment:** {result[0]['label']} 🙁")
            st.metric("Confidence:",f'{result[0]['score']:.2%}')
            st.progress(result[0]['score'])
        else:
            st.warning("Please, write your feedback first.")
analyse_custom_text()


#Load IMDB dataset
@st.cache_data
def load_imdb_dataset():
    dataset=load_dataset("stanfordnlp/imdb", split="test")
    dataset= dataset.shuffle(seed=42)
    return dataset.select(range(1000))


dataset=load_imdb_dataset()

#Function to predict sentiment for evaluation
@st.cache_data
def predict_sentiment(texts, batch_size=32):
    print("Making predictions...")
    predictions=[]
    for i in range(0,len(texts), batch_size):
        batch=texts[i:i+batch_size]
        results=classifier(batch, truncation=True, max_length=512)
        predictions.extend(results)
    return predictions

# Get predictions
texts=list(dataset['text'])
predictions= predict_sentiment(texts)



st.subheader("IMDB Dataset")
st.table(pd.DataFrame({
    'text':texts[:5],
    'True':list(dataset["label"])[:5],
    'Predicted': [p['label'] for p in predictions[:5]],
    'Score': [p['score'] for p in predictions[:5]]
    }))


# Convert predictions to binary
pred_labels=[1 if p['label'] == 'POSITIVE' else 0 for p in predictions]
true_labels=list(dataset['label'])
 
accuracy=accuracy_score(true_labels, pred_labels)
st.metric("Accuracy",f"{accuracy:.4f}")
st.subheader("Classification Report")
report=classification_report(true_labels, pred_labels, target_names=['Negative', 'Positive'], output_dict=True)

st.table(pd.DataFrame(report).transpose())

