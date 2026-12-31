import streamlit as st
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from transformers import pipeline

st.set_page_config(page_title="Iris Classifier and Sentiment Analysis", page_icon="🌸")


EMOJI={
    "positive": "😊",
    "neutral": "😐",
    "negative": "😞"
}

FIELDS = [  # label, key, min, max, default
    ("Sepal Length (cm)", "sl", 4.0, 8.0, 5.0),
    ("Sepal Width (cm)", "sw", 2.0, 4.5, 3.0),
    ("Petal Length (cm)", "pl", 1.0, 7.0, 4.0),
    ("Petal Width (cm)", "pw", 0.1, 2.5, 1.0),
]

EXAMPLES = {
    "Setosa": [5.1, 3.5, 1.4, 0.2],
    "Versicolor": [6.7, 3.1, 4.7, 1.5],
    "Virginica": [7.2, 3.6, 6.1, 2.5],
}                        

@st.cache_resource #load once not on every click

def load_iris_model():
     iris = load_iris()
     model = RandomForestClassifier(n_estimators=100, random_state=42)
     accuracy = cross_val_score(model, iris.data, iris.target, cv=5).mean()
     model.fit(iris.data, iris.target)
     return model,[n.title() for n in iris.target_names], accuracy

@st.cache_resource(show_spinner="Loading sentiment analysis model...")

def load_sentiment_model():
    return pipeline("sentiment-analysis",model="cardiffnlp/twitter-roberta-base-sentiment-latest")

def use_example(values):
  for(_,key,*_),value in zip(FIELDS,values):
      st.session_state[key]=value

st.title("Iris Classifier and Sentiment Analyzer")
iris_tab ,sentiment_tab = st.tabs(["🌸 Iris Classifier", "💬 Sentiment Analysis"])

with iris_tab:
     model,species,accuracy = load_iris_model()
     st.write("5-fold cross validation accuracy of the model: **{accuracy:.2%}**")

     for column,(name,values)in zip(st.columns(3),EXAMPLES.items()):
        column.button(name,on_click=use_example,args=(values,))

     features = []
     for label, key, low, high, default in FIELDS:
        st.session_state.setdefault(key, default)
        features.append(st.slider(label, low, high, step=0.1, key=key)) 


     probs=model.predict_proba([features])[0]
     st.subheader(f"Prediction:{species[probs.argmax()]}")
     for name,p in zip(species,probs):
         st.progress(float(p),text=f"{name}:{p:.0%}")

with sentiment_tab:
    text=st.text_area("Enter text for sentiment analysis",placeholder="enter your review...")
    if st.button("Analyzer",type="primary"):
        if not any(c.isalpha()for c in text):
            st.error("Please enter text messages")
        else:
            results=load_sentiment_model()(
                text,top_k=None,truncation=True,max_length=512
            )  
            for r in results:
                st.progress(float(r["score"]),
                            text=f"{EMOJI[r['label']]} {r['label'].title()}: {r['score']:.0%}")
                
st.caption("Developed by [Deepa](https://github.com/Web-Deepa) | "
           "Powered by Streamlit ")                
                 

             


