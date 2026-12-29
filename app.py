import gradio as gr
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from transformers import pipeline

# Load the Iris dataset and model definition
iris = load_iris()
model = RandomForestClassifier(n_estimators=100,random_state=42)
accuracy = cross_val_score(model, iris.data, iris.target, cv=5).mean()
model.fit(iris.data, iris.target)

#sentiment analysis pipeline
sentiment = pipeline("sentiment-analysis",model="cardiffnlp/twitter-roberta-base-sentiment-latest",)

SPECIES=[name.title() for name in iris.target_names ]
EMOJI={
    "positive": "😊",
    "neutral": "😐",
    "negative": "😞"
}

def predict_species(sepal_length, sepal_width, petal_length, petal_width):
    """Predict the species of an iris flower based on its measurements."""
    
    features = [[sepal_length, sepal_width, petal_length, petal_width]]
    probs = model.predict_proba(features)[0]

    return {name:float(p) for name, p in zip(SPECIES, probs)}

def analyze_sentiment(text):
    """Analyze the sentiment of a given text."""
    if not text or not any(char.isalpha() for char in text):
        raise gr.Error("Please enter valid text containing words (not just numbers or symbols).")
    
    results = sentiment(text, top_k=None, truncation=True, max_length=512)
    return {f"{EMOJI[r['label']]} {r['label'].title()}": r['score'] for r in results}


with gr.Blocks(title="Iris Classifier and Sentiment Analysis") as app:
     gr.Markdown("# Iris Classifier & Sentiment Analyzer")
     with gr.Tab("🌸 Iris"):
         gr.Markdown(
             "Move the sliders to input the measurements of an iris flower and predict its species."
             f"5-fold cross-validation accuracy of the model: ** {accuracy:.2%} **" 
         )

         with gr.Row():
             with gr.Column():
              
                 sliders=[gr.Slider(4.0, 8.0, value=5.0,step=0.1, label="Sepal Length (cm)"),
                          gr.Slider(2.0, 4.5, value=3.0,step=0.1, label="Sepal Width (cm)"),
                          gr.Slider(1.0, 7.0, value=4.0,step=0.1, label="Petal Length (cm)"),
                          gr.Slider(0.1, 2.5, value=1.0,step=0.1, label="Petal Width (cm)")]
            
             with gr.Column():  
                       iris_output = gr.Label(label="Predicted Species")
                       gr.Examples(
                           examples=[[5.1, 3.5, 1.4, 0.2],
                                     [6.7, 3.1, 4.7, 1.5],
                                     [7.2, 3.6, 6.1, 2.5]],
                           example_labels=["Setosa", "Versicolor", "Virginica"],
                           inputs=sliders,  
                       )


        #predict on page  load 
         gr.on([app.load,*[s.change for s in sliders]], predict_species, inputs=sliders, outputs=iris_output,show_progress="hidden")
        
     with gr.Tab("💬 Sentiment"):
         with gr.Row():
             with gr.Column():
                 text_input = gr.Textbox(label="Enter text for sentiment analysis", placeholder="Type your review here...")
                 
                 button = gr.Button("Analyze ",variant="primary")
             with gr.Column():
                     sentiment_output = gr.Label(label="Sentiment Analysis ")
                     gr.Examples(
        examples=[
                         "I love this product!",
                         "This is the worst experience I've ever had.",
                         "It's okay, not great but not bad either."
                     ],
                     inputs=text_input,
                 )
         gr.on(button.click, analyze_sentiment, text_input, sentiment_output)

         gr.Markdown(
        "<div style='text-align: center; margin-top: 20px; color: gray;'>"
        "Developed by <a href='https://github.com' target='_blank'>Deepa</a> | "
        "Powered by Gradio and Hugging Face Transformers"
        "</div>"
    )     

#main
if __name__ == "__main__":
    app.launch(share=True)
    
