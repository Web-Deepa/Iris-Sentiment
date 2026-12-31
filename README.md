# 🌸 Iris Classifier & 💬 Sentiment Analyzer

A Streamlit web app with two machine learning tools: one predicts the species of an Iris flower, and the other detects the sentiment of English text.

## Features

- **Iris classifier:** four measurement sliders, example buttons and a confidence score for each species
- **Sentiment analyzer:** labels text as positive, neutral or negative, with scores

## Tech Stack

Python, Streamlit, scikit-learn, Hugging Face Transformers and PyTorch.

## Models

| Task | Model | Notes |
|---|---|---|
| Iris species | Random Forest (100 trees) | About 96.7% accuracy in 5-fold cross-validation |
| Sentiment | [cardiffnlp/twitter-roberta-base-sentiment-latest](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) | Pretrained on English tweets |

## Run Locally

```bash
git clone https://github.com/Web-Deepa/iris-sentiment-app.git
cd iris-sentiment-app
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501. The first sentiment analysis downloads the model (about 500 MB).

## Deploy on Streamlit Community Cloud

1. Push `app.py` and `requirements.txt` to GitHub.
2. Sign in at https://share.streamlit.io with GitHub.
3. Click **Create app** and select the repository, branch and `app.py`.
4. Choose Python 3.12 under **Advanced settings**, then click **Deploy**.

## Project Structure

```text
├── app.py
├── requirements.txt
└── README.md
```



## Author

**Deepa Paneru**, Computer Engineering student at NAST, Dhangadhi

[Portfolio](https://deepapaneru.com.np/) · [GitHub](https://github.com/Web-Deepa)
