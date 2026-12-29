# 🌸 Iris Classifier & 💬 Sentiment Analyzer

A web app built with Python and Gradio that brings two machine learning tasks together in one tabbed interface: predicting the species of an Iris flower and detecting the sentiment of English text.



## Features

**Iris classifier**
- Four sliders for sepal and petal measurements in centimetres
- Confidence score for each of the three species
- Ready-made example flowers
- Predictions update when the values change

**Sentiment analyzer**
- Labels text as positive, neutral or negative
- Shows a confidence score for each label
- Includes example sentences

## Tech Stack

| Tool | Purpose |
|---|---|
| Python | Programming language |
| Gradio | Web interface |
| scikit-learn | Random Forest classifier and Iris dataset |
| Transformers | Loads the sentiment model |
| PyTorch | Runs the sentiment model |

## How It Works

### Iris classification

The app uses the classic Iris dataset, which has 150 flowers with 50 from each of three species: *setosa*, *versicolor* and *virginica*. A Random Forest with 100 trees is trained each time the app starts.

Its 5-fold cross-validation accuracy is about **96.7%**. This means the data is split into five parts, and the model is tested on each part after training on the other four. The final model is then trained on all the data.

### Sentiment analysis

The app uses the pretrained model [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest). It is a RoBERTa model trained on English tweets. This project does not retrain it.

## Project Structure

```text
iris-sentiment/
├── app.py             # Models and web interface
├── requirements.txt   # Python packages
└── README.md          # Documentation
```

## Getting Started

### Requirements

- Python 3
- pip
- An internet connection for the first run

### Installation

1. Clone the repository:

```bash
git clone https://github.com/Web-Deepa/iris-sentiment-app.git
cd iris-sentiment-app
```





2. Install the packages:

```bash
pip install gradio -r requirements.txt
```

3. Run the app:

```bash
python app.py
```

4. Open http://127.0.0.1:7860 in your browser.

The first run downloads the sentiment model (about 500 MB), so it can take a while.

## Usage

**Iris tab:** move the sliders or click an example to see the predicted species.

| Sepal length | Sepal width | Petal length | Petal width | Typical species |
|---|---|---|---|---|
| 5.1 | 3.5 | 1.4 | 0.2 | Setosa |
| 6.0 | 2.9 | 4.5 | 1.5 | Versicolor |
| 6.5 | 3.0 | 5.5 | 2.0 | Virginica |

**Sentiment tab:** type a sentence in English and click **Analyze**.


```python
app.launch(share=True)
```

## Author

**Deepa Paneru**
Computer Engineering student at NAST, Dhangadhi (Pokhara University)

- Portfolio: https://deepapaneru.com.np/
- GitHub: https://github.com/Web-Deepa
