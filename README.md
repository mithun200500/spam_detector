# 📩 SMS Spam Detector

A machine learning project that classifies SMS messages as **spam** or **ham (not spam)** using NLP techniques and classical ML models. Built as a portfolio project to demonstrate an end-to-end ML workflow — from raw text to a deployed demo.

## 🎯 Problem Statement

Spam messages are a common nuisance and security risk. This project builds a binary text classifier that flags spam messages automatically, using the well-known **SMS Spam Collection** dataset (5,572 labeled messages).

## 📊 Dataset

- Source: SMS Spam Collection Dataset
- 5,572 messages — **4,825 ham (87%)**, **747 spam (13%)**
- Notable insight from EDA: spam messages average **~139 characters**, almost double the average **~71 characters** for ham messages — message length turned out to be a useful signal.

## 🛠️ Approach

1. **Text cleaning**: lowercased, removed URLs/numbers/punctuation, normalized whitespace
2. **Feature engineering**: message length, digit count, punctuation count, uppercase word count (in addition to word frequencies)
3. **Vectorization**: TF-IDF (3,000 features, English stop words removed)
4. **Models compared**:
   - Multinomial Naive Bayes (classic text baseline)
   - Logistic Regression (`class_weight="balanced"` to handle class imbalance)
5. **Model selection**: chose by **F1-score**, not accuracy — because the dataset is imbalanced (87/13), accuracy alone is misleading. Recall on the spam class also matters more than precision here, since missing real spam is costlier than occasionally flagging a real message.

## 📈 Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Multinomial Naive Bayes | 97.0% | 99.2% | 78.5% | 0.876 |
| **Logistic Regression** | **97.6%** | **90.1%** | **92.0%** | **0.910** |

Naive Bayes is more "cautious" (rarely flags a real message as spam) but misses more actual spam (lower recall). Logistic Regression catches more spam at a small cost to precision — chosen as the final model.

**Confusion Matrix (Logistic Regression):**

![Confusion Matrix](models/confusion_matrix.png)

**Class Distribution:**

![Class Distribution](models/class_distribution.png)

## 🚀 Demo

A Streamlit web app is included for live predictions.

```bash
streamlit run app.py
```

Paste any message and get an instant spam/ham prediction with confidence score.

## 📁 Project Structure

```
spam-detector/
├── data/
│   └── sms.tsv
├── models/
│   ├── spam_model.joblib
│   ├── vectorizer.joblib
│   ├── confusion_matrix.png
│   └── class_distribution.png
├── src/
│   ├── preprocess.py     # text cleaning
│   ├── train.py          # training pipeline
│   └── visualize.py      # generates plots
├── app.py                # Streamlit demo
├── requirements.txt
└── README.md
```

## ▶️ How to Run

```bash
# 1. Clone the repo
git clone <your-repo-url>
cd spam-detector

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Retrain the model
cd src
python train.py

# 4. Run the demo app
cd ..
streamlit run app.py
```

## 🔮 Future Improvements

- Try word embeddings (Word2Vec/GloVe) or a fine-tuned transformer (e.g. DistilBERT) for comparison
- Deploy publicly (Streamlit Community Cloud / HuggingFace Spaces)
- Add an explainability layer (e.g. show which words contributed most to the spam prediction)
- Expand to email spam detection with a larger dataset

## 🧰 Tech Stack

Python · scikit-learn · pandas · NumPy · Matplotlib/Seaborn · Streamlit
