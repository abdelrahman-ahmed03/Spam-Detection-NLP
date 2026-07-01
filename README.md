# 📩 Spam Detection NLP

An end-to-end **Spam Detection** web application built using **Python**, **Natural Language Processing (NLP)**, **Machine Learning**, and **Streamlit**. The application classifies SMS or text messages as **Spam** or **Ham (Not Spam)** by leveraging TF-IDF vectorization and multiple machine learning algorithms.

---

## 🚀 Features

- 🧹 Text cleaning and preprocessing
- 🔤 TF-IDF feature extraction
- 🤖 Multiple Machine Learning models
- 📊 Automatic best model selection based on F1-Score
- 🌐 Interactive web application with Streamlit
- ⚡ Real-time spam prediction
- 💾 Saved trained model and vectorizer for fast inference

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Streamlit
- Pickle

---

## 🤖 Machine Learning Models

The project trains and compares the following classification algorithms:

- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Machine (Linear SVM)

The model with the highest **F1-Score** is automatically selected for deployment.

---

## 📂 Project Structure

```text
Spam-Detection-NLP/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
│
├── artifacts/
│   ├── model.pkl
│   ├── tfidf_vectorizer.pkl
│   └── model_info.json
│
├── data/
│   └── spam.csv
│
└── assets/
    └── screenshot.png
```

---

## ⚙️ Installation

### Clone the repository

```bash
git clone https://github.com/abdelrahman-ahmed03/Spam-Detection-NLP.git
```

### Navigate to the project directory

```bash
cd Spam-Detection-NLP
```

### Install the required dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application

Launch the Streamlit application using:

```bash
streamlit run app.py
```

Then open your browser and navigate to:

```text
http://localhost:8501
```

---

## 📊 Project Workflow

1. Load the SMS Spam dataset
2. Clean and preprocess text data
3. Tokenize text
4. Remove stopwords
5. Apply stemming
6. Transform text using TF-IDF
7. Train multiple Machine Learning models
8. Evaluate each model
9. Select the best-performing model
10. Predict new messages through the Streamlit application

---

## 📈 Model Evaluation

The models are evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1-Score

The model with the best **F1-Score** is automatically selected and saved for deployment.

---

## 💡 Example Predictions

### Example 1

**Input**

```text
Congratulations! You've won a free iPhone. Click the link now!
```

**Prediction**

```text
🚨 Spam
```

---

### Example 2

**Input**

```text
Hi Ahmed, don't forget our meeting tomorrow at 10 AM.
```

**Prediction**

```text
✅ Ham
```

---

## 📷 Application Preview

![Spam Detection App](assets/screenshot.png)

---

## 🔮 Future Improvements

- Deploy the application online
- Add confidence probability for predictions
- Support multiple languages
- Email spam classification
- Deep Learning models (LSTM & BERT)
- REST API integration

---

## 👨‍💻 Author

### Abdelrahman Ahmed

**AI Engineer | Machine Learning | Data Analysis**

- **GitHub:** https://github.com/abdelrahman-ahmed03
- **LinkedIn:** https://www.linkedin.com/in/abdelrahman-ahmed-ai/

---

## ⭐ Support

If you found this project useful, please consider giving it a **Star ⭐** on GitHub.

If you have any suggestions or feedback, feel free to open an issue or connect with me on LinkedIn.