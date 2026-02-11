# Iris Classification with Machine Learning 🌸

A beginner-friendly machine learning project that classifies **Iris flower species** using a **Random Forest** classifier built with scikit-learn.

---

## 🎯 Project Objective

Build and evaluate a complete ML classification pipeline on the classic Iris dataset — from data loading and exploration to model training and evaluation.

---

## 📊 Dataset

The [Iris dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#iris-dataset) is one of the most well-known datasets in machine learning. It contains:

| Feature | Description |
|---------|-------------|
| Sepal Length | Length of the sepal (cm) |
| Sepal Width | Width of the sepal (cm) |
| Petal Length | Length of the petal (cm) |
| Petal Width | Width of the petal (cm) |
| Species | Setosa, Versicolor, or Virginica |

- **150 samples** total (50 per class)
- **4 features**, **3 target classes**
- No missing values

---

## ⚙️ ML Pipeline

```
Load Data → Explore → Train/Test Split → Train Model → Evaluate
```

1. **Data Loading** — Load the Iris dataset from `sklearn.datasets`
2. **Exploration** — Display shape, statistics, class distribution
3. **Splitting** — 80% training / 20% testing (stratified)
4. **Model Training** — `RandomForestClassifier` with 100 estimators
5. **Evaluation** — Accuracy, classification report, confusion matrix, feature importances

---

## 🚀 How to Run

```bash
# Clone the repository
git clone https://github.com/SimoCH03/iris-classification-ml.git
cd iris-classification-ml

# Install dependencies
pip install -r requirements.txt

# Run the classifier
python iris_classifier.py
```

---

## 📁 Project Structure

```
iris-classification-ml/
├── iris_classifier.py    # Main ML pipeline script
├── requirements.txt      # Python dependencies
└── README.md             # Project documentation
```

---

## 🧠 Skills Demonstrated

- Data loading and exploration with **Pandas** and **NumPy**
- Train/test splitting with **stratification**
- Model training with **Random Forest** (scikit-learn)
- Model evaluation: **accuracy**, **classification report**, **confusion matrix**
- Feature importance analysis
- Clean, documented, production-style Python code

---

## 🛠️ Technologies

- Python 3.x
- Pandas
- NumPy
- scikit-learn

---

## 👤 Author

**Mohamed CHEBLI**
Engineering Student — Machine Learning & Data Science
📧 mohamed.chebli@centrale-casablanca.ma
