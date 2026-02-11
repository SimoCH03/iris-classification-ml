"""
Iris Species Classification using Random Forest
================================================
A beginner-friendly machine learning project that classifies Iris flower species
using the classic Iris dataset and a Random Forest classifier.

Author: Mohamed CHEBLI
"""

import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def load_data():
    """Load the Iris dataset and return it as a DataFrame."""
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df["species"] = iris.target
    df["species_name"] = df["species"].map(
        {i: name for i, name in enumerate(iris.target_names)}
    )
    return df, iris.feature_names, iris.target_names


def explore_data(df):
    """Print basic information about the dataset."""
    print("=" * 60)
    print("IRIS DATASET — EXPLORATORY OVERVIEW")
    print("=" * 60)
    print(f"\nDataset shape: {df.shape[0]} samples, {df.shape[1]} columns\n")
    print("First 5 rows:")
    print(df.head())
    print("\nStatistical summary:")
    print(df.describe())
    print(f"\nClass distribution:\n{df['species_name'].value_counts()}")
    print(f"\nMissing values: {df.isnull().sum().sum()}")


def train_model(df, feature_names):
    """Split data, train a Random Forest model, and evaluate it."""
    X = df[feature_names]
    y = df["species"]

    # Split into training and testing sets (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n{'=' * 60}")
    print("MODEL TRAINING")
    print(f"{'=' * 60}")
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Testing samples:  {X_test.shape[0]}")

    # Train a Random Forest Classifier
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_test)

    return model, X_test, y_test, y_pred


def evaluate_model(y_test, y_pred, target_names, model, feature_names):
    """Print evaluation metrics."""
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\n{'=' * 60}")
    print("MODEL EVALUATION")
    print(f"{'=' * 60}")
    print(f"\n✅ Accuracy: {accuracy:.2%}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Feature importance
    importances = pd.Series(model.feature_importances_, index=feature_names)
    importances = importances.sort_values(ascending=False)
    print(f"\nFeature Importances:")
    for feat, imp in importances.items():
        bar = "█" * int(imp * 30)
        print(f"  {feat:<25} {imp:.4f} {bar}")


def main():
    """Main pipeline: load, explore, train, evaluate."""
    # Step 1: Load data
    df, feature_names, target_names = load_data()

    # Step 2: Explore data
    explore_data(df)

    # Step 3: Train model
    model, X_test, y_test, y_pred = train_model(df, feature_names)

    # Step 4: Evaluate model
    evaluate_model(y_test, y_pred, target_names, model, feature_names)

    print(f"\n{'=' * 60}")
    print("Pipeline completed successfully!")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
