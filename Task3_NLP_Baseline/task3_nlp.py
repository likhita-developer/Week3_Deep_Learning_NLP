import re
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from datasets import load_dataset

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)
from sklearn.pipeline import Pipeline

from gensim.downloader import load as gensim_load


# ==========================================
# 1. LOAD FULL EMOTION DATASET
# ==========================================

print("========== LOADING EMOTION DATASET ==========")

dataset = load_dataset("dair-ai/emotion", split="train")

df = pd.DataFrame(dataset)
df = df.reset_index(drop=True)

print("Dataset shape:", df.shape)
print("\nClass distribution:")
print(df["label"].value_counts().sort_index())


# ==========================================
# 2. TEXT CLEANING AND TOKENIZATION
# ==========================================

print("\n========== TEXT PREPROCESSING ==========")

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


df["clean_text"] = df["text"].apply(clean_text)

df["tokens"] = df["clean_text"].apply(str.split)

print("Original text:", df["text"].iloc[0])
print("Cleaned text:", df["clean_text"].iloc[0])
print("Tokens:", df["tokens"].iloc[0])


# ==========================================
# 3. TRAIN TEST SPLIT
# ==========================================

X = df["clean_text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n========== DATA SPLIT ==========")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# 4. TF-IDF + LOGISTIC REGRESSION
# ==========================================

print("\n========== TF-IDF CLASSIFICATION ==========")

tfidf_model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        )
    )
])

start_time = time.time()

tfidf_model.fit(X_train, y_train)

tfidf_training_time = time.time() - start_time

start_time = time.time()

tfidf_predictions = tfidf_model.predict(X_test)

tfidf_inference_time = time.time() - start_time

tfidf_accuracy = accuracy_score(
    y_test, tfidf_predictions
)

tfidf_f1 = f1_score(
    y_test,
    tfidf_predictions,
    average="macro",
    zero_division=0
)

print("TF-IDF Accuracy:", round(tfidf_accuracy, 4))
print("TF-IDF Macro F1:", round(tfidf_f1, 4))

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        tfidf_predictions,
        zero_division=0
    )
)


# ==========================================
# 5. CONFUSION MATRIX
# ==========================================

print("\n========== CONFUSION MATRIX ==========")

labels = sorted(df["label"].unique())

cm = confusion_matrix(
    y_test,
    tfidf_predictions,
    labels=labels
)

print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

display.plot(cmap="Blues", xticks_rotation=45)

plt.title("TF-IDF Confusion Matrix")
plt.tight_layout()
plt.savefig("task3_confusion_matrix.png")
plt.close()

print("Confusion matrix saved successfully!")


# ==========================================
# 6. TOP 10 IMPORTANT WORDS PER CLASS
# ==========================================

print("\n========== TOP 10 IMPORTANT WORDS ==========")

vectorizer = tfidf_model.named_steps["tfidf"]
classifier = tfidf_model.named_steps["classifier"]

feature_names = np.array(
    vectorizer.get_feature_names_out()
)

for class_index, class_label in enumerate(
    classifier.classes_
):

    top_indices = np.argsort(
        classifier.coef_[class_index]
    )[-10:][::-1]

    top_words = feature_names[top_indices]

    print(f"\nClass {class_label}:")
    print(", ".join(top_words))


# ==========================================
# 7. LOAD GLOVE MODEL
# ==========================================

print("\n========== LOADING GLOVE MODEL ==========")

glove = gensim_load("glove-wiki-gigaword-50")

print("GloVe model loaded successfully!")
print("Embedding dimensions:", glove.vector_size)


# ==========================================
# 8. FIVE NEAREST WORDS
# ==========================================

print("\n========== NEAREST WORDS ==========")

chosen_words = ["happy", "computer"]

for word in chosen_words:

    print(f"\n5 nearest words to '{word}':")

    for similar_word, similarity in glove.most_similar(
        word, topn=5
    ):

        print(
            similar_word,
            round(similarity, 4)
        )


# ==========================================
# 9. WORD ANALOGY
# king - man + woman = queen
# ==========================================

print("\n========== WORD ANALOGY ==========")

analogy = glove.most_similar(
    positive=["king", "woman"],
    negative=["man"],
    topn=1
)

print(
    "king - man + woman ->",
    analogy[0][0]
)

print("Similarity:", round(analogy[0][1], 4))


# ==========================================
# 10. SENTENCE VECTORS
# ==========================================

print("\n========== SENTENCE EMBEDDINGS ==========")

def sentence_vector(sentence):

    words = sentence.split()

    vectors = [
        glove[word]
        for word in words
        if word in glove
    ]

    if len(vectors) == 0:
        return np.zeros(glove.vector_size)

    return np.mean(vectors, axis=0)


X_train_vectors = np.array([
    sentence_vector(text)
    for text in X_train
])

X_test_vectors = np.array([
    sentence_vector(text)
    for text in X_test
])

print("Training vector shape:", X_train_vectors.shape)
print("Testing vector shape:", X_test_vectors.shape)


# ==========================================
# 11. GLOVE CLASSIFICATION
# ==========================================

print("\n========== GLOVE CLASSIFICATION ==========")

glove_classifier = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=42
)

start_time = time.time()

glove_classifier.fit(
    X_train_vectors,
    y_train
)

glove_training_time = time.time() - start_time

start_time = time.time()

glove_predictions = glove_classifier.predict(
    X_test_vectors
)

glove_inference_time = time.time() - start_time

glove_accuracy = accuracy_score(
    y_test,
    glove_predictions
)

glove_f1 = f1_score(
    y_test,
    glove_predictions,
    average="macro",
    zero_division=0
)

print("GloVe Accuracy:", round(glove_accuracy, 4))
print("GloVe Macro F1:", round(glove_f1, 4))


# ==========================================
# 12. MODEL COMPARISON
# ==========================================

print("\n========== MODEL COMPARISON ==========")

comparison = pd.DataFrame({
    "Model": [
        "TF-IDF + Logistic Regression",
        "GloVe + Logistic Regression"
    ],

    "Accuracy": [
        tfidf_accuracy,
        glove_accuracy
    ],

    "Macro F1": [
        tfidf_f1,
        glove_f1
    ],

    "Training Time (seconds)": [
        tfidf_training_time,
        glove_training_time
    ],

    "Inference Time (seconds)": [
        tfidf_inference_time,
        glove_inference_time
    ]
})

print(comparison.to_string(index=False))

comparison.to_csv(
    "task3_model_comparison.csv",
    index=False
)


# ==========================================
# 13. SAVE CLEANED DATASET
# ==========================================

df.to_csv(
    "task3_cleaned_dataset.csv",
    index=False
)


# ==========================================
# 14. FINAL SUMMARY
# ==========================================

print("\n========== FINAL RESULTS ==========")

print("TF-IDF Accuracy:", round(tfidf_accuracy, 4))
print("TF-IDF Macro F1:", round(tfidf_f1, 4))

print("GloVe Accuracy:", round(glove_accuracy, 4))
print("GloVe Macro F1:", round(glove_f1, 4))

print("\nAll output files saved successfully!")

print("\nTASK 3 COMPLETED SUCCESSFULLY!")