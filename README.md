Week 3 – Deep Learning and NLP Assessment

1. Project Overview

This assessment covers the fundamentals of neural networks, PyTorch model training, Natural Language Processing (NLP), word embeddings, Transformer models, fine-tuning, and model deployment using FastAPI.

The assessment is divided into four tasks:

1. Neural Network Fundamentals
2. PyTorch Training Pipeline
3. Classical NLP Baseline and Word Embeddings
4. Transformers, Fine-tuning and Model Serving

---

2. Task 1 – Neural Network Fundamentals

Objectives

- Implemented a neural network using NumPy.
- Worked with a 2-4-1 neural network architecture.
- Practised activation functions such as ReLU, Sigmoid, and Softmax.
- Implemented Mean Squared Error and Cross-Entropy loss.
- Calculated gradients manually using backpropagation.
- Compared manual gradients with PyTorch Autograd.
- Explored Dropout, Batch Normalization, and Early Stopping.
- Generated loss and learning-rate graphs.

Results

- XOR predictions: "[0, 1, 1, 0]"
- Final XOR loss: "0.000608"
- Softmax output: "[0.659, 0.242, 0.099]"
- Manual gradients matched PyTorch Autograd.

Deliverables

- Neural network implementation
- Loss curve graph
- Learning-rate graph
- Gradient comparison and concept explanations

---

3. Task 2 – PyTorch Training Pipeline

Objectives

- Used the Breast Cancer dataset.
- Scaled the input features.
- Created a custom "CsvDataset" class using PyTorch Dataset.
- Implemented "__len__()" and "__getitem__()".
- Created training and validation DataLoaders with batch size 32.
- Built an MLP using Linear, ReLU, Dropout, and BatchNorm1d.
- Implemented the training loop using Adam optimizer.
- Applied Early Stopping.
- Saved and loaded the model using "torch.save()" and "load_state_dict()".
- Compared the MLP with Logistic Regression.

Model Architecture

- Input layer: 30 features
- Hidden layer 1: 64 neurons
- Hidden layer 2: 32 neurons
- Output layer: 2 classes
- Total trainable parameters: 4,322

Results

Metric| Result
Best validation accuracy| 98.82%
Best epoch| 8
Original model test accuracy| 94.19%
Reloaded model test accuracy| 94.19%
Logistic Regression accuracy| 98.84%

The saved model was successfully reloaded, and its accuracy matched the original model.

Deliverables

- PyTorch training script
- Saved model file: "best_model.pth"
- Training loss graph
- Model evaluation results

---

4. Task 3 – Classical NLP Baseline and Word Embeddings

Objectives

- Loaded the Emotion dataset using Hugging Face Datasets.
- Used 16,000 text records.
- Cleaned and preprocessed text data.
- Applied tokenization and TF-IDF vectorization.
- Trained a Logistic Regression classifier.
- Evaluated the model using Accuracy, Macro F1, and a Confusion Matrix.
- Identified the top 10 important words for each class.
- Loaded GloVe word embeddings.
- Explored nearest-word similarities.
- Performed the analogy: king - man + woman.
- Created sentence vectors by averaging word embeddings.
- Compared TF-IDF and GloVe performance.

TF-IDF Results

Metric| Result
Accuracy| 87%
Macro F1| 0.8459

GloVe Results

Metric| Result
Accuracy| 40.84%
Macro F1| 0.3671

Word Embedding Example

- Nearest word to happy: "everyone"
- Nearest word to computer: "computers"
- king - man + woman = "queen"
- Similarity score for queen: "0.8524"

Deliverables

- NLP implementation script
- Cleaned dataset
- Confusion matrix
- Model comparison CSV

---

5. Task 4 – Transformers, Fine-tuning and Model Serving

Objectives

A. Tokenization

- Loaded the "distilbert-base-uncased" tokenizer.
- Displayed tokens, input IDs, and attention masks for two sentences.

B. Transformers Pipelines

- Used the sentiment-analysis pipeline.
- Used the Named Entity Recognition (NER) pipeline.
- Tested three sentences for each pipeline.

C. Fine-tuning

- Loaded the Emotion dataset.
- Used a stratified sample of 4,000 records.
- Split the data into training and validation sets.
- Fine-tuned DistilBERT using the Hugging Face Trainer API.
- Trained for two epochs.
- Evaluated using Accuracy and Macro F1.
- Saved the fine-tuned model.

D. Model Serving

- Created a FastAPI application.
- Implemented a POST "/predict" endpoint.
- Loaded the saved model once when the application starts.
- Returned the predicted emotion label and confidence.
- Tested successful requests (HTTP 200).
- Tested empty input validation (HTTP 422).

DistilBERT Results

Metric| Result
Accuracy| 85.50%
Macro F1| 0.7862
Training time| 544.56 seconds
Inference time| 2.1408 seconds for 100 samples

Emotion Labels

- 0 – Sadness
- 1 – Joy
- 2 – Love
- 3 – Anger
- 4 – Fear
- 5 – Surprise

Deliverables

- "task4_transformers.py"
- "task4_finetune.py"
- "api.py"
- "task4_distilbert_results.json"
- "task4_model_comparison.csv"
- "distilbert_emotion_model/"
- API testing screenshot

---

6. Model Comparison – TF-IDF vs DistilBERT

Metric| TF-IDF| DistilBERT
Accuracy| 0.8700| 0.8550
Macro F1| 0.8459| 0.7862
Training time (seconds)| 1.3518| 544.56
Inference time (seconds)| 0.0763| 2.1408

Observation:

TF-IDF achieved slightly higher accuracy and Macro F1 in these experiments and required considerably less training time. DistilBERT provided contextual language understanding but required more computational time.

Note: TF-IDF used 16,000 records, whereas DistilBERT used 4,000 records. The inference timings were measured in the respective scripts, so they should not be treated as a perfectly controlled speed comparison.

---

7. BERT vs GPT – Five-Line Explanation

1. BERT uses the Transformer encoder architecture.
2. BERT understands context from both the left and right sides of a word.
3. GPT uses the Transformer decoder architecture.
4. GPT generates text by predicting the next token sequentially.
5. I would choose BERT or DistilBERT for emotion classification because it is suitable for contextual understanding and text classification tasks.

---

8. Technologies and Libraries Used

- Python
- NumPy
- Pandas
- Scikit-learn
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- GloVe
- FastAPI
- Uvicorn
- Matplotlib

---

9. Project Folder Structure

Assessment/
│
├── Task1_Neural Network/
│
├── Task2_Pytorch/
│   └── best_model.pth
│
├── Task3_NLP_Baseline/
│   ├── task3_nlp.py
│   ├── task3_model_comparison.csv
│   └── other generated outputs
│
├── Task4_Transformers/
│   ├── api.py
│   ├── task4_transformers.py
│   ├── task4_finetune.py
│   ├── task4_distilbert_results.json
│   ├── task4_model_comparison.csv
│   ├── distilbert_emotion_model/
│   └── README.md
│
└── README.md

---

10. Conclusion

Successfully completed all four assessment tasks covering neural network implementation, PyTorch training pipelines, classical NLP techniques, word embeddings, Transformer fine-tuning, and model deployment using FastAPI.

The assessment provided practical experience in building, training, evaluating, saving, loading, comparing, and serving machine learning and deep learning models using Python.