Week 3 – Deep Learning and NLP

Task 4: Transformers, Fine-tuning and Serving

1. DistilBERT Tokenizer

Used "distilbert-base-uncased" to tokenize two sentences and display:

- Tokens
- Input IDs
- Attention masks

2. Transformers Pipelines

Implemented:

- Sentiment-analysis pipeline on three sentences.
- Named Entity Recognition (NER) pipeline on three sentences.

3. Fine-tuning with Hugging Face Trainer API

- Model: "distilbert-base-uncased"
- Dataset: Emotion dataset
- Training samples: 3,200
- Validation samples: 800
- Epochs: 2
- Accuracy: 0.8550
- Macro F1: 0.7862
- Training time: 544.56 seconds
- Inference time for 100 samples: 2.1408 seconds

Saved the fine-tuned model in "distilbert_emotion_model".

4. Model Comparison

Metric                  | TF-IDF + Logistic Regression    |DistilBERT
Accuracy                | 0.8700                          |0.8550
Macro F1                |   0.8459                        | 0.7862
Training time (seconds) |    1.3518                       | 544.56
Inference time (seconds)| 0.0763                          | 2.1408

Note: TF-IDF used 16,000 records, whereas DistilBERT used a 4,000-record subset. The results are therefore not a strictly like-for-like comparison.

5. FastAPI Model Serving

Created a FastAPI application with a "POST /predict" endpoint.

The API:

- Loads the saved tokenizer and model once when the application starts.
- Accepts input text.
- Returns the predicted emotion label and confidence.
- Returns HTTP 422 for empty text.

Test results:

- HTTP 200: Successful prediction.
- HTTP 422: Empty-text validation successful.

6. BERT vs GPT

1. BERT uses the Transformer encoder architecture.
2. BERT understands context from both left and right sides of a word.
3. GPT uses the Transformer decoder architecture.
4. GPT generates text by predicting the next token sequentially.
5. I would choose BERT/DistilBERT for emotion classification because it is suitable for contextual understanding and text classification.

Conclusion

Successfully completed tokenizer operations, sentiment analysis, named entity recognition, DistilBERT fine-tuning, model comparison and FastAPI deployment.