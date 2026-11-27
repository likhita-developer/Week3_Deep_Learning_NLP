import torch
from transformers import AutoTokenizer, pipeline

print("=" * 60)
print("TASK 4: TRANSFORMERS, PIPELINES AND FINE-TUNING")
print("=" * 60)

MODEL_NAME = "distilbert-base-uncased"

# --------------------------------------------------
# PART 1: DISTILBERT TOKENIZER
# --------------------------------------------------

print("\n========== DISTILBERT TOKENIZER ==========")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

sentences = [
    "I am very happy today.",
    "I feel nervous about my interview."
]

for sentence in sentences:
    encoded = tokenizer(sentence)

    print("\nSentence:", sentence)
    print("Tokens:", tokenizer.convert_ids_to_tokens(encoded["input_ids"]))
    print("Input IDs:", encoded["input_ids"])
    print("Attention Mask:", encoded["attention_mask"])

# --------------------------------------------------
# PART 2: SENTIMENT ANALYSIS PIPELINE
# --------------------------------------------------

print("\n========== SENTIMENT ANALYSIS PIPELINE ==========")

sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

sentiment_sentences = [
    "I absolutely love this product.",
    "The service was terrible and disappointing.",
    "Today is an ordinary day."
]

sentiment_results = sentiment_analyzer(sentiment_sentences)

for sentence, result in zip(sentiment_sentences, sentiment_results):
    print("\nSentence:", sentence)
    print("Sentiment:", result["label"])
    print("Confidence:", round(result["score"], 4))

# --------------------------------------------------
# PART 3: NAMED ENTITY RECOGNITION PIPELINE
# --------------------------------------------------

print("\n========== NAMED ENTITY RECOGNITION ==========")

ner_analyzer = pipeline(
    "ner",
    model="dslim/bert-base-NER",
    aggregation_strategy="simple"
)

ner_sentences = [
    "Elon Musk works at Tesla in the United States.",
    "Google was founded in California.",
    "Sachin Tendulkar was born in Mumbai, India."
]

ner_results = ner_analyzer(ner_sentences)

for sentence, entities in zip(ner_sentences, ner_results):
    print("\nSentence:", sentence)

    for entity in entities:
        print(
            "Entity:", entity["word"],
            "| Type:", entity["entity_group"],
            "| Confidence:", round(entity["score"], 4)
        )

print("\n========== TASK 4 STEP 2 COMPLETED ==========")