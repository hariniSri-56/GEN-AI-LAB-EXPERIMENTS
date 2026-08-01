print("Program Started")
from transformers import pipeline

# -----------------------------
# A. Sentiment Analysis
# -----------------------------

sentiment_analyzer = pipeline("sentiment-analysis")

text = "The Generative AI workshop was extremely informative and useful."

result = sentiment_analyzer(text)

print("Sentiment Analysis Result:")
print(result)

# -----------------------------
# B. Document Classification
# -----------------------------

classifier = pipeline("zero-shot-classification")

document = """
Artificial Intelligence and Machine Learning are transforming industries
through automation and intelligent decision-making.
"""

labels = [
    "Technology",
    "Sports",
    "Politics",
    "Entertainment"
]

result = classifier(document, labels)

print("\nDocument Classification Result:")
print(result)