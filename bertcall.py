from transformers import pipeline

classifier = pipeline("sentiment-analysis")

result = classifier("BERT so complex language model.")
print(result)