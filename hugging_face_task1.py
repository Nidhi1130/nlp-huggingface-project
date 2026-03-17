from transformers import pipeline

# -------- Part 1: Instruction Rewrite --------

print("\n--- INSTRUCTION REWRITE ---\n")

# load FLAN-T5 model
rewriter = pipeline("text2text-generation", model="google/flan-t5-base")

# get sentence from user
sentence = input("Enter one English sentence:\n")

prompt = (
    "Rewrite this sentence in simpler English. "
    "Write exactly one sentence, 8 to 24 words, and end with a period.\n"
    + sentence
)

# deterministic decoding (no sampling)
result = rewriter(prompt, max_new_tokens=40, do_sample=False)

rewrite = result[0]["generated_text"].strip()

print("\nRewritten sentence:")
print(rewrite)

# check constraints
words = rewrite.split()

if not rewrite.endswith(".") or len(words) < 8 or len(words) > 24 or rewrite.count(".") != 1:
    print("constraint not satisfied")


# -------- Part 2: Sentiment Analysis --------

print("\n--- SENTIMENT ANALYSIS ---\n")

sentiment = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

text = input("Enter three sentences separated by commas:\n")
sentences = [s.strip() for s in text.split(",")]

results = sentiment(sentences)

for s, r in zip(sentences, results):
    print("\nSentence:", s)
    print("Label:", r["label"])
    print("Score:", round(r["score"], 3))


print("\nExplanation:")
print(
    "This DistilBERT model was trained on the SST-2 dataset, which only has two labels: "
    "positive and negative. Because there is no neutral class in the training data, the "
    "model must always choose either positive or negative. This means sentences that are "
    "actually neutral may still be classified as one of these two categories."
)