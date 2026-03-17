from transformers import pipeline
import csv

# ---------- Load Model ----------
rewriter = pipeline("text2text-generation", model="google/flan-t5-base")


# ---------- Prompt ----------
def make_prompt(text):
    return (
        "Rewrite this sentence in simpler English. "
        "Output exactly one sentence, 8 to 24 words, and end with a period.\n"
        + text
    )


# ---------- Token Count (approx) ----------
def count_tokens(text):
    return len(text.split())


# ---------- Constraint Check ----------
def check_constraints(text):
    words = text.split()

    if not text.endswith("."):
        return False, "no period"

    if text.count(".") != 1:
        return False, ">1 sentence"

    if len(words) < 8:
        return False, "too short"

    if len(words) > 24:
        return False, "too long"

    return True, ""


# ---------- Read Input ----------
with open("lines.txt", "r") as f:
    inputs = [line.strip() for line in f if line.strip()]


results = []

# ---------- Run both decoding modes ----------
for text in inputs:

    prompt = make_prompt(text)

    # Beam Search (deterministic)
    beam_output = rewriter(
        prompt,
        max_new_tokens=40,
        do_sample=False,
        num_beams=4
    )[0]["generated_text"].strip()

    # Sampling
    sample_output = rewriter(
        prompt,
        max_new_tokens=40,
        do_sample=True,
        temperature=0.7,
        top_p=0.9
    )[0]["generated_text"].strip()

    outputs = [
        ("beam", beam_output),
        ("sampling", sample_output)
    ]

    for mode, out in outputs:

        tokens = count_tokens(out)
        passed, note = check_constraints(out)

        results.append([
            text,
            out,
            mode,
            tokens,
            passed,
            note
        ])


# ---------- Write CSV ----------
with open("results.csv", "w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        "input",
        "output",
        "decoding",
        "tokens_out",
        "constraint_passed",
        "notes"
    ])

    writer.writerows(results)


# ---------- Mini Report ----------
beam_rows = [r for r in results if r[2] == "beam"]
sample_rows = [r for r in results if r[2] == "sampling"]

for mode, rows in [("beam", beam_rows), ("sampling", sample_rows)]:

    passed = sum(1 for r in rows if r[4])
    total = len(rows)

    avg_tokens = sum(r[3] for r in rows) / total

    percent = (passed / total) * 100

    print("\nMode:", mode)
    print("Constraint pass rate:", round(percent, 2), "%")
    print("Average tokens:", round(avg_tokens, 2))

    if mode == "beam":
        print("Reflection: Beam search gives more controlled and consistent outputs.")
    else:
        print("Reflection: Sampling produces more varied outputs but sometimes breaks constraints.")