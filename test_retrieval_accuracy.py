import json
import re
from difflib import SequenceMatcher

# Load dataset
with open("siva_personal_dataset_v2.json", "r") as f:
    dataset = json.load(f)


def tokenize(text):
    return re.findall(r"\w+", text.lower())


def normalize(text):

    stop_words = {
        "what", "is", "my", "who", "the",
        "a", "an", "am", "are", "was",
        "were", "do", "does", "did",
        "tell", "me", "about", "please",
        "which", "how", "can"
    }

    words = tokenize(text)

    return " ".join(
        word for word in words
        if word not in stop_words
    )


def retrieve_answer(user_question):

    query = normalize(user_question)
    query_words = set(tokenize(query))

    best_record = None
    best_score = 0
    second_score = 0

    for record in dataset:

        stored_question = normalize(record["question"])
        stored_words = set(tokenize(stored_question))

        if not query_words or not stored_words:
            continue

        overlap = len(query_words & stored_words)

        precision = overlap / len(query_words)
        recall = overlap / len(stored_words)

        if precision + recall == 0:
            f1 = 0
        else:
            f1 = (
                2 * precision * recall
                / (precision + recall)
            )

        similarity = SequenceMatcher(
            None, query, stored_question
        ).ratio()

        score = (0.65 * f1) + (0.35 * similarity)

        if query == stored_question:
            score = 1.0

        if score > best_score:
            second_score = best_score
            best_score = score
            best_record = record

        elif score > second_score:
            second_score = score

    if best_record is None:
        return None

    if best_score >= 0.62 and (
        best_score - second_score >= 0.08
        or best_score == 1.0
    ):
        return best_record["answer"]

    return None


# Test all dataset questions
correct = 0
incorrect = 0
not_found = 0

print("\nSIVA WORD GPT - RETRIEVAL ACCURACY")
print("=" * 50)

for record in dataset:

    question = record["question"]
    expected = record["answer"]

    predicted = retrieve_answer(question)

    if predicted is None:
        not_found += 1

    elif predicted.strip().lower() == expected.strip().lower():
        correct += 1

    else:
        incorrect += 1
        print("\nIncorrect:", question)
        print("Expected:", expected)
        print("Predicted:", predicted)


total = len(dataset)

accuracy = (correct / total) * 100

print("\n" + "=" * 50)
print("TOTAL QUESTIONS:", total)
print("CORRECT ANSWERS:", correct)
print("INCORRECT ANSWERS:", incorrect)
print("NOT FOUND:", not_found)
print("RETRIEVAL ACCURACY: {:.2f}%".format(accuracy))
print("=" * 50)