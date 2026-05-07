import re
import string
from collections import Counter


_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def process_docs(dataset):
    def _process(doc):
        return {
            "input": doc["input"],
            "context": doc["context"],
            "answers": doc["answers"],
        }

    return dataset.map(_process)


def _normalize_answer(text):
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def _f1_score(prediction, reference):
    pred_toks = _normalize_answer(prediction).split()
    ref_toks = _normalize_answer(reference).split()
    if not pred_toks and not ref_toks:
        return 1.0
    if not pred_toks or not ref_toks:
        return 0.0
    overlap = Counter(pred_toks) & Counter(ref_toks)
    num_same = sum(overlap.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(ref_toks)
    return (2.0 * precision * recall) / (precision + recall)


def process_results(doc, results):
    if isinstance(results, (list, tuple)):
        prediction = str(results[0]) if results else ""
    else:
        prediction = str(results)
    prediction = prediction.strip()
    # LongBench annotations may provide multiple valid answers.
    score = max(_f1_score(prediction, ref) for ref in doc["answers"])
    return {"f1": score}
