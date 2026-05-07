import difflib
import re
import string
from collections import Counter

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def process_docs_default(dataset):
    def _process(doc):
        return {
            "input": doc.get("input", ""),
            "context": doc.get("context", ""),
            "answers": doc.get("answers", []),
        }

    return dataset.map(_process)


def process_docs_gov_report(dataset):
    def _process(doc):
        return {
            "input": doc.get("input", ""),
            "context": doc.get("context", ""),
            "answers": doc.get("answers", []),
        }

    return dataset.map(_process)


def process_docs_trec(dataset):
    def _process(doc):
        return {
            "input": doc.get("input", ""),
            "context": doc.get("context", ""),
            "answers": doc.get("answers", []),
            "all_classes": doc.get("all_classes", []),
        }

    return dataset.map(_process)


def _normalize_answer(text):
    text = str(text).lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def _get_prediction(results):
    if isinstance(results, (list, tuple)):
        prediction = str(results[0]) if results else ""
    else:
        prediction = str(results)
    return prediction.strip()


def _first_line(text):
    text = str(text).lstrip("\n")
    return text.split("\n")[0] if text else ""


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


def _lcs_len(a, b):
    # O(len(a)*len(b)) DP with O(min(len(a),len(b))) memory.
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            if x == y:
                cur.append(prev[j - 1] + 1)
            else:
                cur.append(max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def _rouge_l_f1(prediction, reference):
    p = _normalize_answer(prediction).split()
    r = _normalize_answer(reference).split()
    if not p or not r:
        return 0.0
    lcs = _lcs_len(p, r)
    if lcs == 0:
        return 0.0
    prec = lcs / len(p)
    rec = lcs / len(r)
    return (2 * prec * rec) / (prec + rec)


def process_results_f1(doc, results):
    prediction = _get_prediction(results)
    refs = doc.get("answers", []) or [""]
    score = max(_f1_score(prediction, ref) for ref in refs)
    return {"f1": score}


def process_results_retrieval_en(doc, results):
    prediction = _get_prediction(results)
    refs = doc.get("answers", []) or [""]
    score = 0.0
    for ref in refs:
        matches = re.findall(r"Paragraph (\d+)", str(ref))
        if not matches:
            continue
        reference_id = matches[0]
        numbers = re.findall(r"\d+", prediction)
        if not numbers:
            cur = 0.0
        else:
            right_num = sum(1 for n in numbers if n == reference_id)
            cur = right_num / len(numbers)
        score = max(score, cur)
    return {"retrieval_score": score}


def process_results_rouge_l(doc, results):
    prediction = _get_prediction(results)
    refs = doc.get("answers", []) or [""]
    score = max(_rouge_l_f1(prediction, ref) for ref in refs)
    return {"rouge_l": score}


def process_results_trec(doc, results):
    prediction = _first_line(_get_prediction(results))
    refs = doc.get("answers", []) or [""]
    all_classes = doc.get("all_classes", []) or []

    score = 0.0
    for reference in refs:
        em_match_list = []
        for class_name in all_classes:
            if class_name in prediction:
                em_match_list.append(class_name)
        for match_term in em_match_list[:]:
            if match_term in reference and match_term != reference:
                em_match_list.remove(match_term)

        if em_match_list:
            if reference in em_match_list:
                score = max(score, 1.0 / len(em_match_list))
        else:
            best_match = None
            highest_similarity = 0.0
            for name in all_classes:
                similarity = difflib.SequenceMatcher(None, name, prediction).ratio()
                if similarity > highest_similarity:
                    highest_similarity = similarity
                    best_match = name
            score = max(score, float(best_match == reference))

    return {"classification": score}


def process_results_code_sim(doc, results):
    prediction = _get_prediction(results)
    refs = doc.get("answers", []) or [""]

    line = ""
    for ln in prediction.lstrip("\n").split("\n"):
        if "`" not in ln and "#" not in ln and "//" not in ln:
            line = ln
            break

    score = 0.0
    for ref in refs:
        score = max(score, difflib.SequenceMatcher(None, line, str(ref)).ratio())

    return {"code_sim": score}
