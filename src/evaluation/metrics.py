def compute_metrics(gold, predicted):
    """
    gold:       list of gold-standard article IDs
    predicted:  list of article IDs produced by your system

    Returns a dict with Recall, Precision and F2 (β = 2).
    """
    gold_set = set(gold)
    pred_set = set(predicted)

    tp = len(gold_set & pred_set)   # true positives
    fp = len(pred_set) - tp         # false positives
    fn = len(gold_set) - tp         # false negatives

    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0

    beta = 2
    if (beta**2 * precision + recall) == 0:
        f2 = 0.0
    else:
        f2 = (1 + beta**2) * precision * recall / (beta**2 * precision + recall)

    return {"recall": recall, "precision": precision, "f2": f2}