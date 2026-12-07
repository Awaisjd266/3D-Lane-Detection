def detection_metrics(tp, fp, fn):
    """Custom diagnostic PR/F1 after Hungarian distance-gated matching."""
    precision = tp / (tp + fp) if tp + fp else 0.
    recall = tp / (tp + fn) if tp + fn else 0.
    return {'custom_precision': precision, 'custom_recall': recall,
            'custom_f1': 2*precision*recall/(precision+recall) if precision+recall else 0.,
            'true_positive': tp, 'false_positive': fp, 'false_negative': fn}
