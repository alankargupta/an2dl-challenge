from sklearn.metrics import f1_score, classification_report

NUM_CLASSES = 10

def weighted_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=list(range(NUM_CLASSES)), average="weighted", zero_division=0)


def report(y_true, y_pred):
    print(classification_report(y_true, y_pred, labels=list(range(NUM_CLASSES)), digits=3, zero_division=0))