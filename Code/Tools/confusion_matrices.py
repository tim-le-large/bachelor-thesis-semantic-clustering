import numpy as np
from numpy import arange


def confusion_matrix(sim_matrix, threshold, rand):
    true_positive = 0
    false_negative = 0
    for i in range(10):
        for row in range(i * 10, i * 10 + 10, 1):
            for column in range(row + 1, i * 10 + 10, 1):
                if sim_matrix[column][row] < threshold:
                    false_negative += 1
                else:
                    true_positive += 1

    false_positive = 0
    true_negative = 0

    for coord in rand:
        if sim_matrix[coord[0]][coord[1]] > threshold:
            false_positive += 1
        else:
            true_negative += 1

    result = {}
    result.update({"TP": true_positive, "FN": false_negative, "TN": true_negative, "FP": false_positive})
    accuracy = round(
        (true_positive + true_negative) / (true_positive + true_negative + false_positive + false_negative), 4)

    recall = round(true_positive / (true_positive + false_negative), 4)
    precision = round(true_positive / (true_positive + false_positive), 4)

    # f1 = round(2 * (precision * recall) / (precision + recall), 4)

    scores = [precision, recall]
    weights = [0.8, 0.2]
    gmean = round(weighted_geometric_mean(scores, weights), 4)
    result.update(
        {"Accuracy": accuracy, "Precision": precision, "Recall": recall,
         "gmean": gmean, "Threshold": threshold})

    return result


def get_opt_confusion(sim_matrix, rand):
    confs = []
    for threshold in arange(0, 1, 0.01):
        conf = confusion_matrix(sim_matrix, threshold, rand)
        confs.append(conf)

    # Get max g-mean
    index = max(enumerate(confs), key=lambda item: item[1]['gmean'])[0]
    return confs[index], confs


def weighted_geometric_mean(scores, weights):
    wgm = np.product(np.power(scores, weights))
    return wgm
