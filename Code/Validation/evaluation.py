import json
import random
import time

from Tools.similarity import euclidean_matrix, cosine_matrix

from Tools.confusion_matrices import get_opt_confusion
from Tools.visualize import heatmap


def eval(duration_embedding, embedding):
    opt_confs = {}

    print("Choose random coords for unequal articles.")
    rand = generate_rand()

    # Eucl
    print("Calculate euclidean distance.")
    sim_matrix = euclidean_matrix(embedding)
    heatmap(sim_matrix, 'euclidean_')
    opt_eucl, confs_eucl = get_sims(sim_matrix, rand, duration_embedding)
    opt_confs.update({"Euclidean": opt_eucl})

    # Cosine
    print("Calculate cosine sim.")
    sim_matrix = cosine_matrix(embedding)
    heatmap(sim_matrix, 'cosine_')
    opt_cosine, confs_cosine = get_sims(sim_matrix, rand, duration_embedding)
    opt_confs.update({"Cosine": opt_cosine})

    return opt_confs, [confs_eucl, confs_cosine]


def get_sims(sim_matrix, rand, duration_embedding):
    duration = time.time()
    opt_confusion, confs = get_opt_confusion(sim_matrix, rand)
    # Track time
    duration = time.time() - duration
    # Update optimal confusion
    opt_confusion.update(
        {"Duration": round(duration + duration_embedding, 4)})
    return opt_confusion, confs


def generate_rand():
    bundled = []
    rand = []
    for i in range(10):
        for row in range(i * 10, i * 10 + 10, 1):
            for column in range(row + 1, i * 10 + 10, 1):
                bundled.append([row, column])
    while len(rand) != 450:
        rand_row = random.randint(0, 499)
        rand_col = random.randint(0, rand_row)

        if [rand_row, rand_col] in bundled:
            continue
        else:
            rand.append([rand_row, rand_col])

    return rand
