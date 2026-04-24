import faiss
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from scipy import sparse


def cosine_matrix(embedding):
    sparse_embedding = sparse.csr_matrix(embedding)
    return cosine_similarity(sparse_embedding)


def euclidean_matrix(embedding):
    sparse_embedding = sparse.csr_matrix(embedding)
    eucl_distance = -euclidean_distances(sparse_embedding)
    eucl_distance = normalize_data(eucl_distance)
    return eucl_distance


def get_faiss(embedding):
    index = faiss.IndexFlatL2(len(embedding))
    index.add(embedding)
    k = 4
    D, I = index.search(embedding)
    print(D, I)


def normalize_data(data):
    return (data - np.min(data)) / (np.max(data) - np.min(data))
