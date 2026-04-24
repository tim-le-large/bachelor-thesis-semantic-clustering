import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.decomposition import PCA


def pca(curr_embedding):
    df = pd.DataFrame(curr_embedding)

    pca = PCA(n_components=3)
    pca_result = pca.fit_transform(df.values)

    df['pca-one'] = pca_result[:, 0]
    df['pca-two'] = pca_result[:, 1]
    df['pca-three'] = pca_result[:, 2]

    np.random.seed(42)

    rndperm = np.random.permutation(df.shape[0])

    print('Explained variation per principal component: {}'.format(pca.explained_variance_ratio_))

    plt.figure(figsize=(16, 10))
    sns.scatterplot(
        x="pca-one", y="pca-two",
        data=df.loc[rndperm, :],
        legend="full",
        alpha=0.3
    )


def heatmap(curr_sim_matrix, path):
    start = 14
    end = 19
    size = end - start
    # 3. Plot the heatmap
    plt.figure(figsize=(size, size))
    tmp = np.array(curr_sim_matrix)
    curr_sim_matrix = tmp[start:end, start:end]
    sns.heatmap(curr_sim_matrix, linewidth=0.1, annot=True)
    plt.title("HeatMap")
    plt.savefig(path + "heatmap.eps")
    plt.show()


def similar_more_than(threshold, curr_sim_matrix):
    curr_sim_matrix = np.array(curr_sim_matrix)
    bundles = np.argwhere(curr_sim_matrix > threshold)
    final_bundle = []
    for bundle in bundles:
        if bundle[0] < bundle[1]:
            final_bundle.append(bundle.tolist())
    return final_bundle


def similar_more_than2(threshold, curr_sim_matrix):
    equals = []
    for article_1_nr in range(len(curr_sim_matrix[0])):
        for article_2_nr in range(len(curr_sim_matrix[1])):
            if article_1_nr != article_2_nr:
                if curr_sim_matrix[article_1_nr][article_2_nr] > threshold:
                    equals.append([article_1_nr, article_2_nr, curr_sim_matrix[article_1_nr][article_2_nr]])
    return equals


def plot_sims(curr_sim_matrix):
    sims = []
    for row in range(len(curr_sim_matrix)):
        for column in range(row):
            sims.append(round(curr_sim_matrix[row][column], 1))
    df_sims = pd.DataFrame(sims)
    counts = df_sims.value_counts()
    counts = counts.sort_index()
    counts.plot.bar()


def write_plot_threshold(confs, path):
    sim_methods = ["euclidean", "cosine"]

    for i in range(2):
        x = []
        y = []
        for cell in confs[i]:
            x.append(cell["Threshold"])
            y.append([cell['Precision'], cell['Recall'], cell['gmean']])
        line1, line2, line3 = plt.plot(x, y)
        plt.legend([line1, line2, line3], ['Precision', 'Recall', 'G-Mean'])
        plt.xlabel("Threshold")
        plt.ylabel("Performance")
        plt.savefig(path + sim_methods[i] + ".eps")
        plt.clf()
