import numpy as np
import pandas as pd

class error_calc: 
    def __init__(self, U, V,R):
        pass

    def calc(U, V, R, ALS=False):
        # Calculating RMSE, MAE, Precision@K, Recall@K, and NDCG@K
        K = 10  # top-K items
        threshold = 4.0  # relevance threshold
        P = U @ V.T

        # RMSE and MAE on observed entries
        mask = (R != 0)
        if np.any(mask):
            preds = P[mask]
            trues = R[mask]
            rmse = float(np.sqrt(np.mean((preds - trues) ** 2)))
            mae = float(np.mean(np.abs(preds - trues)))
        else:
            rmse = 0.0
            mae = 0.0

        precisions = []
        recalls = []
        ndcgs = []

        m = R.shape[0]
        for i in range(m):
            user_r = R[i]
            if not np.any(user_r != 0):
                continue

            user_pred = P[i]
            relevant = (user_r >= threshold).astype(int)
            n_rel = int(relevant.sum())

            topk_idx = np.argsort(-user_pred)[:K]
            hits = relevant[topk_idx].astype(int)
            k_len = len(hits)

            # Precision@K
            precision = hits.sum() / float(K)
            precisions.append(precision)

            # Recall@K
            if n_rel > 0:
                recall = hits.sum() / float(n_rel)
                recalls.append(recall)

            # DCG@K
            if k_len > 0:
                dis = np.log2(np.arange(2, k_len + 2))
                dcg = float((hits / dis).sum())

                # ideal DCG
                ideal_hits = np.array([1] * min(n_rel, k_len) + [0] * (k_len - min(n_rel, k_len)))
                idcg = float((ideal_hits / dis).sum())

                #Normal Distribution Cumulative Gain
                ndcg = (dcg / idcg) if idcg > 0 else 0.0
                ndcgs.append(ndcg)
            else:
                ndcgs.append(0.0)

        precisionk = float(np.mean(precisions)) if precisions else 0.0
        recallk = float(np.mean(recalls)) if recalls else 0.0
        ndcgk = float(np.mean(ndcgs)) if ndcgs else 0.0

        return rmse, mae, precisionk, recallk, ndcgk
      
    def top10(U,V, ALS=False):
        df_movies = pd.read_csv("../data/ml-100k/u.item",sep="|", encoding="latin1", names=["movie id","movie title",
                                "release date","video release date","IMDb URL","unknown","Action","Adventure","Animation","Children's",
                                "Comedy","Crime","Documentary","Drama","Fantasy","Film-Noir","Horror","Musical","Mystery","Romance","Sci-Fi",
                                 "Thriller","War","Western"])

        movies = df_movies.loc[:,"movie title"]

        sums = np.sum(U@V.T, axis=0)
        sorted_indices = np.argsort(sums)
        L_10 = sorted_indices[-10:]

        print("The Top-10 Movies Recommendations for you are:\n")
        count = 1
        for i in L_10:
            print(f"{count}) {movies[i]}")
            count += 1
        print("")
