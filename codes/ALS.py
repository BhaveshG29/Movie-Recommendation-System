import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix, load_npz
from scipy.linalg import solve
import time

#Compare Test and Training data on Graph
#Load Both Training and Testing Data Together
#Compare there Errors by RMSE, MAE only. 
#Print Top-10 Recommendations by Test data only

def loading_data(current_user):
    loc = {"u1":{"train":"../data/ml-100k/u1/S.npz", "test":"../data/ml-100k/u1/S_test.npz"}, 
            "u2":{"train":"../data/ml-100k/u2/S.npz", "test":"../data/ml-100k/u2/S_test.npz"},
            "u3":{"train":"../data/ml-100k/u3/S.npz", "test":"../data/ml-100k/u3/S_test.npz"},
            "u4":{"train":"../data/ml-100k/u4/S.npz", "test":"../data/ml-100k/u4/S_test.npz"},
            "u5":{"train":"../data/ml-100k/u5/S.npz", "test":"../data/ml-100k/u5/S_test.npz"},
            "ua":{"train":"../data/ml-100k/ua/S.npz", "test":"../data/ml-100k/ua/S_test.npz"},
            "ub":{"train":"../data/ml-100k/ub/S.npz", "test":"../data/ml-100k/ub/S_test.npz"},
    }

   
    R_train = load_npz(loc[current_user]["train"]).toarray()     
    R_test =  load_npz(loc[current_user]["test"]).toarray() 

    return R_train, R_test

def J(U, V, R, lamda=0.01):
    mask = (R != 0).astype(float) #Mask to ignore Non-Rated Ratings of Movies by Users

    P = U @ V.T
    
    error = (R - P) * mask
    
    n_obs = np.sum(mask)
    
    if n_obs == 0:
        return 0
    
    loss = np.sum((error**2))/n_obs + lamda * (np.sum(U**2) + np.sum(V**2))/n_obs
    return loss


def ALS(R, iterations, k, testing=False,lamda=0.01, tol=1e-10):
    m,n = R.shape
    U_0 = np.random.normal(0,0.01, size=(m,k))
    V_0 = np.random.normal(0, 0.01, size=(n,k))

    U = U_0.copy()
    V = V_0.copy()
    
    J_hist = np.zeros(iterations)
    mask = R>0
    I = np.identity(k)
    
    for itr in range(iterations):
        
        for u in range(m): 
            idx_item = mask[u, :]

            V_i = V[idx_item,:]
            r_u = R[u,idx_item]

            A = (V_i.T @ V_i) + lamda*I
            b = V_i.T @ r_u
            
            U[u,:] = solve(A,b, assume_a="sym")

        for i in range(n):
            idx_users = mask[:,i]

            U_u = U[idx_users,:]
            r_i = R[idx_users, i]

            A = (U_u.T @ U_u) + lamda*I
            b = U_u.T @ r_i

            V[i,:] = solve(A,b, assume_a="sym")
           
        if ((itr+1)%(iterations/10) == 0 and testing==True):
            if(itr==0):
                print("Testing...\n")
            print(f"Iterations {itr+1:2d}")
        
        if((itr+1)%(iterations/10) == 0 and testing == False):
            if(itr==0):
                print("Training...")

        J_hist[itr] = J(U,V,R, lamda)
    return U, V, J_hist



def plot(J_hist_train, J_hist_test, iterations, user="u1"):

    loc = {"u1":"../output/ALS/fig1.png",
           "u2":"../output/ALS/fig2.png",
           "u3":"../output/ALS/fig3.png",
           "u4":"../output/ALS/fig4.png",
           "u5":"../output/ALS/fig5.png",
           "ua":"../output/ALS/figa.png",
           "ub":"../output/ALS/figb.png"
           }

    X = np.arange(1,iterations+1,1)
    
    plt.figure(figsize=(10,6), dpi=300)
    
    #Training Plot
    plt.plot(X, J_hist_train, c="r", label="Training Loss")
    plt.scatter(iterations,J_hist_train[-1], c="g", marker="*", s=100, zorder=5, label="Final Training Loss")
    
    #Testing Plot
    plt.plot(X, J_hist_test, c="orange", label="Testing Loss")
    plt.scatter(iterations,J_hist_test[-1], c="b", marker="*", s=100, zorder=5, label="Final Testing Loss")

    plt.xlabel("Iterations", fontsize=12)
    plt.ylabel("Cost Function", fontsize=12)
    plt.title("ALS Convergence", fontsize=14, fontweight="bold")

    plt.legend(loc="best")
    plt.savefig(loc[user], dpi=300, bbox_inches="tight")
    plt.show()


def main():
    current_user = input("Enter User Id:")
    R1, R2 = loading_data(current_user) #R1 = Training Data & R2 = Testing Data
    
    #Parameters
    itr = 10
    lamda = 0.01
    K = 50 #Latent Factors ==> [10,19,30,50,100]

    #Training
    start_train = time.time()
    U1, V1, J_hist_train = ALS(R1, itr, K, False, lamda) 
    end_train = time.time() - start_train

    print(f"\nTime Taken to Train: {end_train:.3f} seconds.\n")

    for i in range(18):
        print("==", end="")
    print("")

    #Testing
    start_test = time.time()
    U2, V2, J_hist_test = ALS(R2, itr, K, True, lamda)
    valid_loss = J_hist_test[J_hist_test > 0] 
    end_test = time.time() - start_test

    print(f"\nTime Taken to Test: {end_train:.3f} seconds.\n")

    #Importing Custom made Functions to Calculate Errors
    from error import error_calc as e
    rmse, mae, precision, recall, ndcg = e.calc(U2,V2,R2)

    for i in range(18):
        print("==", end="")
    
    print("\nLoss Metrics")
    initial_loss = valid_loss[0]
    final_loss = valid_loss[-1]
    loss_percent = (initial_loss - final_loss)/initial_loss * 100
    print(f"\n\nInitial Loss: {initial_loss:.8f}")
    print(f"Final Loss: {final_loss:.8f}")
    print(f"Loss Reduced by {loss_percent:.2f}%\n")

    print(f"RMSE: {rmse:.6f}")
    print(f"MAE: {mae:.6f}\n")
    
    for i in range(18):
        print("==", end="")
    
    print("\n\nRanking Metrics")
    print(f"Precision@10: {precision:.8f}")
    print(f"Recall@10: {recall:.8f}")
    print(f"NDCG@10: {ndcg:.8f}\n")

    #Visualizing
    plot(J_hist_train, J_hist_test, itr,  current_user)
    
    for i in range(18):
        print("==", end="")
    print("")

    e.top10(U2,V2)


if __name__ == "__main__":
    main()

else:
    print("Error")
