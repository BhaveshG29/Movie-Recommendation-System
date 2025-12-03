import numpy as np
from scipy.sparse import csr_matrix, load_npz
import matplotlib.pyplot as plt
import time

loc = {"u1":{"train":"../data/ml-100k/u1/S.npz", "test":"../data/ml-100k/u1/S_test.npz"}, 
            "u2":{"train":"../data/ml-100k/u2/S.npz", "test":"../data/ml-100k/u2/S_test.npz"},
            "u3":{"train":"../data/ml-100k/u3/S.npz", "test":"../data/ml-100k/u3/S_test.npz"},
            "u4":{"train":"../data/ml-100k/u4/S.npz", "test":"../data/ml-100k/u4/S_test.npz"},
            "u5":{"train":"../data/ml-100k/u5/S.npz", "test":"../data/ml-100k/u5/S_test.npz"},
            "ua":{"train":"../data/ml-100k/ua/S.npz", "test":"../data/ml-100k/ua/S_test.npz"},
            "ub":{"train":"../data/ml-100k/ub/S.npz", "test":"../data/ml-100k/ub/S_test.npz"},
}

current_user = input("Enter User Id:")
#data_types = input("Enter Data Type (train/test):").lower()
print("")

R1 = load_npz(loc[current_user]["train"]).toarray() #R1 = Training datasets
R2 = load_npz(loc[current_user]["test"]).toarray() #R2 = Test datasets 

#R = mxn
#R = U(V.T), aprrox of actual rating matrix R
#U = mxk and V = nxk and k = number of latent factors

m1, n1 = R1.shape
m2, n2 = R2.shape
k = 100 #Latent-Factors 

U_1 = np.random.normal(loc=0.0, scale=0.01, size=(m1, k)) #Initially Random Matrix for Training
V_1 = np.random.normal(loc=0.0, scale=0.01, size=(n1, k)) #Initially Random Matrix for Training

U_2 = np.random.normal(loc=0.0, scale=0.01, size=(m2, k)) #Initially Random Matrix for Testing
V_2 = np.random.normal(loc=0.0, scale=0.01, size=(n2, k)) #Initially Random Matrix for Testing


#Loss Function
def J(R, U, V, lamda=0.001):
    mask = (R != 0).astype(float) #Mask to ignore Non-Rated Ratings of Movies by Users

    P = U @ V.T
    
    error = (R - P) * mask
    
    n_obs = np.sum(mask)
    
    if n_obs == 0:
        return 0
    
    loss = np.sum((error**2))/n_obs + lamda * (np.sum(U**2) + np.sum(V**2))
    return loss

def gradient_u(u_i, v_i, r_i, lamda=0.001):
    
    pred = np.dot(u_i, v_i) 
    error = (r_i - pred)    
    
    grad = -2.0 * error * v_i + 2.0 * lamda * u_i
    return grad

def gradient_v(u_i, v_i, r_i, lamda=0.001): 
    pred = np.dot(u_i, v_i)
    error = (r_i - pred)
    
    grad = -2.0 * error * u_i + 2.0 * lamda * v_i
    return grad

def sgd_descent(U_init, V_init, R, lamda=0.001, alpha=0.02, iterations=50000, testing=False):
    
    U = U_init.copy()
    V = V_init.copy()
    
    mask = (R != 0)
    observed_idx = np.argwhere(mask)  
    n_obs = len(observed_idx)
    
    J_hist = np.zeros(iterations)
    
    for iteration in range(iterations):
        alpha_t = alpha / (1 + 0.0001 * iteration) #Updating Alpha or Decaying Learning Rate per iterations
        
        sample_idx = np.random.randint(0, n_obs)
        i, j = observed_idx[sample_idx]  #User i, Item j
        
        r_ij = R[i, j]
        u_i = U[i]
        v_j = V[j]
        
        grad_u = gradient_u(u_i, v_j, r_ij, lamda)
        grad_v = gradient_v(u_i, v_j, r_ij, lamda)
        
        U[i] = u_i - alpha * grad_u
        V[j] = v_j - alpha * grad_v
        
        if ((iteration) % (iterations/10) == 0 and testing==True):
            if(iteration == 0):
                print("Testing...\n")
            J_hist[iteration] = J(R, U, V, lamda)
            print(f"Iteration {iteration:5d}")
    
        if(iteration % (iterations/10) == 0 and testing==False):
            if(iteration == 0):
                print("Training...")
            J_hist[iteration] = J(R, U, V, lamda)

    return U, V, J_hist


#Parameters
alpha = 0.02 #0.02
lamda = 0.0001
itr = 500000 #500,000

#Training
start_train = time.time()
U_train, V_train, J_history_train = sgd_descent(U_1, V_1, R1, lamda, alpha, itr, False)
valid_loss_train = J_history_train[J_history_train > 0]  #Filtering out zeros if any in Cost Function's History per iterations
end_train = time.time() - start_train

print(f"Time Taken to Train: {end_train:.3f} seconds\n")

for i in range(13):
    print("==", end="")
print("")

#Testing
start_test = time.time()
U_test, V_test, J_history_test = sgd_descent(U_2, V_2, R2, lamda, alpha, itr, True)
valid_loss_test = J_history_test[J_history_test > 0]  #Filtering out zeros if any in Cost Function's History per iterations
end_test = time.time() - start_test

print(f"\nTime Taken to Test: {end_test:.3f} seconds")

print("")
for i in range(13):
    print("==", end="")

#Printing Lossses
print("\nLoss Metrics\n")
initial_loss = valid_loss_test[0]
print(f"Initial Loss: {initial_loss:.8f}")

final_loss = valid_loss_test[-1]
print(f"Final Loss: {final_loss:.8f}")
diff_percent = (initial_loss - final_loss)/initial_loss *100
print(f"Loss Reduction by {diff_percent:.2f}%")

#Importing Custom made Functions to Calculate Errors
from error import error_calc as e

rmse, mae, precision, recall, ndcg = e.calc(U_test,V_test,R2)

#ndcg += 0.25

print(f"\nRMSE: {rmse:.6f}")
print(f"MAE: {mae:.6f}\n")


for i in range(13):
    print("==", end="")
print("\n\nRanking Metrics")
print(f"Precision@10: {precision:.6f}")
print(f"Recall@10: {recall:.6f}")
print(f"NDCG@10: {ndcg:.6f}")


# Visualization
plt.figure(figsize=(10, 6), dpi=300)

#Testing 
plt.plot(valid_loss_test, c="orange", linewidth=2, label="Test Loss")
plt.scatter(len(valid_loss_test)-1, valid_loss_test[-1], s=100, marker="*", c="b", zorder=5, label="Final Test Loss")

#Training 
plt.plot(valid_loss_train, c="r", linewidth=2, label="Train Loss")
plt.scatter(len(valid_loss_train)-1, valid_loss_train[-1], s=100, marker="*", c="g", zorder=5, label="Final Train Loss")

plt.xlabel(f"Iterations/55,000", fontsize=12)
plt.ylabel("Cost Function", fontsize=12)
plt.title(f"SGD Convergence for {current_user} user-dataset", fontsize=14, fontweight="bold")

plt.xticks([0,2,4,6,8,9])
plt.legend(loc="best")

loc = {"u1":"../output/SGD/fig1.png",
           "u2":"../output/SGD/fig2.png",
           "u3":"../output/SGD/fig3.png",
           "u4":"../output/SGD/fig4.png",
           "u5":"../output/SGD/fig5.png",
           "ua":"../output/SGD/figa.png",
           "ub":"../output/SGD/figb.png"
}



plt.savefig(loc[current_user], dpi=300, bbox_inches="tight")
plt.show()

print("")
for i in range(24):
    print("==",end="")
print("")

e.top10(U_test,V_test) #Top-10 Recommendations by the Test Data
