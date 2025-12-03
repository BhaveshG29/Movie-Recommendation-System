import numpy as np
import matplotlib.pyplot as plt

#Rows = Different Datasets (u1, u2, ...,u5, ua, ub)
#Columns = Different Datapoints of each Datasets

#SGD = BLUE 
#ALS = RED



#SGD Metrics

#Total Time = Time for Training + Time for Testing
sgd_total_time = np.array([[9.941, 10.329, 10.077, 10.280, 10.198],
                           [10.716, 10.340, 10.517, 10.431, 10.367],
                           [10.932, 10.084, 10.554, 10.274, 11.045],
                           [10.747, 11.000, 11.968, 11.787, 11.843],
                           [10.749, 11.637, 11.362, 11.342, 11.212],
                           [11.137, 10.765, 11.496, 11.201, 11.264],
                           [11.065, 11.031, 11.453, 11.082, 11.119]]) 

#Final Value of Loss Function
sgd_final_loss = np.array([[0.86453348, 0.86360415, 0.86585914, 0.864331932, 0.86537879],
                           [0.99043007, 0.99074219, 0.99012443, 0.99150660, 0.99018860],
                           [1.08493734, 1.08430476, 1.08521764, 1.08420702, 1.08445018],
                           [1.10307845, 1.10361519, 1.10424813, 1.10439764, 1.10298312],
                           [1.09756430, 1.09773746, 1.09816066, 1.09766222, 1.09726419],
                           [0.96630763, 0.96659970, 0.96579420, 0.96570402, 0.96528946],
                           [0.97412664, 0.97299549, 0.97332693, 0.97472533, 0.97364938]])

#Error Metrics
sgd_rmse = np.array([[0.056042, 0.053967, 0.054681, 0.055263, 0.054138],
                     [0.060444, 0.060387, 0.059020, 0.058961, 0.059658],
                     [0.065602, 0.064028, 0.064597, 0.064828, 0.065396],
                     [0.064875, 0.065951, 0.066742, 0.065906, 0.066280],
                     [0.068632, 0.066533, 0.066234, 0.068869, 0.067201],
                     [0.008475, 0.009505, 0.009288, 0.009198, 0.009597],
                     [0.008642, 0.009043, 0.009613, 0.009031, 0.008848]])

sgd_mae = np.array([[0.035394, 0.034009, 0.035360, 0.035233, 0.034666],
                    [0.038506, 0.038481, 0.037538, 0.038050, 0.038718],
                    [0.041586, 0.040999, 0.041363, 0.041421, 0.041989],
                    [0.040984, 0.041125, 0.042170, 0.041294, 0.041970],
                    [0.043534, 0.042213, 0.042415, 0.043417, 0.042858],
                    [0.004721, 0.005232, 0.004984, 0.005040, 0.005108],
                    [0.004744, 0.004929, 0.005215, 0.004812, 0.004937]])

#Ranking Metrics
sgd_precision = np.array([[0.322876, 0.336166, 0.322004, 0.337691, 0.322004],
                          [0.296937, 0.301225, 0.297856, 0.301378, 0.292956],
                          [0.237284, 0.244534, 0.236824, 0.237284, 0.237514],
                          [0.246587, 0.254280, 0.242254, 0.241820, 0.247454],
                          [0.214563, 0.222654, 0.222006, 0.214024, 0.218662],
                          [0.255461, 0.246129, 0.248250, 0.254189, 0.257794],
                          [0.276564, 0.265005, 0.257794, 0.275504, 0.270838]])

sgd_recall = np.array([[0.2421277, 0.245792, 0.241016, 0.252847, 0.240857],
                       [0.290128, 0.304010, 0.292313, 0.294945, 0.291209],
                       [0.318048, 0.323921, 0.313402, 0.314603, 0.312868],
                       [0.352783, 0.363187, 0.348013, 0.350043, 0.352264],
                       [0.330308, 0.338539, 0.340768, 0.334619, 0.344677],
                       [0.517370, 0.499867, 0.501903, 0.517383, 0.521430],
                       [0.555512, 0.534786, 0.526075, 0.555117, 0.547798]])

sgd_ndcg = np.array([[0.386987, 0.408717, 0.388079, 0.404405, 0.391178],
                     [0.391757, 0.400977, 0.404016, 0.405127, 0.397562],
                     [0.382399, 0.389838, 0.370478, 0.379472, 0.375564],
                     [0.417040, 0.429308, 0.400885, 0.410449, 0.415356],
                     [0.365448, 0.378230, 0.380404, 0.356329, 0.378922],
                     [0.517963, 0.485489, 0.476916, 0.514829, 0.512794],
                     [0.569781, 0.549763, 0.540962, 0.573355, 0.560325]])



sgd_mean = np.array([[sgd_total_time.mean(axis=1)], [sgd_final_loss.mean(axis=1)], [sgd_rmse.mean(axis=1)], [sgd_mae.mean(axis=1)], [sgd_precision.mean(axis=1)], [sgd_recall.mean(axis=1)], [sgd_ndcg.mean(axis=1)]])

print("SGD Total Time of Computaion of Different Users:", sgd_mean[0])
print("\nSGD Final Loss of Different Users:", sgd_mean[1])
print("\nSGD RMSE of Different Users:", sgd_mean[2])
print("\nSGD MAE of Different Users:", sgd_mean[3])
print("\nSGD Precision of Different Users:", sgd_mean[4])
print("\nSGD Recall of Different Users:", sgd_mean[5])
print("\nSGD NDCG of Different Users:", sgd_mean[6])


print("")
for i in range(52):
    print("==", end="")

print(f"\n\nSGD Average Total Time = {sgd_mean[0].mean():.3f}")
print(f"\nSGD Average Final Loss = {sgd_mean[1].mean():.6f}")
print(f"\nSGD Average RMSE = {sgd_mean[2].mean():.6f}")
print(f"\nSGD Average MAE = {sgd_mean[3].mean():.6f}")
print(f"\nSGD Average Precision = {sgd_mean[4].mean():.6f}")
print(f"\nSGD Average Recall = {sgd_mean[5].mean():.6f}")
print(f"\nSGD Average NDCG = {sgd_mean[6].mean():.6f}")

print("")
for i in range(52):
    print("==", end="")


#ALS Metrics

#Total Time = Time for Training + Time for Testing
als_total_time = np.array([[5.520, 5.538, 5.584, 5.594, 5.572],
                           [5.608, 5.490, 5.626, 5.534, 5.590],
                           [5.538, 5.470, 5.554, 5.584, 5.482],
                           [5.534, 5.492, 5.994, 6.310, 6.526],
                           [5.952, 6.356, 5.518, 5.464, 5.440],
                           [5.832, 5.830, 5.728, 5.724, 5.804],
                           [5.900, 5.944, 5.774, 5.684, 5.696]]) 

#Final Value of Loss Function
als_final_loss = np.array([[0.24810373, 0.23013078, 0.24041084, 0.24721061, 0.24390596],
                           [0.25181609, 0.25903615, 0.26930256, 0.26502317, 0.25703562],
                           [0.28254799, 0.27680046, 0.27471192, 0.28422452, 0.27079910],
                           [0.28118535, 0.29637954, 0.29698199, 0.29207252, 0.29406882],
                           [0.28287474, 0.28094856, 0.28200967, 0.27328201, 0.27404773],
                           [0.40486865, 0.40603010, 0.40858914, 0.41094310, 0.40672944],
                           [0.40696370, 0.40946988, 0.40642362, 0.40332934, 0.40599680]])

#Error Metrics
als_rmse = np.array([[0.012422, 0.011723, 0.012153, 0.012330, 0.012481],
                     [0.010865, 0.010635, 0.011323, 0.010737, 0.010603],
                     [0.010900, 0.010260, 0.010241, 0.010548, 0.010414],
                     [0.011095, 0.012207, 0.011699, 0.011524, 0.011842],
                     [0.011729, 0.012491, 0.012326, 0.011686, 0.011429],
                     [0.004217, 0.004123, 0.003967, 0.004366, 0.003959],
                     [0.004515, 0.004425, 0.004554, 0.004399, 0.0004206]])

als_mae = np.array([[0.004127, 0.003847, 0.004033, 0.004113, 0.004146],
                    [0.003500, 0.003454, 0.003687, 0.003620, 0.003436],
                    [0.003606, 0.003395, 0.003374, 0.003558, 0.003476],
                    [0.003883, 0.004221, 0.004068, 0.003896, 0.004126],
                    [0.003931, 0.004246, 0.004188, 0.003954, 0.003847],
                    [0.001113, 0.001081, 0.001034, 0.001167, 0.001071],
                    [0.001161, 0.001168, 0.001144, 0.001114, 0.001101]])

#Ranking Metrics
als_precision = np.array([[0.28387800, 0.22287582, 0.24161220, 0.29520697, 0.24270153],
                          [0.25558959, 0.28698315, 0.30382848, 0.28085758, 0.27243492],
                          [0.20368239, 0.22704258, 0.22853855, 0.25569620, 0.24188723],
                          [0.24333694, 0.24279523, 0.27258938, 0.24680390, 0.23510293],
                          [0.26515642, 0.25771305, 0.25490831, 0.25102481, 0.20485437],
                          [0.36182397, 0.35874867, 0.35673383, 0.35906681, 0.35683987],
                          [0.36998940, 0.37189820, 0.37359491, 0.37030753, 0.38048780]])

als_recall = np.array([[0.41132863, 0.22287582, 0.37925217, 0.42134908, 0.37718756],
                       [0.46164053, 0.49072736, 0.50418841, 0.48434881, 0.47346877],
                       [0.49235241, 0.51892859, 0.51579349, 0.55032839, 0.53449137],
                       [0.55870720, 0.55698832, 0.58786567, 0.56198247, 0.55112330],
                       [0.60632606, 0.59522066, 0.58995977, 0.58798263, 0.52997655],
                       [0.71111366, 0.70209799, 0.70094235, 0.70539198, 0.70093768],
                       [0.72512988, 0.72775747, 0.72899744, 0.72543659, 0.74223568]])

als_ndcg = np.array([[0.39737467, 0.28556636, 0.33229842, 0.40326366, 0.30879724],
                     [0.35699911, 0.43026753, 0.43019866, 0.40022558, 0.39298832],
                     [0.34880580, 0.41146030, 0.38279422, 0.44730546, 0.44298197],
                     [0.45037981, 0.40976354, 0.46698586, 0.43784518, 0.42145538],
                     [0.51675536, 0.42741535, 0.43723684, 0.46974861, 0.38835015],
                     [0.68354740, 0.67834215, 0.68074611, 0.68763193, 0.66663211],
                     [0.63437879, 0.69633422, 0.69262191, 0.62210130, 0.69385151]])

als_mean = np.array([[als_total_time.mean(axis=1)], 
                     [als_final_loss.mean(axis=1)], 
                     [als_rmse.mean(axis=1)], 
                     [als_mae.mean(axis=1)], 
                     [als_precision.mean(axis=1)], 
                     [als_recall.mean(axis=1)], 
                     [als_ndcg.mean(axis=1)]])

print("\n\nALS Total Time of Computaion of Different Users:", als_mean[0])
print("\nALS Final Loss of Different Users:", als_mean[1])
print("\nALS RMSE of Different Users:", als_mean[2])
print("\nALS MAE of Different Users:", als_mean[3])
print("\nALS Precision of Different Users:", als_mean[4])
print("\nALS Recall of Different Users:", als_mean[5])
print("\nALS NDCG of Different Users:", als_mean[6])


print("")
for i in range(52):
    print("==", end="")

print(f"\n\nALS Average Total Time = {als_mean[0].mean():.3f}")
print(f"\nALS Average Final Loss = {als_mean[1].mean():.6f}")
print(f"\nALS Average RMSE = {als_mean[2].mean():.6f}")
print(f"\nALS Average MAE = {als_mean[3].mean():.6f}")
print(f"\nALS Average Precision = {als_mean[4].mean():.6f}")
print(f"\nALS Average Recall = {als_mean[5].mean():.6f}")
print(f"\nALS Average NDCG = {als_mean[6].mean():.6f}\n")



#Visiualization 
data_als = [als_mean[0].mean()/20, als_mean[1].mean(), als_mean[2].mean(), als_mean[3].mean(), als_mean[4].mean(), als_mean[5].mean(), als_mean[6].mean()]

data_sgd = [sgd_mean[0].mean()/20, sgd_mean[1].mean(), sgd_mean[2].mean(), sgd_mean[3].mean(), sgd_mean[4].mean(), sgd_mean[5].mean(), sgd_mean[6].mean()]

#Divinding Total Time by 20, to get a proper view at other metrics

metrics = ["(Total Time)/20", "Loss Function", "RMSE", "MAE", "Precision@K", "Recall@K", "NDCG@K"]

x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))


rects1 = ax.bar(x - width/2, data_als, width, label="ALS", color="red")
rects2 = ax.bar(x + width/2, data_sgd, width, label="SGD", color="#0047AB")

ax.set_ylabel("Values")
ax.set_title("ALS vs SGD Performance Comparison")
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()

def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f"{height:.3f}",
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center", va="bottom")

autolabel(rects1)
autolabel(rects2)

fig.tight_layout()

plt.savefig("../output/Metrics/bar_graph.png", dpi=300, bbox_inches="tight")
plt.show()
