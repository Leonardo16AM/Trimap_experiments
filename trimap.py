import numpy as np
import torch
import torch.optim as optim
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

class TRIMAP:
    def __init__(self, n_dims=2, n_inliers=12, n_outliers=4, n_random=3, n_iterations=400, lr=100.0, weight_decay=1e-4):
        self.n_dims = n_dims
        self.m = n_inliers       
        self.m_prime = n_outliers 
        self.r = n_random        
        self.n_iterations = n_iterations
        self.lr = lr
        self.weight_decay = weight_decay
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def fit_transform(self, X):
        N, D = X.shape

        pca = PCA(n_components=self.n_dims)
        Y_init = pca.fit_transform(X)
        Y_init = 0.01 * (Y_init / np.std(Y_init[:, 0])) 
        
        n_neighbors_search = max(self.m + 1, 7)
        knn = NearestNeighbors(n_neighbors=n_neighbors_search, algorithm='auto').fit(X)
        distances, indices = knn.kneighbors(X)

        sigma = np.mean(distances[:, 4:7], axis=1)
        sigma = np.maximum(sigma, 1e-8) 

        triplets = []
        weights = []

        for i in range(N):
            neighbors_i = indices[i, 1:self.m+1] 
            
            for j in neighbors_i:
                k_candidates = np.random.choice(N, self.m_prime + self.m, replace=False)
                k_samples = [k for k in k_candidates if k not in indices[i]]
                k_samples = k_samples[:self.m_prime]
                
                for k in k_samples:
                    triplets.append([i, j, k])
                    sigma_ij = sigma[i] * sigma[j]
                    sigma_ik = sigma[i] * sigma[k]
                    
                    d_ij_sq = np.sum((X[i] - X[j])**2) / sigma_ij
                    d_ik_sq = np.sum((X[i] - X[k])**2) / sigma_ik
                    
                    weights.append(max(0.0, d_ik_sq - d_ij_sq))
            
            for _ in range(self.r):
                j_rand, k_rand = np.random.choice(N, 2, replace=False)
                
                sigma_ij_rand = sigma[i] * sigma[j_rand]
                sigma_ik_rand = sigma[i] * sigma[k_rand]
                
                d_ij_sq = np.sum((X[i] - X[j_rand])**2) / sigma_ij_rand
                d_ik_sq = np.sum((X[i] - X[k_rand])**2) / sigma_ik_rand
                
                if d_ij_sq > d_ik_sq:
                    j_rand, k_rand = k_rand, j_rand
                    d_ij_sq, d_ik_sq = d_ik_sq, d_ij_sq
                    
                triplets.append([i, j_rand, k_rand])
                weights.append(max(0.0, d_ik_sq - d_ij_sq))

        weights = np.array(weights)
        omega_min = np.min(weights)
        t=0.5
        weights_tempered = ( (1.0 + weights - omega_min)**(1.0 - t) - 1.0 ) / (1.0 - t)

        triplets = torch.tensor(triplets, dtype=torch.long, device=self.device)
        weights_tensor = torch.tensor(weights_tempered, dtype=torch.float32, device=self.device)

        Y = torch.tensor(Y_init, dtype=torch.float32, device=self.device, requires_grad=True)
    
        optimizer = optim.SGD([Y], lr=self.lr, momentum=0.5, weight_decay=self.weight_decay) 

        for epoch in range(self.n_iterations):
            optimizer.zero_grad()

            Y_i = Y[triplets[:, 0]]
            Y_j = Y[triplets[:, 1]]
            Y_k = Y[triplets[:, 2]]

            dist_ij_sq = torch.sum((Y_i - Y_j)**2, dim=1)
            dist_ik_sq = torch.sum((Y_i - Y_k)**2, dim=1)
            
            s_ij = 1.0 / (1.0 + dist_ij_sq)
            s_ik = 1.0 / (1.0 + dist_ik_sq)

            loss_elements = weights_tensor * (s_ik / (s_ij + s_ik + 1e-8))
            loss = torch.sum(loss_elements)

            loss.backward()
            
            if epoch == 250:
                for param_group in optimizer.param_groups:
                    param_group['momentum'] = 0.8 

            optimizer.step()

        return Y.detach().cpu().numpy()


def global_score(X, Y_emb):
    X_c = X - np.mean(X, axis=0)
    Y_c = Y_emb - np.mean(Y_emb, axis=0)
    
    X_p = X_c.T
    Y_p = Y_c.T
    
    def min_reconstruction_error(X_mat, Y_mat):
        Y_Yt = Y_mat @ Y_mat.T
        Y_Yt_inv = np.linalg.inv(Y_Yt + np.eye(Y_Yt.shape[0]) * 1e-8)
        A_star = X_mat @ Y_mat.T @ Y_Yt_inv
        
        return np.linalg.norm(X_mat - A_star @ Y_mat, 'fro')

    E_Y = min_reconstruction_error(X_p, Y_p)
    
    pca = PCA(n_components=Y_emb.shape[1])
    Y_pca = pca.fit_transform(X).T
    Y_pca_c = Y_pca - np.mean(Y_pca, axis=1, keepdims=True)
    E_PCA = min_reconstruction_error(X_p, Y_pca_c)
    
    gs = np.exp(-(E_Y - E_PCA) / max(E_PCA, 1e-8))
    return gs

def nearest_neighbor_accuracy(X, Y_emb, n_neighbors=10):
    knn_X = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(X)
    _, indices_X = knn_X.kneighbors(X)
    
    knn_Y = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(Y_emb)
    _, indices_Y = knn_Y.kneighbors(Y_emb)
    
    accuracy = 0.0
    N = X.shape[0]
    for i in range(N):
        set_X = set(indices_X[i, 1:])
        set_Y = set(indices_Y[i, 1:])
        accuracy += len(set_X.intersection(set_Y)) / n_neighbors
        
    return accuracy / N