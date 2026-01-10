import numpy as np

# 4. Phuong phap Lap Dong thoi (Simultaneous Iteration) 
def simultaneous_iteration(A, so_vector_cot, sai_so, lap_toi_da):
    n = A.shape[0] # Kich thuoc ma tran A
    m = so_vector_cot # So vector cot cua ma tran Q

    # Khoi tao ma tran truc giao Q ngau nhien (n x m)
    Q, _ = np.linalg.qr(np.random.rand(n, m))
    
    for k in range(lap_toi_da):
        Z = np.dot(A, Q) # Z = A * Q
  
        # Phan ra QR: Q_new * R = Z
        Q, R = np.linalg.qr(Z)
        
        # Kiem tra hoi tu:
        # Ma tran ti so Rayleigh: H = Q.T * A * Q
        H = np.dot(Q.T, np.dot(A, Q))
        
        # Tinh tong cac phan tu nam duoi duong cheo chinh
        tong_duoi_duong_cheo = np.sum(np.abs(np.tril(H, -1)))
        
        if tong_duoi_duong_cheo < sai_so:
            # Tra ve tri rieng nam tren duong cheo cua H
            return np.diag(H), k+1
            
    H = np.dot(Q.T, np.dot(A, Q))
    return np.diag(H), lap_toi_da

