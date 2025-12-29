import numpy as np
import time

# ------------- 4. Phuong phap Lap Dong thoi (Simultaneous Iteration) ------------------
def simultaneous_iteration(A, sai_so=1e-9, lap_toi_da=1000):
    n = A.shape[0] # Kich thuoc ma tran A

    # Khoi tao ma tran truc giao Q ngau nhien (n x n)
    Q, _ = np.linalg.qr(np.random.rand(n, n))
    
    start_time = time.perf_counter()
    
    for k in range(lap_toi_da):
        # Z = A * Q
        Z = np.dot(A, Q)
        
        # Phan ra QR: Q_new * R = Z
        Q, R = np.linalg.qr(Z)
        
        # Kiem tra hoi tu:
        # Ma tran ti so Rayleigh: H = Q.T * A * Q
        H = np.dot(Q.T, np.dot(A, Q))
        
        # Tinh tong cac phan tu nam duoi duong cheo chinh
        tong_duoi_duong_cheo = np.sum(np.abs(np.tril(H, -1)))
        
        if tong_duoi_duong_cheo < sai_so:
            # Tra ve tri rieng nam tren duong cheo cua H
            return np.diag(H), k+1, time.perf_counter() - start_time
            
    H = np.dot(Q.T, np.dot(A, Q))
    return np.diag(H), lap_toi_da, time.perf_counter() - start_time

if __name__ == "__main__":
    np.random.seed(42)
    n = 5
    B = np.random.rand(n, n)
    A = B + B.T
    
    print("--- TEST SIMULTANEOUS ITERATION ---")
    vals, k, t = simultaneous_iteration(A)
    vals = np.sort(vals)[::-1] # Sap xep giam dan
    
    true_vals, _ = np.linalg.eig(A)
    true_vals = np.sort(true_vals)[::-1]
    
    print("Ket qua tinh duoc:")
    print(vals)
    print("Ket qua chuan (Numpy):")
    print(true_vals)
    print(f"So vong lap: {k}")
    print(f"Thoi gian: {t:.6f}s")