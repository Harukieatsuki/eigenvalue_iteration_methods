import numpy as np
import time

# ------------------ 5. Thuat toan QR (QR Algorithm) ---------------------
def qr_algorithm(A, sai_so=1e-9, lap_toi_da=1000):
    A_k = A.copy()
    
    start_time = time.perf_counter()
    
    for k in range(lap_toi_da):
        # Phan ra QR cho ma tran A_{k-1}
        Q, R = np.linalg.qr(A_k)
        # Tinh ma tran A_{k} hien tai: A_k = R_k * Q_k
        A_k = np.dot(R, Q)
        
        # Tinh tong cac phan tu nam duoi duong cheo chinh
        tong_duoi_duong_cheo = np.sum(np.abs(np.tril(A_k, -1)))
        if tong_duoi_duong_cheo < sai_so:
             return np.diag(A_k), k+1, time.perf_counter() - start_time
             
    return np.diag(A_k), lap_toi_da, time.perf_counter() - start_time

if __name__ == "__main__":
    np.random.seed(42)
    n = 5
    B = np.random.rand(n, n)
    A = B + B.T
    
    print("--- TEST QR ALGORITHM ---")
    vals, k, t = qr_algorithm(A)
    vals = np.sort(vals)[::-1]
    
    true_vals, _ = np.linalg.eig(A)
    true_vals = np.sort(true_vals)[::-1]
    
    print("Ket qua tinh duoc:")
    print(vals)
    print("Ket qua chuan (Numpy):")
    print(true_vals)
    print(f"So vong lap: {k}")
    print(f"Thoi gian: {t:.6f}s")