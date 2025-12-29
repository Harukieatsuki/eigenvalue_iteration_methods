import numpy as np
import time

# --------------- 1. Phuong phap Lap Luy thua (Power Iteration) --------------------
def power_iteration(A, sai_so=1e-9, lap_toi_da=1000):
    n = A.shape[0] # Kich thuoc ma tran A
    v_k = np.random.rand(n) # Khoi tao vector ngau nhien ban dau
    v_k = v_k / np.linalg.norm(v_k) # Chuan hoa vector da khoi tao
    
    start_time = time.perf_counter()
    prev_lam = 0 # Khoi tao gia tri lambda = 0
    
    for k in range(lap_toi_da):
        w = np.dot(A, v_k) # Nhan ma tran A voi vector v_k hien tai
        v_k = w / np.linalg.norm(w) # Chuan hoa vector
        
        # Uoc luong lambda bang ti so Rayleigh
        lam = np.dot(v_k.T, np.dot(A, v_k))
        
        # Kiem tra hoi tu
        if np.abs(lam - prev_lam) < sai_so:
            return lam, k+1, time.perf_counter() - start_time
        
        prev_lam = lam
        
    return prev_lam, lap_toi_da, time.perf_counter() - start_time

if __name__ == "__main__":
    np.random.seed(42)
    n = 5
    # Sinh ma tran doi xung ngau nhien
    B = np.random.rand(n, n)
    A = B + B.T
    
    print("--- TEST POWER ITERATION ---")
    val, k, t = power_iteration(A)
    
    # Kiem tra voi numpy
    true_vals, _ = np.linalg.eig(A)
    max_true = np.max(true_vals)
    
    print(f"Ket qua tinh duoc: {val:.6f}")
    print(f"Ket qua chuan (Numpy): {max_true:.6f}")
    print(f"Sai so: {abs(val - max_true):.9f}")
    print(f"So vong lap: {k}")
    print(f"Thoi gian: {t:.6f}s")