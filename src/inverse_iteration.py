import numpy as np
import time

# -------------- 2. Phuong phap Lap Nghich dao (Inverse Iteration) ---------------
def inverse_iteration(A, mu, sai_so=1e-9, lap_toi_da=1000):
    n = A.shape[0] # Kich thuoc ma tran A
    v_k = np.random.rand(n) # Khoi tao vector ngau nhien ban dau
    v_k = v_k / np.linalg.norm(v_k) # Chuan hoa vector da khoi tao
    I = np.eye(n) # Ma tran don vi cap n
    
    start_time = time.perf_counter()
    prev_lam = 0 # Khoi tao gia tri lambda = 0
    
    for k in range(lap_toi_da):
        # Giai he phuong trinh (A - mu*I)x = v_k
        try:
            w = np.linalg.solve(A - mu * I, v_k) 
        except np.linalg.LinAlgError:
            break
            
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
    B = np.random.rand(n, n)
    A = B + B.T
    
    print("--- TEST INVERSE ITERATION ---")
    # Tim tri rieng gan 0 nhat
    mu_target = 0
    val, k, t = inverse_iteration(A, mu=mu_target)
    
    true_vals, _ = np.linalg.eig(A)
    # Tim tri rieng thuc te gan mu nhat
    closest_true = min(true_vals, key=lambda x: abs(x - mu_target))
    
    print(f"Mu (Shift): {mu_target}")
    print(f"Ket qua tinh duoc: {val:.6f}")
    print(f"Ket qua chuan gan nhat: {closest_true:.6f}")
    print(f"Sai so: {abs(val - closest_true):.9f}")
    print(f"So vong lap: {k}")
    print(f"Thoi gian: {t:.6f}s")