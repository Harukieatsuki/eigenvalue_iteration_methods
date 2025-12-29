import numpy as np
import time

# ------------------ 3. Phuong phap Lap Ti so Rayleigh (RQI) --------------------------
def rayleigh_quotient_iteration(A, sai_so=1e-9, lap_toi_da=1000):
    n = A.shape[0] # Kich thuoc ma tran A
    v_k = np.random.rand(n) # Khoi tao vector ngau nhien ban dau
    v_k = v_k / np.linalg.norm(v_k) # Chuan hoa vector da khoi tao
    I = np.eye(n) # Ma tran don vi cap n

    # Tinh gia tri mu ban dau (uoc luong cua lambda) bang ti so Rayleigh
    mu = np.dot(v_k.T, np.dot(A, v_k)) 
    
    start_time = time.perf_counter()
    
    for k in range(lap_toi_da):
        # Giai he phuong trinh (A - mu*I)x = v_k
        try:
            w = np.linalg.solve(A - mu * I, v_k)
        except np.linalg.LinAlgError:
            break
            
        v_k = w / np.linalg.norm(w) # Chuan hoa vector

        # Tinh uoc luong moi cho mu (lambda) bang ti so Rayleigh
        mu_new = np.dot(v_k.T, np.dot(A, v_k))
        
        # Kiem tra hoi tu
        if np.abs(mu_new - mu) < sai_so:
            return mu_new, k+1, time.perf_counter() - start_time
        
        mu = mu_new # Cap nhat lai mu

    return mu, lap_toi_da, time.perf_counter() - start_time

if __name__ == "__main__":
    np.random.seed(42)
    n = 5
    B = np.random.rand(n, n)
    A = B + B.T
    
    print("--- TEST RQI ---")
    val, k, t = rayleigh_quotient_iteration(A)
    
    true_vals, _ = np.linalg.eig(A)
    closest_true = min(true_vals, key=lambda x: abs(x - val))
    
    print(f"Ket qua tinh duoc: {val:.6f}")
    print(f"Ket qua chuan gan nhat: {closest_true:.6f}")
    print(f"Sai so: {abs(val - closest_true):.9f}")
    print(f"So vong lap: {k}")
    print(f"Thoi gian: {t:.6f}s")