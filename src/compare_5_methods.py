import numpy as np
import time
import pandas as pd

np.random.seed(42)

# --------------- 1. Phương pháp Lặp Lũy thừa (Power Iteration) --------------------
def power_iteration(A, sai_so=1e-9, lap_toi_da=1000):
    n = A.shape[0] # Kích thước ma trận A
    v_k = np.random.rand(n) # Khởi tạo vector ngẫu nhiên ban đầu
    v_k = v_k / np.linalg.norm(v_k) # Chuẩn hóa vector đã khởi tạo
    
    start_time = time.perf_counter()
    prev_lam = 0 # Khởi tạo giá trị lambda = 0
    
    for k in range(lap_toi_da):
        w = np.dot(A, v_k) # Nhân ma trận A với vector v_k hiện tại
        v_k = w / np.linalg.norm(w) # Chuẩn hóa vector
        
        # Ước lượng lambda bằng tỉ số Rayleigh
        lam = np.dot(v_k.T, np.dot(A, v_k))
        
        # Kiểm tra hội tụ
        if np.abs(lam - prev_lam) < sai_so:
            return lam, k+1, time.perf_counter() - start_time
        
        prev_lam = lam
        
    return prev_lam, lap_toi_da, time.perf_counter() - start_time

# -------------- 2. Phương pháp Lặp Nghịch đảo (Inverse Iteration) ---------------
def inverse_iteration(A, mu, sai_so=1e-9, lap_toi_da=1000):
    n = A.shape[0] # Kích thước ma trận A
    v_k = np.random.rand(n) # Khởi tạo vector ngẫu nhiên ban đầu
    v_k = v_k / np.linalg.norm(v_k) # Chuẩn hóa vector đã khởi tạo
    I = np.eye(n) # Ma trận đơn vị cấp n
    
    start_time = time.perf_counter()
    prev_lam = 0 # Khởi tạo giá trị lambda = 0
    
    for k in range(lap_toi_da):
        # Giải hệ phương trình (A - mu*I)x = v_k
        try:
            w = np.linalg.solve(A - mu * I, v_k) 
        except np.linalg.LinAlgError:
            # Trường hợp mu trùng khít với trị riêng
            break
            
        v_k = w / np.linalg.norm(w) # Chuẩn hóa vector

        # Ước lượng lambda bằng tỉ số Rayleigh
        lam = np.dot(v_k.T, np.dot(A, v_k))
        
        # Kiểm tra hội tụ
        if np.abs(lam - prev_lam) < sai_so:
            return lam, k+1, time.perf_counter() - start_time
        
        prev_lam = lam
        
    return prev_lam, lap_toi_da, time.perf_counter() - start_time

# ------------------ 3. Phương pháp Lặp Tỉ số Rayleigh (RQI) --------------------------
def rayleigh_quotient_iteration(A, sai_so=1e-9, lap_toi_da=1000):
    n = A.shape[0] # Kích thước ma trận A
    v_k = np.random.rand(n) # Khởi tạo vector ngẫu nhiên ban đầu
    v_k = v_k / np.linalg.norm(v_k) # Chuẩn hóa vector đã khởi tạo
    I = np.eye(n) # Ma trận đơn vị cấp n

    # Tính giá trị mu ban đầu (ước lượng của lambda) bằng tỉ số Rayleigh
    mu = np.dot(v_k.T, np.dot(A, v_k)) 
    
    start_time = time.perf_counter()
    
    for k in range(lap_toi_da):
        # Giải hệ phương trình (A - mu*I)x = v_k
        try:
            w = np.linalg.solve(A - mu * I, v_k)
        except np.linalg.LinAlgError:
            # Trường hợp mu trùng khít với trị riêng
            break
            
        v_k = w / np.linalg.norm(w) # Chuẩn hóa vector

        # Tính ước lượng mới cho mu (lambda) bằng tỉ số Rayleigh
        mu_new = np.dot(v_k.T, np.dot(A, v_k))
        
        # Kiểm tra hội tụ
        if np.abs(mu_new - mu) < sai_so:
            return mu_new, k+1, time.perf_counter() - start_time
        
        mu = mu_new # Cập nhật lại mu

    return mu, lap_toi_da, time.perf_counter() - start_time

# ------------- 4. Phương pháp Lặp Đồng thời (Simultaneous Iteration) ------------------

def simultaneous_iteration(A, sai_so=1e-9, lap_toi_da=1000):
    n = A.shape[0] # Kích thước ma trận A

    # Khởi tạo ma trận trực giao Q ngẫu nhiên (n x n)
    Q, _ = np.linalg.qr(np.random.rand(n, n))
    
    start_time = time.perf_counter()
    
    for k in range(lap_toi_da):
        # Z = A * Q
        Z = np.dot(A, Q)
        
        # Phân rã QR: Q_new * R = Z
        Q, R = np.linalg.qr(Z)
        
        # Kiểm tra hội tụ:
        # Ma trận tỉ số Rayleigh: H = Q.T * A * Q
        # Với ma trận đối xứng, H sẽ hội tụ về ma trận đường chéo
        H = np.dot(Q.T, np.dot(A, Q))
        
        # Tính tổng các phần tử nằm dưới đường chéo chính
        # Nếu tổng này tiến về 0 -> ma trận đã chéo hóa -> hội tụ
        tong_duoi_duong_cheo = np.sum(np.abs(np.tril(H, -1)))
        
        if tong_duoi_duong_cheo < sai_so:
            # Trả về trị riêng nằm trên đường chéo của H
            return np.diag(H), k+1, time.perf_counter() - start_time
            
    # Nếu hết vòng lặp, trả về đường chéo hiện tại
    H = np.dot(Q.T, np.dot(A, Q))
    return np.diag(H), lap_toi_da, time.perf_counter() - start_time

# ------------------ 5. Thuật toán QR (QR Algorithm) ---------------------
def qr_algorithm(A, sai_so=1e-9, lap_toi_da=1000):
    A_k = A.copy()
    
    start_time = time.perf_counter()
    
    for k in range(lap_toi_da):
        # Phân rã QR cho ma trận A_{k-1}
        Q, R = np.linalg.qr(A_k)
        # Tính ma trận A_{k} hiện tại: A_k = R_k * Q_k
        A_k = np.dot(R, Q)
        
        # Tính tổng các phần tử nằm dưới đường chéo chính
        # Nếu tổng này tiến về 0 -> ma trận đã chéo hóa -> hội tụ
        tong_duoi_duong_cheo = np.sum(np.abs(np.tril(A_k, -1)))
        if tong_duoi_duong_cheo < sai_so:
             return np.diag(A_k), k+1, time.perf_counter() - start_time
             
    return np.diag(A_k), lap_toi_da, time.perf_counter() - start_time


# --------------Hàm tạo ma trận để test-------------------

def generate_test_matrix(n, condition="random"):
    # Random: Tạo ma trận ngẫu nhiên đối xứng (các trị riêng đều là số thực)
    if condition == "random":
        B = np.random.rand(n, n)
        return B + B.T
    
    # close_eigenvalues: Tạo ma trận có 2 trị riêng lớn nhất rất gần nhau
    elif condition == "close_eigenvalues":
        # Tạo ma trận chéo có trị riêng biết trước, sau đó xoay bằng ma trận trực giao
        # Ví dụ: Trị riêng là 100, 99.9, 50, ...
        evals = np.sort(np.random.rand(n) * 10)
        evals[-1] = 100
        evals[-2] = 99.99 # Rất gần 100 -> Hội tụ chậm

        D = np.diag(evals)
        Q, _ = np.linalg.qr(np.random.rand(n, n))
        return Q @ D @ Q.T, evals # Trả về cả trị riêng đúng để check

def test():
    n = 5 
    print(f"--- ĐÁNH GIÁ KẾT QUẢ (Kích thước ma trận: {n}x{n}) ---")
    
    # Trường hợp 1: Ma trận ngẫu nhiên thường
    print("\n[Trường hợp 1] Ma trận đối xứng ngẫu nhiên")
    A_rand = generate_test_matrix(n, "random")
    print("Ma trận A random:\n", A_rand, "\n")
    true_evals, _ = np.linalg.eig(A_rand)
    true_abs = abs(true_evals)
    max_lambda_true = np.max(true_evals) 
    min_lambda_true = np.min(true_abs)

    print("Trị riêng max (về độ lớn): ", max_lambda_true)
    print("Trị riêng min (về độ lớn): ", min_lambda_true, "\n")
    results = []

    # 1. Power Iteration
    val, iters, t = power_iteration(A_rand)
    err = abs(val - max_lambda_true)
    results.append(["Lặp Lũy thừa", val, err, iters, t])

    # 2. Inverse Iteration (Shift = 0)
    min_lambda_true = min(true_evals, key=abs)
    val, iters, t = inverse_iteration(A_rand, mu=0)
    err = abs(val - min_lambda_true)
    results.append(["Lặp nghịch đảo (mu=0)", val, err, iters, t])
    
    # 3. RQI
    val, iters, t = rayleigh_quotient_iteration(A_rand)
    closest_true = min(true_evals, key=lambda x: abs(x - val))
    err = abs(val - closest_true)
    results.append(["Lặp Tỉ số Rayleigh", val, err, iters, t])
    
    # 4. Simultaneous Iteration
    vals_sim, iters, t = simultaneous_iteration(A_rand)
    # Lấy trị riêng lớn nhất để so sánh cho đồng bộ bảng
    val_max_sim = np.max(vals_sim)
    err = abs(val_max_sim - max_lambda_true)
    results.append(["Lặp đồng thời", val_max_sim, err, iters, t])

    # 5. QR Algo
    vals_qr, iters, t = qr_algorithm(A_rand)
    val_max_qr = np.max(vals_qr)
    err = abs(val_max_qr - max_lambda_true)
    results.append(["QR", val_max_qr, err, iters, t])

    # Hiển thị bảng
    df = pd.DataFrame(results, columns=["Phương Pháp", "Kết quả", "Sai số", "Số vòng lặp", "Thời gian (s)"])
    print(df.to_string(index=False))

    # Trường hợp 2: Các trị riêng sát nhau
    print("\n[Trường hợp 2] Trường hợp biên: 100 vs 99.9")
    A_hard, true_evals_hard = generate_test_matrix(n, "close_eigenvalues")
    print("Ma trận A có các trị riêng gần nhau\n", A_hard, "\n")
    max_lambda_hard = 100.0
    true_evals, _ = np.linalg.eig(A_hard)
    true_abs = abs(true_evals)
    max_lambda_true = np.max(true_evals) 
    min_lambda_true = np.min(true_abs)

    print("Trị riêng max (về độ lớn): ", max_lambda_true)
    print("Trị riêng min (về độ lớn): ", min_lambda_true, "\n")
    results_hard = []
    
    # Power Iteration
    val, iters, t = power_iteration(A_hard)
    err = abs(val - max_lambda_hard)
    results_hard.append(["Lặp Lũy thừa", val, err, iters, t])

    # Simultaneous Iteration (Thử xem có tốt hơn Power Iteration ở case này không)
    vals_sim, iters, t = simultaneous_iteration(A_hard)
    val_max_sim = np.max(vals_sim)
    err = abs(val_max_sim - max_lambda_hard)
    results_hard.append(["Lặp đồng thời", val_max_sim, err, iters, t])
    
    # RQI 
    val, iters, t = rayleigh_quotient_iteration(A_hard)
    closest_true = min(true_evals_hard, key=lambda x: abs(x - val))
    err = abs(val - closest_true)
    results_hard.append(["Lặp Tỉ số Rayleigh", val, err, iters, t])

    df_hard = pd.DataFrame(results_hard, columns=["Phương Pháp", "Kết quả", "Sai số", "Số vòng lặp", "Thời gian (s)"])
    print(df_hard.to_string(index=False))
    print("\n->Nhận xét: Simultaneous Iteration thường hội tụ chậm hơn RQI, nhưng ổn định hơn Power Iteration khi tìm nhiều trị riêng.")

if __name__ == "__main__":
    test()