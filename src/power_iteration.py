import numpy as np

#  1. Phương pháp Lặp Lũy thừa (Power Iteration)
def power_iteration(A, sai_so, lap_toi_da):
    n = A.shape[0] # Kích thước ma trận A
    v_k = np.random.rand(n) # Khởi tạo vector ngẫu nhiên ban đầu
    v_k = v_k / np.linalg.norm(v_k) # Chuẩn hóa vector đã khởi tạo

    prev_lam = 0 # Khởi tạo giá trị lambda = 0
    
    for k in range(lap_toi_da):
        w = np.dot(A, v_k) # Nhân ma trận A với vector v_k hiện tại
        v_k = w / np.linalg.norm(w) # Chuẩn hóa vector
        
        # Ước lượng lambda bằng tỉ số Rayleigh
        lam = np.dot(v_k.T, np.dot(A, v_k))
        
        # Kiểm tra hội tụ
        if np.abs(lam - prev_lam) < sai_so:
            return lam, k+1
        
        prev_lam = lam
        
    return prev_lam, lap_toi_da

