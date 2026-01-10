import numpy as np

#  2. Phương pháp Lặp Nghịch đảo (Inverse Iteration) 
def inverse_iteration(A, mu, sai_so, lap_toi_da):
    n = A.shape[0] # Kích thước ma trận A
    v_k = np.random.rand(n) # Khởi tạo vector ngẫu nhiên ban đầu
    v_k = v_k / np.linalg.norm(v_k) # Chuẩn hóa vector đã khởi tạo
    I = np.eye(n) # Ma trận đơn vị cấp n
    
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
            return lam, k+1
        
        prev_lam = lam
        
    return prev_lam, lap_toi_da



