import numpy as np

#  3. Phương pháp Lặp Tỉ số Rayleigh (RQI) 
def rayleigh_quotient_iteration(A, sai_so, lap_toi_da):
    n = A.shape[0] # Kích thước ma trận A
    v_k = np.random.rand(n) # Khởi tạo vector ngẫu nhiên ban đầu
    v_k = v_k / np.linalg.norm(v_k) # Chuẩn hóa vector đã khởi tạo
    I = np.eye(n) # Ma trận đơn vị cấp n

    # Tính giá trị mu ban đầu (ước lượng của lambda) bằng tỉ số Rayleigh
    mu = np.dot(v_k.T, np.dot(A, v_k)) 
    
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
            return mu_new, k+1
        
        mu = mu_new # Cập nhật lại mu

    return mu, lap_toi_da

