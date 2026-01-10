import numpy as np

# 5. Thuật toán QR (QR Algorithm) 
def qr_algorithm(A, sai_so, lap_toi_da):
    A_k = A.copy()

    for k in range(lap_toi_da):
        # Phân rã QR cho ma trận A_{k-1}
        Q, R = np.linalg.qr(A_k)
        # Tính ma trận A_{k} hiện tại: A_k = R_k * Q_k
        A_k = np.dot(R, Q)
        
        # Tính tổng các phần tử nằm dưới đường chéo chính
        
        tong_duoi_duong_cheo = np.sum(np.abs(np.tril(A_k, -1)))

        # Nếu tổng này tiến về 0 -> ma trận đã chéo hóa -> hội tụ
        if tong_duoi_duong_cheo < sai_so:
             return np.diag(A_k), k+1
             
    return np.diag(A_k), lap_toi_da

