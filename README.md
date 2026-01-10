**Phương pháp tìm giá trị riêng của ma trận và ứng dụng**

📋**Thông tin chung**

Báo cáo trình bày 5 phương pháp lặp phổ biến để tìm trị riêng và vectơ riêng của ma trận. Đây là bài tập lớn môn Tính toán khoa học IT4110 - Đại học Bách khoa Hà Nội.

🚀**Giới thiệu bài toán**

Theo lý thuyết, để tìm trị riêng của ma trận A, ta đi giải phương trình đặc trưng det(A - λI) = 0. Tuy nhiên, các ma trận trong thực tế có kích thước rất lớn, khiến việc tính định thức ma trận là không khả thi. Một vấn đề nữa là ta không có công thức nghiệm tổng quát để giải phương trình đa thức có bậc lớn hơn 4. Vì vậy, các phương pháp lặp tìm trị riêng, vector riêng được phát triển để giải quyết vấn đề này.

🛠 **Các thuật toán triển khai**

Báo cáo trình bày mã giả và code bằng python cho 5 phương pháp lặp sau: 
  1. **PP lặp lũy thừa**: Tìm trị riêng trội nhất (có độ lớn lớn nhất).
  2. **PP lặp nghịch đảo (kết hợp dịch chuyển)**: Tìm trị riêng gần một giá trị µ cho trước.
  3. **PP lặp tỉ số Rayleigh**: Kết hợp lặp nghịch đảo với cập nhật dịch chuyển tại mỗi bước sử dụng tỉ số Rayleigh.
  4. **PP lặp đồng thời**: Tìm nhiều trị riêng cùng lúc bằng cách sử dụng phân rã QR.
  5. **Thuật toán QR**: Thuật toán mạnh nhất để tìm toàn bộ các trị riêng của ma trận.

📊 **Đánh giá kết quả**

Dựa trên thử nghiệm với các ma trận đối xứng ngẫu nhiên, nhóm rút ra các nhận xét:
  - Độ chính xác: Thuật toán QR và Simultaneous Iteration cho kết quả với sai số cực nhỏ (<1e-6).
  - Tốc độ hội tụ: RQI hội tụ nhanh nhất, thường dưới 10 bước lặp. Power Iteration có thể hội tụ chậm nếu các trị riêng có độ lớn xấp xỉ nhau.
  - Ứng dụng thực tế: Báo cáo cũng phân tích vai trò của trị riêng trong thuật toán PageRank của Google, phân tích thành phần chính PCA và nhận dạng khuôn mặt.

💻 **Hướng dẫn sử dụng**

**Yêu cầu hệ thống**
  - Python 3.x
  - Thư viện: numpy, pandas 

**Chạy chương trình**

  1. Sao chép repository này về máy.
  2. Cài đặt thư viện bổ trợ: pip install numpy pandas.
  3. Chạy file mã nguồn để xem kết quả thử nghiệm so sánh với hàm numpy.linalg.eig chuẩn.

📚 **Tài liệu tham khảo**
M. Panju, “Iterative methods for computing eigenvalues and eigenvectors,” The Waterloo Mathematics Review, 2011.
