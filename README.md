\# Nghiên cứu ứng dụng Mô hình Ngôn ngữ Lớn trong Dịch máy dựa trên kỹ thuật suy luận (R1-T1)

&nbsp;

\- \*\*Sinh viên thực hiện:\*\* Võ Ngọc Tiên (MSV: 4651130026 – Lớp Sư phạm Tin học K46)

\- \*\*Học phần:\*\* Nhập môn Học máy (Mã LHP: 261105025901\) – Trường Đại học Quy Nhơn

\- \*\*Giảng viên hướng dẫn:\*\* TS. Lê Quang Hùng

&nbsp;

\#\# 1\. Giới thiệu

Dự án xây dựng hệ thống dịch máy Anh – Việt dựa trên kỹ thuật suy luận chuỗi tư duy tường minh (\`\<think\>...\</think\>\` trước \`\<translation\>...\</translation\>\`) theo kiến trúc \*\*R1-T1\*\*, kết hợp:

\- \*\*Mô hình nền:\*\* \`Qwen/Qwen2.5-3B-Instruct\` lượng tử hóa 4-bit NF4 \+ Double Quantization.

\- \*\*Truy xuất ngữ cảnh:\*\* TF-IDF (3.000 đặc trưng, 1–2 gram) trích xuất Top-2 cặp câu song ngữ tương đồng từ tập huấn luyện.

\- \*\*Chiến lược chống rò rỉ dữ liệu:\*\* Phân chia 80% Train (1.017 mẫu) / 20% Test (251 mẫu) bằng \`GroupShuffleSplit\` theo câu nguồn (\`Overlap \= 0\`).

\- \*\*Triển khai giao diện:\*\* Ứng dụng Web tương tác trực tuyến bằng thư viện \*\*Gradio\*\*.

&nbsp;

\#\# 2\. Kết quả thực nghiệm chính (Tập Kiểm thử độc lập 20% – 251 câu)

\| Cấu hình mô hình \| BLEU (%) \| chrF++ (%) \| METEOR (%) \| Đạt chuẩn (%) \| R1-T1 Reward (%) \|

\| :--- \| :---: \| :---: \| :---: \| :---: \| :---: \|

\| Base LLM gốc (Zero-shot trực tiếp) \| 20,91 \| 39,66 \| 41,50 \| 28,69 \| 31,60 \|

\| SFT Direct (Dịch thẳng không suy luận) \| 30,74 \| 50,22 \| 53,64 \| 49,80 \| 39,98 \|

\| \*\*Mô hình R1-T1 Đề xuất (\`\<think\>\` \+ SFT \+ TF-IDF)\*\* \| \*\*31,46\*\* \| \*\*50,66\*\* \| \*\*53,88\*\* \| \*\*51,39\*\* \| \*\*60,20\*\* \|

&nbsp;

\#\# 3\. Hướng dẫn tái lập thực nghiệm

1\. Tải thư mục \`data/\` lên Google Drive tại đường dẫn https://drive.google.com/drive/folders/1UvJehXTFx-cuvAdAUyCASKuoEahEifNp?usp=sharing
2\. Mở tệp \`notebooks/DichMay\_LLM\_SuyLuan\_R1\_T1.ipynb\` trên \*\*Google Colab\*\* (chọn Runtime \*\*T4 GPU\*\*).

3\. Chạy tuần tự từ \*\*Ô Code 1\*\* đến \*\*Ô Code 5\*\* để tiền xử lý dữ liệu, huấn luyện Cold-Start SFT, đánh giá Ablation Study và khởi chạy giao diện Web Gradio.

\`\`\`\[cite: 67, 81, 82\]
