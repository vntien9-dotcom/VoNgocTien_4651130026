# Nghiên cứu ứng dụng Mô hình Ngôn ngữ Lớn trong Dịch máy dựa trên kỹ thuật suy luận (R1-T1)

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Model](https://img.shields.io/badge/Base%20Model-Qwen2.5--3B--Instruct-purple.svg)
![Method](https://img.shields.io/badge/Technique-QLoRA%204--bit%20%7C%20R1--T1%20Reasoning-green.svg)
![UI](https://img.shields.io/badge/Demo-Gradio%20Web%20App-orange.svg)

> **Báo cáo Tiểu luận Kết thúc Học phần:** Nhập môn Học máy (Mã LHP: `261105025901`)  
> **Đơn vị:** Khoa Sư phạm – Trường Đại học Quy Nhơn  
> **Sinh viên thực hiện:** Võ Ngọc Tiên (MSV: `4651130026` – Lớp Sư phạm Tin học K46)  
> **Giảng viên hướng dẫn:** TS. Lê Quang Hùng

---

## 1. Giới thiệu tổng quan
Dự án xây dựng hệ thống dịch máy Anh – Việt dựa trên kỹ thuật suy luận chuỗi tư duy tường minh (`<think>...</think>` trước khi sinh bản dịch `<translation>...</translation>`) theo kiến trúc **R1-T1**, tối ưu hóa để huấn luyện và suy luận hiệu quả trên phần cứng phổ thông (Google Colab GPU T4 15 GB):

* **Mô hình nền (Backbone):** `Qwen/Qwen2.5-3B-Instruct` lượng tử hóa 4-bit NF4 kết hợp Double Quantization và bộ điều hợp QLoRA ($r = 16, \alpha = 32$).
* **Truy xuất ngữ cảnh (In-Context Retrieval):** Mô hình hóa không gian vector TF-IDF (3.000 đặc trưng, 1–2 gram) trích xuất Top-2 cặp câu song ngữ tương đồng nhất từ tập huấn luyện để làm mẫu tham chiếu.
* **Chiến lược chống rò rỉ dữ liệu (Data Leakage Prevention):** Chuẩn hóa 1.268 cặp câu bộ dữ liệu IWSLT15 (`tst2013`, 1.252 câu nguồn độc nhất) và phân chia 80% Train (1.017 mẫu) / 20% Test (251 mẫu) bằng thuật toán `GroupShuffleSplit` theo câu tiếng Anh (`Overlap = 0`).
* **Triển khai giao diện trực quan:** Đóng gói thành ứng dụng Web tương tác trực tuyến bằng thư viện **Gradio**, hiển thị đồng thời bản dịch suy luận, chuỗi lập luận 3 bước và bản dịch đối chiếu Baseline.

---

## 2. Kết quả thực nghiệm (Ablation Study trên tập Test 20% – 251 câu)

| Cấu hình mô hình | BLEU (%) | chrF++ (%) | METEOR (%) | Tỷ lệ đạt chuẩn (%) | R1-T1 Reward (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base LLM gốc (Zero-shot trực tiếp) | 20,91 | 39,66 | 41,50 | 28,69 | 31,60 |
| SFT Direct (Dịch thẳng không suy luận) | 30,74 | 50,22 | 53,64 | 49,80 | 39,98 |
| **Mô hình R1-T1 Đề xuất (`<think>` + SFT + TF-IDF)** | **31,46** | **50,66** | **53,88** | **51,39** | **60,20** |

**Điểm nhấn định lượng & định tính:**
* **Khắc phục lỗi rò rỉ ngôn ngữ:** Xóa bỏ hoàn toàn hiện tượng lẫn ký tự chữ Hán (ví dụ: `nhân格识`) thường gặp ở mô hình gốc 3B khi dịch sang tiếng Việt.
* **Bứt phá ở câu dài và phức tạp (> 25 từ):** Tỷ lệ bản dịch đạt chuẩn tăng từ **22,0%** (Base LLM) lên **52,5%** (gấp **2,38 lần**), đồng thời cắt giảm **31,84%** tổng số câu cần hậu hiệu đính trên toàn tập kiểm thử.

---

## 3. Dữ liệu thực nghiệm & Trọng số mô hình (Google Drive)
Do dung lượng bộ trọng số mô hình vượt quá giới hạn tải lên trực tiếp của GitHub, toàn bộ bộ dữ liệu gốc (`tst2013`), bộ truy xuất TF-IDF (`tfidf_retriever.pkl`), cơ sở tri thức huấn luyện (`train_knowledge_base.pkl`), trọng số tinh chỉnh (`lora_reasoning_adapter`) và bảng kết quả đánh giá chi tiết được lưu trữ công khai tại Google Drive:

* 📂 **Thư mục dữ liệu & mô hình đầy đủ:** [Truy cập Google Drive (`DichMay_LLM_Dataset`)](https://drive.google.com/drive/folders/1UvJehXTFx-cuvAdAUyCASKuoEahEifNp?usp=sharing)

---

## 4. Cách cài đặt thực nghiệm & Tái lập kết quả

### 4.1. Yêu cầu phần cứng và môi trường
* **Nền tảng thực thi:** Google Colab (hoặc máy cục bộ Linux/Windows có hỗ trợ CUDA).
* **Phần cứng khuyến nghị:** GPU **NVIDIA Tesla T4 (15 GB VRAM)** trở lên (lượng tử hóa QLoRA 4-bit tiêu thụ dưới 6 GB VRAM).
* **Ngôn ngữ lập trình:** Python `3.10+`.

### 4.2. Cài đặt các thư viện phụ thuộc
Mở tệp `notebooks/code.ipynb` trên Google Colab, chọn **Runtime → Change runtime type → T4 GPU**, sau đó cài đặt các thư viện cần thiết (đã tích hợp sẵn ở đầu **Ô Code 3**):


## 📂 Dữ liệu & Tài nguyên thực nghiệm

- **Bộ dữ liệu gốc (Kaggle - IWSLT15 English-Vietnamese, 1.268 mẫu hợp lệ):**  
  Tải trực tiếp hai tệp `tst2013.en.txt` và `tst2013.vi.txt` tại:  
  👉 https://www.kaggle.com/datasets/tuannguyenvananh/iwslt15-englishvietnamese

- **Kho dữ liệu đã làm sạch (80% Train: 1.017 mẫu / 20% Test: 251 mẫu) & Trọng số mô hình (`DichMay_LLM_Dataset`):**  
  Bao gồm bộ truy xuất `tfidf_retriever.pkl`, kho tri thức `train_knowledge_base.pkl` và bộ điều hợp `lora_reasoning_adapter` trên Google Drive.
```[cite: 19, 27, 42, 52]
```bash
pip install -q transformers accelerate peft bitsandbytes datasets sacrebleu nltk gradio openpyxl scikit-learn pandas numpy matplotlib seaborn joblib 
```[cite: 19, 27, 42, 52]
