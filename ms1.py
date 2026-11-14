import ollama
import math
import sys

# Các model sử dụng
EMBED_MODEL = 'nomic-embed-text'
LLM_MODEL = 'qwen2.5'  # hoặc 'qwen2.5:1.5b'

def ensure_model(model_name):
    """Kiểm tra và tự động tải model từ Ollama nếu chưa có trên máy."""
    try:
        response = ollama.list()
        local_models = [m.model for m in response.models]
    except Exception as e:
        print(f"⚠️ Không thể kết nối tới Ollama ({e}).")
        print("Vui lòng khởi động Ollama trước khi chạy chương trình.")
        sys.exit(1)

    # Kiểm tra model đã có chưa (khớp chính xác hoặc có tag dạng model:tag)
    if not any(m == model_name or m.startswith(f"{model_name}:") for m in local_models):
        print(f"📥 Chưa tìm thấy model '{model_name}'. Đang tự động tải về...")
        try:
            for progress in ollama.pull(model_name, stream=True):
                status = getattr(progress, 'status', '')
                total = getattr(progress, 'total', None)
                completed = getattr(progress, 'completed', None)
                if total and completed:
                    percent = (completed / total) * 100
                    print(f"\r  [{model_name}] {status}: {percent:.1f}%", end="", flush=True)
                elif status:
                    print(f"\r  [{model_name}] {status}...", end="", flush=True)
            print(f"\n✅ Đã tải xong model: '{model_name}'\n")
        except Exception as e:
            print(f"\n❌ Lỗi khi tải model '{model_name}': {e}")
            sys.exit(1)
    else:
        print(f"✓ Model '{model_name}' đã sẵn sàng.")

# Tự động kiểm tra và tải model nếu thiếu
print("Kiểm tra các model Ollama...")
ensure_model(EMBED_MODEL)
ensure_model(LLM_MODEL)
print("-" * 50)

# 1. Khai báo 3 câu kiến thức (Knowledge Base)
documents = [
    "sinh đề toán cho lớp 2",
    "Phép cộng có nhớ trong phạm vi 100: khi cộng hàng đơn vị có kết quả từ 10 trở lên, ta nhớ 1 sang hàng chục.",
    "Hình chữ nhật là hình tứ giác có 4 góc vuông, 2 cạnh dài bằng nhau và 2 cạnh ngắn bằng nhau.",
    "Để tìm số hạng chưa biết trong một tổng, ta lấy tổng trừ đi số hạng đã biết."
]

# Hàm tính toán độ tương đồng (Cosine Similarity) giữa 2 vector
def cosine_similarity(v1, v2):
    dot_product = sum(a * b for a, b in zip(v1, v2))
    magnitude = math.sqrt(sum(a * a for a in v1)) * math.sqrt(sum(b * b for b in v2))
    return dot_product / magnitude if magnitude else 0

# 2. Nhúng (Embed) kiến thức thành vector
doc_embeddings = [
    ollama.embeddings(model=EMBED_MODEL, prompt=doc)['embedding'] 
    for doc in documents
]

# 3. Đặt câu hỏi và chuyển câu hỏi thành vector
question = "Làm sao để tìm số hạng chưa biết?"
q_embedding = ollama.embeddings(model=EMBED_MODEL, prompt=question)['embedding']

# 4. Truy xuất (Retrieval): Tìm câu liên quan nhất
similarities = [cosine_similarity(q_embedding, doc_emb) for doc_emb in doc_embeddings]
best_idx = similarities.index(max(similarities))
best_context = documents[best_idx]

print(f"🔍 KIẾN THỨC TÌM ĐƯỢC:\n{best_context}\n")

# 5. Sinh văn bản (Generation): Dùng LLM trả lời
prompt = f"Chỉ dựa vào thông tin sau: '{best_context}'. Hãy trả lời: '{question}'"
print(f"🤖 {LLM_MODEL.upper()} ĐANG TRẢ LỜI...")

response = ollama.generate(model=LLM_MODEL, prompt=prompt)
print(response['response'])
