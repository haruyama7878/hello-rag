import ollama
import math

# 1. Khai báo 3 câu kiến thức (Knowledge Base)
documents = [
    "sinh đề toán cho lớp 2"
    "Phép cộng có nhớ trong phạm vi 100: khi cộng hàng đơn vị có kết quả từ 10 trở lên, ta nhớ 1 sang hàng chục.",
    "Hình chữ nhật là hình tứ giác có 4 góc vuông, 2 cạnh dài bằng nhau và 2 cạnh ngắn bằng nhau.",
    "Để tìm số hạng chưa biết trong một tổng, ta lấy tổng trừ đi số hạng đã biết."
]

# Hàm tính toán độ tương đồng (Cosine Similarity) giữa 2 vector
def cosine_similarity(v1, v2):
    dot_product = sum(a * b for a, b in zip(v1, v2))
    magnitude = math.sqrt(sum(a * a for a in v1)) * math.sqrt(sum(b * b for b in v2))
    return dot_product / magnitude if magnitude else 0

# 2. Nhúng (Embed) kiến thức thành vector (Yêu cầu: ollama pull nomic-embed-text)
doc_embeddings = [
    ollama.embeddings(model='nomic-embed-text', prompt=doc)['embedding'] 
    for doc in documents
]

# 3. Đặt câu hỏi và chuyển câu hỏi thành vector
question = "Làm sao để tìm số hạng chưa biết?"
q_embedding = ollama.embeddings(model='nomic-embed-text', prompt=question)['embedding']

# 4. Truy xuất (Retrieval): Tìm câu liên quan nhất
similarities = [cosine_similarity(q_embedding, doc_emb) for doc_emb in doc_embeddings]
best_idx = similarities.index(max(similarities))
best_context = documents[best_idx]

print(f"🔍 KIẾN THỨC TÌM ĐƯỢC:\n{best_context}\n")

# 5. Sinh văn bản (Generation): Dùng Qwen 2.5 trả lời
prompt = f"Chỉ dựa vào thông tin sau: '{best_context}'. Hãy trả lời: '{question}'"
print("🤖 QWEN 2.5 ĐANG TRẢ LỜI...")

response = ollama.generate(model='qwen2.5', prompt=prompt)
print(response['response'])