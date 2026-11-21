"""
Hello RAG — Toán Lớp 2 (Ollama Local RAG)
=========================================
Chạy cục bộ với Ollama:
  - Embedding model: nomic-embed-text
  - LLM model:       qwen2.5

Cài đặt & chạy nhanh:
  pip install ollama
  python3 hello_rag_ollama.py
"""

import math
import sys
import ollama

EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "qwen2.5"  

# ---------------------------------------------------------------------------
# 1. Knowledge Base: 8 kỹ năng Toán lớp 2 (Chương trình GDPT 2018)
# ---------------------------------------------------------------------------
GRADE2_SKILLS = [
    {
        "code": "G2-S01",
        "title": "Phép cộng có nhớ trong phạm vi 100",
        "domain": "Số học",
        "difficulty": "Cơ bản",
        "rule": "Phép cộng có nhớ trong phạm vi 100: khi cộng hàng đơn vị có kết quả từ 10 trở lên, ta viết chữ số hàng đơn vị và nhớ 1 sang hàng chục.",
        "common_mistakes": [
            "Quên cộng thêm 1 đã nhớ vào cột hàng chục.",
            "Viết cả hai chữ số của tổng hàng đơn vị xuống hàng kết quả (ví dụ 28 + 15 ra 313).",
        ],
        "sample_question": "Phép cộng có nhớ trong phạm vi 100 khi hàng đơn vị từ 10 trở lên làm thế nào?",
    },
    {
        "code": "G2-S02",
        "title": "Phép trừ có nhớ trong phạm vi 100",
        "domain": "Số học",
        "difficulty": "Cơ bản",
        "rule": "Phép trừ có nhớ trong phạm vi 100: khi chữ số hàng đơn vị của số bị trừ bé hơn số trừ, ta mượn 1 chục (10 đơn vị) để trừ rồi nhớ trả 1 vào hàng chục.",
        "common_mistakes": [
            "Lấy chữ số lớn trừ chữ số bé ở cột đơn vị (ví dụ 52 - 18 lại tính 8 - 2 = 6).",
            "Đã mượn 1 chục nhưng quên trừ đi 1 ở cột hàng chục.",
        ],
        "sample_question": "Khi trừ có nhớ trong phạm vi 100 mà hàng đơn vị không đủ trừ thì làm sao?",
    },
    {
        "code": "G2-S03",
        "title": "Tìm thành phần chưa biết trong phép cộng, trừ",
        "domain": "Đại số",
        "difficulty": "Trung bình",
        "rule": "Để tìm số hạng chưa biết trong một tổng, ta lấy tổng trừ đi số hạng đã biết. Để tìm số bị trừ, ta lấy hiệu cộng với số trừ.",
        "common_mistakes": [
            "Nhầm lẫn dùng phép cộng khi tìm số hạng chưa biết (x + 17 = 42 lại tính 42 + 17).",
            "Không thử lại kết quả bằng cách thay số vừa tìm vào phép tính ban đầu.",
        ],
        "sample_question": "Làm sao để tìm số hạng chưa biết trong một tổng?",
    },
    {
        "code": "G2-S04",
        "title": "Bảng nhân 2 và bảng nhân 5",
        "domain": "Nhân chia",
        "difficulty": "Cơ bản",
        "rule": "Bảng nhân 2 và bảng nhân 5: phép nhân là cách viết gọn của tổng các số hạng bằng nhau; mỗi kết quả liền sau trong bảng nhân 2 tăng thêm 2 và trong bảng nhân 5 tăng thêm 5.",
        "common_mistakes": [
            "Nhầm phép nhân thành phép cộng hai thừa số (ví dụ 2 × 5 lại tính 2 + 5 = 7).",
            "Nhầm thứ tự tích ở các phép nhân lớn như 5 × 7 và 5 × 8.",
        ],
        "sample_question": "Phép nhân liên quan gì đến tổng các số hạng bằng nhau trong bảng nhân 2 và 5?",
    },
    {
        "code": "G2-S05",
        "title": "Bảng chia 2 và bảng chia 5",
        "domain": "Nhân chia",
        "difficulty": "Trung bình",
        "rule": "Bảng chia 2 và bảng chia 5: phép chia là phép tính ngược của phép nhân, dùng để chia đều một số lượng thành 2 phần hoặc 5 phần bằng nhau.",
        "common_mistakes": [
            "Chưa liên kết được phép chia với phép nhân tương ứng (ví dụ 35 : 5 nhờ 5 × 7 = 35).",
            "Nhầm đơn vị đáp số giữa số phần và số đồ vật trong mỗi phần.",
        ],
        "sample_question": "Làm sao tính nhanh phép chia trong bảng chia 2 và bảng chia 5?",
    },
    {
        "code": "G2-S06",
        "title": "Giải toán có lời văn (Nhiều hơn / Ít hơn)",
        "domain": "Giải toán",
        "difficulty": "Nâng cao",
        "rule": "Giải toán có lời văn dạng nhiều hơn hoặc ít hơn: đọc kỹ đề để xác định số đã biết, dạng \"nhiều hơn\" thường dùng phép cộng, dạng \"ít hơn\" thường dùng phép trừ, trình bày đủ câu lời giải, phép tính và đáp số.",
        "common_mistakes": [
            "Thấy chữ \"nhiều hơn\" lập tức cộng mà không kiểm tra xem đang hỏi đối tượng lớn hơn hay bé hơn.",
            "Quên viết đơn vị trong ngoặc đơn sau phép tính hoặc thiếu dòng Đáp số.",
        ],
        "sample_question": "Cách giải bài toán có lời văn dạng nhiều hơn và ít hơn lớp 2 là gì?",
    },
    {
        "code": "G2-S07",
        "title": "Nhận biết hình chữ nhật, hình vuông và tứ giác",
        "domain": "Hình học",
        "difficulty": "Cơ bản",
        "rule": "Hình chữ nhật là hình tứ giác có 4 góc vuông, 2 cạnh dài bằng nhau và 2 cạnh ngắn bằng nhau. Hình vuông là hình tứ giác có 4 góc vuông và 4 cạnh bằng nhau.",
        "common_mistakes": [
            "Gọi nhầm hình vuông đặt xoay chéo 45 độ là hình thoi không có góc vuông.",
            "Đếm thiếu hình ghép khi bài yêu cầu đếm tổng số hình tứ giác trong một hình lớn.",
        ],
        "sample_question": "Hình chữ nhật và hình vuông có đặc điểm gì về góc vuông và cạnh?",
    },
    {
        "code": "G2-S08",
        "title": "Đo độ dài (cm, dm, m) và xem đồng hồ, lịch",
        "domain": "Đo lường",
        "difficulty": "Trung bình",
        "rule": "Đo độ dài và thời gian lớp 2: quy đổi 1 dm = 10 cm, 1 m = 10 dm = 100 cm; xem đồng hồ khi kim phút chỉ số 12 là giờ đúng, chỉ số 6 là giờ rưỡi (30 phút).",
        "common_mistakes": [
            "Cộng trực tiếp hai đại lượng khác đơn vị mà chưa đổi về cùng đơn vị (ví dụ 2 dm + 5 cm = 7 cm).",
            "Nhầm giữa kim ngắn (chỉ giờ) và kim dài (chỉ phút) khi đọc giờ rưỡi.",
        ],
        "sample_question": "Quy đổi đơn vị độ dài cm, dm, m và cách xem đồng hồ giờ rưỡi lớp 2 như thế nào?",
    },
]

# ---------------------------------------------------------------------------
# 2. Hồ sơ 3 nhân vật học sinh lớp 2 (Personas)
# ---------------------------------------------------------------------------
STUDENT_PERSONAS = [
    {
        "id": "student-minh-an",
        "name": "Minh An",
        "age": 7,
        "grade": "Lớp 2A",
        "tier": "Củng cố nền tảng",
        "coaching_style": "Giải thích thật chậm theo từng bước nhỏ (hàng đơn vị trước, hàng chục sau), dùng câu ngắn dễ hiểu và khích lệ sau mỗi bước đúng.",
        "sample_question": "Phép trừ có nhớ trong phạm vi 100 khi hàng đơn vị không đủ trừ thì em làm thế nào?",
        "mastery": {
            "G2-S01": 45,
            "G2-S02": 35,
            "G2-S03": 50,
            "G2-S04": 75,
            "G2-S05": 55,
            "G2-S06": 40,
            "G2-S07": 85,
            "G2-S08": 60,
        },
    },
    {
        "id": "student-gia-bao",
        "name": "Gia Bảo",
        "age": 8,
        "grade": "Lớp 2B",
        "tier": "Thực hành ổn định",
        "coaching_style": "Trình bày súc tích thành công thức ngắn gọn, luôn nhắc thêm 1 bước tự kiểm tra ngược lại kết quả trước khi chốt đáp án.",
        "sample_question": "Làm sao để tìm số hạng chưa biết trong một tổng?",
        "mastery": {
            "G2-S01": 85,
            "G2-S02": 76,
            "G2-S03": 58,
            "G2-S04": 90,
            "G2-S05": 62,
            "G2-S06": 70,
            "G2-S07": 88,
            "G2-S08": 55,
        },
    },
    {
        "id": "student-thao-nhi",
        "name": "Thảo Nhi",
        "age": 8,
        "grade": "Lớp 2C",
        "tier": "Khá giỏi / Mở rộng",
        "coaching_style": "Gợi mở ngắn gọn để học sinh tự suy luận quy tắc, đặt thêm 1 câu hỏi mở rộng hoặc yêu cầu học sinh tự đặt một đề toán tương tự.",
        "sample_question": "Hình chữ nhật và hình vuông có đặc điểm gì về góc vuông và cạnh?",
        "mastery": {
            "G2-S01": 95,
            "G2-S02": 92,
            "G2-S03": 90,
            "G2-S04": 96,
            "G2-S05": 90,
            "G2-S06": 78,
            "G2-S07": 84,
            "G2-S08": 80,
        },
    },
]


def ensure_model(model_name: str) -> None:
    """Kiểm tra và tự động tải model từ Ollama nếu chưa có trên máy."""
    try:
        response = ollama.list()
        local_models = [m.model for m in response.models]
    except Exception as exc:
        print(f"Không thể kết nối tới Ollama ({exc}).")
        print("Vui lòng khởi động Ollama (ollama serve) trước khi chạy.")
        sys.exit(1)

    has_model = any(
        m == model_name or m.startswith(f"{model_name}:")
        for m in local_models
    )
    if not has_model:
        print(f"Chưa có model '{model_name}'. Đang tự động tải về...")
        try:
            for progress in ollama.pull(model_name, stream=True):
                status = getattr(progress, "status", "")
                total = getattr(progress, "total", None)
                completed = getattr(progress, "completed", None)
                if total and completed:
                    percent = (completed / total) * 100
                    print(f"\r  [{model_name}] {status}: {percent:.1f}%", end="", flush=True)
                elif status:
                    print(f"\r  [{model_name}] {status}...", end="", flush=True)
            print(f"\nĐã tải xong model '{model_name}'.\n")
        except Exception as exc:
            print(f"\nLỗi khi tải model '{model_name}': {exc}")
            sys.exit(1)
    else:
        print(f"[OK] Model '{model_name}' đã sẵn sàng.")


def cosine_similarity(v1: list[float], v2: list[float]) -> float:
    """Tính độ tương đồng Cosine giữa 2 vector nhúng."""
    dot_product = sum(a * b for a, b in zip(v1, v2))
    mag1 = math.sqrt(sum(a * a for a in v1))
    mag2 = math.sqrt(sum(b * b for b in v2))
    return dot_product / (mag1 * mag2) if (mag1 and mag2) else 0.0


def embed_knowledge_base() -> list[list[float]]:
    """Chuyển toàn bộ 8 quy tắc kỹ năng Toán lớp 2 thành vector."""
    vectors: list[list[float]] = []
    for skill in GRADE2_SKILLS:
        text = f"{skill['title']}. {skill['rule']}"
        res = ollama.embeddings(model=EMBED_MODEL, prompt=text)
        vectors.append(res["embedding"])
    return vectors


def build_grounded_prompt(skill: dict, question: str, student: dict | None = None) -> str:
    """Tạo prompt ràng buộc tri thức + cá nhân hóa theo nhân vật học sinh."""
    if not student:
        return f"Chỉ dựa vào thông tin sau: '{skill['rule']}'. Hãy trả lời: '{question}'"

    return (
        f"Hồ sơ học sinh: {student['name']} ({student['age']} tuổi, {student['grade']} - {student['tier']}).\n"
        f"Phong cách hướng dẫn: {student['coaching_style']}\n"
        f"Chỉ dựa vào thông tin sau: '{skill['rule']}'. "
        f"Hãy trả lời câu hỏi cho {student['name']}: '{question}'"
    )


def retrieve_top_skills(
    question: str,
    doc_embeddings: list[list[float]],
    top_k: int = 3,
) -> list[tuple[dict, float]]:
    """Nhúng câu hỏi và xếp hạng top_k kỹ năng liên quan nhất bằng Cosine Similarity."""
    q_embedding = ollama.embeddings(model=EMBED_MODEL, prompt=question)["embedding"]
    scored = [
        (skill, cosine_similarity(q_embedding, doc_emb))
        for skill, doc_emb in zip(GRADE2_SKILLS, doc_embeddings)
    ]
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_k]


def choose_student() -> dict | None:
    """Cho phép chọn 1 trong 3 nhân vật học sinh hoặc chế độ chung."""
    print("\nChọn nhân vật học sinh:")
    print("  0. Mặc định (Không cá nhân hóa)")
    for idx, student in enumerate(STUDENT_PERSONAS, start=1):
        print(f"  {idx}. {student['name']} ({student['grade']} - {student['tier']})")

    raw = input("Nhập số [0-3, Enter = 1 (Minh An)]: ").strip()
    if raw == "":
        return STUDENT_PERSONAS[0]
    if raw == "0":
        return None
    if raw.isdigit() and 1 <= int(raw) <= len(STUDENT_PERSONAS):
        return STUDENT_PERSONAS[int(raw) - 1]
    print("Lựa chọn không hợp lệ, dùng mặc định Minh An.")
    return STUDENT_PERSONAS[0]


def main() -> None:
    print("Kiểm tra các model Ollama...")
    ensure_model(EMBED_MODEL)
    ensure_model(LLM_MODEL)
    print("-" * 60)

    print("Đang nhúng 8 kỹ năng Toán lớp 2 vào không gian vector...")
    doc_embeddings = embed_knowledge_base()
    print(f"Hoàn tất nhúng {len(doc_embeddings)} kỹ năng.\n")

    student = choose_student()
    default_q = (
        student["sample_question"]
        if student
        else GRADE2_SKILLS[2]["sample_question"]
    )
    question = input(f"\nNhập câu hỏi Toán lớp 2 (Enter = '{default_q}'): ").strip()
    if not question:
        question = default_q

    top_matches = retrieve_top_skills(question, doc_embeddings, top_k=3)
    best_skill, best_score = top_matches[0]

    print("\n=== TOP 3 KỸ NĂNG TRUY XUẤT (COSINE SIMILARITY) ===")
    for rank, (skill, score) in enumerate(top_matches, start=1):
        print(f"  #{rank} [{skill['code']}] {skill['title']} -> {score:.4f} ({score * 100:.1f}%)")

    print(f"\n=== KIẾN THỨC CHÍNH ĐƯỢC CHỌN ({best_skill['code']}) ===")
    print(best_skill["rule"])

    prompt = build_grounded_prompt(best_skill, question, student)
    print(f"\n=== PROMPT GỬI TỚI {LLM_MODEL.upper()} ===")
    print(prompt)

    print(f"\n=== {LLM_MODEL.upper()} ĐANG TRẢ LỜI ===")
    response = ollama.generate(model=LLM_MODEL, prompt=prompt)
    print(response["response"])


if __name__ == "__main__":
    main()
