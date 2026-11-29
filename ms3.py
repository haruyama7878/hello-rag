"""
Tuần 3: Công cụ tìm kiếm đầu tiên, Thước đo & So sánh 3 mô hình Embedding (Ollama)
===================================================================================
Kế thừa 8 kỹ năng Toán lớp 2 từ Tuần 2 và đánh giá 3 mô hình embedding cục bộ:
  1. nomic-embed-text
  2. mxbai-embed-large
  3. bge-m3

Thước đo đánh giá (Evaluation Metrics):
  - Top-1 Accuracy (P@1)
  - Recall@3 (Hit@3)
  - MRR (Mean Reciprocal Rank)
  - Avg Margin (độ chênh lệch Cosine giữa hạng #1 và #2)
  - Latency trung bình (ms / truy vấn)

Chạy bằng 1 lệnh:
  pip install ollama && python3 week3_benchmark_ollama.py
"""

import json
import math
from pathlib import Path
import sys
import time
import ollama

EMBEDDING_MODELS = [
    "nomic-embed-text",
    "mxbai-embed-large",
    "bge-m3",
]

# ---------------------------------------------------------------------------
# 1. Corpus Tuần 2: 8 kỹ năng Toán lớp 2 (GDPT 2018)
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
# 2. Bộ dữ liệu đánh giá Tuần 3: 16 truy vấn (2 câu / kỹ năng)
# ---------------------------------------------------------------------------
EVAL_QUERIES = [
    {
        "id": "Q01",
        "query": "Phép cộng có nhớ trong phạm vi 100 khi hàng đơn vị từ 10 trở lên làm sao?",
        "expected": "G2-S01",
        "category": "chuẩn",
    },
    {
        "id": "Q02",
        "query": "phep cong co nho hang don vi tu 10 tro len nho 1 sang hang chuc",
        "expected": "G2-S01",
        "category": "không dấu",
    },
    {
        "id": "Q03",
        "query": "Phép trừ có nhớ trong phạm vi 100 khi hàng đơn vị bé hơn số trừ thì làm thế nào?",
        "expected": "G2-S02",
        "category": "chuẩn",
    },
    {
        "id": "Q04",
        "query": "Em trừ 52 cho 18 thấy 2 bé hơn 8 thì phải mượn 1 chục rồi trả 1 thế nào ạ?",
        "expected": "G2-S02",
        "category": "tự nhiên",
    },
    {
        "id": "Q05",
        "query": "Làm sao để tìm số hạng chưa biết trong một tổng?",
        "expected": "G2-S03",
        "category": "chuẩn",
    },
    {
        "id": "Q06",
        "query": "tim so hang chua biet va so bi tru nhu the nao",
        "expected": "G2-S03",
        "category": "không dấu",
    },
    {
        "id": "Q07",
        "query": "Bảng nhân 2 và bảng nhân 5 liên quan gì đến tổng các số hạng bằng nhau?",
        "expected": "G2-S04",
        "category": "chuẩn",
    },
    {
        "id": "Q08",
        "query": "cach viet gon tong cac so hang bang nhau bang phep nhan 2 va 5",
        "expected": "G2-S04",
        "category": "không dấu",
    },
    {
        "id": "Q09",
        "query": "Bảng chia 2 và bảng chia 5 có phải là phép tính ngược của phép nhân không?",
        "expected": "G2-S05",
        "category": "chuẩn",
    },
    {
        "id": "Q10",
        "query": "Chia đều số lượng thành 2 phần hoặc 5 phần bằng nhau dùng phép tính gì?",
        "expected": "G2-S05",
        "category": "tự nhiên",
    },
    {
        "id": "Q11",
        "query": "Giải toán có lời văn dạng nhiều hơn hoặc ít hơn trình bày mấy phần?",
        "expected": "G2-S06",
        "category": "chuẩn",
    },
    {
        "id": "Q12",
        "query": "bai toan co loi van nhieu hon dung phep cong it hon dung phep tru",
        "expected": "G2-S06",
        "category": "không dấu",
    },
    {
        "id": "Q13",
        "query": "Hình chữ nhật và hình vuông có đặc điểm gì về 4 góc vuông và các cạnh?",
        "expected": "G2-S07",
        "category": "chuẩn",
    },
    {
        "id": "Q14",
        "query": "hinh tu giac co 4 goc vuong 2 canh dai bang nhau la hinh gi",
        "expected": "G2-S07",
        "category": "không dấu",
    },
    {
        "id": "Q15",
        "query": "Quy đổi 1 dm bằng bao nhiêu cm và 1 m bằng bao nhiêu cm?",
        "expected": "G2-S08",
        "category": "tự nhiên",
    },
    {
        "id": "Q16",
        "query": "xem dong ho khi kim phut chi so 6 la gio ruoi va doi don vi dm cm",
        "expected": "G2-S08",
        "category": "không dấu",
    },
]


def ensure_model(model_name: str) -> None:
    """Kiểm tra và tự động tải mô hình embedding từ Ollama nếu chưa có."""
    try:
        local_models = [m.model for m in ollama.list().models]
    except Exception as exc:
        print(f"Không thể kết nối tới Ollama ({exc}). Hãy chạy 'ollama serve' trước.")
        sys.exit(1)

    has_model = any(
        m == model_name or m.startswith(f"{model_name}:")
        for m in local_models
    )
    if not has_model:
        print(f"Đang tải mô hình embedding '{model_name}'...")
        for progress in ollama.pull(model_name, stream=True):
            status = getattr(progress, "status", "")
            total = getattr(progress, "total", None)
            completed = getattr(progress, "completed", None)
            if total and completed:
                pct = (completed / total) * 100
                print(f"\r  [{model_name}] {status}: {pct:.1f}%", end="", flush=True)
        print(f"\n[OK] Đã tải xong '{model_name}'.")
    else:
        print(f"[OK] Mô hình '{model_name}' đã sẵn sàng.")


def cosine_similarity(v1: list[float], v2: list[float]) -> float:
    """Tính độ tương đồng Cosine giữa hai vector."""
    dot = sum(a * b for a, b in zip(v1, v2))
    mag1 = math.sqrt(sum(a * a for a in v1))
    mag2 = math.sqrt(sum(b * b for b in v2))
    return dot / (mag1 * mag2) if (mag1 and mag2) else 0.0


class VectorSearchEngine:
    """Công cụ tìm kiếm vector đầu tiên cho bộ 8 kỹ năng Toán lớp 2."""

    def __init__(self, model_name: str, skills: list[dict]) -> None:
        self.model_name = model_name
        self.skills = skills
        self.doc_vectors: list[list[float]] = []
        self.dimensions: int = 0

    def index(self) -> float:
        """Nhúng toàn bộ 8 kỹ năng vào bộ nhớ và trả về thời gian index (ms)."""
        start = time.perf_counter()
        self.doc_vectors = []
        for skill in self.skills:
            text = f"{skill['title']}. {skill['rule']}"
            emb = ollama.embeddings(model=self.model_name, prompt=text)["embedding"]
            self.doc_vectors.append(emb)
        self.dimensions = len(self.doc_vectors[0]) if self.doc_vectors else 0
        return (time.perf_counter() - start) * 1000.0

    def search(self, query: str, top_k: int = 3) -> tuple[list[tuple[dict, float]], float]:
        """Tìm top_k kỹ năng gần nhất với câu hỏi và đo thời gian truy vấn (ms)."""
        start = time.perf_counter()
        q_emb = ollama.embeddings(model=self.model_name, prompt=query)["embedding"]
        scored = [
            (skill, cosine_similarity(q_emb, doc_vec))
            for skill, doc_vec in zip(self.skills, self.doc_vectors)
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return scored[:top_k], elapsed_ms


def evaluate_model(model_name: str) -> dict:
    """Chạy toàn bộ 16 câu kiểm thử và tính các thước đo chuẩn IR."""
    engine = VectorSearchEngine(model_name, GRADE2_SKILLS)
    index_ms = engine.index()

    passed_top1 = 0
    passed_top3 = 0
    sum_rr = 0.0
    sum_margin = 0.0
    total_query_ms = 0.0
    details: list[dict] = []

    for item in EVAL_QUERIES:
        ranked, elapsed_ms = engine.search(item["query"], top_k=len(GRADE2_SKILLS))
        total_query_ms += elapsed_ms

        codes = [skill["code"] for skill, _ in ranked]
        expected_rank = codes.index(item["expected"]) + 1
        top1_code, top1_score = ranked[0][0]["code"], ranked[0][1]
        top2_score = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = max(0.0, top1_score - top2_score)

        is_top1 = top1_code == item["expected"]
        is_top3 = expected_rank <= 3
        rr = 1.0 / expected_rank

        if is_top1:
            passed_top1 += 1
        if is_top3:
            passed_top3 += 1
        sum_rr += rr
        sum_margin += margin

        details.append({
            "id": item["id"],
            "category": item["category"],
            "expected": item["expected"],
            "predicted": top1_code,
            "expected_rank": expected_rank,
            "top1_score": round(top1_score, 4),
            "margin": round(margin, 4),
            "passed_top1": is_top1,
            "latency_ms": round(elapsed_ms, 2),
        })

    n = len(EVAL_QUERIES)
    return {
        "model": model_name,
        "dimensions": engine.dimensions,
        "index_ms": round(index_ms, 2),
        "total_queries": n,
        "passed_top1": passed_top1,
        "top1_accuracy": round(passed_top1 / n, 4),
        "recall_at_3": round(passed_top3 / n, 4),
        "mrr": round(sum_rr / n, 4),
        "avg_margin": round(sum_margin / n, 4),
        "avg_latency_ms": round(total_query_ms / n, 2),
        "details": details,
    }


def render_markdown_table(results: list[dict]) -> str:
    """Xuất bảng so sánh Markdown cho báo cáo Tuần 3."""
    lines = [
        "| Mô hình Embedding | Chiều (Dims) | Top-1 Accuracy | Recall@3 | MRR | Avg Margin | Latency TB (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        top1_str = f"{r['top1_accuracy'] * 100:.1f}% ({r['passed_top1']}/{r['total_queries']})"
        lines.append(
            f"| **{r['model']}** | {r['dimensions']} | {top1_str} | "
            f"{r['recall_at_3'] * 100:.1f}% | {r['mrr']:.3f} | "
            f"{r['avg_margin']:.3f} | {r['avg_latency_ms']:.2f} ms |"
        )
    return "\n".join(lines)


def main() -> None:
    print("=== TUẦN 3: BENCHMARK 3 MÔ HÌNH EMBEDDING (OLLAMA) ===")
    for model_name in EMBEDDING_MODELS:
        ensure_model(model_name)
    print("-" * 70)

    results: list[dict] = []
    for model_name in EMBEDDING_MODELS:
        print(f"Đang chấm điểm mô hình: {model_name} ...")
        results.append(evaluate_model(model_name))

    results_sorted = sorted(
        results,
        key=lambda r: (r["mrr"], r["top1_accuracy"], r["avg_margin"]),
        reverse=True,
    )
    winner = results_sorted[0]
    table_md = render_markdown_table(results)

    print("\n=== BẢNG SO SÁNH 3 MÔ HÌNH EMBEDDING ===")
    print(table_md)
    print(
        f"\nMô hình dẫn đầu: {winner['model']} "
        f"(Top-1: {winner['top1_accuracy'] * 100:.1f}%, MRR: {winner['mrr']:.3f}, "
        f"Latency: {winner['avg_latency_ms']:.2f} ms)"
    )

    Path("week3_benchmark_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    Path("WEEK3_REPORT.md").write_text(
        "# Báo Cáo Tuần 3 — Bảng So Sánh 3 Mô Hình Embedding\n\n"
        f"{table_md}\n\n"
        f"**Mô hình khuyến nghị:** `{winner['model']}`\n",
        encoding="utf-8",
    )
    print("Đã lưu kết quả vào week3_benchmark_results.json và WEEK3_REPORT.md.")


if __name__ == "__main__":
    main()
