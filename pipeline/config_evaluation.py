import csv
from pathlib import Path

from pipeline.retrieval_pipeline import RetrievalPipeline


QUESTIONS = [
    "What is HR-204?",
    "What is LEAVE-105?",
    "What is Kavya's leave balance?",
    "When are employee salaries credited?",
    "How can employees request sick leave?"
]


BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_PATH = BASE_DIR / "reports" / "pipeline_quality_comparison.csv"


def evaluate():

    pipeline = RetrievalPipeline()
    comparison_rows = []

    for query in QUESTIONS:

        print("\n" + "=" * 70)
        print("QUESTION:", query)

        # Run without reranker
        pipeline.config["retrieval"]["use_reranker"] = False
        off_result = pipeline.retrieve(query)

        # Run with reranker
        pipeline.config["retrieval"]["use_reranker"] = True
        on_result = pipeline.retrieve(query)

        off_context = "\n".join(
            f"{i}. {r['metadata']['source']}: {r['text']}"
            for i, r in enumerate(off_result["results"], start=1)
        )

        on_context = "\n".join(
            f"{i}. {r['metadata']['source']}: {r['text']}"
            for i, r in enumerate(on_result["results"], start=1)
        )

        print("\nRERANKER OFF - TOP RESULT")
        print(off_result["results"][0]["text"][:250])

        print("\nRERANKER ON - TOP RESULT")
        print(on_result["results"][0]["text"][:250])

        print("\nOFF time: {:.2f} ms".format(
            off_result["total_time_ms"]
        ))

        print("ON time: {:.2f} ms".format(
            on_result["total_time_ms"]
        ))

        comparison_rows.append({
            "question": query,
            "reranker_off_top5": off_context,
            "reranker_on_top5": on_context,
            "quality_off": "",
            "quality_on": ""
        })

    REPORT_PATH.parent.mkdir(exist_ok=True)

    with open(REPORT_PATH, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "question",
                "reranker_off_top5",
                "reranker_on_top5",
                "quality_off",
                "quality_on"
            ]
        )

        writer.writeheader()
        writer.writerows(comparison_rows)

    print("\nComparison report created successfully!")
    print("Report:", REPORT_PATH)


if __name__ == "__main__":
    evaluate()

