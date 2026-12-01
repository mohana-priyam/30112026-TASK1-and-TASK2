from search.hybrid_search import hybrid_search
from search.reranker import rerank_results


QUESTIONS = [
    {
        "question": "What is HR-204?",
        "source": "benchmark_hr_policy.txt",
        "expected_text": "HR-204:"
    },
    {
        "question": "What is LEAVE-105?",
        "source": "benchmark_leave_policy.txt",
        "expected_text": "LEAVE-105:"
    },
    {
        "question": "How many casual leave days are employees eligible for?",
        "source": "leave_policy.pdf",
        "expected_text": "12 casual leave days"
    },
    {
        "question": "What approval is required for working remotely?",
        "source": "benchmark_hr_policy.txt",
        "expected_text": "manager approval"
    },
    {
        "question": "When are employee salaries credited?",
        "source": "salary_policy.pdf",
        "expected_text": "last working day"
    },
    {
        "question": "How often is employee performance reviewed?",
        "source": "hr_policy.pdf",
        "expected_text": "reviewed annually"
    },
    {
        "question": "What is Kavya's leave balance?",
        "source": "leaves.csv",
        "expected_text": "Employee Name: Kavya"
    },
    {
        "question": "Which department does Divya work in?",
        "source": "employees.csv",
        "expected_text": "Name: Divya"
    },
    {
        "question": "What is Arun's leave balance?",
        "source": "leaves.csv",
        "expected_text": "Employee Name: Arun"
    },
    {
        "question": "How can employees request sick leave?",
        "source": "leave_policy.pdf",
        "expected_text": "Employees can request sick leave"
    }
]


def find_correct_rank(results, source, expected_text):

    for result in results:
        if (
            result["metadata"]["source"] == source
            and expected_text.lower() in result["text"].lower()
        ):
            return result["rank"]

    return "Not Retrieved"


def evaluate():

    print("\nCROSS-ENCODER EVALUATION")
    print("=" * 70)

    for number, item in enumerate(QUESTIONS, start=1):

        query = item["question"]

        before_results = hybrid_search(query, k=20)

        before_rank = find_correct_rank(
            before_results,
            item["source"],
            item["expected_text"]
        )

        after_results, latency = rerank_results(
            query,
            before_results,
            top_k=5,
            batch_size=16
        )

        after_rank = find_correct_rank(
            after_results,
            item["source"],
            item["expected_text"]
        )

        print(f"\nQuestion {number}: {query}")
        print("Expected source:", item["source"])
        print("Before reranking:", before_rank)
        print("After reranking:", after_rank)
        print("Reranking latency: {:.2f} ms".format(latency))


if __name__ == "__main__":
    evaluate()
