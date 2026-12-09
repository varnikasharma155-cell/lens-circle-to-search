from main import judge_answers, numbers_contradict
from rapidfuzz import fuzz

from main import SIMILARITY_THRESHOLD


def test_similarity_and_judge(label, question, grounded_answer, groq_answer):
    
    print(f"\n{'='*60}")
    print(f"TEST CASE: {label}")
    print(f"{'='*60}")
    print(f"Question: {question}")
    print(f"Grounded answer: {grounded_answer}")
    print(f"Groq answer: {groq_answer}")
    
    similarity_score = fuzz.token_sort_ratio(grounded_answer, groq_answer)
    print(f"Similarity score: {similarity_score}")
    
    if similarity_score >= SIMILARITY_THRESHOLD:
        if numbers_contradict(grounded_answer, groq_answer):
            print("Result: High similarity but numbers contradict — trusting grounded answer.")
            final, source_tag = grounded_answer, "llm_grounded_conflict"
        else:
            print("Result: Answers agree, returning grounded answer.")
            final, source_tag = grounded_answer, "llm_grounded"
    else:
        print("Result: Answers disagree, invoking LLM-as-judge...")
        final, source_tag = judge_answers(question, grounded_answer, groq_answer)
    
    print(f"\nFinal answer chosen: {final}")
    print(f"Source tag: {source_tag}")


if __name__ == "__main__":
    
    test_similarity_and_judge(
        label="Similar wording, same fact",
        question="What is Newton's third law?",
        grounded_answer="Newton's third law states that every action has an equal and opposite reaction.",
        groq_answer="For every action, there is an equal and opposite reaction, as per Newton's third law."
    )
    
    test_similarity_and_judge(
        label="Contradicting facts (high text similarity, different number)",
        question="What is the boiling point of water at sea level in Celsius?",
        grounded_answer="The boiling point of water at sea level is 100 degrees Celsius.",
        groq_answer="The boiling point of water at sea level is 90 degrees Celsius."
    )
    
    test_similarity_and_judge(
        label="Completely different answers",
        question="What is the capital of France?",
        grounded_answer="The capital of France is Paris.",
        groq_answer="Photosynthesis is the process by which plants convert sunlight into energy."
    )