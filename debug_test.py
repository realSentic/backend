from validator import validate_questions, MIN_RELEVANCE_SCORE
source_text = "The quick brown fox jumps over the lazy dog."
empty_qs = [
    {
        "type": "multiple_choice",
        "topic": "Test",
        "prompt": "What is the capital of France?",
        "choices": ["Paris", "London", "Berlin", "Rome"],
        "answer": "Paris",
        "explanation": "France's capital.",
        "source_quote": "",
        "source_excerpt": "",
    }
]
valid, rejected = validate_questions(empty_qs, source_text)
print('valid:', valid)
print('rejected:', rejected)
for r in rejected:
    print('notes:', repr(r.get('validation_notes')))
    print('score:', r.get('relevance_score'))
