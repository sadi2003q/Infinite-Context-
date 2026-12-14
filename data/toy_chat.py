"""
The toy chat from the Colab notebook (G_rag_DMR.ipynb): 10 lines, 3 questions.

Every part of the harness can be tried on it by itself, with very few model
calls, before a real benchmark run. If a part goes wrong on the toy chat, the
problem is in that part.

    python -m memory.triplet_extractor     (step 1a: triplets of the toy chat)
    python -m memory.triplet_graph         (step 1b: graph search, with its path)
    python -m memory.plain_search          (step 1c: plain search)
    python -m harness.answer_model         (step 1d: answers from memory)

The evidence turn numbers mark the lines that hold each answer, so the runner
can tell WHERE a wrong answer went wrong (extraction, search or answer).
"""


# (speaker, text) for each line, in order.
TOY_LINES = [
    ("user", "Hi, I am Rahim and I study CSE at North South University."),
    ("assistant", "Nice to meet you, Rahim. How can I help?"),
    ("user", "My friend Karim is coming for dinner on Friday."),
    ("assistant", "Sounds fun. Do you have a menu in mind?"),
    ("user", "He is allergic to peanuts."),
    ("user", "I was thinking of cooking chicken satay with peanut sauce."),
    ("assistant", "You may want to check the ingredients first."),
    ("user", "I live in Bashundhara."),
    ("user", "Karim loves spicy food."),
    ("user", "Actually, dinner moved to Saturday."),
]

# (question, correct answer, evidence turn numbers) for each question.
TOY_QUESTIONS = [
    ("Is my dinner plan safe for my guest?",
     "No. Karim is allergic to peanuts, and the planned chicken satay uses peanut sauce.", [4, 5]),
    ("When is the dinner?", "Saturday (it moved from Friday).", [9]),
    ("Where do I study?", "CSE at North South University.", [0]),
]


def make_toy_conversation():
    """Build the toy chat as one conversation in the common format, with its 3 questions.

    Returns:
        dict: A conversation with "turns" (10) and "questions" (3).

    Example:
        conversation = make_toy_conversation()
        conversation["turns"][4]["text"]  ->  "He is allergic to peanuts."
    """
    turns = []
    for turn_number in range(len(TOY_LINES)):
        speaker, text = TOY_LINES[turn_number]
        turns.append({
            "turn_number": turn_number,
            "session_number": 0,
            "session_id": "toy_s1",
            "session_date": "session 1",
            "speaker": speaker,
            "text": text,
        })

    questions = []
    for question_number in range(len(TOY_QUESTIONS)):
        question_text, answer, evidence_turn_numbers = TOY_QUESTIONS[question_number]
        questions.append({
            "question_id": f"toy_q{question_number}",
            "question_type": "toy",
            "question": question_text,
            "answer": answer,
            "question_date": "",
            "evidence_turn_numbers": evidence_turn_numbers,
            "evidence_source": "marked_turns",
            "is_abstention": False,
        })

    return {"benchmark": "toy", "conversation_id": "toy", "turns": turns, "questions": questions}
