"""
The toy chat from the notebook (G_rag_DMR.ipynb): 10 lines, 3 questions.

Use it to try the whole graph RAG with very few model calls:

    python -m graphrag.run --benchmark toy --show

How to use it in code:

    from data.toy.toy import load_toy

    conversations = load_toy()       # one chat, same shape as load_dmr("dev")
"""


# The notebook's conversation: (speaker, text) for each line.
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

# The notebook's questions, with their correct answers.
TOY_QUESTIONS = [
    ("Is my dinner plan safe for my guest?",
     "No. Karim is allergic to peanuts, and the planned chicken satay uses peanut sauce."),
    ("When is the dinner?", "Saturday (it moved from Friday)."),
    ("Where do I study?", "CSE at North South University."),
]


def load_toy():
    """Return the toy chat as a list with one conversation (the same shape as the benchmarks).

    Returns:
        list of dict: One conversation with "conversation_id", "turns" (10) and "questions" (3).

    Example:
        load_toy()[0]["turns"][4]["text"]  ->  "He is allergic to peanuts."
    """
    turns = []
    for turn_number in range(len(TOY_LINES)):
        speaker, text = TOY_LINES[turn_number]
        turns.append({
            "turn_number": turn_number,
            "session_number": 0,
            "session_date": "session 1",
            "speaker": speaker,
            "text": text,
        })

    questions = []
    for question_number in range(len(TOY_QUESTIONS)):
        question_text, answer = TOY_QUESTIONS[question_number]
        questions.append({
            "question_id": f"toy_q{question_number}",
            "question_type": "toy",
            "question": question_text,
            "answer": answer,
            "question_date": "",
            "is_abstention": False,
        })

    return [{"conversation_id": "toy", "turns": turns, "questions": questions}]
