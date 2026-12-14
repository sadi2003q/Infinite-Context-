"""
Step 1d: the answer model reads ONLY the memory found by a search, and answers.

The main model (config.MAIN_MODEL_NAME) gets the memory, the date of the
question and the question. It first lists the memory lines it uses ("FACTS:"),
then gives "FINAL ANSWER: ...". Only the final answer is judged.

Writing the facts first helps a model that does no hidden thinking to count,
compare dates and connect two lines (for example "Karim is allergic to peanuts"
+ "the dish has peanut sauce" -> "not safe").

If the evidence was in memory but the answer is still wrong, the gap is here
(this prompt or this model), not in the search.

Check this step by itself (plain search on the toy chat, then the answer model):

    python -m harness.answer_model

Public functions: answer(question, memory_text)
"""

import time

from harness.groq_client import RequestTooLargeError
from harness.groq_client import make_messages


ANSWER_SYSTEM_PROMPT = "You answer questions about a long past conversation, using only the memory you are given."

ANSWER_PROMPT_TEMPLATE = """Memory found by search in the past conversation:
{memory_text}

Date of the question: {question_date}
Question: {question}

Rules:
- Use only the memory. If two lines disagree, trust the later one (newer date or higher turn number).
- If the memory does not hold the answer, say that you don't know.
- First write FACTS: the memory lines you use, in short. Then write FINAL ANSWER: a short answer (one or two sentences)."""

# The words that start the part of the reply that is judged.
FINAL_ANSWER_MARKER = "FINAL ANSWER:"


class AnswerModel:
    """Asks the main model to answer a question from a memory text.

    Attributes:
        groq_client (GroqClient): The shared client (key switching is inside it).

    Example:
        answer_model = AnswerModel(groq_client)
        result = answer_model.answer(question, memory_text)
        result["final_answer"]  ->  "Saturday."
    """

    def __init__(self, groq_client):
        """Get ready to answer.

        Args:
            groq_client (GroqClient): A ready client.

        Example:
            AnswerModel(GroqClient())
        """
        self.groq_client = groq_client

    def answer(self, question, memory_text):
        """Answer one question from the memory only.

        Args:
            question (dict): A question in the common format ("question", "question_date").
            memory_text (str): The memory found by a search ("" if nothing was found).

        Returns:
            dict:
                - final_answer (str): the part after "FINAL ANSWER:" ("" on error)
                - full_reply (str): the whole reply
                - seconds (float): time taken
                - error (str): "" unless the request was too large for the model

        Raises:
            AllKeysUsedUpError: If every key is used up for the main model.

        Example:
            answer_model.answer({"question": "When is the dinner?", "question_date": ""}, memory_text)
            ->  {"final_answer": "Saturday.", "full_reply": "FACTS: ...", "seconds": 1.2, "error": ""}
        """
        if memory_text.strip() == "":
            memory_text = "(nothing found)"

        question_date = question.get("question_date", "")
        if question_date == "":
            question_date = "unknown"

        prompt_text = ANSWER_PROMPT_TEMPLATE.format(
            memory_text=memory_text,
            question_date=question_date,
            question=question["question"],
        )
        messages = make_messages(ANSWER_SYSTEM_PROMPT, prompt_text)

        start_time = time.time()
        try:
            reply = self.groq_client.ask_main_model(messages)
        except RequestTooLargeError as error:
            return {"final_answer": "", "full_reply": "", "seconds": time.time() - start_time,
                    "error": str(error)[:200]}

        return {
            "final_answer": read_final_answer(reply.text),
            "full_reply": reply.text,
            "seconds": time.time() - start_time,
            "error": "",
        }


def read_final_answer(reply_text):
    """Return the part of the reply after the last "FINAL ANSWER:" (the whole reply if it is missing).

    Args:
        reply_text (str): The model's reply.

    Returns:
        str: The answer to judge.

    Example:
        read_final_answer("FACTS: dinner moved.\\nFINAL ANSWER: Saturday.")  ->  "Saturday."
    """
    upper_text = reply_text.upper()
    marker_position = upper_text.rfind(FINAL_ANSWER_MARKER)
    if marker_position == -1:
        return reply_text.strip()

    answer_text = reply_text[marker_position + len(FINAL_ANSWER_MARKER):]
    return answer_text.strip()


# ------------------------------------------------------------------
# Check this step by itself
# ------------------------------------------------------------------
def main():
    """Answer the toy chat's questions from plain-search memory and print the replies (3 Groq calls).

    Returns:
        None.
    """
    from data.toy_chat import make_toy_conversation
    from harness.groq_client import GroqClient
    from memory.plain_search import PlainSearch

    conversation = make_toy_conversation()
    plain_search = PlainSearch(conversation)
    answer_model = AnswerModel(GroqClient())

    print("=" * 70)
    print("Step 1d check | answers to the toy questions (plain-search memory, 300 tokens)")
    print("=" * 70)

    for question in conversation["questions"]:
        found = plain_search.plain_search(question["question"], 300)
        result = answer_model.answer(question, found["memory_text"])
        print("-" * 70)
        print(f"Q: {question['question']}")
        print(f"Correct     : {question['answer']}")
        print(f"Final answer: {result['final_answer']}")
        print("Full reply:")
        print(result["full_reply"])


if __name__ == "__main__":
    main()
