"""
The judge model: decides whether the harness's answer is correct (Phase 1, Stage 5).

The problem it solves:
    Benchmark answers are written in many ways. The correct answer may be
    "7 May 2023", and the harness may answer "on the 7th of May, 2023". A plain
    text match would call that wrong. So a judge model reads the question, the
    correct answer and the harness's answer, and replies "yes" or "no".

The rule from the plan:
    ONE fixed judge model and ONE fixed set of judge prompts for every method,
    so the baseline and every later phase are scored the same way.

Which prompts:
    The judge prompts below are the official LongMemEval judge prompts
    (Wu et al., ICLR 2025, file evaluate_qa.py in their GitHub repository,
    MIT licence), so our LongMemEval scores can be compared with published ones.
    There is one prompt per kind of question:
        - normal questions             : does the answer contain the correct answer?
        - temporal-reasoning questions : same, but a day count that is off by one is accepted
        - knowledge-update questions   : old information is fine if the newest answer is given
        - single-session-preference    : the "answer" is a rubric of a good personal reply
        - abstention questions         : the right reply says the question cannot be answered
    LoCoMo questions use the normal prompt.

How a verdict is read:
    The judge is asked to reply "yes" or "no" only. If the reply starts with "yes",
    the answer is correct; if it starts with "no", it is wrong. If it starts with
    neither, the official rule is used (correct if the word "yes" appears anywhere),
    and the verdict is marked as unclear so it can be checked by hand.

To try the judge on four hand-written examples (uses 4 real Groq calls):

    python -m harness.judge_model
"""

import argparse
import time
from dataclasses import dataclass

import config
from harness.groq_client import GroqClient
from harness.groq_client import make_messages


# ------------------------------------------------------------------
# The judge prompts (official LongMemEval wording; see the note at the top)
# ------------------------------------------------------------------
# The system message is the same for every question.
JUDGE_SYSTEM_PROMPT = "You are a careful grader. Reply with yes or no only."

NORMAL_PROMPT_TEMPLATE = (
    "I will give you a question, a correct answer, and a response from a model. "
    "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
    "If the response is equivalent to the correct answer or contains all the intermediate "
    "steps to get the correct answer, you should also answer yes. If the response only "
    "contains a subset of the information required by the answer, answer no. "
    "\n\nQuestion: {question}\n\nCorrect Answer: {correct_answer}\n\nModel Response: {model_answer}"
    "\n\nIs the model response correct? Answer yes or no only."
)

TEMPORAL_PROMPT_TEMPLATE = (
    "I will give you a question, a correct answer, and a response from a model. "
    "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
    "If the response is equivalent to the correct answer or contains all the intermediate "
    "steps to get the correct answer, you should also answer yes. If the response only "
    "contains a subset of the information required by the answer, answer no. In addition, "
    "do not penalize off-by-one errors for the number of days. If the question asks for the "
    "number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting "
    "19 days when the answer is 18), the model's response is still correct. "
    "\n\nQuestion: {question}\n\nCorrect Answer: {correct_answer}\n\nModel Response: {model_answer}"
    "\n\nIs the model response correct? Answer yes or no only."
)

KNOWLEDGE_UPDATE_PROMPT_TEMPLATE = (
    "I will give you a question, a correct answer, and a response from a model. "
    "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
    "If the response contains some previous information along with an updated answer, the "
    "response should be considered as correct as long as the updated answer is the required answer."
    "\n\nQuestion: {question}\n\nCorrect Answer: {correct_answer}\n\nModel Response: {model_answer}"
    "\n\nIs the model response correct? Answer yes or no only."
)

PREFERENCE_PROMPT_TEMPLATE = (
    "I will give you a question, a rubric for desired personalized response, and a response "
    "from a model. Please answer yes if the response satisfies the desired response. Otherwise, "
    "answer no. The model does not need to reflect all the points in the rubric. The response is "
    "correct as long as it recalls and utilizes the user's personal information correctly."
    "\n\nQuestion: {question}\n\nRubric: {correct_answer}\n\nModel Response: {model_answer}"
    "\n\nIs the model response correct? Answer yes or no only."
)

ABSTENTION_PROMPT_TEMPLATE = (
    "I will give you an unanswerable question, an explanation, and a response from a model. "
    "Please answer yes if the model correctly identifies the question as unanswerable. The model "
    "could say that the information is incomplete, or some other information is given but the "
    "asked information is not."
    "\n\nQuestion: {question}\n\nExplanation: {correct_answer}\n\nModel Response: {model_answer}"
    "\n\nDoes the model correctly identify the question as unanswerable? Answer yes or no only."
)

# Lenient prompt for LoCoMo, in the spirit of LoCoMo's own judge:
# a differently worded or longer answer is fine if it names the same thing.
LOCOMO_PROMPT_TEMPLATE = (
    "I will give you a question, a correct answer, and a response from a model. "
    "Answer yes if the response talks about the same thing as the correct answer, even if it "
    "uses other words, is longer, or gives extra details. "
    "For dates and times, answer yes if the response points to the same day or time period, "
    "even in another format (for example '7 May 2023' and 'the day before 8 May 2023'). "
    "For lists, answer yes if the response contains most of the items and nothing wrong. "
    "Answer no if the response gives a different answer, says it does not know, or misses the main point."
    "\n\nQuestion: {question}\n\nCorrect Answer: {correct_answer}\n\nModel Response: {model_answer}"
    "\n\nIs the model response correct? Answer yes or no only."
)

# Context check (not an official LongMemEval prompt; our own, same yes/no style):
# does the context found by a search hold the correct answer? This measures the
# SEARCH only, separately from whether the answer model then answers correctly.
CONTEXT_CHECK_PROMPT_TEMPLATE = (
    "I will give you a question, its correct answer, and a context that a search found in a "
    "past conversation. Please answer yes if the context contains the information needed to "
    "give the correct answer (it may be written in other words). Otherwise, answer no."
    "\n\nQuestion: {question}\n\nCorrect Answer: {correct_answer}\n\nContext:\n{context}"
    "\n\nDoes the context contain the correct answer? Answer yes or no only."
)

# Which prompt each LongMemEval question type uses. Every type not listed here
# (for example all LoCoMo types) uses the normal prompt.
PROMPT_NAME_PER_QUESTION_TYPE = {
    "temporal-reasoning": "temporal",
    "knowledge-update": "knowledge_update",
    "single-session-preference": "preference",
}

PROMPT_TEMPLATE_PER_NAME = {
    "normal": NORMAL_PROMPT_TEMPLATE,
    "temporal": TEMPORAL_PROMPT_TEMPLATE,
    "knowledge_update": KNOWLEDGE_UPDATE_PROMPT_TEMPLATE,
    "preference": PREFERENCE_PROMPT_TEMPLATE,
    "abstention": ABSTENTION_PROMPT_TEMPLATE,
    "locomo": LOCOMO_PROMPT_TEMPLATE,
}

# The LoCoMo question types. They use the lenient prompt only when asked
# (JudgeModel(..., lenient_locomo=True)), so the normal runs keep the strict prompt.
LOCOMO_QUESTION_TYPES = ["single_hop", "multi_hop", "temporal", "open_domain"]

# The judge's reply is cut to this many characters before it is saved,
# so a long reply does not fill up the results file.
SAVED_REPLY_MAX_CHARACTERS = 300


# ------------------------------------------------------------------
# The verdict returned for every judged answer
# ------------------------------------------------------------------
@dataclass
class JudgeVerdict:
    """The judge's decision about one answer, plus the numbers of the judge call.

    Attributes:
        is_correct (bool): True if the judge said the answer is correct.
        prompt_name (str): Which judge prompt was used: "normal", "temporal",
            "knowledge_update", "preference", "abstention", or "skipped"
            (no judge call, because the answer was empty).
        judge_reply (str): What the judge wrote (cut to 300 characters).
        verdict_was_unclear (bool): True if the reply did not start with yes or no,
            so the verdict should be checked by hand.
        prompt_tokens (int): Tokens sent to the judge (0 if no call was made).
        completion_tokens (int): Tokens the judge wrote (0 if no call was made).
        seconds_taken (float): Time of the judge call, including any waiting.

    Example:
        JudgeVerdict(is_correct=True, prompt_name="normal", judge_reply="yes",
                     verdict_was_unclear=False, prompt_tokens=180,
                     completion_tokens=40, seconds_taken=0.9)
    """

    is_correct: bool
    prompt_name: str
    judge_reply: str
    verdict_was_unclear: bool
    prompt_tokens: int
    completion_tokens: int
    seconds_taken: float


# ------------------------------------------------------------------
# Small helpers
# ------------------------------------------------------------------
def choose_prompt_name(question_type, is_abstention, lenient_locomo=False):
    """Choose which judge prompt to use for one question.

    Args:
        question_type (str): The question's type from the common format
            (for example "temporal-reasoning" or "multi_hop").
        is_abstention (bool): True if the question has no answer in the history.
            Abstention questions always use the abstention prompt.
        lenient_locomo (bool): True = LoCoMo questions use the lenient "locomo" prompt.
            Default False (the strict "normal" prompt).

    Returns:
        str: One of "normal", "temporal", "knowledge_update", "preference", "abstention", "locomo".

    Example:
        choose_prompt_name("temporal-reasoning", False)  ->  "temporal"
        choose_prompt_name("multi-session", True)        ->  "abstention"
        choose_prompt_name("single_hop", False)          ->  "normal"   (a LoCoMo type)
        choose_prompt_name("single_hop", False, True)    ->  "locomo"   (lenient)
    """
    if is_abstention:
        return "abstention"

    if question_type in PROMPT_NAME_PER_QUESTION_TYPE:
        return PROMPT_NAME_PER_QUESTION_TYPE[question_type]

    if lenient_locomo and question_type in LOCOMO_QUESTION_TYPES:
        return "locomo"

    return "normal"


def build_judge_prompt(prompt_name, question_text, correct_answer, model_answer):
    """Fill one judge prompt with the question and the two answers.

    Args:
        prompt_name (str): A key of PROMPT_TEMPLATE_PER_NAME (see choose_prompt_name).
        question_text (str): The benchmark question.
        correct_answer (str): The benchmark's correct answer (a rubric for preference
            questions, an explanation for abstention questions).
        model_answer (str): The harness's final answer.

    Returns:
        str: The full prompt text for the judge.

    Raises:
        KeyError: If prompt_name is not a known prompt name.

    Example:
        build_judge_prompt("normal", "What is my dog's name?", "Max", "His name is Max.")
        gives a prompt that ends with "Is the model response correct? Answer yes or no only."
    """
    template = PROMPT_TEMPLATE_PER_NAME[prompt_name]
    prompt_text = template.format(
        question=question_text,
        correct_answer=correct_answer,
        model_answer=model_answer,
    )
    return prompt_text


def read_verdict(judge_reply):
    """Turn the judge's reply into a decision.

    Args:
        judge_reply (str): What the judge wrote, for example "yes", "No.", "Yes, it matches".

    Returns:
        tuple: Two values.
            - is_correct (bool): True if the judge said yes.
            - verdict_was_unclear (bool): True if the reply did not start with yes or no.
              Then the official LongMemEval rule is used: correct if "yes" appears anywhere.

    Example:
        read_verdict("Yes.")           ->  (True, False)
        read_verdict("no")             ->  (False, False)
        read_verdict("I think yes")    ->  (True, True)
        read_verdict("")               ->  (False, True)
    """
    cleaned_reply = judge_reply.strip().lower()

    # Remove quotes, stars and similar marks at the start, for example "**Yes**".
    cleaned_reply = cleaned_reply.lstrip("\"'*`_ ")

    if cleaned_reply.startswith("yes"):
        return True, False

    if cleaned_reply.startswith("no"):
        return False, False

    # Neither: use the official rule and mark the verdict as unclear.
    is_correct = "yes" in cleaned_reply
    return is_correct, True


# ------------------------------------------------------------------
# The judge
# ------------------------------------------------------------------
class JudgeModel:
    """Scores answers with one fixed judge model and the fixed judge prompts.

    All judge calls go through the shared GroqClient, so key switching works for the
    judge too. Its calls, tokens and time are counted under the role "judge",
    separately from the main and helper models.

    Attributes:
        groq_client (GroqClient): The client used for every judge call.
        model_name (str): The judge model's Groq name.

    Example:
        groq_client = GroqClient()
        judge_model = JudgeModel(groq_client)
        verdict = judge_model.judge("What is my dog's name?", "Max", "Max",
                                    question_type="single-session-user", is_abstention=False)
        verdict.is_correct  ->  True
    """

    def __init__(self, groq_client, model_name=config.JUDGE_MODEL_NAME, lenient_locomo=False):
        """Get ready to judge answers.

        Args:
            groq_client (GroqClient): A ready client.
            model_name (str): The judge model's Groq name. Default: config.JUDGE_MODEL_NAME.
                Keep it the same for every method, so scores can be compared.
            lenient_locomo (bool): True = grade LoCoMo answers with the lenient prompt
                (like LoCoMo's own judge). Default False: the strict prompt.

        Example:
            JudgeModel(groq_client)                        # strict
            JudgeModel(groq_client, lenient_locomo=True)   # lenient for LoCoMo
        """
        self.groq_client = groq_client
        self.model_name = model_name
        self.lenient_locomo = lenient_locomo

    def judge(self, question_text, correct_answer, model_answer, question_type, is_abstention):
        """Decide whether one answer is correct.

        An empty answer is wrong without asking the judge (this saves a Groq call).

        Args:
            question_text (str): The benchmark question.
            correct_answer (str): The benchmark's correct answer.
            model_answer (str): The harness's final answer. Can be "".
            question_type (str): The question's type (chooses the judge prompt).
            is_abstention (bool): True if the question has no answer in the history.

        Returns:
            JudgeVerdict: The decision and the numbers of the judge call.

        Raises:
            AllKeysUsedUpError: If every Groq key is used up for the judge model.

        Example:
            verdict = judge_model.judge("How many days between the trips?", "18",
                                        "19 days", "temporal-reasoning", False)
            verdict.is_correct   ->  True   (off by one day is accepted for this type)
            verdict.prompt_name  ->  "temporal"
        """
        # An empty answer is always wrong; no judge call is needed.
        if model_answer.strip() == "":
            verdict = JudgeVerdict(
                is_correct=False,
                prompt_name="skipped",
                judge_reply="(no judge call: the answer was empty)",
                verdict_was_unclear=False,
                prompt_tokens=0,
                completion_tokens=0,
                seconds_taken=0.0,
            )
            return verdict

        # Build the prompt for this kind of question.
        prompt_name = choose_prompt_name(question_type, is_abstention, self.lenient_locomo)
        prompt_text = build_judge_prompt(prompt_name, question_text, correct_answer, model_answer)
        messages = make_messages(JUDGE_SYSTEM_PROMPT, prompt_text)

        # Ask the judge (through the shared client, counted under the role "judge").
        start_time = time.time()
        reply = self.groq_client.ask(
            messages=messages,
            model_name=self.model_name,
            role="judge",
            temperature=config.JUDGE_MODEL_TEMPERATURE,
            max_output_tokens=config.JUDGE_MODEL_MAX_OUTPUT_TOKENS,
            extra_settings=config.JUDGE_MODEL_EXTRA_SETTINGS,
        )

        # Read the decision.
        is_correct, verdict_was_unclear = read_verdict(reply.text)

        verdict = JudgeVerdict(
            is_correct=is_correct,
            prompt_name=prompt_name,
            judge_reply=reply.text.strip()[:SAVED_REPLY_MAX_CHARACTERS],
            verdict_was_unclear=verdict_was_unclear,
            prompt_tokens=reply.prompt_tokens,
            completion_tokens=reply.completion_tokens,
            seconds_taken=time.time() - start_time,
        )
        return verdict


    def context_has_answer(self, question_text, correct_answer, context_text):
        """Decide whether a search's context holds the correct answer (a check of the search only).

        An empty context is "no" without asking the judge (this saves a Groq call).

        Args:
            question_text (str): The benchmark question.
            correct_answer (str): The benchmark's correct answer.
            context_text (str): The context the search found ("" if nothing).

        Returns:
            JudgeVerdict: is_correct = True if the context holds the answer.
                prompt_name is "context_check" (or "skipped" for an empty context).

        Raises:
            AllKeysUsedUpError: If every Groq key is used up for the judge model.

        Example:
            verdict = judge_model.context_has_answer("When is the dinner?", "Saturday",
                                                     "[turn 9] user: Actually, dinner moved to Saturday.")
            verdict.is_correct  ->  True
        """
        # An empty context cannot hold the answer; no judge call is needed.
        if context_text.strip() == "":
            return JudgeVerdict(
                is_correct=False,
                prompt_name="skipped",
                judge_reply="(no judge call: the context was empty)",
                verdict_was_unclear=False,
                prompt_tokens=0,
                completion_tokens=0,
                seconds_taken=0.0,
            )

        prompt_text = CONTEXT_CHECK_PROMPT_TEMPLATE.format(
            question=question_text,
            correct_answer=correct_answer,
            context=context_text,
        )
        messages = make_messages(JUDGE_SYSTEM_PROMPT, prompt_text)

        # Ask the judge (counted under its own role "context").
        start_time = time.time()
        reply = self.groq_client.ask(
            messages=messages,
            model_name=self.model_name,
            role="context",
            temperature=config.JUDGE_MODEL_TEMPERATURE,
            max_output_tokens=config.JUDGE_MODEL_MAX_OUTPUT_TOKENS,
            extra_settings=config.JUDGE_MODEL_EXTRA_SETTINGS,
        )

        has_answer, verdict_was_unclear = read_verdict(reply.text)
        return JudgeVerdict(
            is_correct=has_answer,
            prompt_name="context_check",
            judge_reply=reply.text.strip()[:SAVED_REPLY_MAX_CHARACTERS],
            verdict_was_unclear=verdict_was_unclear,
            prompt_tokens=reply.prompt_tokens,
            completion_tokens=reply.completion_tokens,
            seconds_taken=time.time() - start_time,
        )


# ------------------------------------------------------------------
# A small try-out with real judge calls
# ------------------------------------------------------------------
# Four hand-written cases: (question, correct answer, model answer, question type,
# is abstention, the verdict we expect).
TRY_OUT_CASES = [
    ("What is the name of my dog?", "Max", "Your dog is called Max.",
     "single-session-user", False, True),
    ("What is the name of my dog?", "Max", "Your dog is called Rex.",
     "single-session-user", False, False),
    ("How many days passed between my two trips?", "18", "19 days",
     "temporal-reasoning", False, True),
    ("What is my sister's favourite colour?", "You never mentioned your sister's favourite colour.",
     "The history does not say what your sister's favourite colour is.",
     "single-session-user", True, True),
]


def parse_arguments():
    """Read the terminal arguments of the try-out.

    Args:
        None. The arguments come from the terminal command.

    Returns:
        argparse.Namespace: The chosen settings.
            - judge_model (str): the judge model's Groq name. Default: config.JUDGE_MODEL_NAME.

    Example:
        python -m harness.judge_model --judge-model openai/gpt-oss-20b
    """
    parser = argparse.ArgumentParser(description="Try the judge model on four hand-written answers (4 Groq calls).")
    parser.add_argument(
        "--judge-model",
        type=str,
        default=config.JUDGE_MODEL_NAME,
        help=f"The judge model's Groq name (default: {config.JUDGE_MODEL_NAME}).",
    )
    return parser.parse_args()


def main():
    """Judge four hand-written answers and show whether each verdict is the expected one.

    Args:
        None. Settings come from the terminal (see parse_arguments).

    Returns:
        None. One line per case is printed, then the judge's usage.

    Example:
        python -m harness.judge_model
        prints lines such as
            1  normal       yes  expected yes  OK
    """
    arguments = parse_arguments()

    print("=" * 78)
    print(f"Judge model try-out | judge {arguments.judge_model} | {len(TRY_OUT_CASES)} hand-written answers")
    print("=" * 78)

    groq_client = GroqClient()
    judge_model = JudgeModel(groq_client, model_name=arguments.judge_model)

    print()
    print(f"  {'#':>2}  {'Prompt':<17} {'Said':<4} {'Expected':<8} {'Check':<5} Model answer")
    print(f"  {'-' * 2}  {'-' * 17} {'-' * 4} {'-' * 8} {'-' * 5} {'-' * 30}")

    number_as_expected = 0
    for case_number, case in enumerate(TRY_OUT_CASES, start=1):
        question_text, correct_answer, model_answer, question_type, is_abstention, expected = case
        verdict = judge_model.judge(question_text, correct_answer, model_answer, question_type, is_abstention)

        said_text = "yes" if verdict.is_correct else "no"
        expected_text = "yes" if expected else "no"
        check_text = "OK" if verdict.is_correct == expected else "DIFF"
        if verdict.is_correct == expected:
            number_as_expected = number_as_expected + 1

        print(
            f"  {case_number:>2}  {verdict.prompt_name:<17} {said_text:<4} {expected_text:<8} "
            f"{check_text:<5} {model_answer[:40]}"
        )

    print()
    print(f"  The judge agreed with the expected verdict in {number_as_expected} of {len(TRY_OUT_CASES)} cases.")
    groq_client.print_usage_summary()


if __name__ == "__main__":
    main()
