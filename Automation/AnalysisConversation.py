"""Bounded in-memory question history for one running analysis session."""
from collections import deque
import json

from Automation.LogAnalysisIndex import safe_data


def read_answer_excerpt(request):
    excerpt = request.get("answer_excerpt", "")
    if not isinstance(excerpt, str) or len(excerpt) > 5000:
        raise ValueError("답변의 인용 부분은 5000자 이내로 선택해 주세요.")
    return excerpt.strip()


class AnalysisConversation:
    def __init__(self):
        self.turns = deque(maxlen=6)

    def clear(self):
        self.turns.clear()

    def remember(self, question, answer):
        if not isinstance(answer, str) or not answer.strip():
            return
        if len(answer) > 3000:
            answer = answer[:2190] + "\n[…]\n" + answer[-800:]
        self.turns.append(safe_data({
            "question": (question.strip() or "기본 분석 요청")[:1000],
            "answer": answer,
        }))

    def snapshot(self):
        history = []
        for turn in reversed(self.turns):
            candidate = [turn, *history]
            if len(json.dumps(candidate, ensure_ascii=False).encode("utf-8")) > 20_000:
                break
            history = candidate
        return history
