from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.schema import EvalQuestion


def draft_questions(paper_id: str, title: str, section: str) -> list[EvalQuestion]:
    return [
        EvalQuestion(
            question_id=f"{paper_id}-method",
            question=f"What does the paper describe in {section}?",
            question_type="section_summary",
            paper_ids=[paper_id],
        ),
        EvalQuestion(
            question_id=f"{paper_id}-evidence",
            question=f"What evidence does {title} provide?",
            question_type="evidence",
            paper_ids=[paper_id],
        ),
        EvalQuestion(
            question_id=f"{paper_id}-unknown",
            question="What claim is not supported by this paper?",
            question_type="unanswerable",
            paper_ids=[paper_id],
            answerable=False,
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper-id", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--section", required=True)
    parser.add_argument("--output", type=Path, default=Path("eval/questions.json"))
    args = parser.parse_args()
    questions = [question.model_dump() for question in draft_questions(args.paper_id, args.title, args.section)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(questions, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
