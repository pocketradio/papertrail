import pytest
from pydantic import ValidationError

from app.models import SubmitPapersRequest


def test_paper_submission_requires_at_least_one_id() -> None:
    with pytest.raises(ValidationError):
        SubmitPapersRequest(arxiv_ids=[])

