import time
import re
from openai import APIStatusError
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from src.config import build_llm, get_llm_config

load_dotenv()


def sanitize_error(exc: APIStatusError) -> str:
    body = exc.response.text
    body = re.sub(r"nvapi-[A-Za-z0-9_-]+", "<redacted-key>", body)
    body = re.sub(r"(Function ['\"])[^'\"]+(['\"])", r"\1<redacted-function-id>\2", body, flags=re.I)
    body = re.sub(r"(account ['\"])[^'\"]+(['\"])", r"\1<redacted-account-id>\2", body, flags=re.I)
    return body[:1000]


class ReviewFinding(BaseModel):
    severity: str = Field(description="blocking, architectural, or nitpick")
    line_number: int
    issue_type: str
    description: str


MINI_DIFF = """
+ query = f"SELECT * FROM users WHERE id = {user_id}"
+ api_key = "sk-hardcoded-secret-12345"
+ for user in users:
+     profile = requests.get(f"https://api.example.com/users/{user.id}")
"""


def main() -> None:
    cfg = get_llm_config()

    print(
        f"Provider: {cfg.provider}, "
        f"Model: {cfg.model}, "
        f"Method: {cfg.structured_method}"
    )

    llm = build_llm(cfg)

    structured = llm.with_structured_output(
        ReviewFinding,
        method=cfg.structured_method,
    )

    start = time.perf_counter()

    try:
        result = structured.invoke(
            f"Analyse ce diff et retourne le problème de sécurité "
            f"le plus grave:\n{MINI_DIFF}"
        )

        elapsed = time.perf_counter() - start

        print(f"Elapsed: {elapsed:.2f}s")
        print(result.model_dump_json(indent=2))

    except APIStatusError as exc:
        print(f"HTTP status: {exc.status_code}")
        print(f"Sanitized API error: {sanitize_error(exc)}")
        raise


if __name__ == "__main__":
    main()