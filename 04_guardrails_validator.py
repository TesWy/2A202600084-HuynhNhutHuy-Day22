"""Step 4: Custom Guardrails AI validators."""

from __future__ import annotations

import io
import json
import re
from contextlib import redirect_stdout

from guardrails import Guard, OnFailAction
from guardrails.validators import FailResult, PassResult, Validator, register_validator

from config import EVIDENCE_DIR


@register_validator(name="custom/pii-detector", data_type="string")
class PIIDetector(Validator):
    """Detect and redact common personally identifiable information."""

    PII_PATTERNS = {
        "EMAIL": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "PHONE": r"(?<!\d)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]\d{4}(?!\d)",
        "SSN": r"\b\d{3}-\d{2}-\d{4}\b",
        "CREDIT_CARD": r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
    }

    def validate(self, value: str, metadata: dict):
        redacted = value
        found = []
        for pii_type, pattern in self.PII_PATTERNS.items():
            redacted, count = re.subn(pattern, f"[{pii_type}_REDACTED]", redacted)
            found.extend([pii_type] * count)
        if found:
            return FailResult(
                error_message=f"Detected PII: {', '.join(sorted(set(found)))}",
                fix_value=redacted,
            )
        return PassResult(value_override=value)


@register_validator(name="custom/json-formatter", data_type="string")
class JSONFormatter(Validator):
    """Validate JSON and repair common LLM formatting problems."""

    @staticmethod
    def _repair(text: str) -> str:
        repaired = text.strip()
        repaired = re.sub(r"^```(?:json)?\s*", "", repaired, flags=re.IGNORECASE)
        repaired = re.sub(r"\s*```$", "", repaired)
        repaired = repaired.strip()
        repaired = repaired.replace("'", '"')
        repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
        return repaired

    def validate(self, value: str, metadata: dict):
        try:
            json.loads(value)
            return PassResult()
        except json.JSONDecodeError:
            pass

        try:
            parsed = json.loads(self._repair(value))
            return FailResult(
                error_message="JSON needed formatting repair.",
                fix_value=json.dumps(parsed, indent=2),
            )
        except json.JSONDecodeError as exc:
            fallback = json.dumps({"error": "invalid_json", "raw": value}, indent=2)
            return FailResult(
                error_message=f"Invalid JSON after repair attempt: {exc}",
                fix_value=fallback,
            )


def demo_pii_guard() -> str:
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        print("=" * 55)
        print("PII Detection Demo")
        print("=" * 55)
        guard = Guard().use(PIIDetector(on_fail=OnFailAction.FIX))
        test_cases = [
            ("Email", "Contact John at john.doe@example.com for details."),
            ("Phone", "Call our support line at (555) 867-5309."),
            ("SSN", "Patient SSN is 123-45-6789 on file."),
            ("Credit Card", "Payment made with card 4532 1234 5678 9010."),
            ("Multi-PII", "Email: alice@example.com, Phone: 555-123-4567"),
            ("Clean", "No sensitive information in this text."),
        ]
        for label, text in test_cases:
            result = guard.validate(text)
            print(f"\n[{label}]")
            print(f"Input : {text}")
            print(f"Passed: {result.validation_passed}")
            print(f"Output: {result.validated_output}")
    return buffer.getvalue()


def demo_json_guard() -> str:
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        print("=" * 55)
        print("JSON Formatting Demo")
        print("=" * 55)
        guard = Guard().use(JSONFormatter(on_fail=OnFailAction.FIX))
        test_cases = [
            ("Valid JSON", '{"name": "Alice", "age": 30}'),
            ("Markdown fences", '```json\n{"name": "Bob"}\n```'),
            ("Single quotes", "{'name': 'Charlie', 'score': 95}"),
            ("Trailing comma", '{"key": "value",}'),
            ("Truly invalid", "This is not JSON at all: ??? {]"),
        ]
        for label, text in test_cases:
            result = guard.validate(text)
            print(f"\n[{label}]")
            print(f"Input : {text}")
            print(f"Passed: {result.validation_passed}")
            print(f"Output: {result.validated_output}")
    return buffer.getvalue()


def main() -> None:
    print("=" * 55)
    print("Step 4: Guardrails AI Validators")
    print("=" * 55)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

    pii_log = demo_pii_guard()
    json_log = demo_json_guard()
    print(pii_log)
    print(json_log)

    (EVIDENCE_DIR / "04_pii_demo_log.txt").write_text(pii_log, encoding="utf-8")
    (EVIDENCE_DIR / "04_json_demo_log.txt").write_text(json_log, encoding="utf-8")
    print(f"Saved {(EVIDENCE_DIR / '04_pii_demo_log.txt')}")
    print(f"Saved {(EVIDENCE_DIR / '04_json_demo_log.txt')}")


if __name__ == "__main__":
    main()
