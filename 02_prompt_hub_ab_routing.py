"""Step 2: LangSmith Prompt Hub and deterministic A/B routing."""

from __future__ import annotations

import hashlib

from langchain_core.output_parsers import StrOutputParser
from langsmith import Client, traceable

from config import EVIDENCE_DIR, load_config
from prompts import PROMPT_V1, PROMPT_V1_NAME, PROMPT_V2, PROMPT_V2_NAME
from qa_pairs import QA_PAIRS
from rag_utils import build_vectorstore, format_docs, get_llm


def push_prompts_to_hub(client: Client) -> None:
    for name, prompt, description in [
        (PROMPT_V1_NAME, PROMPT_V1, "Concise RAG prompt for public speaking answers"),
        (PROMPT_V2_NAME, PROMPT_V2, "Structured coaching RAG prompt for public speaking answers"),
    ]:
        try:
            url = client.push_prompt(name, object=prompt, description=description)
            print(f"Pushed {name}: {url}")
        except Exception as exc:
            print(f"Prompt push skipped for {name}: {exc}")


def pull_prompts_from_hub(client: Client) -> dict:
    prompts = {}
    fallbacks = {PROMPT_V1_NAME: PROMPT_V1, PROMPT_V2_NAME: PROMPT_V2}
    for name, fallback in fallbacks.items():
        try:
            prompts[name] = client.pull_prompt(name)
            print(f"Pulled {name} from Prompt Hub")
        except Exception as exc:
            prompts[name] = fallback
            print(f"Using local fallback for {name}: {exc}")
    return prompts


def get_prompt_version(request_id: str) -> str:
    hash_int = int(hashlib.md5(request_id.encode("utf-8")).hexdigest(), 16)
    return PROMPT_V1_NAME if hash_int % 2 == 0 else PROMPT_V2_NAME


@traceable(name="ab-rag-query", tags=["ab-test", "step2"])
def ask_ab(retriever, llm, prompt, question: str, version: str) -> dict:
    docs = retriever.invoke(question)
    context = format_docs(docs)
    answer = (prompt | llm | StrOutputParser()).invoke(
        {"context": context, "question": question}
    )
    return {
        "question": question,
        "answer": answer,
        "version": version,
        "contexts": [doc.page_content for doc in docs],
    }


def main() -> None:
    cfg = load_config(require_langsmith=True, require_openai=True)
    print("=" * 60)
    print("Step 2: Prompt Hub and A/B Routing")
    print("=" * 60)
    print(f"Project: {cfg['langchain_project']}")

    client = Client()
    push_prompts_to_hub(client)
    prompts = pull_prompts_from_hub(client)

    vectorstore = build_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 6})
    llm = get_llm(temperature=0.0)

    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    routing_lines = []

    for i, qa in enumerate(QA_PAIRS, 1):
        request_id = f"day22-question-{i:02d}"
        version = get_prompt_version(request_id)
        short_version = "prompt-v1" if version == PROMPT_V1_NAME else "prompt-v2"
        result = ask_ab(retriever, llm, prompts[version], qa["question"], short_version)
        line = f"[{i:02d}/50] [{short_version}] {qa['question']} -> {result['answer'][:160].strip()}"
        routing_lines.append(line)
        print(line)

    output_path = EVIDENCE_DIR / "02_ab_routing_log.txt"
    output_path.write_text("\n".join(routing_lines) + "\n", encoding="utf-8")
    print(f"Saved routing log to {output_path}")


if __name__ == "__main__":
    main()
