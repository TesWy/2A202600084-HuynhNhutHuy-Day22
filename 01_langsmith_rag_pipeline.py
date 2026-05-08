"""Step 1: LangSmith-instrumented RAG pipeline."""

from __future__ import annotations

import os

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langsmith import traceable

from config import load_config
from qa_pairs import QA_PAIRS
from rag_utils import build_vectorstore, format_docs, get_llm


RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a careful communication tutor. Answer using only the "
            "provided context from The Art of Public Speaking. If the context "
            "does not contain enough evidence, say you do not have enough "
            "information.\n\nContext:\n{context}",
        ),
        ("human", "{question}"),
    ]
)


def build_rag_chain():
    vectorstore = build_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 6})
    llm = get_llm(temperature=0.0)
    chain = RAG_PROMPT | llm | StrOutputParser()
    return chain, retriever


@traceable(name="rag-query", tags=["rag", "step1"])
def ask(chain, retriever, question: str) -> dict:
    docs = retriever.invoke(question)
    context = format_docs(docs)
    answer = chain.invoke({"context": context, "question": question})
    return {
        "question": question,
        "answer": answer,
        "contexts": [doc.page_content for doc in docs],
    }


def main() -> None:
    cfg = load_config(require_langsmith=True, require_openai=True)
    print("=" * 60)
    print("Step 1: LangSmith RAG Pipeline")
    print("=" * 60)
    print(f"Project: {cfg['langchain_project']}")

    chain, retriever = build_rag_chain()

    for i, qa in enumerate(QA_PAIRS, 1):
        result = ask(chain, retriever, qa["question"])
        print(f"[{i:02d}/{len(QA_PAIRS)}] Q: {qa['question']}")
        print(f"Answer: {result['answer'][:240].strip()}\n")

    print(f"Sent {len(QA_PAIRS)} traced RAG calls to LangSmith.")
    print(f"Open https://smith.langchain.com and check project '{os.environ['LANGCHAIN_PROJECT']}'.")


if __name__ == "__main__":
    main()
