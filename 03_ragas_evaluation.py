"""Step 3: RAGAS evaluation for both prompt versions."""

from __future__ import annotations

import json
import math
import shutil
import warnings
import argparse

import numpy as np
from langchain_core.output_parsers import StrOutputParser
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.embeddings.base import LangchainEmbeddingsWrapper
from ragas.llms.base import LangchainLLMWrapper
from ragas.metrics import (
    _Faithfulness,
    _LLMContextPrecisionWithReference,
    _LLMContextRecall,
    _ResponseRelevancy,
)

from config import DATA_DIR, EVIDENCE_DIR, load_config
from prompts import PROMPT_V1, PROMPT_V2
from qa_pairs import QA_PAIRS
from rag_utils import build_vectorstore, format_docs, get_embeddings, get_llm


warnings.filterwarnings("ignore")

PROMPTS = {
    "v1": PROMPT_V1,
    "v2": PROMPT_V2,
}

RAG_OUTPUT_PATHS = {
    "v1": DATA_DIR / "rag_outputs_v1_grounded_v2.json",
    "v2": DATA_DIR / "rag_outputs_v2_grounded_v2.json",
}


def run_rag(retriever, llm, prompt, question: str) -> dict:
    docs = retriever.invoke(question)
    contexts = [doc.page_content for doc in docs]
    answer = (prompt | llm | StrOutputParser()).invoke(
        {"context": format_docs(docs), "question": question}
    )
    return {"answer": answer, "contexts": contexts}


def collect_rag_outputs(vectorstore, prompt_version: str, sample_size: int | None = None) -> list[dict]:
    qa_pairs = QA_PAIRS[:sample_size] if sample_size else QA_PAIRS
    cache_path = RAG_OUTPUT_PATHS[prompt_version]
    if sample_size:
        cache_path = DATA_DIR / f"rag_outputs_{prompt_version}_smoke_{sample_size}.json"
    results = []
    if cache_path.exists():
        results = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(results) == len(qa_pairs):
            print(f"\nLoading cached RAG outputs for prompt {prompt_version}: {cache_path}")
            return results
        print(
            f"\nResuming prompt {prompt_version} from cached "
            f"{len(results)}/{len(qa_pairs)} outputs"
        )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 6})
    llm = get_llm(temperature=0.0)
    prompt = PROMPTS[prompt_version]

    print(f"\nRunning {len(qa_pairs)} questions with prompt {prompt_version}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for i, qa in enumerate(qa_pairs[len(results) :], len(results) + 1):
        out = run_rag(retriever, llm, prompt, qa["question"])
        results.append(
            {
                "question": qa["question"],
                "reference": qa["reference"],
                "answer": out["answer"],
                "contexts": out["contexts"],
            }
        )
        cache_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[{i:02d}/{len(qa_pairs)}] {qa['question']}")
    return results


def build_ragas_dataset(rag_results: list[dict]) -> EvaluationDataset:
    samples = [
        SingleTurnSample(
            user_input=item["question"],
            response=item["answer"],
            retrieved_contexts=item["contexts"],
            reference=item["reference"],
        )
        for item in rag_results
    ]
    return EvaluationDataset(samples=samples)


def _metric_mean(result, key: str) -> float:
    raw = result[key]
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if not isinstance(raw, list):
        raw = [raw]
    values = []
    for value in raw:
        if value is None:
            continue
        value = float(value)
        if not math.isnan(value):
            values.append(value)
    return float(np.mean(values)) if values else 0.0


def run_ragas_eval(rag_results: list[dict], version: str) -> dict[str, float]:
    print(f"\nRunning RAGAS evaluation for prompt {version}")
    dataset = build_ragas_dataset(rag_results)
    ragas_llm = LangchainLLMWrapper(get_llm(temperature=0.0))
    ragas_embeddings = LangchainEmbeddingsWrapper(get_embeddings())
    metrics = [
        _Faithfulness(llm=ragas_llm),
        _ResponseRelevancy(llm=ragas_llm, embeddings=ragas_embeddings, strictness=1),
        _LLMContextRecall(llm=ragas_llm),
        _LLMContextPrecisionWithReference(name="context_precision", llm=ragas_llm),
    ]
    result = evaluate(
        dataset,
        metrics=metrics,
    )
    scores = {
        "faithfulness": _metric_mean(result, "faithfulness"),
        "answer_relevancy": _metric_mean(result, "answer_relevancy"),
        "context_recall": _metric_mean(result, "context_recall"),
        "context_precision": _metric_mean(result, "context_precision"),
    }
    for metric, score in scores.items():
        print(f"{metric:20s}: {score:.4f}")
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-size", type=int, help="Evaluate only the first N QA pairs")
    parser.add_argument("--force-rag", action="store_true", help="Delete cached RAG outputs before running")
    args = parser.parse_args()

    load_config(require_langsmith=True, require_openai=True)
    print("=" * 60)
    print("Step 3: RAGAS Evaluation")
    print("=" * 60)

    if args.force_rag:
        for path in RAG_OUTPUT_PATHS.values():
            if path.exists():
                path.unlink()
        if args.sample_size:
            for version in ["v1", "v2"]:
                path = DATA_DIR / f"rag_outputs_{version}_smoke_{args.sample_size}.json"
                if path.exists():
                    path.unlink()

    vectorstore = build_vectorstore()
    v1_results = collect_rag_outputs(vectorstore, "v1", args.sample_size)
    v2_results = collect_rag_outputs(vectorstore, "v2", args.sample_size)

    v1_scores = run_ragas_eval(v1_results, "v1")
    v2_scores = run_ragas_eval(v2_results, "v2")

    print("\nMetric comparison")
    print("-" * 60)
    for metric in ["faithfulness", "answer_relevancy", "context_recall", "context_precision"]:
        winner = "V1" if v1_scores[metric] > v2_scores[metric] else "V2"
        print(f"{metric:20s}: V1={v1_scores[metric]:.4f}  V2={v2_scores[metric]:.4f}  winner={winner}")

    best_faithfulness = max(v1_scores["faithfulness"], v2_scores["faithfulness"])
    target_met = best_faithfulness >= 0.8
    print(f"\nTarget met: {target_met} (best faithfulness={best_faithfulness:.4f})")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    report_path = DATA_DIR / "ragas_report.json"
    evidence_report_path = EVIDENCE_DIR / "03_ragas_report.json"
    report = {
        "prompt_v1_scores": v1_scores,
        "prompt_v2_scores": v2_scores,
        "best_faithfulness": best_faithfulness,
        "target_met": target_met,
        "analysis": (
            "V1 and V2 were both revised to be source-grounded. V1 uses a concise "
            "paragraph style, while V2 uses a two-line Core idea/Grounding format. "
            "The intent is to preserve prompt version differences while avoiding "
            "unsupported advice or external examples."
        ),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    shutil.copyfile(report_path, evidence_report_path)
    print(f"Saved {report_path}")
    print(f"Copied {evidence_report_path}")


if __name__ == "__main__":
    main()
