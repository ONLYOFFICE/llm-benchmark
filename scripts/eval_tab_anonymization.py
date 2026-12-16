"""Evaluate document anonymization quality on the Text Anonymization Benchmark (TAB).

TAB: https://huggingface.co/datasets/ildpil/text-anonymization-benchmark
ECHR court judgments annotated by legal experts. For each document the task is to
protect the identity of one person (the applicant). Every annotated mention is
marked as a DIRECT identifier, a QUASI identifier or NO_MASK.

The model gets one whole document per request and returns the exact text spans
to mask. Every occurrence of a returned span in the document is masked.

Metrics (mention level, close to the TAB paper):
  recall_direct / recall_quasi - share of DIRECT / QUASI mentions whose letters
      and digits are all masked (titles like "Mr" before a name are not
      required); computed per annotator, then averaged.
  precision - share of predicted occurrences that overlap a mention which at
      least one annotator marked DIRECT or QUASI.
  f1 - harmonic mean of precision and recall over DIRECT + QUASI mentions.

The server must expose an OpenAI-compatible /v1/chat/completions endpoint
(vLLM or llama-server).
"""

import argparse
import asyncio
import json
import re
import statistics
import sys
import time
from collections import defaultdict

from datasets import load_dataset
from openai import AsyncOpenAI

MASK_TYPES = ("DIRECT", "QUASI")

SYSTEM_PROMPT = """You are a document anonymization engine for court judgments.
Your goal is to protect the identity of the person named in the task, so that a reader cannot find out who that person is.

Mark for masking every text span that is:
- a direct identifier: names of people, application or case numbers, addresses, phone numbers, e-mails, ID numbers;
- a quasi identifier: information that together with other details could re-identify the person or other individuals, such as specific dates, places and locations, names of organizations, courts and institutions involved in the person's case, nationality, ethnicity, profession, age, amounts of money and other quantities, and other specific details.

Do not mark:
- the respondent State and its government;
- the European Court of Human Rights, the European Commission of Human Rights, the Convention and its Articles;
- generic legal terms, generic roles ("the applicant", "the Government", "the prosecutor") and very general time references ("March", "today").

Return only valid JSON in the format {"spans": ["...", "..."]}.
Each span must be copied exactly as it appears in the document, without changes. List each distinct span once."""


def letters_and_digits(text, start, end):
    """Character positions inside [start, end) that are letters or digits."""
    return {i for i in range(start, end) if text[i].isalnum()}


# Titles and honorifics before a name do not identify a person, so a mention
# like "Mr Galip Yalman" counts as masked when "Galip Yalman" is masked.
TITLES = re.compile(
    r"^(?:(?:Mr|Mrs|Ms|Miss|Messrs|Mmes|Dr|Prof|Professor|Doctor|Judge|Lord|Lady|Sir|Dame|"
    r"Captain|Colonel|General|Major|Lieutenant|Sergeant|Father|Sister)\.?\s+)+"
)


def required_positions(text, start, end, entity_type):
    """Positions of a gold mention that must be masked for it to count as masked."""
    if entity_type == "PERSON":
        prefix = TITLES.match(text[start:end])
        if prefix and prefix.end() < end - start:
            start += prefix.end()
    return letters_and_digits(text, start, end)


def load_documents(split, limit):
    rows = load_dataset("ildpil/text-anonymization-benchmark", split=split)
    docs = {}
    for row in rows:
        doc = docs.setdefault(row["doc_id"], {
            "doc_id": row["doc_id"],
            "text": row["text"],
            "task": row["task"],
            "annotators": {},
        })
        doc["annotators"][row["annotator_id"]] = row["entity_mentions"]
    result = list(docs.values())
    return result[:limit] if limit else result


def parse_spans(content):
    content = (content or "").strip()
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content)
    match = re.search(r"\{.*\}", content, re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    spans = data.get("spans") if isinstance(data, dict) else None
    if not isinstance(spans, list):
        return None
    return [s for s in spans if isinstance(s, str) and s.strip()]


def mask_positions(text, spans):
    """Mask every occurrence of every span; return masked positions and occurrences."""
    masked = set()
    occurrences = []
    for span in set(spans):
        for m in re.finditer(re.escape(span), text):
            occurrences.append((m.start(), m.end()))
            masked.update(range(m.start(), m.end()))
    return masked, occurrences


def score_document(doc, spans):
    text = doc["text"]
    masked, occurrences = mask_positions(text, spans)

    # Recall per annotator.
    per_type = defaultdict(lambda: [0, 0])  # identifier_type -> [masked, total]
    per_entity = defaultdict(lambda: [0, 0])  # entity_type -> [masked, total]
    annotators = doc["annotators"]
    for mentions in annotators.values():
        for m in mentions:
            if m["identifier_type"] not in MASK_TYPES:
                continue
            chars = required_positions(text, m["start_offset"], m["end_offset"], m["entity_type"])
            hit = 1 if chars and chars <= masked else 0
            per_type[m["identifier_type"]][0] += hit / len(annotators)
            per_type[m["identifier_type"]][1] += 1 / len(annotators)
            per_entity[m["entity_type"]][0] += hit / len(annotators)
            per_entity[m["entity_type"]][1] += 1 / len(annotators)

    # Precision against the union of all annotators.
    gold_chars = set()
    for mentions in annotators.values():
        for m in mentions:
            if m["identifier_type"] in MASK_TYPES:
                gold_chars |= letters_and_digits(text, m["start_offset"], m["end_offset"])
    correct = sum(1 for s, e in occurrences if letters_and_digits(text, s, e) & gold_chars)

    return {
        "per_type": {k: list(v) for k, v in per_type.items()},
        "per_entity": {k: list(v) for k, v in per_entity.items()},
        "occurrences": len(occurrences),
        "correct_occurrences": correct,
        "spans_not_found": sum(1 for s in set(spans) if s not in text),
    }


async def annotate(client, args, doc, semaphore):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{doc['task'].replace('Annotate the document to anonymise', 'Anonymize the document to protect')}\n\nDocument:\n{doc['text']}"},
    ]
    extra_body = {"chat_template_kwargs": {"enable_thinking": args.enable_thinking}}
    async with semaphore:
        started = time.perf_counter()
        try:
            response = await client.chat.completions.create(
                model=args.model,
                messages=messages,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                extra_body=extra_body,
            )
        except Exception as error:  # noqa: BLE001 - keep evaluating other documents
            return {"doc_id": doc["doc_id"], "error": str(error)}
        latency = time.perf_counter() - started
    content = response.choices[0].message.content
    usage = response.usage
    return {
        "doc_id": doc["doc_id"],
        "latency_s": latency,
        "prompt_tokens": usage.prompt_tokens if usage else None,
        "completion_tokens": usage.completion_tokens if usage else None,
        "finish_reason": response.choices[0].finish_reason,
        "content": content,
        "spans": parse_spans(content),
    }


def ratio(a, b):
    return a / b if b else 0.0


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", help="Server URL, e.g. http://host:8000/v1")
    parser.add_argument("--model", help="Model name as served")
    parser.add_argument("--rescore", help="Score saved *_predictions.jsonl instead of querying a server")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=0, help="Number of documents, 0 = all")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--output", default="tab_eval")
    args = parser.parse_args()
    if not args.rescore and not (args.base_url and args.model):
        parser.error("--base-url and --model are required unless --rescore is given")

    docs = load_documents(args.split, args.limit)
    print(f"TAB {args.split}: {len(docs)} documents", flush=True)

    if args.rescore:
        with open(args.rescore, encoding="utf-8") as f:
            saved = [json.loads(line) for line in f]
        results = [{k: v for k, v in r.items() if k != "score"} for r in saved]
        ids = {r["doc_id"] for r in results}
        docs = [d for d in docs if d["doc_id"] in ids]
        wall_time = 0.0
    else:
        client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key, timeout=1800)
        semaphore = asyncio.Semaphore(args.concurrency)
        started = time.perf_counter()
        results = await asyncio.gather(*(annotate(client, args, d, semaphore) for d in docs))
        wall_time = time.perf_counter() - started

    by_id = {d["doc_id"]: d for d in docs}
    totals_type = defaultdict(lambda: [0.0, 0.0])
    totals_entity = defaultdict(lambda: [0.0, 0.0])
    occurrences = correct = not_found = 0
    errors = invalid_json = truncated = 0
    with open(f"{args.output}_predictions.jsonl", "w", encoding="utf-8") as out:
        for r in results:
            if "error" in r:
                errors += 1
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
                continue
            if r["finish_reason"] == "length":
                truncated += 1
            if r["spans"] is None:
                invalid_json += 1
                r["spans"] = []
            score = score_document(by_id[r["doc_id"]], r["spans"])
            r["score"] = score
            for k, (hit, total) in score["per_type"].items():
                totals_type[k][0] += hit
                totals_type[k][1] += total
            for k, (hit, total) in score["per_entity"].items():
                totals_entity[k][0] += hit
                totals_entity[k][1] += total
            occurrences += score["occurrences"]
            correct += score["correct_occurrences"]
            not_found += score["spans_not_found"]
            out.write(json.dumps(r, ensure_ascii=False) + "\n")

    ok = [r for r in results if "error" not in r]
    hit_all = sum(totals_type[t][0] for t in MASK_TYPES)
    total_all = sum(totals_type[t][1] for t in MASK_TYPES)
    precision = ratio(correct, occurrences)
    recall = ratio(hit_all, total_all)
    metrics = {
        "documents": len(docs),
        "errors": errors,
        "invalid_json": invalid_json,
        "truncated": truncated,
        "recall_direct": ratio(*totals_type["DIRECT"]),
        "recall_quasi": ratio(*totals_type["QUASI"]),
        "recall": recall,
        "precision": precision,
        "f1": ratio(2 * precision * recall, precision + recall),
        "recall_by_entity_type": {k: round(ratio(*v), 4) for k, v in sorted(totals_entity.items())},
        "spans_not_found_in_text": not_found,
        "wall_time_s": wall_time,
        "docs_per_minute": ratio(len(ok) * 60, wall_time),
        "mean_latency_s": statistics.mean(r["latency_s"] for r in ok) if ok else None,
        "mean_prompt_tokens": statistics.mean(r["prompt_tokens"] for r in ok if r["prompt_tokens"]) if ok else None,
        "mean_completion_tokens": statistics.mean(r["completion_tokens"] for r in ok if r["completion_tokens"]) if ok else None,
        "settings": {k: v for k, v in vars(args).items() if k != "api_key"},
    }
    with open(f"{args.output}_metrics.json", "w", encoding="utf-8") as out:
        json.dump(metrics, out, indent=2, ensure_ascii=False)

    lines = [
        "## TAB anonymization quality",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Documents | {len(docs)} (errors {errors}, invalid JSON {invalid_json}, truncated {truncated}) |",
        f"| Recall DIRECT | {metrics['recall_direct']:.3f} |",
        f"| Recall QUASI | {metrics['recall_quasi']:.3f} |",
        f"| Precision | {precision:.3f} |",
        f"| F1 | {metrics['f1']:.3f} |",
        f"| Docs per minute | {metrics['docs_per_minute']:.1f} |",
        f"| Mean latency, s | {metrics['mean_latency_s'] or 0:.1f} |",
        f"| Mean prompt / completion tokens | {metrics['mean_prompt_tokens'] or 0:.0f} / {metrics['mean_completion_tokens'] or 0:.0f} |",
        "",
        "Recall by entity type: " + ", ".join(f"{k} {v:.2f}" for k, v in metrics["recall_by_entity_type"].items()),
    ]
    summary = "\n".join(lines) + "\n"
    with open(f"{args.output}_summary.md", "w", encoding="utf-8") as out:
        out.write(summary)
    print(summary)
    if errors == len(docs):
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
