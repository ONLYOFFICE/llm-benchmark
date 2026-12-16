"""Evaluate document layout recognition on DocLayNet v1.2 with a vision-language model.

DocLayNet: https://huggingface.co/datasets/docling-project/DocLayNet-v1.2
Pages of business documents (financial reports, manuals, laws, tenders, patents,
scientific articles) rendered as 1025x1025 images, with human-annotated boxes of
11 element classes.

The model gets one page image per request and returns every layout element with
its type and bounding box. Boxes are matched to the ground truth greedily by IoU.

Metrics:
  per class precision / recall / F1 at IoU >= 0.5 (type and box must match);
  micro F1 and macro F1 over classes;
  detection F1 - box matches regardless of the type;
  type accuracy - share of detected boxes (IoU >= 0.5) with the correct type.

The server must expose an OpenAI-compatible /v1/chat/completions endpoint with
image input (vLLM with a multimodal model, or llama-server with --mmproj).
"""

import argparse
import asyncio
import base64
import io
import json
import random
import re
import statistics
import sys
import time
from collections import Counter, defaultdict

from datasets import load_dataset
from openai import AsyncOpenAI

# DocLayNet COCO category ids.
CLASSES = {
    1: "caption",
    2: "footnote",
    3: "formula",
    4: "list_item",
    5: "page_footer",
    6: "page_header",
    7: "picture",
    8: "section_header",
    9: "table",
    10: "text",
    11: "title",
}
ALIASES = {
    "paragraph": "text", "body_text": "text", "list": "list_item", "listitem": "list_item",
    "figure": "picture", "image": "picture", "chart": "picture", "heading": "section_header",
    "header": "page_header", "footer": "page_footer", "page_number": "page_footer",
    "equation": "formula", "figure_caption": "caption", "table_caption": "caption",
}

SYSTEM_PROMPT = """You are a document layout analysis engine. The input is an image of one document page.
Find every layout element on the page and return its type and bounding box.

Element types:
- title: the main title of the whole document
- section_header: a heading of a chapter, section or subsection
- text: a regular paragraph of text
- list_item: one item of a bulleted or numbered list (each item is a separate element)
- table: a table, including all its rows and cells, as one element
- picture: a figure, chart, diagram, photo, logo or other graphic
- caption: a caption of a table or a picture
- formula: a mathematical formula displayed on its own line
- footnote: a footnote at the bottom of the page
- page_header: running header at the top of the page (document name, chapter name, page number)
- page_footer: running footer at the bottom of the page (page number, copyright)

Bounding box: [x1, y1, x2, y2] in coordinates normalized to 0-1000, where (0, 0) is the top-left and (1000, 1000) is the bottom-right corner of the image.

Return only valid JSON in the format:
{"elements": [{"type": "section_header", "bbox": [80, 120, 600, 150]}, {"type": "text", "bbox": [80, 160, 920, 300]}]}"""


def to_xyxy(bbox):
    x, y, w, h = bbox
    return [x, y, x + w, y + h]


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def greedy_match(preds, gts, threshold, same_class):
    """Match predictions to ground truth by descending IoU; return list of (pred_i, gt_i)."""
    pairs = []
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            if same_class and p["type"] != g["type"]:
                continue
            value = iou(p["bbox"], g["bbox"])
            if value >= threshold:
                pairs.append((value, i, j))
    pairs.sort(reverse=True)
    used_p, used_g, matches = set(), set(), []
    for _, i, j in pairs:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        matches.append((i, j))
    return matches


def load_pages(split, limit, seed, streaming):
    if streaming:
        rows = load_dataset("docling-project/DocLayNet-v1.2", split=split, streaming=True)
        selected = list(rows.take(limit or 50))
    else:
        rows = load_dataset("docling-project/DocLayNet-v1.2", split=split)
        rows = rows.remove_columns([c for c in ("pdf", "pdf_cells", "segmentation") if c in rows.column_names])
        by_category = defaultdict(list)
        for index, meta in enumerate(rows["metadata"]):
            by_category[meta["doc_category"]].append(index)
        rng = random.Random(seed)
        for indices in by_category.values():
            rng.shuffle(indices)
        # Round-robin over document categories, so every category is represented.
        order = []
        while any(by_category.values()):
            for category in sorted(by_category):
                if by_category[category]:
                    order.append(by_category[category].pop())
        selected = [rows[i] for i in (order[:limit] if limit else order)]

    pages = []
    for row in selected:
        image = row["image"].convert("RGB")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        gts = [
            {"type": CLASSES[c], "bbox": to_xyxy(b)}
            for b, c in zip(row["bboxes"], row["category_id"])
            if c in CLASSES
        ]
        pages.append({
            "page_id": row["metadata"]["page_hash"],
            "doc_category": row["metadata"]["doc_category"],
            "width": image.width,
            "height": image.height,
            "image_b64": base64.b64encode(buffer.getvalue()).decode(),
            "gt": gts,
        })
    return pages


def parse_elements(content, width, height, coords):
    content = (content or "").strip()
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content)
    match = re.search(r"[\[{].*[\]}]", content, re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    items = data.get("elements") if isinstance(data, dict) else data
    if not isinstance(items, list):
        return None
    elements = []
    for item in items:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("type", "")).strip().lower().replace("-", "_").replace(" ", "_")
        kind = ALIASES.get(kind, kind)
        bbox = item.get("bbox") or item.get("bbox_2d")
        if kind not in CLASSES.values() or not isinstance(bbox, list) or len(bbox) != 4:
            continue
        try:
            x1, y1, x2, y2 = (float(v) for v in bbox)
        except (TypeError, ValueError):
            continue
        if coords == "norm1000":
            x1, x2 = x1 * width / 1000, x2 * width / 1000
            y1, y2 = y1 * height / 1000, y2 * height / 1000
        elements.append({"type": kind, "bbox": [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]})
    return elements


async def recognize(client, args, page, semaphore):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{page['image_b64']}"}},
            {"type": "text", "text": "Find all layout elements on this page."},
        ]},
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
        except Exception as error:  # noqa: BLE001 - keep evaluating other pages
            return {"page_id": page["page_id"], "error": str(error)}
        latency = time.perf_counter() - started
    usage = response.usage
    return {
        "page_id": page["page_id"],
        "latency_s": latency,
        "prompt_tokens": usage.prompt_tokens if usage else None,
        "completion_tokens": usage.completion_tokens if usage else None,
        "finish_reason": response.choices[0].finish_reason,
        "content": response.choices[0].message.content,
    }


def ratio(a, b):
    return a / b if b else 0.0


def f1(p, r):
    return ratio(2 * p * r, p + r)


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", help="Server URL, e.g. http://host:8000/v1")
    parser.add_argument("--model", help="Model name as served")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=300, help="Number of pages, 0 = all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--streaming", action="store_true", help="Take the first pages without downloading the split")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--coords", choices=["norm1000", "pixel"], default="norm1000",
                        help="Coordinate system of the boxes the model returns")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--rescore", help="Score saved *_predictions.jsonl instead of querying a server")
    parser.add_argument("--output", default="layout_eval")
    args = parser.parse_args()
    if not args.rescore and not (args.base_url and args.model):
        parser.error("--base-url and --model are required unless --rescore is given")

    if args.rescore:
        with open(args.rescore, encoding="utf-8") as f:
            results = [json.loads(line) for line in f]
        pages = {r["page_id"]: r["page"] for r in results}
        wall_time = 0.0
    else:
        page_list = load_pages(args.split, args.limit, args.seed, args.streaming)
        print(f"DocLayNet {args.split}: {len(page_list)} pages, {dict(Counter(p['doc_category'] for p in page_list))}", flush=True)
        client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key, timeout=1800)
        semaphore = asyncio.Semaphore(args.concurrency)
        started = time.perf_counter()
        results = await asyncio.gather(*(recognize(client, args, p, semaphore) for p in page_list))
        wall_time = time.perf_counter() - started
        pages = {p["page_id"]: {k: v for k, v in p.items() if k != "image_b64"} for p in page_list}

    tp, fp, fn = Counter(), Counter(), Counter()
    det_tp = det_pred = det_gt = 0
    confusion = Counter()
    errors = invalid_json = truncated = 0
    category_scores = defaultdict(lambda: [0, 0, 0])  # doc_category -> [tp, pred, gt]
    with open(f"{args.output}_predictions.jsonl", "w", encoding="utf-8") as out:
        for r in results:
            page = pages[r["page_id"]]
            r["page"] = page
            if "error" in r:
                errors += 1
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
                continue
            if r.get("finish_reason") == "length":
                truncated += 1
            preds = parse_elements(r["content"], page["width"], page["height"], args.coords)
            if preds is None:
                invalid_json += 1
                preds = []
            gts = page["gt"]

            matches = greedy_match(preds, gts, args.iou, same_class=True)
            for i, j in matches:
                tp[gts[j]["type"]] += 1
            matched_p = {i for i, _ in matches}
            matched_g = {j for _, j in matches}
            for i, p in enumerate(preds):
                if i not in matched_p:
                    fp[p["type"]] += 1
            for j, g in enumerate(gts):
                if j not in matched_g:
                    fn[g["type"]] += 1
            category = category_scores[page["doc_category"]]
            category[0] += len(matches)
            category[1] += len(preds)
            category[2] += len(gts)

            agnostic = greedy_match(preds, gts, args.iou, same_class=False)
            det_tp += len(agnostic)
            det_pred += len(preds)
            det_gt += len(gts)
            for i, j in agnostic:
                if preds[i]["type"] != gts[j]["type"]:
                    confusion[(gts[j]["type"], preds[i]["type"])] += 1
            r["elements"] = preds
            out.write(json.dumps(r, ensure_ascii=False) + "\n")

    per_class = {}
    for name in CLASSES.values():
        p = ratio(tp[name], tp[name] + fp[name])
        rc = ratio(tp[name], tp[name] + fn[name])
        per_class[name] = {"precision": round(p, 4), "recall": round(rc, 4), "f1": round(f1(p, rc), 4),
                           "gt": tp[name] + fn[name], "pred": tp[name] + fp[name]}
    present = [c for c in per_class.values() if c["gt"] > 0]
    micro_p = ratio(sum(tp.values()), sum(tp.values()) + sum(fp.values()))
    micro_r = ratio(sum(tp.values()), sum(tp.values()) + sum(fn.values()))
    det_p, det_r = ratio(det_tp, det_pred), ratio(det_tp, det_gt)
    ok = [r for r in results if "error" not in r]
    metrics = {
        "pages": len(results),
        "errors": errors,
        "invalid_json": invalid_json,
        "truncated": truncated,
        "iou_threshold": args.iou,
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "micro_f1": f1(micro_p, micro_r),
        "macro_f1": statistics.mean(c["f1"] for c in present) if present else 0.0,
        "detection_f1": f1(det_p, det_r),
        "type_accuracy": ratio(det_tp - sum(confusion.values()), det_tp),
        "per_class": per_class,
        "f1_by_doc_category": {k: round(f1(ratio(v[0], v[1]), ratio(v[0], v[2])), 4) for k, v in sorted(category_scores.items())},
        "top_confusions": [f"{g} -> {p}: {n}" for (g, p), n in confusion.most_common(8)],
        "wall_time_s": wall_time,
        "pages_per_minute": ratio(len(ok) * 60, wall_time) if wall_time else None,
        "mean_latency_s": statistics.mean(r["latency_s"] for r in ok) if ok else None,
        "mean_prompt_tokens": statistics.mean(r["prompt_tokens"] for r in ok if r.get("prompt_tokens")) if ok else None,
        "mean_completion_tokens": statistics.mean(r["completion_tokens"] for r in ok if r.get("completion_tokens")) if ok else None,
        "settings": {k: v for k, v in vars(args).items() if k != "api_key"},
    }
    with open(f"{args.output}_metrics.json", "w", encoding="utf-8") as out:
        json.dump(metrics, out, indent=2, ensure_ascii=False)

    speed = (f"{metrics['pages_per_minute']:.1f}" if metrics["pages_per_minute"] else "n/a")
    lines = [
        f"## DocLayNet layout recognition (IoU >= {args.iou})",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Pages | {len(results)} (errors {errors}, invalid JSON {invalid_json}, truncated {truncated}) |",
        f"| F1, type and box (micro / macro) | {metrics['micro_f1']:.3f} / {metrics['macro_f1']:.3f} |",
        f"| Detection F1, box only | {metrics['detection_f1']:.3f} |",
        f"| Type accuracy on detected boxes | {metrics['type_accuracy']:.3f} |",
        f"| Pages per minute | {speed} |",
        f"| Mean latency, s | {metrics['mean_latency_s'] or 0:.1f} |",
        f"| Mean prompt / completion tokens | {metrics['mean_prompt_tokens'] or 0:.0f} / {metrics['mean_completion_tokens'] or 0:.0f} |",
        "",
        "| Class | Precision | Recall | F1 | GT boxes |",
        "|---|---|---|---|---|",
    ]
    for name, c in per_class.items():
        lines.append(f"| {name} | {c['precision']:.2f} | {c['recall']:.2f} | {c['f1']:.2f} | {c['gt']} |")
    lines += [
        "",
        "F1 by document category: " + ", ".join(f"{k} {v:.2f}" for k, v in metrics["f1_by_doc_category"].items()),
        "",
        "Top confusions (ground truth -> predicted): " + "; ".join(metrics["top_confusions"]),
    ]
    summary = "\n".join(lines) + "\n"
    with open(f"{args.output}_summary.md", "w", encoding="utf-8") as out:
        out.write(summary)
    print(summary)
    if errors == len(results):
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
