import argparse
import json
import os
import re
from typing import Dict, List


COLORS = (
    "black", "white", "red", "blue", "green", "yellow", "gray", "grey",
    "brown", "pink", "purple", "orange", "beige", "dark", "light",
)
STABLE_WORDS = (
    "man", "woman", "male", "female", "boy", "girl", "person", "hair",
    "hat", "cap", "glasses", "shirt", "t-shirt", "tee", "jacket", "coat",
    "hoodie", "sweater", "dress", "skirt", "pants", "trousers", "jeans",
    "shorts", "shoes", "sneakers", "boots", "bag", "backpack", "handbag",
    "purse", "accessory", "helmet", "scarf",
) + COLORS
VIEW_PATTERNS = (
    r"\bfrom the back\b",
    r"\bfrom behind\b",
    r"\bside view\b",
    r"\bfront view\b",
    r"\bwalking away\b",
    r"\bwalking toward[s]?\b",
    r"\bwalking\b",
    r"\brunning\b",
    r"\bstanding\b",
    r"\bsitting\b",
    r"\bnear\b.*",
    r"\bon the street\b",
    r"\bin the background\b",
    r"\bbackground\b.*",
    r"\boccluded\b",
    r"\bpartially visible\b",
    r"\blighting\b.*",
    r"\bshadow[s]?\b",
    r"\bcamera\b.*",
)


def pick_summary(value) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for key in ("stable_summary", "summary", "text", "answer", "caption"):
            text = value.get(key)
            if isinstance(text, str) and text.strip():
                return text.strip()
        dialogue = value.get("dialogue")
        if dialogue:
            return pick_summary(dialogue)
    if isinstance(value, list):
        for item in reversed(value):
            text = pick_summary(item)
            if text:
                return text
    return ""


def clean_view_cues(text: str) -> str:
    text = " ".join((text or "").split())
    for pattern in VIEW_PATTERNS:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+[,;]\s+", ", ", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip(" ,.;")


def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?;])\s+|,\s+(?=(?:wearing|with|has|carrying|in)\b)", text)
    return [p.strip(" .;") for p in parts if p.strip(" .;")]


def stable_summary_from_text(text: str) -> str:
    cleaned = clean_view_cues(text)
    stable_parts = []
    for sent in split_sentences(cleaned):
        low = sent.lower()
        if any(re.search(pattern, low) for pattern in VIEW_PATTERNS):
            continue
        if any(word in low for word in STABLE_WORDS):
            stable_parts.append(sent)
    if not stable_parts and cleaned:
        stable_parts = [cleaned]
    return ". ".join(stable_parts).strip(" .") + ("." if stable_parts else "")


def extract_attributes(text: str) -> Dict[str, str]:
    low = text.lower()
    attrs = {"gender": "", "hair": "", "upper": "", "lower": "", "shoes": "", "accessory": ""}
    if any(w in low for w in ("woman", "female", "girl")):
        attrs["gender"] = "female"
    elif any(w in low for w in ("man", "male", "boy")):
        attrs["gender"] = "male"
    for key, words in {
        "hair": ("hair",),
        "upper": ("shirt", "t-shirt", "jacket", "coat", "hoodie", "sweater", "dress"),
        "lower": ("pants", "trousers", "jeans", "shorts", "skirt"),
        "shoes": ("shoes", "sneakers", "boots"),
        "accessory": ("bag", "backpack", "handbag", "purse", "hat", "cap", "glasses", "scarf"),
    }.items():
        hits = [w for w in words if w in low]
        if hits:
            attrs[key] = ", ".join(hits)
    return attrs


def make_aug_list(stable_summary: str, attrs: Dict[str, str], num_aug: int) -> List[str]:
    stable_summary = stable_summary.strip()
    phrases = [p for p in split_sentences(stable_summary) if p]
    variants = []
    if stable_summary:
        variants.append(stable_summary)
    if phrases:
        variants.append(". ".join(reversed(phrases)).strip(" .") + ".")
    attr_values = [v for v in attrs.values() if v]
    if attr_values:
        variants.append("Identity attributes include " + ", ".join(attr_values) + ".")
    if phrases:
        variants.append("The person is described by stable clothing and accessories: " + "; ".join(phrases) + ".")

    out = []
    seen = set()
    for text in variants:
        text = " ".join(text.split())
        if text and text not in seen:
            seen.add(text)
            out.append(text)
        if len(out) >= num_aug:
            break
    return out


def iter_items(data):
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                yield item
    elif isinstance(data, dict):
        if isinstance(data.get("items"), list):
            for item in data["items"]:
                if isinstance(item, dict):
                    yield item
        else:
            for key, value in data.items():
                if isinstance(value, dict):
                    item = dict(value)
                    item.setdefault("image_id", key)
                    yield item


def build_vi_rda(input_json: str, output_json: str, num_aug: int):
    with open(input_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    output = []
    for item in iter_items(data):
        image_id = item.get("image_id") or item.get("img_id") or item.get("file_path") or item.get("img_path") or item.get("path") or ""
        summary = pick_summary(item)
        caption = item.get("caption", "") if isinstance(item.get("caption"), str) else ""
        stable_summary = stable_summary_from_text(summary or caption)
        attrs = extract_attributes(stable_summary)
        output.append({
            "image_id": image_id,
            "pid": item.get("pid", item.get("id", -1)),
            "caption": caption,
            "summary": summary,
            "stable_summary": stable_summary,
            "stable_attributes": attrs,
            "summary_aug_list": make_aug_list(stable_summary, attrs, num_aug),
        })

    os.makedirs(os.path.dirname(os.path.abspath(output_json)) or ".", exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    return len(output)


def main():
    parser = argparse.ArgumentParser(description="Build rule-based VI-RDA training JSON.")
    parser.add_argument("--input_json", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--num_aug", type=int, default=3)
    args = parser.parse_args()
    count = build_vi_rda(args.input_json, args.output_json, args.num_aug)
    print(f"Wrote {count} VI-RDA items to {args.output_json}")


if __name__ == "__main__":
    main()
