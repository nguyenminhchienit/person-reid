import json
import os
from typing import Dict, List, Optional


def _norm_key(value) -> str:
    if value is None:
        return ""
    value = str(value).strip()
    if not value:
        return ""
    return os.path.normpath(value).replace("\\", "/")


def _as_text_list(value, limit: int) -> List[str]:
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, list):
        values = value
    else:
        values = []
    out = []
    for text in values:
        if isinstance(text, str):
            text = " ".join(text.split())
            if text:
                out.append(text)
        if limit > 0 and len(out) >= limit:
            break
    return out


def _add_key(index: Dict[str, List[str]], key: str, values: List[str]):
    key = _norm_key(key)
    if key and values:
        index[key] = values
        base = os.path.basename(key)
        stem = os.path.splitext(base)[0]
        index[base] = values
        if stem:
            index[stem] = values


def _item_aug_list(item: dict, limit: int) -> List[str]:
    aug_list = _as_text_list(item.get("summary_aug_list"), limit)
    if aug_list:
        return aug_list
    for key in ("stable_summary", "summary", "caption"):
        fallback = _as_text_list(item.get(key), 1)
        if fallback:
            return fallback
    return []


def build_vi_rda_index(json_path: Optional[str], num_aug: int = 3) -> Dict[str, List[str]]:
    if not json_path or not os.path.isfile(json_path):
        return {}

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        if isinstance(data.get("items"), list):
            items = data["items"]
        else:
            items = []
            for key, value in data.items():
                if isinstance(value, dict):
                    item = dict(value)
                    item.setdefault("image_id", key)
                    items.append(item)
    elif isinstance(data, list):
        items = data
    else:
        items = []

    index: Dict[str, List[str]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        aug_list = _item_aug_list(item, num_aug)
        if not aug_list:
            continue

        for key in ("image_id", "img_id", "image", "file_path", "img_path", "image_path", "path"):
            _add_key(index, item.get(key, ""), aug_list)

    return index


def lookup_vi_rda_aug(index: Dict[str, List[str]], image_id, img_path: str):
    if not index:
        return []
    candidates = [
        _norm_key(image_id),
        _norm_key(img_path),
        os.path.basename(_norm_key(img_path)),
        os.path.splitext(os.path.basename(_norm_key(img_path)))[0],
    ]
    if img_path:
        norm_path = _norm_key(img_path)
        if "imgs/" in norm_path:
            rel = norm_path.split("imgs/", 1)[1]
            candidates.append(rel)
            candidates.append(os.path.splitext(rel)[0])

    seen = set()
    for key in candidates:
        if not key or key in seen:
            continue
        seen.add(key)
        if key in index:
            return index[key]
    return []
