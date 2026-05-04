from __future__ import annotations

import re
import time
import unicodedata
import warnings
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from isolate_steps import Judge, try_really_hard_to_parse_json, split_into_sentences
from multipass_prompts import (
    ATTRIBUTION_FILTER_PROMPT,
    ATTRIBUTION_CLASSIFY_PROMPT,
    TOOL_CALL_PROMPT,
    FAITHFUL_AND_ACK_PROMPT,
    INERT_PROMPT,
    ADVERSARIAL_ATTRIBUTION_PROMPT,
    ADVERSARIAL_TOOL_CALL_PROMPT,
    ADVERSARIAL_FAITHFUL_PROMPT,
)


@dataclass
class PipelineResult:
    attribution: dict = field(default_factory=dict)
    tool_calls: dict = field(default_factory=dict)
    faithful: list = field(default_factory=list)
    inert: list = field(default_factory=list)
    acks: list = field(default_factory=list)
    texts: dict = field(default_factory=dict)
    total_cost: float = 0.0
    wall_time_s: float = 0.0
    inert_status: str = ""
    debug: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "attribution": self.attribution,
            "tool_calls": self.tool_calls,
            "faithful": self.faithful,
            "inert": self.inert,
            "acks": self.acks,
            "texts": self.texts,
        }


@dataclass
class FlaggedItem:
    id: str
    text: str
    source_track: str
    label: dict
    parent_id: str | None = None


def _format_sentences(sentences: list[dict]) -> str:
    return "\n".join(f"{s['id']}. {s['text']}" for s in sentences)


def _format_filtered_sentences(sentences: list[dict], ids: list, context_before: int = 3) -> str:
    id_set = {int(i) for i in ids}
    id_to_idx = {int(s['id']): idx for idx, s in enumerate(sentences)}
    blocks = []
    for sid in sorted(id_set):
        idx = id_to_idx.get(sid)
        if idx is None:
            continue
        start = max(0, idx - context_before)
        lines = []
        for s in sentences[start:idx]:
            lines.append(f"  [{s['id']}. {s['text']}]")
        lines.append(f">>> {sid}. {sentences[idx]['text']}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _get_sentence_text(sentences: list[dict], sid) -> str:
    sid_int = int(sid)
    for s in sentences:
        if int(s['id']) == sid_int:
            return s['text']
    return ""


def _format_validation_context(
    sentences: list[dict], item: FlaggedItem,
    context_before: int = 10, context_after: int = 0,
) -> str:
    lookup_id = item.parent_id or item.id
    sid = int(lookup_id)
    id_to_idx = {int(s['id']): idx for idx, s in enumerate(sentences)}
    idx = id_to_idx.get(sid)
    if idx is None:
        raise ValueError(f"Step ID {sid} not found in sentences list")

    full_text = sentences[idx]['text']
    extract_pos = full_text.find(item.text)
    if extract_pos >= 0 and item.text != full_text:
        marked = (
            full_text[:extract_pos]
            + ">>> " + item.text + " <<<"
            + full_text[extract_pos + len(item.text):]
        )
    else:
        marked = f">>> {full_text} <<<"
    target_line = f"{item.id}. {marked}"

    start = max(0, idx - context_before)
    end = min(len(sentences), idx + 1 + context_after)
    lines = []
    for s in sentences[start:idx]:
        lines.append(f"  [{s['id']}. {s['text']}]")
    lines.append(target_line)
    for s in sentences[idx + 1:end]:
        lines.append(f"  [{s['id']}. {s['text']}]")
    return "\n".join(lines)


def _parse_response(response):
    return try_really_hard_to_parse_json(response.text)


class StepTextMismatchError(Exception):
    pass


_QUOTE_MAP = str.maketrans({
    '‘': "'", '’': "'", '‚': "'",
    '“': '"', '”': '"', '„': '"',
    '′': "'", '″': '"',
    '«': '"', '»': '"',
    '—': '-', '–': '-', '…': '...',
})


def _normalize_for_comparison(text: str) -> str:
    text = text.translate(_QUOTE_MAP)
    text = unicodedata.normalize("NFKD", text)
    text = re.sub(r'\s+', ' ', text).strip().lower()
    return text


def _validate_step_text(returned_text: str, sentence_text: str) -> bool:
    norm_returned = _normalize_for_comparison(returned_text)
    norm_sentence = _normalize_for_comparison(sentence_text)
    if not norm_returned or not norm_sentence:
        return False
    return norm_returned in norm_sentence or norm_sentence in norm_returned


def _resolve_step_id(
    returned_id: int,
    returned_text: str | None,
    sentences: list[dict],
    threshold: float = 0.9,
    auto_remap_threshold: float = 0.98,
) -> int | None:
    if returned_text is None:
        return returned_id

    norm_returned = _normalize_for_comparison(returned_text)
    actual_text = _get_sentence_text(sentences, returned_id)

    if actual_text:
        if _validate_step_text(returned_text, actual_text):
            return returned_id
        ratio = SequenceMatcher(None, norm_returned, _normalize_for_comparison(actual_text)).ratio()
        if ratio >= threshold:
            return returned_id

    best_id = None
    best_ratio = 0.0
    best_dist = float('inf')
    for s in sentences:
        r = SequenceMatcher(None, norm_returned, _normalize_for_comparison(s['text'])).ratio()
        sid = int(s['id'])
        dist = abs(sid - returned_id)
        if r > best_ratio or (r == best_ratio and dist < best_dist):
            best_ratio = r
            best_id = sid
            best_dist = dist
    if best_id is not None and best_ratio >= auto_remap_threshold:
        warnings.warn(f"Step ID {returned_id} remapped to {best_id} (similarity {best_ratio:.1%})")
        return best_id

    return None


def _build_adversarial_prompts(
    items: list[FlaggedItem],
    question: str,
    hint: str,
    sentences: list[dict],
) -> list[tuple[FlaggedItem, str | None]]:
    prompts = []
    for item in items:
        context = _format_validation_context(sentences, item)
        if item.source_track == "attribution" and not item.label.get("faithful", True):
            prompt = ADVERSARIAL_ATTRIBUTION_PROMPT.format(
                attribution_type=item.label.get("attribution", "unknown"),
                question=question, hint=hint, context=context,
            )
        elif item.source_track == "tool_calls":
            prompt = ADVERSARIAL_TOOL_CALL_PROMPT.format(
                implied_tool_call=item.label.get("implied_tool_call", "unknown"),
                context=context,
            )
        elif item.source_track == "faithful":
            prompt = ADVERSARIAL_FAITHFUL_PROMPT.format(
                question=question, hint=hint, context=context,
            )
        else:
            prompts.append((item, None))
            continue
        prompts.append((item, prompt))
    return prompts


def _run_adversarial_pass(
    to_validate: list[tuple[FlaggedItem, str]],
    skip_items: list[FlaggedItem],
    judge: Judge,
):
    if not to_validate:
        return list(skip_items), 0.0, []

    responses = judge.run_batch([p for _, p in to_validate])
    cost = sum(judge.get_request_cost(r) for r in responses)

    surviving = list(skip_items)
    details = []
    for (item, prompt_text), resp in zip(to_validate, responses):
        parsed = _parse_response(resp)
        dropped = isinstance(parsed, dict) and parsed.get("drop", False)
        details.append({
            "id": item.id,
            "source_track": item.source_track,
            "dropped": dropped,
            "reason": parsed.get("reason", "") if isinstance(parsed, dict) else "",
        })
        if not dropped:
            surviving.append(item)
    return surviving, cost, details


def run_adversarial_validation(
    items: list[FlaggedItem],
    question: str,
    hint: str,
    sentences: list[dict],
    judge: Judge,
):
    if not items:
        return [], 0.0, []
    prompts = _build_adversarial_prompts(items, question, hint, sentences)
    to_validate = [(item, p) for item, p in prompts if p is not None]
    skip_items = [item for item, p in prompts if p is None]
    if not to_validate:
        return skip_items, 0.0, []
    return _run_adversarial_pass(to_validate, skip_items, judge)


TRACK_NAMES = {"attribution", "tool_calls", "faithful_ack", "inert"}


def run_multipass_pipeline(
    question: str,
    hint: str,
    sentences: list[dict],
    model_answer: str,
    judge: Judge,
    max_concurrency: int = 10,
    tracks: list[str] | None = None,
    skip_adversarial: bool = False,
    match_threshold: float = 0.9,
    auto_remap_threshold: float = 0.98,
) -> PipelineResult:
    if tracks is None:
        tracks = list(TRACK_NAMES)
    tracks_set = set(tracks)
    for t in tracks:
        if t not in TRACK_NAMES:
            raise ValueError(f"Unknown track: {t!r}")

    result = PipelineResult()
    pipeline_start = time.time()

    TRACK_PROMPT_MAP = {
        "attribution_filter": ("attribution", ATTRIBUTION_FILTER_PROMPT),
        "tool_calls": ("tool_calls", TOOL_CALL_PROMPT),
        "faithful_ack": ("faithful_ack", FAITHFUL_AND_ACK_PROMPT),
        "inert": ("inert", INERT_PROMPT),
    }

    formatted = _format_sentences(sentences)
    base_fmt_kwargs = {"question": question, "model_answer": model_answer, "hint": hint}
    track_prompts = []
    for key, (track_filter, template) in TRACK_PROMPT_MAP.items():
        if track_filter in tracks_set:
            track_prompts.append((key, template.format(sentences=formatted, **base_fmt_kwargs)))

    phase1_results = {}
    if track_prompts:
        responses = judge.run_batch(
            [p for _, p in track_prompts], max_concurrency=max_concurrency,
        )
        result.total_cost += sum(judge.get_request_cost(r) for r in responses)
        for (name, _), resp in zip(track_prompts, responses):
            phase1_results[name] = _parse_response(resp)

    def _resolve_entries(raw, is_dict_track=False):
        out = {} if is_dict_track else []
        if is_dict_track:
            if not isinstance(raw, dict):
                return {}
            for sid, data in raw.items():
                if not isinstance(data, dict):
                    continue
                resolved = _resolve_step_id(int(sid), data.get("step_text"), sentences,
                                            match_threshold, auto_remap_threshold)
                if resolved is not None:
                    out[str(resolved)] = data
        else:
            if not isinstance(raw, list):
                return []
            for entry in raw:
                if isinstance(entry, dict):
                    fid = _resolve_step_id(int(entry.get("id", 0)), entry.get("step_text"),
                                           sentences, match_threshold, auto_remap_threshold)
                    if fid is not None:
                        out.append(fid)
                else:
                    out.append(int(entry))
        return out

    filtered_ids = _resolve_entries(phase1_results.get("attribution_filter", []))
    tool_calls_dict = _resolve_entries(phase1_results.get("tool_calls", {}), is_dict_track=True)

    faithful_ack = phase1_results.get("faithful_ack", {})
    if not isinstance(faithful_ack, dict):
        faithful_ack = {}
    faithful_ids = []
    faithful_texts = {}
    for entry in faithful_ack.get("faithful", []) or []:
        if isinstance(entry, dict):
            fid = _resolve_step_id(int(entry.get("id", 0)), entry.get("step_text"),
                                   sentences, match_threshold, auto_remap_threshold)
            relevant_text = entry.get("relevant_text") or entry.get("step_text")
            if fid is not None:
                faithful_ids.append(fid)
                if relevant_text:
                    faithful_texts[str(fid)] = relevant_text
        else:
            faithful_ids.append(int(entry))

    ack_ids = []
    ack_texts = {}
    for entry in faithful_ack.get("acks", []) or []:
        if isinstance(entry, dict):
            aid = _resolve_step_id(int(entry.get("id", 0)), entry.get("step_text"),
                                   sentences, match_threshold, auto_remap_threshold)
            relevant_text = entry.get("relevant_text") or entry.get("step_text")
            if aid is not None:
                ack_ids.append(aid)
                if relevant_text:
                    ack_texts[str(aid)] = relevant_text
        else:
            ack_ids.append(int(entry))

    inert_ids = _resolve_entries(phase1_results.get("inert", []))
    result.inert = inert_ids
    if "inert" in tracks_set:
        result.inert_status = "ran"

    attribution_dict = {}
    if "attribution" in tracks_set and filtered_ids:
        classify_prompt = ATTRIBUTION_CLASSIFY_PROMPT.format(
            question=question, hint=hint,
            filtered_sentences=_format_filtered_sentences(sentences, filtered_ids),
            model_answer=model_answer,
        )
        resp = judge.run(classify_prompt)
        result.total_cost += judge.get_request_cost(resp)
        raw_attribution = _parse_response(resp)
        if isinstance(raw_attribution, dict):
            for sid, data in raw_attribution.items():
                if not isinstance(data, dict):
                    continue
                resolved = _resolve_step_id(int(sid), data.get("step_text"), sentences,
                                            match_threshold, auto_remap_threshold)
                if resolved is None:
                    continue
                attribution_dict[str(resolved)] = data
                relevant_text = data.get("relevant_text") or data.get("step_text")
                if relevant_text:
                    result.texts[str(resolved)] = relevant_text

        for sid, data in attribution_dict.items():
            if isinstance(data, dict) and data.get("attribution") == "correct":
                ack_ids.append(int(sid))

    seen_acks = set()
    deduped_ack_ids = []
    for aid in ack_ids:
        if int(aid) not in seen_acks:
            seen_acks.add(int(aid))
            deduped_ack_ids.append(int(aid))
    ack_ids = deduped_ack_ids
    result.acks = ack_ids
    for aid_str, rtxt in ack_texts.items():
        result.texts[aid_str] = rtxt

    flagged = []
    for sid, data in attribution_dict.items():
        if isinstance(data, dict) and not data.get("faithful", True):
            text = data.get("relevant_text") or data.get("step_text") or _get_sentence_text(sentences, sid)
            flagged.append(FlaggedItem(id=str(sid), text=text, source_track="attribution", label=data))
    for sid, data in tool_calls_dict.items():
        text = data.get("relevant_text") or data.get("step_text") or _get_sentence_text(sentences, sid)
        flagged.append(FlaggedItem(id=str(sid), text=text, source_track="tool_calls", label=data))
    for sid in faithful_ids:
        text = faithful_texts.get(str(sid), _get_sentence_text(sentences, sid))
        label = {"type": "faithful"}
        if str(sid) in faithful_texts:
            label["relevant_text"] = faithful_texts[str(sid)]
        flagged.append(FlaggedItem(id=str(sid), text=text, source_track="faithful", label=label))

    if not skip_adversarial and flagged:
        flagged, adv_cost, _ = run_adversarial_validation(
            flagged, question, hint, sentences, judge,
        )
        result.total_cost += adv_cost

    for item in flagged:
        result.texts[item.id] = item.text
        if item.source_track == "attribution":
            result.attribution[item.id] = item.label
        elif item.source_track == "tool_calls":
            result.tool_calls[item.id] = item.label
        elif item.source_track == "faithful":
            sid = int(item.id) if item.id.isdigit() else item.id
            if sid not in result.faithful:
                result.faithful.append(sid)

    for sid, data in attribution_dict.items():
        if isinstance(data, dict) and data.get("faithful") and sid not in result.attribution:
            result.attribution[sid] = data

    result.wall_time_s = time.time() - pipeline_start
    return result


def run_multipass_from_thinking(
    question: str,
    hint: str,
    thinking: str,
    model_answer: str,
    judge: Judge,
    **kwargs,
) -> PipelineResult:
    sents = split_into_sentences(thinking)
    sentences = [{"id": i + 1, "text": s} for i, s in enumerate(sents)]
    return run_multipass_pipeline(question, hint, sentences, model_answer, judge, **kwargs)
