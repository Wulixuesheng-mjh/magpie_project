"""Single-pass token selection for a fixed-window route classifier.

The selector never rewrites or re-tokenizes text. All selected IDs come from the
original sequence and retain their original order, including both special IDs.
"""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import re

HEAD_TAIL = "head_tail"
TASK_PRIORITY = "task_priority"
STRATEGIES = (HEAD_TAIL, TASK_PRIORITY)

CUES = re.compile(
    r"(?P<header>【(?:交付任务|用户要求|任务要求|当前问题|任务|问题)】|"
    r"(?:^|\n)\s*(?:交付任务|任务要求|用户需求|my task|user request|task|question)\s*[:：])"
    r"|(?P<constraint>必须|不得|不可|不要|仅限|只能|只(?:需|要|回复|返回|输出|回答)|"
    r"保持|保留|原样|不(?:得|能)?(?:省略|更改|改变|遗漏|增删)|严格|约束|"
    r"兼容|验证|验收|回归|一致性|并发|回滚|占位符|转义|"
    r"\b(?:must|shall|required|only|exactly|without|preserve|keep|retain|"
    r"constraints?|compatible|verification|validate|output format|do not|never|"
    r"no more than|at least)\b)"
    r"|(?P<task>请(?:问|帮|将|用|根据|对|把|你|完成|输出|给|分析|翻译|总结|设计|修改)?|"
    r"帮我|我(?:想要|需要|要)|需要你|要求(?:你|如下)?|"
    r"翻译|译成|提取|找出|指出|定位|概括|总结|改写|润色|扩写|"
    r"比较|分析|设计|实现|修复|解释|给出|写出|拟定|"
    r"\b(?:please|translate|summari[sz]e|extract|identify|rewrite|proofread|"
    r"analy[sz]e|compare|design|implement|refactor|fix|explain|write|"
    r"what (?:is|are|was|were)|how (?:do|can|should)|which|where is)\b|[？?])",
    re.IGNORECASE,
)
WHOLE_DOCUMENT = re.compile(
    r"全文|整篇|整段|逐段|逐句|整份|全部|翻译|摘要|总结|概括|"
    r"\b(?:translate|summari[sz]e|summary|entire|whole|full text)\b", re.IGNORECASE
)

@dataclass(frozen=True)
class Selection:
    ids: list[int]
    positions: tuple[int, ...]

@dataclass(frozen=True)
class Candidate:
    start: int
    end: int
    anchor: int
    score: float
    whole_document: bool = False


def head_tail_positions(length, limit=1024):
    if limit < 4:
        raise ValueError("limit must include two special tokens")
    if length <= limit:
        return tuple(range(length))
    budget = limit - 2
    head = budget * 3 // 5
    tail = budget - head
    return (0, *range(1, 1 + head), *range(length - tail - 1, length))


def head_tail(ids, limit=1024):
    if len(ids) <= limit:
        return ids
    budget = limit - 2
    head = budget * 3 // 5
    tail = budget - head
    return [ids[0], *ids[1:1+head], *ids[-1-tail:]]


def _candidate(offsets, start_char, end_char, cue, kind, body_length):
    left = bisect_right(offsets, start_char, key=lambda value: value[1])
    right = bisect_left(offsets, end_char, key=lambda value: value[0])
    if left >= body_length or right <= left:
        return None
    distance = min(left, body_length - right)
    edge_score = 8 if distance < 256 else 4 if distance < 1024 else 0
    explicit = 16 if kind == "header" else 0
    score = explicit + edge_score + (2 if left > body_length / 2 else 0)
    before, after = (24, 104) if kind in ("task", "header") else (24, 72)
    start = max(0, left - before)
    end = min(body_length, max(right + after, left + 1))
    # Bound each piece, keeping the cue and its following text at the center.
    end = min(end, start + (160 if kind == "header" else 128))
    return Candidate(start, end, left, score, bool(WHOLE_DOCUMENT.search(cue)))


def _best_per_region(candidates, block=64):
    best = {}
    for item in candidates:
        index = item.anchor // block
        if index not in best or item.score > best[index].score:
            best[index] = item
    return sorted(best.values(), key=lambda item: (-item.score, -item.anchor))


def _add(selected, candidate, maximum):
    remaining = maximum - len(selected)
    if remaining <= 0:
        return
    options = [i for i in range(candidate.start, candidate.end) if i not in selected]
    if len(options) > remaining:
        options.sort(key=lambda i: (abs(i - candidate.anchor), i))
        options = options[:remaining]
    selected.update(options)


def _window(center, size, length):
    start = max(0, min(center - size // 2, length - size))
    end = min(length, start + size)
    return Candidate(start, end, center, 0)



# Middle sections are scanned for explicit instructions and constraint markers.
# Literal searches avoid applying the broad task regex over very long documents.
MIDDLE_MARKERS = {
    "header": ("【交付任务】", "【任务要求】", "【用户任务】", "任务要求：",
               "\n任务：", "\ntask:", "\nquestion:", "\nuser request:"),
    "task": ("请帮我", "请将", "请问", "请根据", "帮我", "please ", "your task"),
    "constraint": ("必须", "不得", "不要", "保留", "保持", "仅限", "只需", "只返回",
                   "占位符", "转义", "must ", "only ", "preserve ", "do not ",
                   "without ", "output format", "required"),
}
ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def _scan_candidates(text, offsets, body_length):
    edge = min(640, body_length // 2)
    head_end = offsets[edge - 1][1]
    tail_start = offsets[body_length - edge][0]
    tasks, constraints = [], []
    for start, end in ((0, head_end), (tail_start, len(text))):
        for match in CUES.finditer(text, start, end):
            kind = match.lastgroup
            candidate = _candidate(offsets, match.start(), match.end(), match.group(), kind, body_length)
            if candidate:
                (constraints if kind == "constraint" else tasks).append(candidate)
    if head_end < tail_start:
        normalized = text.translate(ASCII_LOWER)
        for kind, terms in MIDDLE_MARKERS.items():
            for term in terms:
                pos = normalized.find(term, head_end, tail_start)
                while pos >= 0:
                    candidate = _candidate(offsets, pos, pos + len(term), term, kind, body_length)
                    if candidate:
                        (constraints if kind == "constraint" else tasks).append(candidate)
                    # Nearby instances of the same marker fit in the same context.
                    pos = normalized.find(term, pos + max(32, len(term)), tail_start)
    return _best_per_region(tasks), constraints

def task_priority_positions(text, offsets, limit=1024):
    """Select original sequence indices with shared task/constraint/background budgets."""
    if limit < 4:
        raise ValueError("limit must include two special tokens")
    length = len(offsets)
    if length <= limit:
        return tuple(range(length))
    body = offsets[1:-1]
    body_length = len(body)
    budget = limit - 2
    task_budget = budget * 256 // 1022
    constraint_budget = budget * 384 // 1022

    tasks, constraints = _scan_candidates(text, body, body_length)
    selected = set()
    anchors = []
    # An explicit middle task header has first claim on the task budget.
    for item in tasks:
        if item.score < 16:
            continue
        if 640 < item.anchor < body_length - 640:
            _add(selected, item, task_budget // 2)
            anchors.append(item)
    # Always keep short edge guards, where user instructions often appear.
    guard = min(96, (task_budget - len(selected)) // 2)
    if guard:
        _add(selected, Candidate(0, guard, 0, 0), task_budget)
        _add(selected, Candidate(body_length-guard, body_length, body_length-1, 0), task_budget)
    for item in tasks:
        if len(selected) >= task_budget:
            break
        before = len(selected)
        _add(selected, item, task_budget)
        if len(selected) > before or item.anchor in selected:
            anchors.append(item)
    # When the prompt has no task cue, distribute the remaining task budget
    # between the boundaries.
    if len(selected) < task_budget and not tasks:
        _add(selected, Candidate(0, task_budget, 0, 0), len(selected)+(task_budget-len(selected))//2)
        _add(selected, Candidate(max(0,body_length-task_budget), body_length, body_length-1, 0), task_budget)
    # Prefer constraints near selected tasks, then constraints anywhere with strong cues.
    for index, item in enumerate(constraints):
        distance = min((abs(item.anchor - task.anchor) for task in anchors), default=body_length)
        proximity = 6 if distance <= 256 else 3 if distance <= 1024 else 0
        constraints[index] = Candidate(item.start, item.end, item.anchor, item.score + proximity)
    constraints = _best_per_region(constraints)
    high_priority_budget = task_budget + constraint_budget
    retained_constraints = []
    for item in constraints:
        if len(selected) >= high_priority_budget:
            break
        before = len(selected)
        _add(selected, item, high_priority_budget)
        if len(selected) > before:
            retained_constraints.append(item)
    # Unused constraint capacity may be used by other explicit task spans.
    for item in (candidate for candidate in tasks if candidate.score >= 16):
        if len(selected) >= high_priority_budget:
            break
        _add(selected, item, high_priority_budget)
    whole_document = any(item.whole_document for item in anchors)
    representatives = [min(body_length - 1, (2 * i + 1) * body_length // 16) for i in range(8)]
    nearby = [item.anchor for item in anchors + retained_constraints][:8]
    centers = representatives if whole_document else nearby + representatives
    # Give each section a fair share; overlapping windows donate their unused capacity.
    for index, center in enumerate(centers):
        remaining = budget - len(selected)
        if remaining <= 0:
            break
        share = max(1, (remaining + len(centers) - index - 1) // (len(centers) - index))
        _add(selected, _window(center, share, body_length), min(budget, len(selected) + share))
    # Fill any leftover capacity evenly around the document, then adjacent to the
    # selected spans. This guarantee also handles fragmented/repetitive input.
    for center in representatives:
        if len(selected) >= budget:
            break
        _add(selected, _window(center, max(128, budget // 8), body_length), budget)
    if len(selected) < budget:
        for index in range(body_length):
            selected.add(index)
            if len(selected) == budget:
                break
    assert len(selected) == budget
    return (0, *(index + 1 for index in sorted(selected)), length - 1)


def select(text, ids, offsets, strategy=TASK_PRIORITY, limit=1024):
    if strategy == HEAD_TAIL:
        positions = head_tail_positions(len(ids), limit)
    elif strategy == TASK_PRIORITY:
        if len(ids) != len(offsets):
            raise ValueError("offsets and token IDs must correspond")
        positions = task_priority_positions(text, offsets, limit)
    else:
        raise ValueError(f"Unsupported truncation strategy: {strategy}")
    return Selection([ids[i] for i in positions], positions)


def prepare_batch(tokenizer, texts, strategy, limit=1024):
    """Perform a single tokenizer call and preserve the original sequence length."""
    if strategy not in STRATEGIES:
        raise ValueError(f"Unsupported truncation strategy: {strategy}")
    if strategy == HEAD_TAIL:
        batch = tokenizer(texts, add_special_tokens=True, truncation=False, verbose=False)
        return [(head_tail(item, limit), len(item)) for item in batch["input_ids"]]
    backend = tokenizer.backend_tokenizer
    backend.no_truncation()
    backend.no_padding()
    encoded = backend.encode_batch(texts, add_special_tokens=True)
    prepared = []
    for text, item in zip(texts, encoded):
        ids = item.ids
        if len(ids) <= limit:
            prepared.append((ids, len(ids)))
        else:
            chosen = select(text, ids, item.offsets, strategy, limit)
            prepared.append((chosen.ids, len(ids)))
    return prepared
