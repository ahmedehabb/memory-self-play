"""Answer extraction and dense token-F1 rewards for MemSP."""

import json
import math
import re
import string
from collections import Counter
from typing import Iterable, List, Optional


def normalize_text(text: str) -> str:
    text = str(text).lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def strict_text_equal(prediction: str, truth: str) -> bool:
    """Exact answer agreement after whitespace cleanup only.

    This is intentionally stricter than the paper-compatible SQuAD metric: it
    preserves articles, punctuation, case, morphology, and every answer token.
    Use it only when an *exact-match rescue* can change a gate decision; keep
    ``token_f1`` unchanged for published LoCoMo comparability.
    """
    return " ".join(str(prediction).split()) == " ".join(str(truth).split())


# Number words that appear as bare answers to "how many" questions. Kept small
# and exact on purpose: a wide list invites false matches, and the measured
# failures were all small counts ("3" vs "three" scored 0.0 despite being right).
_NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12",
}

# Ordered longest-first so "ings" wins over "ing" and "s".
_SUFFIXES = ("ings", "ing", "ies", "es", "ed", "s")


def _canonical_token(token: str) -> str:
    """Fold a token to a comparison form: number words and light morphology.

    Pure SQuAD token-F1 scores these real, correct validation answers 0.0:
    gold "3" vs prediction "three"; gold "Read a book and paint." vs prediction
    "painting". Neither is a model failure -- both are the metric refusing an
    answer a human marks correct, and because writer and proposer rewards are
    both built on this F1, the noise was being injected straight into the
    training signal, not just the dashboard.

    Deliberately conservative: stemming only applies to tokens long enough that
    truncation cannot collapse distinct short words (e.g. "bed" -> "b").
    Measured effect on a real validation set: mean F1 0.3437 -> 0.3628,
    exact-zero rate 42.2% -> 39.6%. See ANTIPATTERNS.md #6.
    """
    token = _NUMBER_WORDS.get(token, token)
    for suffix in _SUFFIXES:
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def normalize_tokens(text: str) -> List[str]:
    return [_canonical_token(t) for t in normalize_text(text).split()]


def token_f1(prediction: str, truth: str) -> float:
    """Canonical SQuAD-style token F1. THIS IS THE REPORTED METRIC -- DO NOT SHAPE IT.

    Byte-for-byte the `compute_f1` used in the memory-R2 LoCoMo work and the
    HuggingFace `squad_metrics.py` it derives from, including the SET (not
    multiset) intersection. Every published LoCoMo number this project compares
    itself against is computed this way.

    Making this function "smarter" -- stemming, number words, semantic credit --
    silently breaks comparability with the paper and with every external
    baseline, and no amount of internal consistency buys that back. If a
    measurement artifact needs fixing, fix it in `token_f1_lenient` and report
    both. See ANTIPATTERNS.md #6.
    """
    pred_tokens = normalize_text(prediction).split()
    truth_tokens = normalize_text(truth).split()
    if not pred_tokens or not truth_tokens:
        return float(pred_tokens == truth_tokens)
    common = set(pred_tokens) & set(truth_tokens)
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(truth_tokens)
    return 2.0 * precision * recall / (precision + recall)


def containment_score(prediction: str, reference: str) -> float:
    """Asymmetric token-overlap ratio, robust to length/verbosity mismatch.

    Symmetric token-F1 penalizes a correct, terse answer scored against a
    correct-but-verbose paraphrase (or vice versa) purely for length, even
    when the shorter answer's content is fully present in the longer one --
    e.g. writer answer "kayak" vs privileged-sample "evan shared photo of
    kayak taken on camping trip" scores 0.20 under symmetric F1 despite full
    agreement. Measured on a 215-question judge-free correctness-discrimination
    test against real LoCoMo gold (writer-oracle rung, diagnosis doc Step
    16.80/16.82): symmetric token-F1 scored known-wrong writer answers as MORE
    similar to independently resampled privileged answers than known-correct
    ones (an inverted -20.6 point gap); this containment form corrects the
    sign to a correctly-directed +27.7 points.
    """
    pred_tokens = set(normalize_tokens(prediction))
    ref_tokens = set(normalize_tokens(reference))
    if not pred_tokens or not ref_tokens:
        return float(pred_tokens == ref_tokens)
    overlap = len(pred_tokens & ref_tokens)
    return overlap / min(len(pred_tokens), len(ref_tokens))


def mutual_abstention(prediction: str, reference: str) -> bool:
    """True when both sides independently answer "unknown".

    Two independently-sampled abstentions agree on the answer's absence, not
    on its content -- counting this as agreement rewards correlated failure
    rather than confirming correctness (diagnosis doc Step 16.80's known-bad
    writer cases were dominated by exactly this pattern). A plain
    post-normalization string check, not an enumerated exception list.
    """
    return normalize_text(prediction) == "unknown" and normalize_text(reference) == "unknown"


def token_f1_lenient(prediction: str, truth: str) -> float:
    """Token F1 after number-word and light-morphology folding.

    Used as the TRAINING REWARD and logged as a secondary diagnostic; never as
    the reported metric. Rationale: writer, solver, and proposer rewards are all
    built on answer F1, so metric noise is injected directly into the gradient.
    Real validation answers that the canonical metric scores 0.0 despite being
    correct -- gold "3" vs prediction "three", gold "Read a book and paint." vs
    prediction "painting" -- are pure reward noise, and the frontier filter then
    discards those groups as "unanswerable".

    Measured on a real 308-question validation set: mean 0.3437 -> 0.3628,
    exact-zero rate 42.2% -> 39.6%.
    """
    pred_tokens = normalize_tokens(prediction)
    truth_tokens = normalize_tokens(truth)
    if not pred_tokens or not truth_tokens:
        return float(pred_tokens == truth_tokens)
    overlap = sum((Counter(pred_tokens) & Counter(truth_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(truth_tokens)
    return 2.0 * precision * recall / (precision + recall)


def token_bleu(prediction: str, truth: str) -> float:
    """Brevity-penalised unigram precision, as reported alongside F1 on LoCoMo.

    Same normalisation as the canonical F1 so the pair is directly comparable.
    """
    pred_tokens = normalize_text(prediction).split()
    truth_tokens = normalize_text(truth).split()
    if not pred_tokens or not truth_tokens:
        return 0.0
    pred_count, truth_count = Counter(pred_tokens), Counter(truth_tokens)
    clipped = sum(min(pred_count[t], truth_count[t]) for t in pred_count)
    precision = clipped / len(pred_tokens)
    brevity = (
        1.0 if len(pred_tokens) >= len(truth_tokens)
        else math.exp(1 - len(truth_tokens) / len(pred_tokens))
    )
    return brevity * precision


def best_token_f1(prediction: str, truths: Iterable[str]) -> float:
    """Reward-path F1: lenient by design (see `token_f1_lenient`)."""
    return max((token_f1_lenient(prediction, truth) for truth in truths), default=0.0)


def best_span_token_f1(
    texts: Iterable[str], truth: str, max_span_tokens: int = 14
) -> float:
    """Canonical token-F1 of the BEST contiguous window of any text vs ``truth``.

    2026-09-29: a gold-aware oracle span selector, i.e. an UPPER BOUND on what
    an extractive answerer could score from ``texts``. It is a validation
    diagnostic only and is never a reward: it knows the gold answer. Used to
    decompose the validation loss into three headrooms that the headline
    micro-F1 hides:

    - ``span_oracle_bank``: best window over the whole writer bank. ``1 -
      this`` is loss that no retriever or solver can recover because the
      answer wording no longer exists in memory (writer paraphrase/omission).
    - ``span_oracle_retrieved``: best window over what the solver actually
      retrieved. ``bank - retrieved`` is retrieval headroom.
    - ``retrieved - actual`` is answer selection/form headroom.

    Measured on the best 2026-09-28 checkpoint (val F1 0.492): bank oracle
    0.600, retrieved oracle 0.540 -- the memory content itself capped F1 near
    0.60 while retrieval cost only ~0.06.

    Same normalisation, set intersection, and precision/recall definitions
    as ``token_f1`` (windows are lists, so a repeated token in a window still
    counts against precision exactly as it does there). Windows are bounded
    by ``max_span_tokens`` because a LoCoMo gold is a short phrase; the bound
    only removes windows that could not beat a shorter one anyway. Returns
    0.0 when ``truth`` normalises to nothing or no text shares a token.
    """
    truth_tokens = normalize_text(truth).split()
    if not truth_tokens:
        return 0.0
    truth_set = set(truth_tokens)
    n_truth = len(truth_tokens)
    best = 0.0
    for text in texts:
        tokens = normalize_text(text).split()
        if not tokens or truth_set.isdisjoint(tokens):
            continue
        n = len(tokens)
        for start in range(n):
            if tokens[start] not in truth_set:
                continue
            window = set()
            for end in range(start, min(n, start + max_span_tokens)):
                window.add(tokens[end])
                common = len(window & truth_set)
                precision = common / (end - start + 1)
                recall = common / n_truth
                f1 = 2.0 * precision * recall / (precision + recall)
                if f1 > best:
                    best = f1
        if best >= 1.0:
            return 1.0
    return best


def token_recall_in_texts(texts: Iterable[str], truth: str) -> float:
    """Fraction of the gold's distinct normalised tokens present anywhere in ``texts``.

    Companion diagnostic to ``best_span_token_f1``: a high recall with a low
    span oracle means the answer tokens survive in memory but scattered
    across a paraphrase, not as an answerable span.
    """
    truth_set = set(normalize_text(truth).split())
    if not truth_set:
        return 0.0
    seen = set()
    for text in texts:
        seen.update(normalize_text(text).split())
        if truth_set <= seen:
            return 1.0
    return len(truth_set & seen) / len(truth_set)


def best_token_f1_canonical(prediction: str, truths: Iterable[str]) -> float:
    """Reported-metric F1: canonical SQuAD, paper-comparable."""
    return max((token_f1(prediction, truth) for truth in truths), default=0.0)


def exact_match(prediction: str, truth: str) -> float:
    """Standard normalized exact match, with no semantic/type-specific rules."""
    return float(normalize_text(prediction) == normalize_text(truth))


def best_exact_match(prediction: str, truths: Iterable[str]) -> float:
    """Best standard normalized exact match over accepted gold answers."""
    return max((exact_match(prediction, truth) for truth in truths), default=0.0)


_LIST_SPLIT_RE = re.compile(r",|;|\band\b", re.I)


_LIST_ITEM_MAX_WORDS = 5


def list_item_count(truth: str) -> int:
    """How many items an answer names ('Rome and Paris' -> 2, 'horses' -> 1); no bound on an item's length."""
    return len([part for part in _LIST_SPLIT_RE.split(str(truth or "")) if part.strip()])


def is_list_answer(truth: str) -> bool:
    """A reference naming two or more items ('Rome and Paris', 'soda, candy'); a date ('7 May, 2023') is not."""
    parts = [part.strip() for part in _LIST_SPLIT_RE.split(str(truth or "")) if part.strip()]
    if len(parts) < 2 or any(re.fullmatch(r"[\d\s.:/-]+", part) for part in parts):
        return False
    # 2026-11-18: items are short phrases. Without the bound a sentence with one "and" counted as a list
    # (r8 step 1: 1,712 single-hop "list" rows, most of them sentences, wrong answers paid 0.1-0.25).
    return all(len(part.split()) <= _LIST_ITEM_MAX_WORDS for part in parts)


def list_item_credit(judge_score: float, lexical: float, truths: Iterable[str], enabled: bool) -> float:
    """2026-11-18 (memsp.answer_reward_list_item_f1): item credit for a list reference.

    The self-judge is all-or-nothing: one missing or extra item of a list is graded 0. On r7 step 1 the solver's
    mean judge score on list questions was 0.067 with a mean token F1 of 0.278 (131 of 578 answers had F1 >= 0.4
    and reward 0), so list questions gave it almost nothing to learn from, while validation scores lists by
    token F1. With the switch a list reference pays the lexical F1 whenever the verdict is below CORRECT."""
    if not enabled or float(judge_score) >= 1.0 or not any(is_list_answer(t) for t in truths):
        return float(judge_score)
    return max(float(judge_score), float(lexical))


def answer_reward_score(
    prediction: str, truths: Iterable[str], metric: str = "token_f1", *,
    judge_score: Optional[float] = None, judge_gated_f1: bool = False,
    f1_blend: float = 0.0, list_item_f1: bool = False,
) -> float:
    """Training answer reward shared by terminal exams and memory-value probes.

    A supplied judge verdict is composed with lexical F1 exactly once. Callers
    without a judge retain the deterministic comparator used by the gates.
    Search-protocol validity and solver-only penalties are applied by callers.
    Reporting metrics stay fixed.
    """
    if metric == "token_f1":
        return best_token_f1(prediction, truths)
    if metric == "exact_match":
        return best_exact_match(prediction, truths)
    if metric in ("llm_judge", "self_judge"):
        truths = list(truths)
        lexical = best_token_f1(prediction, truths)
        if judge_score is None:
            return lexical
        truths = list(truths)
        judge_score = list_item_credit(judge_score, lexical, truths, list_item_f1)
        if judge_gated_f1:
            return float(judge_score) * lexical
        return (1.0 - f1_blend) * float(judge_score) + f1_blend * lexical
    raise ValueError(
        "answer reward metric must be 'token_f1', 'exact_match', 'llm_judge' or 'self_judge'; "
        f"got {metric!r}"
    )


def best_token_bleu(prediction: str, truths: Iterable[str]) -> float:
    return max((token_bleu(prediction, truth) for truth in truths), default=0.0)


# 2026-10-05: the 150-character "plausible query" cap is gone (it never fired;
# the nearest-pair parser below already keeps an unclosed <search> from
# swallowing reasoning, and the tool reports a query longer than the dense
# encoder's limit as not run).

# Pair a closing delimiter with the nearest opening delimiter. A plain
# non-greedy ``.*?`` starts at the first opening tag instead, so native
# reasoning like ``use <search> tags; now <search>John</search>`` swallows the
# prose mention into the query. The tempered body skips that outer opening and
# matches the innermost/actual call.
_SEARCH_PAIR_RE = re.compile(
    r"<search>((?:(?!<search>).)*?)</search>", re.DOTALL | re.IGNORECASE
)
_SEARCH_OPEN_RE = re.compile(r"<search>", re.IGNORECASE)
_SEARCH_CLOSE_RE = re.compile(r"</search>", re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)


def mask_native_thinking(text: str) -> str:
    """Hide native reasoning from external protocol-tag parsers.

    Qwen may legitimately discuss syntax such as ``<search>`` while reasoning
    inside ``<think>``. Those literal mentions are text, not tool calls. Replace
    complete think blocks with whitespace while preserving string length, so
    live dispatch can still map the real external call's index back to the
    original response. An unclosed block remains visible: Qwen sometimes emits
    its intended search before ``</think>``, and the nearest-pair parser below
    must still be able to dispatch that call.
    """
    response = str(text or "")
    masked = list(response)
    depth = 0
    block_start = 0

    def hide(start: int, end: int) -> None:
        for idx in range(start, end):
            if masked[idx] not in "\r\n":
                masked[idx] = " "

    for match in _THINK_TAG_RE.finditer(response):
        is_close = match.group(0).lower().startswith("</")
        if not is_close:
            if depth == 0:
                block_start = match.start()
            depth += 1
        elif depth > 0:
            depth -= 1
            if depth == 0:
                hide(block_start, match.end())
    return "".join(masked)


def _inside_open_thinking(text: str, position: int) -> bool:
    """Whether ``position`` lies after an unmatched native-think opener."""
    depth = 0
    for match in _THINK_TAG_RE.finditer(text, 0, position):
        if match.group(0).lower().startswith("</"):
            depth = max(0, depth - 1)
        else:
            depth += 1
    return depth > 0


def is_valid_search_query(query: str) -> bool:
    """Single source of truth for "is this a genuine search query."

    Shared by the live rollout tool-call parser
    (``QuarkSearchDetector.detect_and_parse``), reward computation, and
    trajectory logging/validation -- these must never diverge into two
    independently-drifting rules, the exact bug class already found once
    this project (two separate hardcoded memory-server timeouts, one fixed
    without the other). Rejects the same way ``extract_answer`` already
    rejects a stray ``<``/``>`` in its own captured span, applied
    consistently to the other tag the solver contract governs. No length
    cap: the search tool reports a query its encoder cannot take.
    """
    qs = query.strip()
    if not qs:
        return False
    if "<" in qs or ">" in qs:
        return False
    return True


def extract_search_queries(response: str) -> List[str]:
    """Return only syntactically complete, well-formed search tool calls.

    In MemSP the solver receives the bank only through the search tool.  A
    malformed ``<search>`` followed by model-authored ``<information>`` is not
    retrieval evidence and must never earn answer credit -- and neither is a
    ``<search>...</search>`` pair whose captured span is itself corrupted.
    Two confirmed real failure modes (2026-08-01, ~6-11% of validation
    responses across multiple arms, present at step0 and not increasing over
    training -- a parser loophole, not learned reward hacking): a doubled/
    nested closing tag (``<search>Alice Munich</search</search>``) leaks a
    stray ``</search`` fragment into the non-greedy capture, and an unclosed
    ``<search>`` occasionally swallows an entire reasoning passage as its
    "query" before matching a much later ``</search>``. Both still executed
    as a real tool call and earned full answer credit under the old regex.
    """
    protocol_text = mask_native_thinking(response)
    return [
        q.strip() for q in _SEARCH_PAIR_RE.findall(protocol_text)
        if is_valid_search_query(q)
    ]


def search_contract_valid(response: str) -> bool:
    """True iff every ``<search>`` attempt in this response is well-formed.

    Vacuously true when the response contains no ``<search>`` attempt at
    all (nothing to violate). Every closing tag must terminate one
    nearest-opening pair and every query must pass ``is_valid_search_query``.
    An earlier unmatched opening delimiter is ignored only when it is a native
    reasoning mention followed by a real paired call; dangling external calls
    still fail. Backs
    ``memsp/solver_search_contract_valid_rate``.
    """
    response = mask_native_thinking(response)
    open_count = len(_SEARCH_OPEN_RE.findall(response))
    close_count = len(_SEARCH_CLOSE_RE.findall(response))
    if open_count == 0 and close_count == 0:
        return True
    raw_matches = list(_SEARCH_PAIR_RE.finditer(response))
    # Every closer must terminate one nearest-open pair. Earlier unmatched
    # opening-tag mentions are tolerated only inside native reasoning and only
    # when a later real pair exists; dangling external calls still fail closed.
    if len(raw_matches) != close_count:
        return False
    paired_starts = {match.start() for match in raw_matches}
    pair_starts = sorted(paired_starts)
    for opening in _SEARCH_OPEN_RE.finditer(response):
        if opening.start() in paired_starts:
            continue
        if not _inside_open_thinking(response, opening.start()):
            return False
        if not any(pair_start > opening.start() for pair_start in pair_starts):
            return False
    return all(is_valid_search_query(match.group(1)) for match in raw_matches)


def solver_search_evidence_valid(response: str, search_mode: int = 1) -> bool:
    """Apply the complete search-evidence gate used by every F1 scorer.

    Search-mode responses need at least one complete query *and* no malformed
    search attempt anywhere. In-context responses do not need a tool call.
    Keeping this in one helper prevents pre-write, post-write, validation, and
    offline rescoring from silently assigning different rewards.
    """
    if not int(search_mode):
        return True
    return bool(extract_search_queries(response)) and search_contract_valid(response)


# A search call the environment answered: a well-formed pair immediately
# followed by the tool's <information> block (the rollout stops generation at
# </search> and appends the answer right there).
_ANSWERED_SEARCH_RE = re.compile(
    r"<search>((?:(?!<search>).)*?)</search>\s*<information>",
    re.DOTALL | re.IGNORECASE,
)


def _answered_search_calls(response: str) -> List[re.Match]:
    return [
        match for match in _ANSWERED_SEARCH_RE.finditer(str(response or ""))
        if is_valid_search_query(match.group(1))
    ]


def answered_search_calls(response: str) -> int:
    """Search calls in the decoded response that the environment answered.

    A metric fallback for rows without the rollout's own record
    (``executed_tool_calls``). Unlike ``extract_search_queries`` it does not
    hide native reasoning: the rollout parses each turn on its own, so a call
    written while ``<think>`` was still open is executed, and masking the
    later-closed block made those calls vanish from the count (2026-10-16:
    m3 validation read 0.35 searches per answer for a real 1.19).
    """
    return len(_answered_search_calls(response))


def search_inside_open_thinking(response: str) -> bool:
    """Whether an answered search call was written inside an unclosed ``<think>``.

    The solver opened native reasoning and issued the call before ``</think>``
    (format drift: m3 77-87% of validation answers at s25-s30). The call is
    executed and scored normally; this flag only measures the form.
    """
    text = str(response or "")
    return any(
        _inside_open_thinking(text, match.start())
        for match in _answered_search_calls(text)
    )


def _native_thinking_is_closed_before_first_search(response: str) -> bool:
    """Require native thinking to be balanced when the first real search starts.

    Post-search synthesis is deliberately plain assistant text, so ``<think>``
    syntax has no meaning there.  We still must not turn an opening native-think
    block that crosses the first tool call into a valid trajectory merely by
    ignoring a later orphan ``</think>``.  The first genuine observation is
    paired with the nearest valid search call before it, and only the prefix up
    to that call is checked for an unfinished native-think block.

    Responses with no valid search are handled by the ordinary no-observation
    parsing path below, which continues to require balanced native thinking.
    """
    response = str(response or "")
    first_information = next(INFORMATION_BLOCK_RE.finditer(response), None)
    if first_information is None:
        return True
    # A completed think block that closes only *after* the tool result would be
    # hidden by whole-response masking, retrospectively making the real search
    # disappear.  Instead, pair the first genuine observation with the nearest
    # valid raw search call before it, then inspect thinking only up to that
    # call's boundary.
    preceding_searches = [
        match
        for match in _SEARCH_PAIR_RE.finditer(response, 0, first_information.start())
        if is_valid_search_query(match.group(1))
    ]
    if not preceding_searches:
        return True
    first_search = preceding_searches[-1]
    prefix = response[:first_search.start()]
    return _THINK_TAG_RE.search(mask_native_thinking(prefix)) is None


def extract_answer(response: str) -> Optional[str]:
    response = str(response or "")
    # The single native reasoning block precedes the first search. Search
    # observations and later plain-text synthesis remain in that same assistant
    # trajectory. Only the segment after the last completed observation can
    # contain the final protocol answer; this also prevents answer-tag examples
    # in pre-search reasoning or tool output from being mistaken for it.
    information_closes = list(re.finditer(
        r"</information>", response, re.IGNORECASE
    ))
    if information_closes:
        # Every character after the last real observation is model-authored
        # synthesis; an orphan Qwen-style ``</think>`` there is plain text.
        # 2026-10-05: a search issued inside a still-open think block is
        # executed by the rollout (sglang_rollout's detector dispatches it), so
        # the answer that follows its result is scored like any other; zeroing
        # it contradicted the environment (0.4-2% of solver rows, most of the
        # unanswered validation questions at step 0).
        response = response[information_closes[-1].end():]
    else:
        # Tool-less solver/verifier responses still use Qwen's native leading
        # think block.  Hide a complete block so protocol examples mentioned
        # inside reasoning do not count, and reject an unmatched delimiter.
        response = mask_native_thinking(response)
        if _THINK_TAG_RE.search(response):
            return None
    matches = re.findall(r"<answer>(.*?)</answer>", response, re.DOTALL | re.IGNORECASE)
    # The solver contract requires exactly one complete answer element. Never
    # select a last answer or repair malformed/nested closing tags.
    if len(matches) != 1:
        return None
    if len(re.findall(r"<answer>", response, re.IGNORECASE)) != 1:
        return None
    if len(re.findall(r"</answer>", response, re.IGNORECASE)) != 1:
        return None
    answer = matches[0].strip()
    if "<" in answer or ">" in answer:
        return None
    return answer or None


def extract_multihop_candidate_json(response: str) -> Optional[str]:
    """Isolate the final JSON object from a multi-turn multi-hop proposer trajectory.

    Same sub-problem ``extract_answer`` already solves for the solver's
    ``<search>...<information>...<answer>`` pattern, applied to the proposer's
    ``<search>...<information>...{"question":...}`` pattern: only the segment
    after the last completed tool observation can contain the final protocol
    JSON. Before any observation, a native ``<think>`` block left unmatched
    after masking means the trajectory is malformed. After an observation,
    synthesis is plain text and think-looking strings have no parser meaning.
    Returns the trimmed candidate text (still requires ``json.loads``
    downstream, e.g. via ``parse_candidate_details``) or ``None``.
    """
    response = str(response or "")
    information_closes = list(re.finditer(
        r"</information>", response, re.IGNORECASE
    ))
    if information_closes:
        # As in extract_answer: the rollout executed the search, so the text
        # after its result is scored whether or not thinking was closed first.
        response = response[information_closes[-1].end():]
    else:
        response = mask_native_thinking(response)
        # Tool-less historical/direct paths still fail closed on an unmatched
        # native-thinking delimiter.  After a real observation, think syntax is
        # intentionally not interpreted at all.
        if _THINK_TAG_RE.search(response):
            return None
    # Historical fresh-turn trajectories can contain a decoded assistant role
    # marker before the model text. The current one-think protocol continues
    # inline and does not create that marker, but last-brace extraction remains
    # compatible with old audit artifacts.
    #
    # Taking the FIRST opening brace here was safe only as long
    # as nothing between the last real tool result and the model's own
    # answer ever contained a "{" -- real v24a/v24b data showed exactly this
    # break when an older controller injected a COMPOSE-state user message
    # containing a literal JSON example: the FIRST brace after
    # `</information>` was the controller's example, not the model's answer.
    # The current controller injects no such message, but free post-search
    # analysis can still contain braces. Generation stops right after the
    # model's own JSON object
    # -- nothing model-generated ever follows it -- and that object is flat
    # (three string/list fields, no nested braces), so its own opening brace
    # is always the LAST "{" in the whole remainder, regardless of how many
    # earlier braces sit in injected controller text before it. Anchoring on
    # the last brace instead of the first makes this immune to that whole
    # bug class rather than merely safe under the current message text. See
    # program.md 2026-09-11.
    brace = response.rfind("{")
    if brace == -1:
        return None
    tail = response[brace:].strip()
    if not tail:
        return None
    return tail


# One environment-inserted tool result: an <information> opening, its body, and the NEAREST
# closing tag, where the body contains no other <information> opening. 2026-10-02: the old
# non-greedy pattern started at the FIRST literal "<information>" anywhere, so a tag the model
# merely mentioned in prose ("I need a real <information> result") swallowed the following real
# result up to its closing tag; that body was not JSON and the real block was never parsed.
# 149 multi-hop proposals across d2/d3/d6 were penalized as "no search" after searching.
INFORMATION_BLOCK_RE = re.compile(
    r"<information>((?:(?!<information>).)*?)</information>", re.DOTALL | re.IGNORECASE
)


def extract_returned_information_ids(response: str) -> set:
    """Every entry id actually returned inside a real ``<information>`` block.

    2026-09-09: found via real data that a multi-hop citation's validity
    check (``allowed_evidence_ids`` in ``parse_candidate_details``) only
    verifies an ``mN`` id exists SOMEWHERE in the dialog's full historical
    universe -- not that this trajectory's own search calls actually
    returned it. Since ids are plain sequential integers with no semantic
    content, a model can guess a plausible-looking id without ever
    searching and have the citation pass format validation; 35 real
    zero-search candidates did exactly this in one batch (all still caught
    downstream by gate_A/gate_MH, since the guessed content doesn't match
    reality, but at the cost of a wasted rollout). This function recovers
    the ids a trajectory ACTUALLY saw returned, so the trainer can check a
    historical citation against real search provenance instead of the
    full universe.

    Multiple ``<information>`` blocks (one per search round) are all
    scanned. Each block's JSON is either a bare list of entry dicts (the
    normal case) or a ``{"result": [...]}`` wrapper; a "no results"/
    "no new results" string body yields no ids, not an error.
    """
    ids = set()
    for match in INFORMATION_BLOCK_RE.finditer(str(response or "")):
        try:
            obj = json.loads(match.group(1))
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(obj, dict):
            obj = obj.get("result")
        if not isinstance(obj, list):
            continue
        for entry in obj:
            if isinstance(entry, dict) and isinstance(entry.get("id"), str):
                ids.add(entry["id"])
    return ids


def aggregate_judge_votes(votes, mode: str = "mean") -> float:
    """One answer's self-judge verdict from its sampled votes (2026-11-02, ledger 410).

    ``mean`` (legacy): the average vote. ``unanimous``: correct only when every vote says correct (the minimum).
    With a noisy judge the mean turns a split vote into 0.5, which the proposer's 4s(1-s) difficulty reward pays
    as ideal difficulty: on c63 the accepted single-hop gold answers grew from 4 to 65 words (median) by step 17,
    where the judge is near chance (filter_audit). Unanimity scores an answer the judge cannot grade reliably 0,
    so only reliably gradable correctness counts; it is a measurement rule, not a reward term.
    """
    votes = [float(v) for v in votes]
    if not votes:
        raise ValueError("no votes")
    if mode == "mean":
        return sum(votes) / len(votes)
    if mode == "unanimous":
        return min(votes)
    raise ValueError(f"self_judge_aggregate must be mean or unanimous, got {mode!r}")
