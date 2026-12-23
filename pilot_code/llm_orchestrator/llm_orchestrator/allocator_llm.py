"""LLM-driven allocator with a deterministic safety net.

Flow per ``allocate`` call:
  1. If no API key / no client -> fall back to Hungarian (so the node runs
     fine without any credentials).
  2. Call the LLM (JSON-forced) with the current state, with a timeout.
  3. Validate the proposal through ``safety.validate_assignments``.
  4. If valid -> use it. Otherwise (bad JSON, timeout, error, or any safety
     violation) -> fall back to Hungarian and record why.

When ``safety_enabled=False`` (Baseline B2, LLM-only), steps 3-4 change: the
proposal is still validated but ONLY for logging/counting (``safety_would_reject``)
— it is never filtered or fallen back on safety grounds, and the empty-proposal
guard is disabled. Hard transport/parse errors still fall back so the run cannot
crash.

After every call, ``self.last_meta`` holds CSV-ready metadata:
``{allocator, model, llm_latency, used_fallback, rationale, safety_enabled,
safety_would_reject}`` plus running ``hallucination_caught`` /
``safety_would_reject`` counts.
"""

import json
import time
from typing import Dict, List, Optional, Tuple

from .allocator_base import AllocatorBase
from .allocator_hungarian import HungarianAllocator
from .llm_client import LLMClient
from .safety import validate_assignments

SYSTEM_PROMPT = (
    "You are a drone mission allocator. Assign idle drones to unvisited targets "
    "to minimise total travel distance. You MUST reply with a single JSON object "
    "of exactly this shape:\n"
    '{"assignments": [{"drone_id": <int>, "target_id": <int>}], '
    '"rationale": "<short string>"}\n'
    "Rules: only use drone ids and target ids that appear in the input; each "
    "drone at most once; each target at most once; never exceed max_range (a "
    "drone may carry its own 'max_range' which overrides the global one); it is "
    "OK to leave drones or targets unassigned if there is no good pairing. If a "
    "target has a 'priority' > 0 (optionally with a 'deadline_s'), prefer "
    "assigning it first."
)


class LLMAllocator(AllocatorBase):
    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: Optional[str],
        max_range: Optional[float],
        field_bounds: Optional[dict] = None,
        timeout: float = 10.0,
        logger=None,
        safety_enabled: bool = True,
    ):
        self.model = model
        self.max_range = max_range
        self.field_bounds = field_bounds
        self.timeout = timeout
        self.logger = logger
        # Safety layer toggle. True (default) = safety net active. False =
        # Baseline B2 (LLM-only): validate for metrics only, never filter/fallback
        # on safety grounds.
        self.safety_enabled = safety_enabled
        self.fallback = HungarianAllocator(max_range=max_range)
        # Caught invalid/unsafe LLM output (bad ids, dup, out-of-range, bad JSON).
        # Only incremented when the safety layer is ENABLED and actually acts.
        self.hallucination_caught = 0
        # LLM returned an empty list while feasible work existed — a *quality*
        # miss, NOT a safety violation, so it is counted separately to keep the
        # hallucination metric honest.
        self.empty_proposal_fallback = 0
        # Baseline B2 metric: how many safety violations the LLM emitted while the
        # safety layer was OFF (counted per violation, logged, but NOT acted on).
        self.safety_would_reject = 0
        # Stage 3 usage accounting (accumulated across the run).
        self.tokens_total = 0
        self.cost_total = 0.0
        self.last_raw = ''            # raw LLM response of the most recent call
        # Stage 4: the LLM's own proposal (before any fallback) and the safety
        # problems found in it, for the most recent call. Logged as PROPOSAL rows.
        self.last_proposal = None     # list of (drone_id, target_id) or None
        self.last_problems = []       # list of problem strings
        self.n_llm_calls = 0          # completed LLM API calls in this run
        self.last_user_prompt = ''    # most recent user prompt (for provenance)
        self._last_usage = {}         # per-call usage for last_meta

        self.client: Optional[LLMClient] = None
        if api_key:
            try:
                self.client = LLMClient(base_url=base_url, api_key=api_key, model=model)
            except Exception as exc:  # noqa: BLE001
                self._warn(f"LLM client init failed, will use fallback: {exc}")

        self.last_meta = self._meta(used_fallback=True, rationale='not run yet')

    # ------------------------------------------------------------------ #
    def allocate(
        self,
        drones: List[Dict],
        targets: List[Dict],
    ) -> List[Tuple[int, int]]:
        self.last_proposal = None
        self.last_problems = []
        if not drones or not targets:
            self.last_meta = self._meta(used_fallback=False, rationale='')
            return []

        # 1) no client -> deterministic fallback
        if self.client is None:
            return self._do_fallback(drones, targets, 'no api key / client unavailable')

        # 2) call the LLM
        user_prompt = self._build_user_prompt(drones, targets)
        self.last_user_prompt = user_prompt
        self._last_usage = {}  # cleared so an LLM-error fallback shows no usage
        t0 = time.monotonic()
        try:
            data, info = self.client.complete_json(
                SYSTEM_PROMPT, user_prompt, self.timeout)
            latency = time.monotonic() - t0
        except Exception as exc:  # noqa: BLE001 - timeout / network / parse
            latency = time.monotonic() - t0
            return self._do_fallback(
                drones, targets, f'llm error: {exc}', latency=latency)

        # Record usage for this call (accumulated across the run) + raw response.
        self._record_usage(info)
        self.n_llm_calls += 1

        # 3) parse + validate
        try:
            assignments = self._parse(data)
        except Exception as exc:  # noqa: BLE001
            self.hallucination_caught += 1
            self.last_problems = [f'bad json shape: {exc}']
            return self._do_fallback(
                drones, targets, f'bad json shape: {exc}',
                latency=latency, hallucination=True)

        rationale = str(data.get('rationale', ''))[:300]

        # 3) safety layer. Always run validate for metrics; behaviour then depends
        #    on whether the safety layer is enabled.
        ok, problems = validate_assignments(
            assignments, drones, targets, self.max_range)
        self.last_proposal = list(assignments)
        self.last_problems = list(problems)

        if not self.safety_enabled:
            # Baseline B2 (LLM-only, no safety): count/log what safety WOULD have
            # rejected, but do NOT filter, fall back, or apply the empty-proposal
            # guard. Return the raw LLM assignments. (Hard transport/parse errors
            # above still fall back so the run does not crash.)
            if problems:
                self.safety_would_reject += len(problems)
                for p in problems:
                    self._warn(f"B2 safety-off: would reject {p}")
            self._info(
                f"LLM allocated (safety OFF) {assignments} in {latency:.2f}s "
                f"({self.client.transport}); rationale: {rationale}")
            self.last_meta = self._meta(
                used_fallback=False, rationale=rationale, latency=latency)
            return assignments

        # --- safety layer ENABLED (default) ---
        if not ok:
            self.hallucination_caught += 1
            self._warn(f"safety rejected LLM proposal: {problems}")
            return self._do_fallback(
                drones, targets,
                f'safety reject: {"; ".join(problems)[:200]}',
                latency=latency, hallucination=True)

        # 3b) empty-proposal guard: an empty list is *valid* but may be a quality
        # miss. Only accept it if Hungarian on the SAME snapshot is also empty
        # (i.e. nothing is genuinely reachable within max_range); otherwise fall
        # back to Hungarian. This is NOT a hallucination — count it separately.
        if not assignments:
            hint = self.fallback.allocate(drones, targets)
            if hint:
                self.empty_proposal_fallback += 1
                self._warn(
                    "LLM returned empty despite feasible work -> Hungarian "
                    f"{hint}")
                self.last_meta = self._meta(
                    used_fallback=True,
                    rationale='LLM returned empty despite feasible work',
                    latency=latency)
                return hint
            # Hungarian also empty -> genuinely nothing feasible; accept empty.

        # 4) accept
        self._info(
            f"LLM allocated {assignments} in {latency:.2f}s ({self.client.transport}); "
            f"rationale: {rationale}")
        self.last_meta = self._meta(
            used_fallback=False, rationale=rationale, latency=latency)
        return assignments

    # ------------------------------------------------------------------ #
    def _record_usage(self, info: dict):
        """Accumulate token/cost usage and stash the raw response."""
        info = info or {}
        self.last_raw = info.get('raw', '') or ''
        tot = info.get('total_tokens')
        cost = info.get('cost')
        self._last_usage = {
            'tokens': tot, 'cost': cost,
            'prompt_tokens': info.get('prompt_tokens'),
            'completion_tokens': info.get('completion_tokens'),
        }
        if isinstance(tot, (int, float)):
            self.tokens_total += int(tot)
        if isinstance(cost, (int, float)):
            self.cost_total += float(cost)

    def _build_user_prompt(self, drones: List[Dict], targets: List[Dict]) -> str:
        # Include per-drone range (S3 range-limit) and target priority/deadline
        # (S3 priority) only when present, so ordinary rounds stay compact.
        def drone_entry(d):
            e = {'id': d['id'], 'x': round(d['x'], 3), 'y': round(d['y'], 3),
                 'idle': True}
            if d.get('max_range') is not None:
                e['max_range'] = round(float(d['max_range']), 2)
            return e

        def target_entry(t):
            e = {'id': t['id'], 'x': round(t['x'], 3), 'y': round(t['y'], 3)}
            if t.get('priority'):
                e['priority'] = t['priority']
            if t.get('deadline') is not None:
                e['deadline_s'] = round(float(t['deadline']), 1)
            return e

        state = {
            'drones': [drone_entry(d) for d in drones],
            'targets': [target_entry(t) for t in targets],
            'field_bounds': self.field_bounds,
            'max_range': self.max_range,
        }
        return (
            "Current mission state (all listed drones are idle; all listed "
            "targets are unvisited):\n"
            + json.dumps(state)
            + "\nReturn the JSON assignment object now."
        )

    def _parse(self, data: dict) -> List[Tuple[int, int]]:
        items = data['assignments']
        out: List[Tuple[int, int]] = []
        for it in items:
            out.append((int(it['drone_id']), int(it['target_id'])))
        return out

    def _do_fallback(self, drones, targets, reason, latency='', hallucination=False):
        res = self.fallback.allocate(drones, targets)
        self._warn(f"fallback to Hungarian ({reason}) -> {res}")
        self.last_meta = self._meta(
            used_fallback=True, rationale=reason, latency=latency)
        return res

    def _meta(self, used_fallback: bool, rationale: str, latency='') -> dict:
        if isinstance(latency, float):
            latency = f'{latency:.3f}'
        u = self._last_usage or {}
        return {
            'allocator': 'llm',
            'model': self.model,
            'llm_latency': latency,
            'used_fallback': used_fallback,
            'rationale': rationale,
            'safety_enabled': self.safety_enabled,
            'safety_would_reject': self.safety_would_reject,
            'tokens': u.get('tokens', ''),
            'api_cost': u.get('cost', ''),
        }

    # --- logging helpers (no-op if no logger given) -------------------- #
    def _info(self, msg: str):
        if self.logger:
            self.logger.info(msg)

    def _warn(self, msg: str):
        if self.logger:
            self.logger.warn(msg)
