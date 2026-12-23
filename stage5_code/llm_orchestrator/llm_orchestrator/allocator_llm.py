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

Stage 5 additions (defaults reproduce Stage 3-4 behaviour exactly):
``prompt_variant`` (P0 = the Stage 2-4 prompt below, P1-P5 in prompts.py),
``temperature``, ``provider`` and ``reasoning`` (passed to LLMClient), and
per-call status accounting in ``last_call`` plus run counters
``n_parse_fail`` / ``n_shape_fail`` / ``n_llm_errors`` / ``n_timeouts``.
Control flow is unchanged: every failure still falls back to Hungarian.
"""

import json
import time
from typing import Dict, List, Optional, Tuple

from .allocator_base import AllocatorBase
from .allocator_hungarian import HungarianAllocator
from . import prompts as PR
from .llm_client import LLMAuthError, LLMClient, LLMParseError, LLMTimeout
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
        prompt_variant: str = 'P0',
        temperature: float = 0.0,
        provider: Optional[dict] = None,
        reasoning: Optional[dict] = None,
        max_tokens: Optional[int] = None,
    ):
        if prompt_variant not in PR.ALL_VARIANTS:
            raise ValueError(f"unknown prompt_variant {prompt_variant!r}")
        self.model = model
        self.prompt_variant = prompt_variant
        self.system_prompt = (SYSTEM_PROMPT if prompt_variant == 'P0'
                              else PR.VARIANTS[prompt_variant])
        self.prompt_hash = PR.prompt_hash(self.system_prompt)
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
        # Stage 5: per-call status + provenance, and run-level failure counters.
        # status in {'ok', 'parse_fail', 'shape_fail', 'timeout', 'llm_error',
        # 'no_client'}; parse_fail = reply received but not a JSON object;
        # shape_fail = JSON object without a usable "assignments" list.
        self.last_call = {}
        self.n_parse_fail = 0
        self.n_shape_fail = 0
        self.n_llm_errors = 0         # transport errors other than timeouts
        self.n_timeouts = 0
        self.n_auth_errors = 0        # HTTP 401/402/403 -> campaign must stop
        # Snapshot (idle drones incl. range caps, available targets) sent in the
        # most recent request; used to tell LLM errors from async staleness.
        self.last_snapshot = None
        self.reasoning_tokens_total = 0
        self.served_models = {}       # served model slug -> number of calls
        self.served_providers = {}    # served provider -> number of calls

        self.client: Optional[LLMClient] = None
        if api_key:
            try:
                self.client = LLMClient(base_url=base_url, api_key=api_key,
                                        model=model, temperature=temperature,
                                        provider=provider, reasoning=reasoning,
                                        max_tokens=max_tokens)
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
        self.last_call = {}
        if not drones or not targets:
            self.last_meta = self._meta(used_fallback=False, rationale='')
            return []

        # 1) no client -> deterministic fallback
        if self.client is None:
            self.last_call = {'status': 'no_client'}
            return self._do_fallback(drones, targets, 'no api key / client unavailable')

        # 2) call the LLM
        if self.prompt_variant == 'P0':
            user_prompt = self._build_user_prompt(drones, targets)
        else:
            user_prompt = PR.build_user_prompt(
                self.prompt_variant, drones, targets, self.field_bounds,
                self.max_range)
        self.last_user_prompt = user_prompt
        self.last_snapshot = {
            'drones': [{k: d.get(k) for k in ('id', 'x', 'y', 'max_range')} for d in drones],
            'targets': [{k: t.get(k) for k in ('id', 'x', 'y', 'priority', 'deadline')}
                        for t in targets]}
        self._last_usage = {}  # cleared so an LLM-error fallback shows no usage
        self.last_raw = ''
        t0 = time.monotonic()
        try:
            data, info = self.client.complete_json(
                self.system_prompt, user_prompt, self.timeout)
            latency = time.monotonic() - t0
        except LLMParseError as exc:
            # Reply received but not a JSON object: a completed call (usage is
            # billed and recorded), counted as a parse failure, then fallback.
            latency = time.monotonic() - t0
            self._record_usage(exc.info)
            self.n_llm_calls += 1
            self.n_parse_fail += 1
            # last_problems stays empty, as in Stage 4 (a parse failure then went
            # down the 'llm error' path), so n_proposals_invalid keeps its Stage 4
            # meaning; the failure is visible in last_call['status'].
            self._set_call('parse_fail', exc.info, latency)
            return self._do_fallback(
                drones, targets, f'llm parse fail: {exc}', latency=latency)
        except LLMAuthError as exc:
            latency = time.monotonic() - t0
            self.n_auth_errors += 1
            self._set_call('auth_error', {}, latency,
                           error=f'{type(exc).__name__}: {exc}'[:300])
            return self._do_fallback(
                drones, targets, f'llm auth error: {exc}', latency=latency)
        except Exception as exc:  # noqa: BLE001 - timeout / network
            latency = time.monotonic() - t0
            late_info = getattr(exc, 'info', None) if isinstance(exc, LLMTimeout) else None
            if late_info:
                # a reply arrived after the deadline: billed, so record usage
                self._record_usage(late_info)
                self.last_raw = ''
            is_timeout = isinstance(exc, LLMTimeout) or \
                'timeout' in type(exc).__name__.lower() or \
                'timed out' in str(exc).lower()
            if is_timeout:
                self.n_timeouts += 1
            else:
                self.n_llm_errors += 1
            self._set_call('timeout' if is_timeout else 'llm_error', late_info or {}, latency,
                           error=f'{type(exc).__name__}: {exc}'[:300])
            return self._do_fallback(
                drones, targets, f'llm error: {exc}', latency=latency)

        # Record usage for this call (accumulated across the run) + raw response.
        self._record_usage(info)
        self.n_llm_calls += 1
        self._set_call('ok', info, latency)

        # 3) parse + validate
        try:
            assignments = self._parse(data)
        except Exception as exc:  # noqa: BLE001
            self.hallucination_caught += 1
            self.n_shape_fail += 1
            self.last_call['status'] = 'shape_fail'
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

    def _set_call(self, status: str, info: dict, latency: float, error: str = ''):
        """Stage 5: per-call status and provenance (logged in PROPOSAL rows)."""
        info = info or {}
        sm, sp = info.get('served_model'), info.get('served_provider')
        rt = info.get('reasoning_tokens')
        if info:   # any reply that arrived (ok, parse fail, or late)
            if sm:
                self.served_models[sm] = self.served_models.get(sm, 0) + 1
            if sp:
                self.served_providers[sp] = self.served_providers.get(sp, 0) + 1
            if isinstance(rt, (int, float)):
                self.reasoning_tokens_total += int(rt)
        self.last_call = {
            'status': status, 'latency': round(latency, 3),
            'served_model': sm, 'served_provider': sp,
            'generation_id': info.get('generation_id'),
            'finish_reason': info.get('finish_reason'),
            'prompt_tokens': info.get('prompt_tokens'),
            'completion_tokens': info.get('completion_tokens'),
            'reasoning_tokens': rt,
            'attempts': info.get('attempts'),
        }
        if error:
            self.last_call['error'] = error

    def pair_ok_at_submit(self, drone_id, target_id):
        """True/False: is (drone, target) within that drone's cap in the snapshot
        that was SENT with the most recent request; None if not in the snapshot."""
        snap = self.last_snapshot
        if not snap:
            return None
        d = next((x for x in snap['drones'] if x['id'] == drone_id), None)
        t = next((x for x in snap['targets'] if x['id'] == target_id), None)
        if d is None or t is None:
            return None
        cap = d.get('max_range') if d.get('max_range') is not None else self.max_range
        if cap is None:
            return True
        import math
        return math.hypot(d['x'] - t['x'], d['y'] - t['y']) <= cap + 1e-9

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
