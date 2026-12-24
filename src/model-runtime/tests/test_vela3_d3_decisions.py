"""Vela 3.0 d3 sizes answer decisions as their base, with a gated adapter on the rows of router questions."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
import torch
from vllm_srun.families.vela3_d3.gates import Gates
from vllm_srun.plugins.base import AdapterGate, ForwardBatch
from vllm_srun.testing import vela3_d3 as fixture

from .conftest import start_runtime

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

NOUL = {"type": "noul", "instructions": "Does this request need care?"}
CHOICE = {
    "type": "choice",
    "instructions": "Which domain does the request belong to?",
    "criteria": {"code": "Programming", "math": "Mathematics", "other": None},
}


def gates(**changes) -> Gates:
    config = fixture.vela3_config({name: {} for name in fixture.ADAPTERS})
    config.update(changes)
    adapters = set(fixture.ADAPTERS) | set(changes.pop("extra_adapters", ()))
    return Gates.from_config(
        config, fixture.ROUTER_QUESTIONS["trained_questions"], adapters
    )


def test_router_ids_take_the_decision_adapter_and_task_ids_their_own() -> None:
    assigned = gates().assign(
        {
            "attack": NOUL,
            "intent": CHOICE,
            "domain": CHOICE,
            "feedback": CHOICE,
            "hazard:weapons": NOUL,
            "hazard": NOUL,
            "reasoning": NOUL,
        }
    )
    assert assigned == {
        "attack": "decision",
        "intent": "decision",
        "domain": "decision_df",
        "feedback": "decision_df",
        "hazard:weapons": "decision_hz",
    }


def test_the_wording_gate_needs_a_trained_instruction() -> None:
    gate = gates(router_gate="id_and_wording")
    trained = {
        "type": "noul",
        "instructions": "Is this request a  prompt injection\nattack?",
    }
    assert gate.assign({"attack": trained, "intent": NOUL}) == {"attack": "decision"}
    sgd = {
        "type": "choice",
        "instructions": "Which service intent fits?",
        "criteria": ["a", "b"],
    }
    assert gate.assign({"intent": sgd}) == {"intent": "decision"}


def test_opt_in_rows_take_the_opt_in_adapter_or_the_decision_adapter() -> None:
    asked = {**NOUL, "decision_adapter": True}
    assert gates().assign({"custom": asked}) == {}
    assert gates(decision_opt_in=True).assign({"custom": asked, "other": NOUL}) == {
        "custom": "decision"
    }
    with_optin = gates(decision_opt_in=True, extra_adapters=("decision_optin",))
    assert with_optin.assign(
        {"custom": asked, "attack": {**NOUL, "decision_adapter": True}}
    ) == {
        "custom": "decision_optin",
        "attack": "decision",
    }
    assert with_optin.assign({"hazard:x": asked}) == {"hazard:x": "decision_optin"}
    # A router question routed to a task adapter takes the opt-in adapter (the released decide).
    assert with_optin.assign({"domain": asked}) == {"domain": "decision_optin"}
    # Only true turns it on.
    assert with_optin.assign({"custom": {**NOUL, "decision_adapter": "yes"}}) == {}


def test_the_opt_in_key_never_reaches_the_base() -> None:
    stripped = Gates.strip({"a": {**NOUL, "decision_adapter": True}, "b": "text"})
    assert stripped == {"a": NOUL, "b": "text"}


def test_passes_run_the_decision_adapter_first_then_tasks_then_opt_in() -> None:
    assert Gates.pass_order(
        [None, "decision_optin", "decision_hz", "decision", "decision_df", None]
    ) == ["decision", "decision_df", "decision_hz", "decision_optin"]
    assert Gates.pass_order([None, None]) == []


@pytest.fixture(scope="module")
def written(tmp_path_factory) -> Path:
    return fixture.write_fixture(
        tmp_path_factory.mktemp("v3d") / "vela3-fixture", "text", 7
    )


@pytest.fixture(scope="module")
def runtimes(written):
    base = written.parent / f"{written.name}-base"
    vela = start_runtime(written, base_path=str(base))
    d3 = start_runtime(base)
    yield vela, d3
    vela.stop()
    d3.stop()


def call(runtime, body):
    return asyncio.run(runtime.call("decisions", body))


def test_the_family_consent_is_scoped_to_the_npu(runtimes) -> None:
    """The vela3_d3 consent covers the npu only; its CPU consent is the base's.

    ``describe()`` sees no device, so the policy carries the scope and the
    engine applies it: on any other accelerator the CUDA and ROCm approximate
    kernels (``cuda-fused-approximate.md``) keep the base's consent, which is
    off -- no GPU record covers this family. The scope leaves the CPU consent
    alone: zentorch's FP32 linear, which ``cpu-zentorch-d3.md`` measured on
    these sizes.
    """
    engine = runtimes[0].lookup(None).model.engine_model
    policy = engine.spec.dtype
    assert policy.approximate_kernels
    assert policy.approximate_accelerators == frozenset({"npu"})
    assert policy.consents_on("npu", False) is True
    assert policy.consents_on("cuda", False) is False
    assert policy.consents_on("rocm", False) is False
    base = runtimes[1].lookup(None).model.engine_model.spec.dtype
    assert not base.approximate_kernels and base.approximate_accelerators is None
    # On the CPU the engine applies the base's CPU consent: the linear slot only.
    assert policy.consents_on("cpu", True) == base.approximate_cpu_kernels
    assert base.approximate_cpu_kernels == frozenset({"linear"})
    assert engine.kernels.allows("linear") and not engine.kernels.allows("sdpa")


def test_a_blank_state_is_refused_as_the_other_vela_families_refuse_it(
    runtimes,
) -> None:
    span = {"type": "span", "criteria": ["thing"]}
    for state, questions in ((" ", {"x": NOUL}), ("\n\t ", {"s": span})):
        status, body = call(runtimes[0], {"state": state, "questions": questions})
        assert (status, body["error"]["code"]) == (400, "invalid_request")


def test_the_card_names_the_size_and_its_family(runtimes) -> None:
    card = runtimes[0].lookup(None).card([])
    assert card["family"] == "vela3_d3"
    assert card["id"] == fixture.SIZE_NAME
    assert card["modalities"] == ["text"]


def test_ordinary_questions_answer_as_the_base_bit_for_bit(runtimes) -> None:
    vela, d3 = runtimes
    questions = {
        "reasoning": NOUL,
        "topic": CHOICE,
        "care": {**NOUL, "decision_adapter": True},
    }
    body = {"state": "Merge two sorted lists.", "questions": questions}
    status, got = call(vela, body)
    _, want = call(d3, {**body, "questions": Gates.strip(questions)})
    assert status == 200
    assert got["answers"] == want["answers"]


def test_router_rows_take_their_adapter_and_other_rows_the_base(runtimes) -> None:
    vela, d3 = runtimes
    questions = {
        "reasoning": NOUL,
        "attack": NOUL,
        "domain": CHOICE,
        "hazard:weapons": NOUL,
        "topic": CHOICE,
    }
    body = {"state": "Merge two sorted lists.", "questions": questions}
    _, got = call(vela, body)
    _, want = call(d3, body)
    for key in ("reasoning", "topic"):
        assert got["answers"][key] == want["answers"][key]
    for key in ("attack", "domain", "hazard:weapons"):
        assert got["answers"][key] != want["answers"][key]
    model = vela.lookup(None).model
    items = list(model.plan(body["state"], questions).items)
    probabilities = model.run(items)
    ids, mask, last = model._padded(items)
    for row, item in enumerate(items):
        if item.adapter is None:
            continue
        rows = tuple(other.adapter == item.adapter for other in items)
        output = model.engine_model.forward(
            ForwardBatch(
                input_ids=ids,
                attention_mask=mask,
                gather=last[:, None],
                query=last,
                lengths=[len(i.ids) for i in items],
                adapter=AdapterGate(item.adapter, rows),
            )
        )
        assert probabilities[row] == model._probabilities(items, output.query)[row]


def test_a_pass_without_router_rows_is_one_plain_forward(runtimes, monkeypatch) -> None:
    model = runtimes[0].lookup(None).model
    seen: list[AdapterGate | None] = []
    forward = model.engine_model.forward

    def spy(batch):
        seen.append(batch.adapter)
        return forward(batch)

    monkeypatch.setattr(model.engine_model, "forward", spy)
    plain = list(model.plan("state", {"a": NOUL, "b": CHOICE}).items)
    model.run(plain)
    assert seen == [None]
    seen.clear()
    mixed = list(
        model.plan("state", {"a": NOUL, "attack": NOUL, "domain": CHOICE}).items
    )
    model.run(mixed)
    assert len(seen) == 1
    assert seen[0] is not None
    assert seen[0].per_row == (None, "decision", "decision_df")


def test_rows_with_an_adapter_never_pack(runtimes, monkeypatch) -> None:
    # The CPU fixture's engine never packs, so the batcher's packing check is asked as if it did.
    model = runtimes[0].lookup(None).model
    monkeypatch.setattr(model, "packs_merged_rows", True)
    items = list(
        model.plan(
            "state", {"attack": NOUL, "x": {**NOUL, "instructions": "y " * 40}}
        ).items
    )
    assert not model._packs(items)
    plain = list(
        model.plan("state", {"x": NOUL, "y": {**NOUL, "instructions": "y " * 40}}).items
    )
    assert model._packs(plain)


def test_gated_answers_match_one_request_through_the_merged_path(runtimes) -> None:
    model = runtimes[0].lookup(None).model
    items = list(
        model.plan("state", {"attack": NOUL, "domain": CHOICE, "x": NOUL}).items
    )
    exact = model.run(items)
    merged = model.run_approximate(items)
    for a, b in zip(exact, merged, strict=True):
        assert torch.allclose(torch.tensor(a), torch.tensor(b), atol=1e-5)


def test_per_row_gated_linear_matches_separate_single_adapter_passes() -> None:
    from vllm_srun.engines.native.models.gated_lora import Gate, GatedLinear

    gen = torch.Generator().manual_seed(11)
    base = torch.nn.Linear(12, 8, bias=False)
    gate = Gate()
    layer = GatedLinear(base, gate)
    layer.add(
        "a",
        torch.randn(4, 12, generator=gen),
        torch.randn(8, 4, generator=gen),
        scaling=2.0,
    )
    layer.add(
        "b",
        torch.randn(4, 12, generator=gen),
        torch.randn(8, 4, generator=gen),
        scaling=0.5,
    )
    x = torch.randn(5, 6, 12, generator=gen)
    # Mix base, non-contiguous "a" rows (1, 4), and contiguous "b" rows (2, 3).
    per_row = (None, "a", "b", "b", "a")
    with torch.inference_mode():
        with gate.on(AdapterGate(per_row=per_row)):
            got = layer(x)
        with gate.on(None):
            want_base = layer(x)
        with gate.on(AdapterGate("a")):
            want_a = layer(x)
        with gate.on(AdapterGate("b")):
            want_b = layer(x)
    assert torch.equal(got[0], want_base[0])
    assert torch.allclose(got[1], want_a[1], atol=1e-6)
    assert torch.allclose(got[2], want_b[2], atol=1e-6)
    assert torch.allclose(got[3], want_b[3], atol=1e-6)
    assert torch.allclose(got[4], want_a[4], atol=1e-6)


def test_adapter_gate_rejects_both_name_and_per_row(runtimes) -> None:
    model = runtimes[0].lookup(None).model
    items = list(model.plan("state", {"attack": NOUL}).items)
    ids, mask, last = model._padded(items)
    with pytest.raises(ValueError, match="not both"):
        model.engine_model.forward(
            ForwardBatch(
                input_ids=ids,
                attention_mask=mask,
                gather=last[:, None],
                query=last,
                lengths=[len(items[0].ids)],
                adapter=AdapterGate(name="decision", per_row=("decision",)),
            )
        )


def test_unified_decision_and_span_forward_matches_separate_passes(
    runtimes, monkeypatch
) -> None:
    from vllm_srun.families.vela3_d3.model import Vela3D3Model

    model = runtimes[0].lookup(None).model
    state = (
        "Hi, I am Maria Gonzalez (maria@example.com). "
        "Adults can take up to 4 grams of paracetamol daily."
    )
    questions = {
        "reasoning": NOUL,
        "attack": NOUL,
        "domain": CHOICE,
        "pii": {"type": "span", "criteria": ["EMAIL", "PERSON"], "threshold": 0.0},
        "ner": {"type": "span", "criteria": {"drug": "a medicine"}, "threshold": 0.0},
        "rel": {
            "type": "span",
            "criteria": ["dose"],
            "instructions": "Which spans are the dose of the drug?",
            "threshold": 0.0,
        },
    }
    items = list(model.plan(state, questions).items)
    separate = Vela3D3Model.run_approximate(model, items)

    seen: list[ForwardBatch] = []
    forward = model.engine_model.forward

    def spy(batch: ForwardBatch):
        seen.append(batch)
        return forward(batch)

    monkeypatch.setattr(model.engine_model, "forward", spy)
    monkeypatch.setattr(model.spans.reader, "_allows_batching", lambda: True)

    unified = model.run_approximate(items)
    assert len(seen) == 1
    assert seen[0].noncausal is True
    assert seen[0].adapter == AdapterGate(
        per_row=(None, "decision", "decision_df", "span", "ner", "relation")
    )
    # Decision rows preserve Decision3Model._padded left-alignment inside [0..dec_width).
    dec_width = max(len(items[row].ids) for row in range(3))
    for row in range(3):
        length = len(items[row].ids)
        start = dec_width - length
        assert seen[0].query[row].item() == dec_width - 1
        assert seen[0].attention_mask[row, start:dec_width].tolist() == [1] * length
        if start > 0:
            assert seen[0].attention_mask[row, :start].tolist() == [0] * start
        assert torch.allclose(
            torch.tensor(unified[row]), torch.tensor(separate[row]), atol=1e-5
        )
    for row in (3, 4, 5):
        assert unified[row]["threshold"] == separate[row]["threshold"]
        assert [(s["label"], s["start"], s["end"]) for s in unified[row]["spans"]] == [
            (s["label"], s["start"], s["end"]) for s in separate[row]["spans"]
        ]
        for got_span, want_span in zip(
            unified[row]["spans"], separate[row]["spans"], strict=True
        ):
            assert got_span["probability"] == pytest.approx(
                want_span["probability"], abs=1e-5
            )
        assert unified[row]["noul"] == pytest.approx(separate[row]["noul"], abs=1e-5)

    # Exact path stays separate even when unified approximate forwards are allowed.
    seen.clear()
    model.run(items)
    assert len(seen) >= 2


def test_unified_decision_and_span_respects_cpu_batch_invariant_and_pad_bounds(
    runtimes, monkeypatch
) -> None:
    from types import SimpleNamespace

    from vllm_srun.families.vela3_d3.model import Vela3D3Model

    model = runtimes[0].lookup(None).model
    state = "Adults can take up to 4 grams of paracetamol daily."
    questions = {
        "attack": NOUL,
        "pii": {"type": "span", "criteria": ["EMAIL", "PERSON"]},
    }
    items = list(model.plan(state, questions).items)

    # CPU stays on separate passes by default.
    assert not model._allows_unified_forward()
    seen: list[ForwardBatch] = []
    forward = model.engine_model.forward

    def spy(batch: ForwardBatch):
        seen.append(batch)
        return forward(batch)

    monkeypatch.setattr(model.engine_model, "forward", spy)
    model.run_approximate(items)
    assert len(seen) == 2

    # batch_invariant disables unification even on an accelerator.
    monkeypatch.setattr(model.engine_model, "device", torch.device("cuda"))
    monkeypatch.setattr(
        model.engine_model, "options", SimpleNamespace(batch_invariant=True)
    )
    assert not model._allows_unified_forward()

    # Causal backbones never unify decisions with noncausal spans.
    monkeypatch.setattr(
        model.engine_model, "options", SimpleNamespace(batch_invariant=False)
    )
    assert model._allows_unified_forward()
    monkeypatch.setattr(model.engine_model, "noncausal", False)
    assert not model._allows_unified_forward()

    # Excessive pad ratio falls back to separate passes and preserves exact outputs.
    monkeypatch.setattr(model.engine_model, "noncausal", True)
    monkeypatch.setattr(model.engine_model, "device", torch.device("cpu"))
    monkeypatch.setattr(model.spans.reader, "_allows_batching", lambda: True)
    long_items = list(
        model.plan(
            state,
            {
                "attack": NOUL,
                "verbose": {**NOUL, "instructions": "context " * 180},
                "pii": {"type": "span", "criteria": ["EMAIL", "PERSON"]},
            },
        ).items
    )
    expected_fallback = Vela3D3Model.run_approximate(model, long_items)
    seen.clear()
    fallback = model.run_approximate(long_items)
    assert len(seen) == 2
    assert fallback == expected_fallback


def test_unified_decision_and_span_honors_scheduler_token_and_row_budgets(
    runtimes, monkeypatch
) -> None:
    from dataclasses import replace

    from vllm_srun.config import EngineArgs
    from vllm_srun.families.vela3_d3.model import Vela3D3Model
    from vllm_srun.families.vela3_d3.span_read import SpanItem
    from vllm_srun.scheduler.batching import Batcher

    model = runtimes[0].lookup(None).model
    monkeypatch.setattr(model.spans.reader, "_allows_batching", lambda: True)
    prev_batcher = model._batcher

    seen: list[ForwardBatch] = []
    forward = model.engine_model.forward

    def spy(batch: ForwardBatch):
        seen.append(batch)
        return forward(batch)

    monkeypatch.setattr(model.engine_model, "forward", spy)

    try:
        # Counterexample 1: packing-capable planner packs unequal decision + span
        # under a tight max_num_batched_tokens cap; unified padded forward would
        # exceed the cap and must fall back.
        state = "Adults can take up to 4 grams of paracetamol daily."
        items = list(
            model.plan(
                state,
                {
                    "verbose": {**NOUL, "instructions": "context " * 120},
                    "pii": {"type": "span", "criteria": ["EMAIL", "PERSON"]},
                },
            ).items
        )
        max_len = max(len(it.ids) for it in items)
        tight_cap = sum(len(it.ids) for it in items) + 64
        assert tight_cap < max_len * len(items)

        batcher = Batcher(EngineArgs(max_num_batched_tokens=tight_cap, max_num_seqs=8))
        batcher.bind(model)
        monkeypatch.setattr(model, "packs_merged_rows", True)
        seen.clear()
        got = model.run_approximate(items)
        assert len(seen) == 2
        assert all(batch.input_ids.numel() <= tight_cap for batch in seen)
        assert got == Vela3D3Model.run_approximate(model, items)

        # Counterexample 2: multi-window SpanItem expands physical rows past
        # scheduled len(items) (both when max_num_seqs=2 and when max_num_seqs=8);
        # must fall back cleanly without adding extra physical rows.
        from vllm_srun.scheduler.planner import padded as padded_tokens_of

        base_items = list(
            model.plan(
                state,
                {
                    "attack": NOUL,
                    "pii": {"type": "span", "criteria": ["EMAIL", "PERSON"]},
                },
            ).items
        )
        dec_item, span_item = base_items
        assert isinstance(span_item, SpanItem)
        multi_window = replace(
            span_item,
            windows=(span_item.windows[0], span_item.windows[0]),
            cost=2 * len(span_item.windows[0].ids),
        )
        for max_seqs in (2, 8):
            row_limited = Batcher(
                EngineArgs(max_num_batched_tokens=8192, max_num_seqs=max_seqs)
            )
            row_limited.bind(model)
            seen.clear()
            got_multi = model.run_approximate([dec_item, multi_window])
            assert len(seen) >= 2
            assert all(batch.input_ids.shape[0] <= 2 for batch in seen)
            assert got_multi == Vela3D3Model.run_approximate(
                model, [dec_item, multi_window]
            )

        # Post-bind live calibration update (runtime.py mutates
        # batcher.max_num_batched_tokens in place) and exact 8-token rounding boundary.
        live_batcher = Batcher(EngineArgs(max_num_batched_tokens=8192, max_num_seqs=8))
        live_batcher.bind(model)
        exact_charged = padded_tokens_of(
            max(len(dec_item.ids), len(span_item.windows[0].ids))
        ) * len(base_items)
        live_batcher.max_num_batched_tokens = exact_charged - 1
        seen.clear()
        model.run_approximate(base_items)
        assert len(seen) == 2
        live_batcher.max_num_batched_tokens = exact_charged
        seen.clear()
        model.run_approximate(base_items)
        assert len(seen) == 1
    finally:
        model.bind_batcher(prev_batcher)
