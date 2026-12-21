"""Inspect source choices with MCEG without promoting their scientific support."""

import json
from pathlib import Path
import re

import pytest

pytest.importorskip("mceg.schema_v04")

from mceg import load_contract
from mceg.__main__ import main
from mceg.decisions import decision_basis_checks
from mceg.check import check_contract


ROOT = Path(__file__).resolve().parents[2]
DECISIONS = ROOT / "mceg/decisions"
DIGEST_PROFILE = "pydantic-2.7.3"


def test_all_decision_basis_pins_resolve_to_the_recorded_review():
    paths = sorted(DECISIONS.glob("*.yaml"))
    assert len(paths) == 17
    count = 0
    for path in paths:
        contract = load_contract(path)
        for decision in contract.decisions:
            check = decision_basis_checks(contract, decision, digest_profile=DIGEST_PROFILE)[0]
            assert check["status"] == "PASS", (path.name, decision.id, check)
        count += len(contract.decisions)
    assert count == 131


def test_transcribed_assessments_preserve_original_claims_and_subjects():
    for path in sorted(DECISIONS.glob("*.yaml")):
        contract = load_contract(path)
        evidence = next(item for item in contract.evidence if item.id == "archived_review")
        source = next(item.source for item in evidence.artifacts
                      if item.source.startswith("mceg/contracts/"))
        original = load_contract(ROOT / source)
        if original.schema_version == "0.1":
            # The legacy declaration predates explicit Subjects and Assessments.
            continue
        for assessment in contract.assessments:
            before = next(item for item in original.assessments if item.id == assessment.id)
            for field in ("claim", "claim_revision", "status", "reasons", "context"):
                assert getattr(assessment, field) == getattr(before, field)
            claim = next(item for item in contract.claims
                         if (item.id, item.revision) == (assessment.claim, assessment.claim_revision))
            old_claim = next(item for item in original.claims
                             if (item.id, item.revision) == (before.claim, before.claim_revision))
            for field in ("kind", "statement", "scope"):
                assert getattr(claim, field) == getattr(old_claim, field)
            context = next(item for item in contract.contexts if item.id == assessment.context)
            old_context = next(item for item in original.contexts if item.id == before.context)
            assert context == old_context
            subject = next(item for item in contract.subjects if item.id == assessment.subject)
            old_subject = next(item for item in original.subjects if item.id == before.subject)
            assert subject.implementation == old_subject.implementation
            for source, digest in subject.selected_files.items():
                assert old_subject.selected_files[source] == digest


def test_changed_recorded_premise_requires_review_without_changing_selection():
    contract = load_contract(DECISIONS / "c2h_v1.yaml")
    decision = contract.decisions[0]
    selected = decision.selected
    evidence = next(item for item in contract.evidence if item.id == "archived_review")
    evidence.summary += " Synthetic changed premise."
    assert decision_basis_checks(contract, decision, digest_profile=DIGEST_PROFILE)[0]["status"] == "FAIL"
    assert decision.selected == selected


def test_c2h_cli_exposes_conditional_choice_and_unknown_support(capsys):
    path = DECISIONS / "c2h_v1.yaml"
    contract = load_contract(path)
    decision = contract.decisions[0]
    assert any(a.status == "unknown" for a in contract.assessments)
    assert main(["explain", str(path), "--decision", decision.id,
                 "--investigation", "--digest-profile", DIGEST_PROFILE, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)["contracts"][0]
    item = report["items"][0]
    assert item["record"]["selected"] == decision.selected
    assert item["basis_checks"][0]["status"] == "PASS"
    assert any(a["status"] == "unknown" for a in item["basis_assessments"])
    assert any(a.status == "unknown" for a in load_contract(path).assessments)


def _decision_id(species):
    species = species.replace("+", "_plus").replace("-", "_minus")
    return "source_choice_" + re.sub(r"[^A-Za-z0-9_.-]", "_", species)


def test_every_frozen_source_choice_has_a_scoped_mceg_decision():
    count = 0
    datasets = sorted((ROOT / "src/exogibbs/data/curated").glob("*.json"))
    assert {p.stem for p in DECISIONS.glob("*.yaml")} == {p.stem for p in datasets}
    assert len(datasets) == 17
    for path in datasets:
        data = json.loads(path.read_text())
        choices = data.get("decisions") or {data["species"]: data["decision"]}
        choices = {**choices, **data.get("retained_decisions", {})}
        contract = load_contract(DECISIONS / (path.stem + ".yaml"))
        assert contract.schema_version == "0.4"
        decisions = {item.id: item for item in contract.decisions}
        assert len(decisions) == len(contract.decisions) == len(choices)
        assert set(decisions) == {_decision_id(species) for species in choices}
        for species, choice in choices.items():
            decision = decisions[_decision_id(species)]
            assert decision.revision == "1"
            assert decision.reasons[0] == choice["reason"]
            expected = "retain_base" if species in data.get("retained_decisions", {}) else "recorded_source"
            assert decision.selected == expected
            assert decision.selected in {option.id for option in decision.options}
            assert decision.scope and decision.limitations
            if "condition" in choice:
                assert choice["condition"] in decision.limitations
            assert decision.basis
        count += len(decisions)
    assert count == 131


def test_decisions_pin_existing_evidence_without_rewriting_frozen_artifacts():
    for path in sorted(DECISIONS.glob("*.yaml")):
        contract = load_contract(path)
        evidence = next(item for item in contract.evidence if item.id == "archived_review")
        sources = {item.source for item in evidence.artifacts}
        assert f"src/exogibbs/data/curated/{path.stem}.json" in sources
        assert any(source.startswith("mceg/contracts/") for source in sources)
        report = check_contract(path, {}, evidence_id=evidence.id, root=ROOT)
        integrity = next(c for c in report["checks"] if c["name"] == "artifact_hashes")
        assert integrity["status"] == "PASS", (path.name, integrity)
        assert len(report["integrity"]["artifact_hashes"]) == len(evidence.artifacts)
        assert all(any(pin.kind == "evidence" and pin.id == evidence.id for pin in decision.basis)
                   for decision in contract.decisions)
