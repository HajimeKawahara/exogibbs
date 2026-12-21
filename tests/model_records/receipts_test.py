"""Provider-specific receipt expectations; MCEG checks the saved file bytes."""

import json
from pathlib import Path

import pytest


DATA = Path(__file__).resolve().parents[2] / "tests/data/validation"


@pytest.fixture
def receipt(request):
    return json.loads((DATA / request.param).read_text())


@pytest.mark.parametrize('receipt,expected', [
    ('alh_equilibrium_impact/20261102/receipt.json', {'result': 'passed', 'dtype': 'float64'}),
    ('alh_source_review/20261102/receipt.json', {'execution_kind': 'fresh_offline_execution', 'result': 'passed'}),
    ('c2h2_equilibrium_impact/20261106/receipt.json', {'result': 'passed', 'dtype': 'float64'}),
    ('c2h_equilibrium_impact/20261102/receipt.json', {'result': 'passed'}),
    ('c2n2_candidate/20261106/receipt.json', {'result': 'passed', 'backend': 'cpu'}),
    ('c3_equilibrium_impact/20261102/receipt.json', {'result': 'passed', 'dtype': 'float64'}),
    ('c3_source_review/20261102/receipt.json', {'execution_kind': 'fresh_offline_execution', 'result': 'passed'}),
    ('c3o2_candidate/20261106/receipt.json', {'result': 'passed', 'backend': 'cpu'}),
    ('ch2_equilibrium_impact/20261106/receipt.json', {'result': 'passed', 'dtype': 'float64', 'backend': 'cpu'}),
    ('ch2o_candidate/20261105/receipt.json', {'result': 'passed'}),
    ('ch2o_equilibrium_impact/20261105/receipt.json', {'result': 'passed', 'dtype': 'float64'}),
    ('cn_candidate/20261106/receipt.json', {'result': 'passed', 'dtype': 'float64'}),
    ('cn_equilibrium_impact/20261106/receipt.json', {'result': 'passed', 'dtype': 'float64'}),
    ('cos_candidate/20261105/receipt.json', {'result': 'passed', 'dtype': 'float64'}),
    ('cos_equilibrium_impact/20261105/receipt.json', {'result': 'passed', 'dtype': 'float64'}),
    ('cs2_candidate/20261105/receipt.json', {'result': 'passed', 'dtype': 'float64'}),
    ('cs2_equilibrium_impact/20261105/receipt.json', {'result': 'passed', 'dtype': 'float64'}),
    ('cs_candidate/20261105/receipt.json', {'result': 'passed', 'dtype': 'float64'}),
    ('cs_equilibrium_impact/20261105/receipt.json', {'result': 'passed', 'dtype': 'float64'}),
    ('curated_c2h2_adoption/20261106/receipt.json', {'result': 'passed', 'backend': 'cpu', 'dtype': 'float64'}),
    ('curated_ch2_adoption/20261106/receipt.json', {'result': 'passed', 'backend': 'cpu', 'dtype': 'float64'}),
    ('curated_cn_adoption/20261106/receipt.json', {'result': 'passed', 'backend': 'cpu', 'dtype': 'float64'}),
    ('curated_co2_adoption/20261104/receipt.json', {'result': 'passed'}),
    ('curated_cos_adoption/20261105/receipt.json', {'result': 'passed', 'backend': 'cpu', 'dtype': 'float64'}),
    ('curated_default_adoption/20261102/receipt.json', {'result': 'passed'}),
    ('curated_fastchem4_comparison/20261106/receipt.json', {'backend': 'cpu', 'dtype': 'float64'}),
    ('curated_gas_v2_adoption/20261106/receipt.json', {'result': 'passed', 'backend': 'cpu', 'dtype': 'float64'}),
    ('curated_gas_v3_adoption/20261203/receipt.json', {'result': 'passed', 'backend': 'cpu', 'dtype': 'float64', 'pyfastchem': '3.1.3'}),
    ('curated_h2o_adoption/20261104/receipt.json', {'result': 'passed', 'backend': 'cpu', 'dtype': 'float64'}),
    ('curated_hcp_adoption/20261106/receipt.json', {'result': 'passed', 'backend': 'cpu', 'dtype': 'float64'}),
    ('curated_ho2_adoption/20261105/receipt.json', {'result': 'passed', 'backend': 'cpu', 'dtype': 'float64'}),
    ('curated_kh_adoption/20261105/receipt.json', {'result': 'passed', 'backend': 'cpu', 'dtype': 'float64'}),
    ('curated_oh_adoption/20261105/receipt.json', {'result': 'passed', 'backend': 'cpu', 'dtype': 'float64'}),
    ('curated_ps_adoption/20261106/fit_receipt.json', {'result': 'passed', 'dtype': 'float64'}),
    ('curated_ps_adoption/20261106/receipt.json', {'result': 'passed', 'backend': 'cpu', 'dtype': 'float64'}),
    ('curated_tio2_adoption/20261106/receipt.json', {'result': 'passed', 'backend': 'cpu', 'dtype': 'float64'}),
    ('curated_tio_adoption/20261103/receipt.json', {'result': 'passed'}),
    ('h2o_equilibrium_impact/20261104/receipt.json', {'result': 'passed', 'dtype': 'float64'}),
    ('hcp_candidate/20261106/receipt.json', {'result': 'passed', 'dtype': 'float64'}),
    ('hcp_equilibrium_impact/20261106/receipt.json', {'result': 'passed', 'dtype': 'float64', 'fastchem_binary_sha256': '64cb8d525346cb3b68116d53de08f74855744db01b161b27fa753973f95680a2'}),
    ('ho2_candidate/20261105/receipt.json', {'result': 'passed'}),
    ('ho2_equilibrium_impact/20261105/receipt.json', {'result': 'passed', 'dtype': 'float64'}),
    ('kh_candidate/20261105/receipt.json', {'result': 'passed'}),
    ('kh_equilibrium_impact/20261105/receipt.json', {'result': 'passed', 'dtype': 'float64'}),
    ('koh_equilibrium_impact/20261105/receipt.json', {'result': 'passed', 'dtype': 'float64'}),
    ('naoh_equilibrium_impact/20261105/receipt.json', {'result': 'passed', 'dtype': 'float64'}),
    ('o3_candidate/20261106/receipt.json', {'result': 'passed', 'backend': 'cpu'}),
    ('oh_equilibrium_impact/20261105/receipt.json', {'result': 'passed', 'dtype': 'float64'}),
    ('ph2_equilibrium_impact/20261102/receipt.json', {'result': 'passed', 'dtype': 'float64'}),
    ('ph2_source_review/20261102/receipt.json', {'execution_kind': 'fresh_offline_execution'}),
    ('ps_candidate/20261106/receipt.json', {'result': 'passed', 'dtype': 'float64'}),
    ('ps_equilibrium_impact/20261106/receipt.json', {'result': 'passed', 'dtype': 'float64'}),
    ('s8_candidate/20261105/receipt.json', {'result': 'passed', 'dtype': 'float64'}),
    ('s8_equilibrium_impact/20261105/receipt.json', {'result': 'passed', 'dtype': 'float64'}),
    ('so3_candidate/20261105/receipt.json', {'result': 'passed', 'dtype': 'float64'}),
    ('so3_equilibrium_impact/20261105/receipt.json', {'result': 'passed', 'dtype': 'float64'}),
    ('tio2_equilibrium_impact/20261106/receipt.json', {'result': 'passed', 'dtype': 'float64'}),
    ('tio_equilibrium_impact/20261103/receipt.json', {'result': 'passed'}),
    ('vo2_equilibrium_impact/20261102/receipt.json', {'result': 'passed', 'dtype': 'float64'}),
], indirect=["receipt"])
def test_recorded_execution_fields(receipt, expected):
    assert {key: receipt[key] for key in expected} == expected


@pytest.mark.parametrize('receipt,expected', [
    ('cn_candidate/20261106/receipt.json', ['mceg/reviews/cn_candidate.py', '--build']),
    ('cos_candidate/20261105/receipt.json', ['mceg/reviews/cos_candidate.py', '--build']),
    ('cs2_candidate/20261105/receipt.json', ['mceg/reviews/cs2_candidate.py', '--build']),
    ('cs_candidate/20261105/receipt.json', ['mceg/reviews/cs_candidate.py', '--build']),
    ('curated_ps_adoption/20261106/fit_receipt.json', ['mceg/reviews/build_ps_adoption.py', '--validate']),
    ('hcp_candidate/20261106/receipt.json', ['mceg/reviews/hcp_candidate.py', '--build']),
    ('ps_candidate/20261106/receipt.json', ['mceg/reviews/ps_candidate.py', '--build']),
    ('s8_candidate/20261105/receipt.json', ['mceg/reviews/s8_candidate.py', '--build']),
    ('so3_candidate/20261105/receipt.json', ['mceg/reviews/so3_candidate.py', '--build']),
], indirect=["receipt"])
def test_candidate_command_tails(receipt, expected):
    assert receipt["command"][-2:] == expected


@pytest.mark.parametrize('receipt,expected', [
    ('curated_c2h2_adoption/20261106/receipt.json', 'mceg/reviews/curated_c2h2_adoption.py'),
    ('curated_ch2_adoption/20261106/receipt.json', 'mceg/reviews/curated_ch2_adoption.py'),
    ('curated_cn_adoption/20261106/receipt.json', 'mceg/reviews/curated_cn_adoption.py'),
    ('curated_cos_adoption/20261105/receipt.json', 'mceg/reviews/curated_cos_adoption.py'),
    ('curated_gas_v2_adoption/20261106/receipt.json', 'mceg/reviews/curated_gas_v2_adoption.py'),
    ('curated_hcp_adoption/20261106/receipt.json', 'mceg/reviews/curated_hcp_adoption.py'),
    ('curated_ps_adoption/20261106/receipt.json', 'mceg/reviews/curated_ps_adoption.py'),
    ('curated_tio2_adoption/20261106/receipt.json', 'mceg/reviews/curated_tio2_adoption.py'),
], indirect=["receipt"])
def test_adoption_command_scripts(receipt, expected):
    assert receipt["command"][1] == expected


@pytest.mark.parametrize('receipt', [
    'c2h2_equilibrium_impact/20261106/receipt.json',
    'ch2o_equilibrium_impact/20261105/receipt.json',
    'cn_equilibrium_impact/20261106/receipt.json',
    'cos_equilibrium_impact/20261105/receipt.json',
    'cs2_equilibrium_impact/20261105/receipt.json',
    'cs_equilibrium_impact/20261105/receipt.json',
    'h2o_equilibrium_impact/20261104/receipt.json',
    'ho2_equilibrium_impact/20261105/receipt.json',
    'kh_equilibrium_impact/20261105/receipt.json',
    'koh_equilibrium_impact/20261105/receipt.json',
    'naoh_equilibrium_impact/20261105/receipt.json',
    'oh_equilibrium_impact/20261105/receipt.json',
    'ps_equilibrium_impact/20261106/receipt.json',
    's8_equilibrium_impact/20261105/receipt.json',
    'so3_equilibrium_impact/20261105/receipt.json',
    'tio2_equilibrium_impact/20261106/receipt.json',
], indirect=["receipt"])
def test_independent_binary_identity_is_recorded(receipt):
    assert receipt["fastchem_binary_sha256"]


@pytest.mark.parametrize('receipt', [
    'h2o2_equilibrium_impact/20261105/receipt.json',
    'n2o3_equilibrium_impact/20261105/receipt.json',
], indirect=["receipt"])
def test_candidate_binary_digest_length(receipt):
    assert len(receipt["fastchem_binary_sha256"]) == 64


@pytest.mark.parametrize('receipt,field,expected', [
    ('koh_candidate/20261105/receipt.json', 'input_sha256', ['src/exogibbs/data/FastChem4/element_abundances/asplund_2021.dat', 'src/exogibbs/presets/curated_cos.py']),
    ('naoh_candidate/20261105/receipt.json', 'input_sha256', ['src/exogibbs/data/FastChem4/element_abundances/asplund_2021.dat', 'src/exogibbs/presets/curated_cos.py']),
    ('tio2_candidate/20261106/receipt.json', 'input_sha256', ['src/exogibbs/presets/curated_cos.py']),
    ('tio_equilibrium_impact/20261103/receipt.json', 'selected_file_sha256', ['tests/data/validation/curated_default_adoption/20261102/ions.npz']),
], indirect=["receipt"])
def test_selected_numerical_inputs_are_recorded(receipt, field, expected):
    assert set(expected).issubset(receipt[field])


@pytest.mark.parametrize('receipt,dataset_suffix', [
    ('alh_equilibrium_impact/20261102/receipt.json', 'raw-nasa-alh-diagnostic'),
    ('c3_equilibrium_impact/20261102/receipt.json', 'raw-nasa-c3-diagnostic'),
    ('ph2_equilibrium_impact/20261102/receipt.json', 'raw-nasa-ph2-diagnostic'),
], indirect=["receipt"])
def test_diagnostic_receipts_do_not_claim_adoption(receipt, dataset_suffix):
    assert receipt["datasets"][1].endswith(dataset_suffix)
    assert "not adoption" in receipt["scope"]
