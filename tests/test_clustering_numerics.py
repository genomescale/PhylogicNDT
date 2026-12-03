"""Numerical equivalence of the vectorized DP probability reductions."""
import csv
from io import StringIO
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import logsumexp

from gritic_phylogicndt.Cluster.ClusterEngine import ClusterEngine
from gritic_phylogicndt.Cluster.DpEngine import DpEngine
from gritic_phylogicndt.data.Patient import NDHistogram, Patient
from gritic_phylogicndt.data.Sample import TumorSample
from gritic_phylogicndt.data.SomaticEvents import CopyNumberEvent
from gritic_phylogicndt.output.PhylogicOutput import PhylogicOutput


@pytest.mark.parametrize("samples,bins", [(1, 51), (4, 101), (20, 201)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_reductions_match_rowwise_reference(samples, bins, dtype):
    rng = np.random.default_rng(7)
    # Strided, read-only inputs exercise both the copying and zero-copy paths.
    loghist = rng.uniform(-10000, 1000, (samples, bins * 2)).astype(dtype)[:, ::2]
    loghist[:, ::7] = -np.inf
    prior = np.log(rng.dirichlet(np.ones(bins), size=samples)).astype(dtype)
    original_hist = loghist.copy()
    original_prior = prior.copy()
    loghist.setflags(write=False)
    prior.setflags(write=False)
    engine = SimpleNamespace(logprior=prior)

    marginal = DpEngine.logsum_of_marginals_per_sample(loghist)
    expected_marginal = np.array([logsumexp(row) for row in loghist.astype(np.float32)])
    assert marginal.shape == (samples,)
    assert marginal.dtype == np.float32
    np.testing.assert_allclose(marginal, expected_marginal, rtol=1e-6, atol=1e-6)

    normalized = DpEngine.normalize_loghist_with_prior(engine, loghist)
    expected_normalized = np.array([row - logsumexp(row) for row in loghist + prior])
    assert normalized.shape == (samples, bins)
    assert normalized.dtype == dtype
    np.testing.assert_allclose(normalized, expected_normalized, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.exp(normalized).sum(axis=1), 1, atol=1e-4)
    np.testing.assert_array_equal(loghist, original_hist)
    np.testing.assert_array_equal(prior, original_prior)


def test_nonuniform_prior_normalizes_each_sample_independently():
    weights = np.array([[1., 2., 3.], [4., 2., 1.]])
    prior = np.array([[.5, .25, .25], [.2, .3, .5]])
    normalized = DpEngine.normalize_loghist_with_prior(
        SimpleNamespace(logprior=np.log(prior)), np.log(weights))
    expected = weights * prior
    expected /= expected.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(np.exp(normalized), expected, rtol=1e-12)


def test_three_mutations_can_form_two_final_clusters():
    grid = np.arange(101)
    peaks = (90, 40, 40)
    densities = [[np.exp(-0.5 * ((grid - peak) / 2) ** 2)] for peak in peaks]
    histogram = NDHistogram(densities, ["first", "second", "third"])
    engine = DpEngine(histogram, N_iter=40, Pi_k={"r": 3, "mu": 3}, seed=7)

    np.testing.assert_array_equal(engine.results.assign, [1, 2, 2])


def test_seeded_clustering_matches_rowwise_reductions(monkeypatch):
    grid = np.arange(101)
    peaks = [(95, 90, 99, 95)] * 5 + [(40, 60, 30, 50)] * 5
    densities = [[np.exp(-0.5 * ((grid - peak) / 3) ** 2) for peak in sample_peaks]
                 for sample_peaks in peaks]

    def run():
        histogram = NDHistogram(densities, [str(i) for i in range(len(peaks))])
        return DpEngine(histogram, N_iter=12, Pi_k={"r": 3, "mu": 3}, seed=7).results

    def rowwise_marginal(loghist):
        return np.array([logsumexp(row) for row in np.asarray(loghist, dtype=np.float32)])

    def rowwise_normalize(self, loghist):
        return np.array([row - logsumexp(row) for row in loghist + self.logprior])

    with monkeypatch.context() as reference:
        reference.setattr(DpEngine, "logsum_of_marginals_per_sample", staticmethod(rowwise_marginal))
        reference.setattr(DpEngine, "normalize_loghist_with_prior", rowwise_normalize)
        expected = run()
    actual = run()

    np.testing.assert_array_equal(actual.assign, expected.assign)
    np.testing.assert_array_equal(actual.K, expected.K)
    np.testing.assert_allclose(actual.alpha, expected.alpha, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(actual.var_loc, expected.var_loc, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(actual.clust_CCF_dens, expected.clust_CCF_dens, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("order", [("low", "high"), ("high", "low")])
def test_engine_reassigns_set_aside_events_across_all_samples(tmp_path, order):
    # Only "low" sets aside the shared SNPs. Both samples contain the same fitted mutations.
    patient = Patient(indiv_name=str(tmp_path / "case"))
    for name in order:
        depth = 4 if name == "low" else 40
        rows = [(pos, 95, 40) for pos in range(1, 6)]
        rows.extend([(101, 95, depth), (102, 1, depth), (103, 95, depth)])
        if name == "low":
            rows.append((104, 95, depth))
        stream = StringIO()
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["Chromosome", "Start_position", "Reference_Allele", "Tumor_Seq_Allele2",
                         "t_ref_count", "t_alt_count", *(f"ccf_raw_{i / 100}" for i in range(101))])
        for position, peak, reads in rows:
            writer.writerow(["1", position, "A", "T", reads // 2, reads // 2,
                             *(int(i == peak) for i in range(101))])
        stream.seek(0)
        sample = TumorSample(stream, "tab", sample_name=name)
        if name == "high":
            sample.known_blacklisted_mut.add("1:103:A:T")
        patient.sample_list.append(sample)

    patient._add_cn_event_to_samples("1", 0, 0, "p", [2, 2], "Arm_gain", [1., 1.], [1., 1.], [.98, .98])
    patient.preprocess_samples()
    engine = ClusterEngine(patient)
    engine.run_DP_ND(N_iter=12, seed=7)
    assert patient.ClusteringResults is engine.results
    for sample in patient.sample_list:
        assert sample.get_mut_by_varstr("1:101:A:T").cluster_assignment == 1
        assert sample.get_mut_by_varstr("gain_1p").cluster_assignment == 1
        assert sample.get_mut_by_varstr("1:103:A:T").cluster_assignment is None

    patient.cluster_temp_removed()
    assert patient.unclustered_muts == ["1:102:A:T", "1:104:A:T"]
    output = PhylogicOutput()
    densities = dict(enumerate(patient.ClusteringResults.clust_CCF_dens, start=1))
    output.write_patient_mut_ccfs(patient, densities)
    output.write_patient_cnvs(patient, densities)
    output.write_patient_unclustered_events(patient)

    with (tmp_path / "case.mut_ccfs.txt").open() as stream:
        assigned = [(r["Sample_ID"], r["Start_position"], r["Cluster_Assignment"])
                    for r in csv.DictReader(stream, delimiter="\t") if int(r["Start_position"]) >= 101]
    assert sorted(assigned) == [("high", "101", "1"), ("low", "101", "1")]
    with (tmp_path / "case.cnvs.txt").open() as stream:
        cnvs = [(r["Sample_ID"], r["Event_Name"]) for r in csv.DictReader(stream, delimiter="\t")]
    assert sorted(cnvs) == [("high", "gain_1p"), ("low", "gain_1p")]
    with (tmp_path / "case.unclustered.txt").open() as stream:
        unclustered = [(r["Sample_ID"], r["Start_position"]) for r in csv.DictReader(stream, delimiter="\t")]
    assert sorted(unclustered) == [("high", "102"), ("low", "102"), ("low", "104")]


def test_single_sample_cnv_uses_ccf_overlap_for_assignment():
    patient = Patient()
    gain = CopyNumberEvent("1", "Arm_gain", arm="p", ccf_hat=1., ccf_high=1., ccf_low=.98)
    events = {gain.var_str: gain}
    sample = SimpleNamespace(low_coverage_mutations=events, known_blacklisted_mut=set(),
                             artifacts_in_blacklist=[], unclustered_muts=[], get_mut_by_varstr=events.__getitem__)
    patient.sample_list = [sample]

    # The first cluster peaks exactly at the gain's CCF but assigns less mass there.
    closest_peak = np.full(101, .009)
    closest_peak[100] = .1
    best_overlap = np.zeros(101)
    best_overlap[[95, 100]] = [.51, .49]
    patient.ClusteringResults = SimpleNamespace(clust_CCF_dens=[[closest_peak], [best_overlap]])
    patient.cluster_temp_removed()
    assert gain.cluster_assignment == 2

    sample.known_blacklisted_mut.add(gain.var_str)
    patient.cluster_temp_removed()
    assert gain.cluster_assignment is None
    assert sample.unclustered_muts == []
