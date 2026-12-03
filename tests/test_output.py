"""Exercise serialized reports with Python 3 and current plotting libraries."""

import base64
import csv
import json
import re
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest

from gritic_phylogicndt.BuildTree.Tree import Tree
from gritic_phylogicndt.output.PhylogicOutput import PhylogicOutput


def _density(bin_index):
    density = np.zeros(101)
    density[bin_index] = 1.0
    return density


@pytest.mark.parametrize(
    "bins,weights,expected",
    [
        ((8, 13), (0.1, 0.9), (0.13, 0.13, 0.13)),  # Exact midpoint 0.125
        ((1, 2), (0.5, 0.5), (0.01, 0.01, 0.02)),  # Float just below decimal 0.015
    ],
)
def test_cluster_ccf_summary_rounding(tmp_path, bins, weights, expected):
    density = np.zeros(101)
    density[list(bins)] = weights
    patient = SimpleNamespace(
        indiv_name=tmp_path / "summary", sample_list=[SimpleNamespace(sample_name="sample")],
    )
    PhylogicOutput().write_patient_cluster_ccfs(patient, {1: [density]})

    with (tmp_path / "summary.cluster_ccfs.txt").open() as stream:
        row = next(csv.DictReader(stream, delimiter="\t"))
    fields = ("postDP_ccf_mean", "postDP_ccf_CI_low", "postDP_ccf_CI_high")
    assert tuple(float(row[key]) for key in fields) == expected


@pytest.mark.parametrize("iterations,dtype", [(3, np.float32), (25, np.float64)])
def test_tree_report_round_trip(tmp_path, monkeypatch, iterations, dtype):
    """Read integer counts from TSV and render even a short MCMC trace."""
    monkeypatch.chdir(tmp_path)
    densities = {1: [_density(100)], 2: [_density(40)]}
    mutations = [
        SimpleNamespace(
            type="SNV", cluster_assignment=cluster, ccf_1d=densities[cluster][0],
            gene=f"GENE{cluster}", chrN="1", pos=cluster, ref="A", alt="T",
            ref_cnt=20, alt_cnt=10, prot_change="p.V1E", mut_category="Missense_Mutation",
            local_cn_a1=1, local_cn_a2=1,
        )
        for cluster in densities
    ]
    patient = SimpleNamespace(
        indiv_name="report", sample_list=[SimpleNamespace(
            sample_name="sample", mutations=mutations, low_coverage_mutations={},
        )],
    )
    output = PhylogicOutput()
    output.write_patient_cluster_ccfs(patient, densities)
    output.write_patient_mut_ccfs(patient, densities)
    likelihoods = list(np.linspace(0.1, 0.9, iterations, dtype=dtype))
    output.write_tree_tsv([{"n_iter": iterations, "likelihood": likelihoods, "edges": [(1, 2)]}], "report")
    with (tmp_path / "report_build_tree_posteriors.tsv").open() as stream:
        row = next(csv.DictReader(stream, delimiter="\t"))
    assert json.loads(row["likelihood"]) == [float(value) for value in likelihoods]
    output.write_constrained_ccf_tsv({"sample": [(1, 100), (2, 40)]}, {1: [1], 2: [1, 2]}, "report")
    output.generate_html_from_tree(
        "report.mut_ccfs.txt", "report.cluster_ccfs.txt",
        "report_build_tree_posteriors.tsv", "report_constrained_ccf.tsv",
    )

    html = (tmp_path / "report.phylogic_report.html").read_text()
    assert "@@" not in html
    tree_options = json.loads(re.search(r"let tree_options = (.*);", html).group(1))
    assert tree_options["child_dict"] == {"1": [2], "2": [], "null": [1]}
    assert "let tree_switch_options = false;" in html
    table = json.loads(re.search(r"\.sample_name_table\((\{.*\})\)", html).group(1))
    assert base64.b64decode(table["pie_plots"][0], validate=True).startswith(b"\x89PNG\r\n\x1a\n")
    assert (tmp_path / "report_pie_plots/sample.pie_plot.svg").is_file()


def test_tree_selector_only_offers_plotted_trees(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    trees = [
        {None: [1], 1: [2, 3], 2: [], 3: []},
        {None: [1], 1: [2], 2: [3], 3: []},
        {None: [1], 1: [3], 2: [], 3: [2]},
    ]
    clusters = {c: {"muts": {f"gene{c}": {}}} for c in (1, 2, 3)}
    PhylogicOutput.write_html_report("report", ["sample"], clusters, child_dicts=trees,
                                     tree_iterations=[25, 10, 9])

    html = (tmp_path / "report.phylogic_report.html").read_text()
    selector = json.loads(re.search(r"let tree_switch_options = (.*);", html).group(1))
    assert selector["tree_iterations"] == [25, 10]
    assert [tree["1"] for tree in selector["child_dicts"]] == [[2, 3], [2]]
    assert len(selector["tree_coordinates"]) == 2


def test_pie_plot_png_independent_of_default_save_format():
    tree = Tree()
    root = tree.add_node(1)
    tree.set_root(root)
    with plt.rc_context({"savefig.format": "svg"}):
        image = PhylogicOutput.make_pie_plot(tree, {1: 100})
    assert base64.b64decode(image, validate=True).startswith(b"\x89PNG\r\n\x1a\n")


def test_abundance_sampling_preserves_integer_bins():
    tree = Tree()
    root = tree.add_node(1)
    child = tree.add_node(2)
    grandchild = tree.add_node(3)
    tree.set_root(root)
    tree.add_edge(root, child)
    tree.add_edge(child, grandchild)
    abundances = PhylogicOutput._get_abundances(
        {1: _density(100), 2: _density(40), 3: _density(20)}, tree, n_iter=2,
    )
    assert abundances == {1: 100, 2: 40, 3: 20}


def test_timing_graph_and_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    comps = {("gain_1p", "loss_2q"): (.95, .01, .04)}
    events = [SimpleNamespace(event_name=name, chrN="1", pi_dist=_density(index))
              for name, index in [("gain_1p", 20), ("loss_2q", 80)]]
    timing = SimpleNamespace(WGD=None, all_cn_events={"events": events}, mutations={})
    output = PhylogicOutput()
    output.generate_html_from_timing("timing", timing, comps)
    assert (tmp_path / "timing.comp_graph.png").read_bytes().startswith(b"\x89PNG")
    html = (tmp_path / "timing.phylogic_timing_report.html").read_text()
    assert "@@" not in html
    graph = json.loads(re.search(r"\.comp_graph\((.*)\)", html).group(1))
    assert graph["edges"] == [["gain_1p", "loss_2q"]]
    assert graph["pos"]["gain_1p"][0] < graph["pos"]["loss_2q"][0]


def test_growth_plot_with_current_seaborn(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    figures = plt.get_fignums()
    PhylogicOutput().plot_growth_rates({1: np.linspace(-.2, .5, 50)}, "growth")
    assert (tmp_path / "growth.growth_rate.pdf").read_bytes().startswith(b"%PDF")
    assert plt.get_fignums() == figures
