# this is the phylogic engine module that is responsible for all computation and clustering
# standard library
import collections
import logging

# statistics modules
import numpy as np

# modules from this PhylogicNDT package
from .DpEngine import DpEngine


class ClusterEngine:


    def __init__(self, patient):
        """

        Args:
            patient: data.Patient object

        Returns:
            None:
        """

        self.patient = patient
        """:type : data.Patient"""
        self.results = []
        self.common_mutations = collections.OrderedDict()
        self.common_subclones = collections.OrderedDict()

    def run_DP_ND(self, N_iter=5, PriorK=None, use_fixed=False, mode="tree", seed=None):

        if use_fixed:
            logging.error("Fixed mutations not configured for ND, proceed with caution.")

        if not PriorK:
            logging.error(
                "gamma prior mean and variance not specified, please specify --Pi_k_mu 10 and  --Pi_k_r 10, assuming values of 10.")
            PriorK = {'r': 10, 'mu': 10}  # standard values

        nd_hist = self.patient._make_ND_histogram()
        clustering = DpEngine(nd_hist, N_iter, PriorK, seed=seed)
        self.results = clustering.results
        self._ND_cluster_postprocess()  # Set cluster assignment, etc.
        self.patient.ClusteringResults = self.results
        self.patient.cluster_temp_removed()

    def _ND_cluster_postprocess(self, clonal_cutoff=0.9):
        assign = self.results["assign"]

        for smpl_index, sample in enumerate(self.patient.sample_list):
            sample.DPresults_ND = self.results

            for mut_index, mut in enumerate(sample.concordant_variants):
                mut.cluster_assignment = assign[mut_index]

            for mut in sample.concordant_variants:
                mut.clust_ccf = np.argmax(self.results.clust_CCF_dens[mut.cluster_assignment - 1][smpl_index]) / float(sample.ccf_grid_size - 1)

            for mut in sample.concordant_variants:
                if mut.clust_ccf >= clonal_cutoff:
                    mut.clonality = 'clonal'
                elif mut.alt_cnt is not None and mut.alt_cnt > 0:
                    mut.clonality = 'subclonal'
                else:
                    mut.clonality = 'not_detected'

    def _build_common_sample_clone_table(self):
        data = self.patient
        results = self.results
        grid_size = data.sample_list[0].ccf_grid_size

        var_classes = collections.OrderedDict()
        tree_building_mutations = collections.OrderedDict()
        for smpl_index, sample in enumerate(data.sample_list):
            var_classes[smpl_index] = []
            for mut_index, mut in enumerate(sample.concordant_variants):
                if results["clust_CCF_dens"][results["assign"][mut_index] - 1][smpl_index].argmax() / float(
                                grid_size - 1) >= 0.95:
                    mut.cluster_assignment = results["assign"][mut_index]

                    var_classes[smpl_index].append("C")
                    # logging.info( 'adding mutation as private clonal '+str(mut.var_str))
                    if mut not in self.common_mutations:
                        self.common_mutations[mut] = [0] * (
                        len(data.sample_list) + 1)  # init as zeros for all including normal
                    self.common_mutations[mut][smpl_index] = 1
                else:
                    var_classes[smpl_index].append("S")

                if results["clust_CCF_dens"][results["assign"][mut_index] - 1][smpl_index].argmax() / float(
                                grid_size - 1) >= 0.90:
                    # logging.info( 'adding mutation as private clonal '+str(mut.var_str))
                    if mut not in tree_building_mutations:
                        tree_building_mutations[mut] = [0] * (
                        len(data.sample_list) + 1)  # init as zeros for all including normal
                    tree_building_mutations[mut][smpl_index] = 1
                elif results["clust_CCF_dens"][results["assign"][mut_index] - 1][smpl_index].argmax() / float(
                                grid_size - 1) >= 0.25:
                    if mut not in tree_building_mutations:
                        tree_building_mutations[mut] = [0] * (
                        len(data.sample_list) + 1)  # init as zeros for all including normal
                    tree_building_mutations[mut][
                        smpl_index] = 0#.5  # results["clust_CCF_dens"][results["assign"][mut_index]-1][smpl_index].argmax()/float(grid_size-1)

        for smpl_index, sample in enumerate(data.sample_list):
            for mut_index, mut in enumerate(sample.concordant_variants):
                if mut.alt_cnt == 0 or results["clust_CCF_dens"][results["assign"][mut_index] - 1][
                    smpl_index].argmax() / float(grid_size - 1) < 0.05:
                    continue
                mut.cluster_assignment = results["assign"][mut_index]
                if mut in self.common_mutations:
                    if self.common_mutations[mut][smpl_index] < 1:  # If it's clonal in a sample other than this one.
                        self.common_mutations[mut][smpl_index] = 0.5
                    else:
                        continue
                elif mut not in self.common_mutations:
                    if mut not in self.common_subclones:
                        self.common_subclones[mut] = [0] * (
                        len(data.sample_list) + 1)  # init as zeros for all including normal
                    self.common_subclones[mut][smpl_index] = 0.5

        return tree_building_mutations

    def _init_clust_CCF_prior(self, grid_length):
        prior_size = grid_length ** len(self.patient.sample_list)
        clust_CCF_prior = [1.0 / prior_size] * (prior_size)  # make list grid_size^2 with normalized
        return clust_CCF_prior

    def _init_clust_CCF_prior_1D(self, grid_length):

        prior_size = grid_length
        clust_CCF_prior = [1.0 / prior_size] * (prior_size)  # make list grid_size^2 with normalized
        return clust_CCF_prior


