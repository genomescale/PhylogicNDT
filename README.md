# gritic-phylogicndt

`gritic-phylogicndt` is the GRITIC fork of PhylogicNDT for analyzing tumor heterogeneity and evolution with Python 3.11 or newer. [Upstream PhylogicNDT](https://github.com/broadinstitute/PhylogicNDT)

## Installation

From a checkout of this repository, install with pip:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

For development, use `python -m pip install -e '.[test]'` instead. All Python
runtime dependencies are declared in `pyproject.toml`. R is optional and is only
required to import mutation histograms from ABSOLUTE `.RData` files (`Rscript`
must be on your PATH). Copy-number segments must be supplied as text tables.

## Using the package

```sh
gritic-phylogicndt --help
gritic-phylogicndt Cluster --help
```

Run from a writable working directory: results and `phylogicndt.log` are written
there. The installed package includes its report templates, gene lists,
blacklist, cytobands, and R extraction script. You can also run
the CLI with `python -m gritic_phylogicndt`.

### Clustering

To run clustering on the provided sample input data:

 To specify inputs:

	gritic-phylogicndt Cluster -i Patient_ID  -s Sample1_id:Sample1_maf:Sample1_CN_seg:Sample1_Purity:Sample1_Timepoint -s Sample2_id:Sample2_maf:Sample2_CN_seg:Sample2_Purity:Sample2_Timepoint ... SampleN_info

alternatively - provide a tsv sample_information_file (.sif)

with headers: sample_id maf_fn seg_fn purity timepoint

    gritic-phylogicndt Cluster -i Patient_ID  -sif Patient.sif

the .maf should contain pre-computed raw ccf histograms based on mutations alt/ref count
(Absolute annotated mafs or .Rdata files are also supported)
if the ccf histograms are absent - the `--maf_input_type` flag must be set to
`calc_ccf` and sample purity must be provided. Also local copy number must
be attached to each mutation in the maf with columns named `local_cn_a1` and `local_cn_a2`

Earlier releases of `calc_ccf` left excess probability above the cutoff in one
component of the CCF histogram for fractional major-allele copy numbers.
Recomputing these histograms can change downstream cluster assignments.

The default minimum read depth is 8. Mutations below the threshold in any
sample are set aside for assignment after clustering. Python callers can pass
`min_coverage=None` to disable depth filtering.

CN_seg is optional to annotate copy-number information on the trees

To specify number of iterations:

	gritic-phylogicndt Cluster -ni 1000


<sub>Acknowledgment: Clustering Module is partially inspired (primary 1D clustering) by earlier work of Carter & Getz (Landau D, Carter S , Stojanov P et al. Cell 152, 714–726, 2013)</sub>

### BuildTree (and GrowthKinetics)
BuildTree constructs trees and writes cell population abundance traces.
The HTML report shows the top tree and offers other trees in the selector when they appear in at least 10 posterior iterations.
Pass the resulting `_cell_population_mcmc_trace.tsv` file to GrowthKinetics
to estimate growth rates across at least two samples.

 - The -w flag should provide a measure of tumor burden, with one value per input sample maf in clustering. **When ommited, stable tumor burden is assumed.**
  - The -t flag should provide relative time for spacing the samples.
    **When omitted, equal spacing is assumed.**

Just BuildTree

	gritic-phylogicndt BuildTree -i Indiv_ID -sif Patient.sif  -m mutation_ccf_file -c cluster_ccf_file

GrowthKinetics

	gritic-phylogicndt GrowthKinetics -i Indiv_ID -ab Indiv_ID_cell_population_mcmc_trace.tsv -w 10 10 10 10 10 -t 1 2 3 4 5

To resample cell populations for an existing tree:

    gritic-phylogicndt CellPopulation -i Indiv_ID -sif Patient.sif -m mutation_ccf_file -c cluster_ccf_file -t Indiv_ID_build_tree_posteriors.tsv

Run Cluster together with BuildTree

	gritic-phylogicndt Cluster -i Patient_ID  -sif Patient.sif -rb

### SinglePatientTiming

SinglePatientTiming requires a maf input and a seg file input for each sample.
The maf file should be the output of PhylogicNDT Clustering module.
The seg file should have the following columns:

    Chromosome  Start   End A1.Seg.CN   A2.Seg.CN

To run SinglePatientTiming:

    gritic-phylogicndt Timing -i Indiv_ID -sif Patient.sif

### LeagueModel
LeagueModel requires an input of comparison tables.
The comparison tables should be the output of SinglePatientTiming ending in ".comp.tsv"

LeagueModel breaks equal season scores at random so each event receives a unique rank. Use `--seed` to reproduce the rankings.

To run LeagueModel:

    gritic-phylogicndt LeagueModel -cohort Cohort -comps comp1 comp2 ... compN

Alternatively, one can use a single aggregated table. The table should have the following columns:

    sample  event1  event2  p_event1_win    p_event2_win    unknown

To run with the aggregated table:

    gritic-phylogicndt LeagueModel -cohort Cohort -comparison_fn comps

### PhylogicSim
A simulation module is provided for convenience.

    gritic-phylogicndt PhylogicSim --help

Command to visualize all the options and help.

    gritic-phylogicndt PhylogicSim

Run the simulation with the default paramters.

    gritic-phylogicndt PhylogicSim -i MySimulation

Specify a prefix for all the output files

    gritic-phylogicndt PhylogicSim -i MySimulation -ns 7

Specify the number of samples you want to simulate.

    gritic-phylogicndt PhylogicSim -i MySimulation -nodes 5

Specify the number of distinct clones present in your samples. Minimum 2 (The first clone is always the clonal clone)

    gritic-phylogicndt PhylogicSim -i MySimulation -nodes 5 -seg /Example_SegFile.txt

Specify a segment file with copy number values to sample from. See the "Example_SegFile.txt" for a format example. If no file is specified, a build-in CN profile is used, based on the hg19 contigs.

    gritic-phylogicndt PhylogicSim -i MySimulation -nodes 5 -clust_file /Example_Clust_File.txt

Force the ccf values of each cluster on each sample, instead of generating a new random phylogeny from scratch. If -clust_file is specified, the -ns and -nodes flags are ignored an instead replaced with the values from the Clust_File. Each line of the tsv file represents a sample, with each tab separated value the ccf of a cluster. The last value of each line must always be -1 to account for the artifact cluster.

    gritic-phylogicndt PhylogicSim -i MySimulation -nodes 5 -clust_file /Example_Clust_File.txt -a 0.3

Specify the proportion of mutations that are artifactual (Random af unrelated to mutation/CN). Can be combined with a clust_file.

    gritic-phylogicndt PhylogicSim -i MySimulation -nodes 5 -clust_file /Example_Clust_File.txt -pfile /Example_PurityFile.txt

TSV file to specify the purity of each sample individualy (Otherwise, the purity is specified for all the samples using the -p flag.). Each line represents a sample. The file can optionally contain an extra three columns with the alpha, beta and N values for the coverage betabinomial for each sample (Otherwise, those values are set for all samples using the -ap, -b and -nb flags respectively).

## Development checks

```sh
python -m pytest
python -m build
```

The tests cover Python 3 numerical and collection semantics, packaged resources,
CLI behavior, reports, and small analysis workflows. Source and wheel builds use
Hatchling through the standard Python build interface.
