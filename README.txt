REVISITING MOAT: A LINEAR SVM MATCHES ITS FEDERATED CNN ON UNSEEN IOT ATTACKS
================================================================================
CSE553 Data Mining (MS), GIK Institute - final project
Team:       Nabeel Ahmad (CS2573), Ebadullah (CS2531), Kashan Ali (CS2575)
Instructor: Dr. Ayaz Umer


1. WHAT THIS PROJECT IS
-----------------------
This is a reproduction and extension study. It is not a new method.

We rebuilt the experiments of the MOAT paper (the reproduction). Then we
tested where its results come from (the extension). MOAT is the work of
Zhang, Liu and Zhu. The extension is our own.

Source paper (reproduced):
  Y. Zhang, W. Liu, T. Zhu, "MOAT: Federated Learning-Based Method for
  Improved Detection of IoT Botnets," IEEE Internet of Things Journal,
  vol. 13, no. 2, pp. 3082-3093, Jan. 2026.
  https://doi.org/10.1109/JIOT.2025.3631450

MOAT's code is not public. Where MOAT does not give a setting, we followed
the public code of the paper that MOAT builds on (MOAT's reference [24]):
  S. Ghosh, A. S. M. M. Jameel, A. El Gamal, "Improving transferability of
  network intrusion detection in a federated learning setup," 2024,
  arXiv:2401.03560. Code: https://github.com/ghosh64/transferability

Dataset: CIC-IDS2017, the eight MachineLearningCVE CSV files.
  Original source: https://www.unb.ca/cic/datasets/ids-2017.html
  Our code downloads the same files from a public copy:
  https://huggingface.co/datasets/c01dsnap/CIC-IDS2017
  The data are not in this folder (about 0.9 GB).

Fixed seeds: 1, 2 and 3 for every reported run.


2. WHAT IS IN THIS FOLDER
-------------------------
The code and its results (this part is also on GitHub):

3_Code/
  MOAT_project.ipynb        The main code: every experiment, table and figure (Google Colab).
  moat_project_pc.py        The same code as one script, for a PC with an NVIDIA GPU.
  report_figures.py         Draws Figs. 1-3 of the paper from the saved run files.
  verify_results.py         Checks every number in the paper against the saved run files.
  requirements.txt          The Python packages.

4_Results/
  run_files/                The 63 saved runs (JSON), one per part and seed,
                            from our Colab run of 25 Dec 2026 (the main results).
  tables/                   The result tables that the code made from these runs (CSV).
  PC_result/                The same 63 runs repeated on a local PC with a CUDA
                            GPU on 1 Jan 2027: runs/ (JSON), the tables (CSV)
                            and three figures (PNG), as the code wrote them.
  number_check/             The output of verify_results.py (read summary.txt first).

README.txt                  This file.

Our own documents (not on GitHub):

0_Original Paper/           A copy of the MOAT paper PDF (IEEE copyright: never upload it).

1_Paper/
  Final_Paper.pdf           The final report (IEEE format, 8 pages plus references).
  LaTeX_Source/             Final_Paper.tex and the three figure PDFs it uses.

2_Slides/
  Final_Presentation.pptx   19 slides and 2 backup slides, with speaker notes.

5_Figures/
  Fig1_reproduction.png     Fig. 1: the four federated setups, pairs over three seeds.
  Fig2_comparison.png       Fig. 2: 4x training, CNN alone, SVM with FedAvg, SVM alone.
  Fig3_extension_bars.png   Fig. 3: unseen pairs of every model on MOAT's data.

Viva_Preparation.txt        Our questions and answers for the viva.
Group_Contribution_Division.txt
                            Who did what in the team, and what each of us explains
                            in the viva.
Individual_Viva_Preparation.txt
                            A short talk and questions with answers for each member.


3. MAIN RESULTS (mean of seeds 1-3)
-----------------------------------
An unseen pair (i, j): the model of the node that trained on attack i
reaches an attack accuracy above 70% on attack j, which it never saw.
With 11 attacks there are 11 x 10 = 110 such pairs.

                                  MOAT's paper    Our runs (range)
  Plain FedAvg                    2               5.0  (4-6)
  Bootstrapping only              22              29.3 (24-33)
  Averaging only                  14              16.3 (15-18)
  MOAT (both steps)               31              39.3 (35-43)
  MOAT, 4x local training         -               30.3 (29-31)
  MOAT, every node alone          -               27.3 (25-30)
  Centralized model               17              not reproduced
  MOAT: accuracy on own attack    96.25%          97.5%
  MOAT: false-positive rate       0.7%            2.5%

- The paper's order of the four setups holds in every seed.
- We find 68 of the paper's 69 pairs at least once, and 53 in every seed.
- A linear SVM trained with FedAvg exactly like the CNN finds 40.7 pairs
  (CNN: 39.3). It has 79 weights instead of 970,706. On Colab's CPU it
  trains about 3,300 times faster (0.54 s against 1,784 s per node).
- Sharing adds about 12 pairs (27.3 when every node trains alone).
- Size and count features carry most of the paper's pairs: without them,
  random forest keeps 5.0 of the paper's pairs (10.7 with all features).

Two parts of the protocol come from the public code we followed. They may
inflate every count:
- Bootstrapping copies the attack rows before the train/test split. So for
  10 of the 11 attacks, every attack test row is a copy of a training row.
- Averaging uses the true labels, also at test time.
The corrected experiments have not been run.

Re-run on a local GPU (Section V-F and Table VII of the paper). We ran all
63 runs again on a local PC with a CUDA GPU, with the same code, data,
settings and seeds. Mean of seeds 1-3, the paper's pairs in brackets:

                                  Colab (main)    Local GPU
  CNN, plain FedAvg               5.0  (2.0)      5.0  (2.0)
  CNN, bootstrapping only         29.3 (19.7)     29.7 (19.3)
  CNN, averaging only             16.3 (13.0)     11.7 (9.3)
  CNN, MOAT                       39.3 (27.7)     35.7 (27.0)
  CNN, 4x local training          30.3 (28.0)     31.7 (28.3)
  CNN, every node alone           27.3 (21.0)     28.0 (21.3)
  Linear SVM, FedAvg              40.7 (27.3)     40.7 (27.3)
  MOAT: false-positive rate       2.5%            1.6%
  One MOAT run (minutes)          4.0             1.5
  All 63 runs (hours)             3.4             1.0

- KNN, naive Bayes and the federated SVM give identical results on both
  machines, so the data, the split and the sampled rows are the same.
- The CNN differs in every run, as expected with mixed precision on
  another GPU. DT, RF and voting also differ (DT by up to 5.7 pairs),
  probably because the library versions differ.
- The order of the four setups holds in every seed, and the SVM still
  matches or beats the CNN. But some CNN means move by up to 4.7 pairs,
  so differences of a few pairs are not meaningful.
- Sharing adds 7.7 pairs on the local GPU (12.0 on Colab).
- The cost ratios depend on the CPU: on the local PC the CNN trains about
  860 times slower than the federated SVM (3,300 times on Colab).
- The run files do not record the GPU model or the library versions.
The Colab runs stay our main results. Every experiment of both machines is
in 4_Results/number_check/colab_vs_local_gpu.csv, with the columns
Experiment, Environment, Model/Method, Dataset, Configuration, Actual
Result and Observation.


4. HOW TO CHECK THE RESULTS (no GPU, no dataset, a few seconds)
---------------------------------------------------------------
Open a terminal in 3_Code and run:

  python verify_results.py
  python report_figures.py

verify_results.py needs only numpy. It recomputes every number in the paper
from the 63 Colab run files and the 63 run files in 4_Results/PC_result,
and writes its output to 4_Results/number_check/. It should print:

  Run files read: 63 (Colab) + 63 (local GPU)
  Paper numbers checked: 325: PASS 318, FAIL 0, NOT IN RUN FILES 7

It also compares the two machines: colab_vs_local_gpu.csv has one row per
experiment and machine, and local_gpu_identity.csv counts, model by model,
the result tables that are identical on both. To check another results
folder of the code, pass it with --local (without PC_result, that part is
skipped).

report_figures.py needs numpy and matplotlib. It draws Figs. 1-3 into a new
folder, 5_Figures/redrawn/, so the figures of the paper are never overwritten.


5. HOW TO RUN THE EXPERIMENTS
-----------------------------
Google Colab (what we used):
  1. Open 3_Code/MOAT_project.ipynb in Colab.
  2. Runtime > Change runtime type > T4 GPU.
  3. Runtime > Run all, and allow Google Drive access.
     The results are kept in MyDrive/moat_results/.
  4. If Colab disconnects, choose Run all again: finished parts are skipped.
  The full run (63 parts, seeds 1-3) took about 3.4 hours in our run.

PC with an NVIDIA GPU:
  1. Install PyTorch with CUDA (see the top of moat_project_pc.py).
  2. pip install numpy pandas scikit-learn matplotlib
  3. python moat_project_pc.py --data C:/data/cic-ids2017 --out .
  Missing CSV files are downloaded into the --data folder.
  The notebook and the script write the same files. 4_Results/PC_result
  holds a full run on a local PC with a CUDA GPU (about 1.0 hour).

Live demo (quick mode):
  Set MODE = 'quick' in the notebook's settings cell (on a PC: --mode quick).
  Every part then runs on small samples, with one seed and 3 rounds.
  The quick numbers only show that the code runs. They are not results.

Main functions (the same names in the notebook and the script; Algorithm 1
of the paper shows how they fit together):
  make_nodes()      the node split and bootstrapping
  average()         averaging, within each class
  cnn()             the federated CNN (also alone, and with 4x training)
  classical()       the five classical models and voting, each node alone
  federated_svm()   the linear SVM trained with FedAvg
  pairs()           the unseen pairs above 70%

Rebuilding our tables without training:
  Copy the 63 files from 4_Results/run_files into moat_results/full/runs/
  (on Colab: MyDrive/moat_results/full/runs/), then choose Run all.
  Every part is skipped and only the tables and figures are made.
  The data are still loaded first, because the cost section uses them.

Without a GPU, the 18 CNN parts are skipped and the other 45 parts still run.

Will a rerun give exactly the same numbers? The seeds fix the initial
weights, the rows drawn in each round and the test rows. Our re-run on a
local GPU (4_Results/PC_result) shows what else matters. KNN, naive Bayes
and the federated SVM repeated exactly, and the per-node SVM changed only
slightly and found the same pairs. DT, RF and voting changed, probably
because of other library versions. The CNN changed in every run, as
expected: GPU training with mixed precision need not repeat bit for bit on
another GPU or library version. So differences of a few pairs are normal.


6. WHAT WAS LEFT OUT, AND WHERE IT IS
-------------------------------------
This folder is a clean copy for the final submission and the presentation.
The complete project, with its history, stays in our own folder
MOAT_Final_Project, which is not uploaded here. Nothing was deleted there.
It holds:
- the MOAT paper PDF (01_Original_Papers). It is under IEEE copyright: keep
  it out of GitHub and any public place, and cite the DOI above.
- 18 small unit tests of the code (02_Clean_Source_Code/Tests);
- the original Colab archive moat_results_full.zip, which records when each
  run file was written (04_Experimental_Results). To check it, run
  verify_results.py with --zip and the path of the archive.
- dataset notes and the row count of every class (03_Datasets);
- older notebooks, pilot notebooks and report drafts (08_Old_Versions_Archive);
- project documents: code review, verification report, course brief and
  proposal (00_Project_Documentation);
- a Word copy of the paper (06_Final_Research_Paper). It has the old title
  and older wording. The PDF and .tex in this folder are the final version.
- the earlier slides (09_Presentation), replaced by 2_Slides here.


7. NUMBERS THAT CANNOT BE RECHECKED FROM THE RUN FILES
------------------------------------------------------
verify_results.py marks 7 numbers in the paper as NOT IN RUN FILES:
- The dataset size, 2,830,743 flows. It comes from the label counts of the
  eight files. (When the code loads the data, it checks the row count of
  every class it uses.)
- Six pilot results. Each was a single run (seed 42) of an earlier version
  of our notebook. We noted the printed output but saved no run files:
    without weight decay:                      23 pairs, 16 of them the paper's
    centralized model:                         0 pairs
    MOAT's stated layer sizes:                 37 pairs, 29 of them the paper's
    averaging in time order, without labels:   21 pairs, 14 of them the paper's
                                               (33 and 27 with labels)
    averaging rows with the same dest. port:   22 pairs, 18 of them the paper's
    N-BaIoT (five seeds, a different recipe):  MOAT minus plain FedAvg = -0.2 pairs
Also not recorded: the GPU type. The paper and the notebook say T4, but the
run files do not record which GPU was used. The same holds for the re-run
in 4_Results/PC_result: its run files record the run times, but not the
GPU model or the library versions. Only its three PNG files name a version:
their metadata says they were drawn with matplotlib 3.11.2.


8. AI USE
---------
We used Claude (Anthropic), an AI assistant, throughout the project. The AI
disclosure in the paper gives the details. Claude also prepared this folder:
it copied the final files, simplified the wording of the paper, changed the
title, arranged the paper in its final sections, rebuilt the slides, and
wrote this README, Viva_Preparation.txt, Group_Contribution_Division.txt and
Individual_Viva_Preparation.txt. For the re-run on a local GPU, Claude
compared its run files with the Colab runs, extended verify_results.py and
drafted Section V-F of the paper and slide 13. The contribution division
follows the team's own account of who did what. All results come from the
team's Colab runs of 25 Dec 2026 and from Nabeel Ahmad's re-run on a local
GPU on 1 Jan 2027.
