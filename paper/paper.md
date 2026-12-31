---
title: 'PyPREP: A Python implementation of the preprocessing pipeline (PREP) for EEG data'
tags:
  - Python
  - EEG
  - electroencephalography
  - neuroscience
  - preprocessing
  - artifact detection
  - MNE-Python
authors:
  - name: Stefan Appelhoff
    orcid: 0000-0001-8002-0877
    corresponding: true
    affiliation: 1
affiliations:
  - name: Independent Researcher, Germany
    index: 1
date: 30 December 2026
bibliography: paper.bib
---

# Summary

Electroencephalography (EEG) measures the electrical activity of the brain with electrodes placed on the scalp.
Recordings usually contain line noise from the power supply and bad channels, that is, electrodes with poor signal
quality, and they must be cleaned before analysis. The PREP pipeline [@Bigdely-Shamlo2015] is a standardized procedure
for this early stage. It removes line noise, detects bad channels with several complementary criteria, and subtracts the
average of all channels as a reference, estimated so that bad channels do not contaminate it. PREP was originally
published as a MATLAB toolbox. `PyPREP` is a Python implementation of PREP that works directly with the data structures
of MNE-Python [@Gramfort2013]. It provides all processing steps of the pipeline, together or one by one, and an optional
mode that follows the computations of the MATLAB version.

# Statement of need

Average referencing subtracts the mean of all channels from every channel, so a single bad channel can spread its noise
to the whole recording. Finding bad channels by eye is slow, subjective, and impractical for large datasets. PREP
addresses both problems by alternating between automatic bad channel detection and reference estimation, and it reports
which channels were affected and why.

Many EEG researchers work in Python with MNE-Python, but PREP requires EEGLAB [@Delorme2004] and MATLAB, a commercial
product. `PyPREP` makes the method available without a MATLAB license and without converting data between software
ecosystems. The MATLAB version is still maintained, but its releases since 2018 mainly contain bug fixes and
compatibility updates. In `PyPREP`, the method itself continues to develop, in small and documented steps. `PyPREP` is
intended for researchers who want to clean EEG recordings reproducibly, and for developers who need automated bad
channel detection as part of their own pipelines.

# State of the field

Pipelines such as Automagic [@Pedroni2019] build on the original MATLAB implementation of PREP. In Python, several tools
address parts of the same problem. `autoreject` [@Jas2017] repairs or rejects epochs and includes an adaptation of the
RANSAC-based channel detection from PREP. MNE-Python offers bad channel detection based on the local outlier factor
[@Kumaravel2022]. PyLossless [@Huberty2026] is an independent pipeline that annotates data instead of modifying them,
and EEGPrep [@Delorme2026] is a Python port of the default EEGLAB pipeline.

None of these Python tools implements PREP itself, with its combination of bad channel criteria and iterative robust
referencing. We developed `PyPREP` as a separate package because a complete, citable pipeline with its own defaults and
a MATLAB-compatible mode is beyond the scope of a general-purpose library such as MNE-Python. By default, `PyPREP` uses
MNE-Python for data handling, filtering, and interpolation, and it is listed among the related software in the
documentation of MNE-Python.

# Software design

`PyPREP` mirrors the structure of PREP in three classes. `NoisyChannels` detects bad channels from missing or flat
signal, extreme amplitudes, high-frequency noise, low correlation with other channels, signal dropouts, low
signal-to-noise ratio, and poor predictability from other channels (RANSAC). `Reference` performs robust referencing
and uses `NoisyChannels` in each iteration. `PrepPipeline` adds line-noise removal and runs all steps, either with a
single call or one stage at a time, so that users can inspect intermediate results or replace a step. All classes
operate on MNE-Python `Raw` objects.

A central design decision was how to treat behavior of the MATLAB version that we consider improvable. By default,
`PyPREP` deviates where we see a methodological reason. For example, it computes a true median of the RANSAC
predictions, interpolates channels with signal dropouts, and uses the spherical spline interpolation of MNE-Python
[@Perrin1989]. Setting `matlab_strict=True` restores the original computations, except for line-noise removal and
details of RANSAC. The documentation describes the differences. With this setting, users can choose between
comparability with earlier work and the revised defaults. The cost is that two code paths must be maintained and tested.

We verify the MATLAB-compatible mode with automated tests. A workflow runs version 0.57.0 of the original MATLAB code
[@Bigdely-Shamlo2025] on a public 64-channel recording with three artificially corrupted channels and stores the output
of each stage. The tests give `PyPREP` the same input for each stage and compare its output with the stored one.
Detected bad channels are identical, and the signals after trend removal and after robust referencing differ from the
MATLAB output by less than 0.0001 µV. Line-noise removal is the exception: `PyPREP` uses the spectrum-fit method of
MNE-Python, whereas MATLAB PREP uses a modified version of CleanLine. Therefore, the output of the complete pipeline is
similar but not identical to that of MATLAB PREP, even in the MATLAB-compatible mode. In the default mode, differences
can be larger, mainly because of the different interpolation method. These tests cover a single recording and do not
show which mode yields better data quality.

`PyPREP` also provides features that are not part of the original pipeline. For example, it can exclude annotated data
segments, and it can apply an average reference before detection.

# Research impact statement

`PyPREP` has been developed in public since 2018, with 18 releases and code contributions from 18 people. In December
2026, a search of Google Scholar, OpenAlex, and Europe PMC found about 200 publications, preprints, and theses that use
or mention `PyPREP`. For 137 of them, we could check whether they are independent of the developers: 129 have no author
who contributed to the software. Citations of the software archive underestimate this use: of 56 studies with full text
in PubMed Central, 37 list the original PREP article in their references, but not `PyPREP`. Most of these studies use
the bad channel detection within their own pipelines.

The software has been used, for example, to study lucid dreaming [@Demirel2025], social interaction
[@Formica2024], and the reliability of findings in psychiatry [@Ebadi2026]. It also helped to prepare public
EEG datasets on imagined speech [@Zhang2024], reading [@Mou2024], and the perception of natural scenes
[@Zhang2025]. Other software builds on it, such as SleepEEGpy for the analysis of sleep recordings
[@Falach2025].

# AI usage disclosure

To the best of our knowledge, `PyPREP` was developed without generative AI assistance by its maintainers from 2018 until
the end of 2025. Since early 2026, the maintainer has used AI tools for code, tests, documentation, and code review. The
models include Claude Opus (4.8 and 5.6) and Claude Sonnet (5.6; both Anthropic, in Claude Code), and Gemini Flash
(Google; 3.7 and 3.8). We did not keep a record of AI use for each change, so all maintainer changes from 2026 on should
be regarded as AI-assisted. In December 2026, Gemini 4 Neon, Gemini Carbon, and Gemini Helium (Google) were
additionally used to review changes before they were merged. One contributor disclosed using OpenAI Codex for
implementation, tests, and review (#220, #224). **[Add replies of other contributors.]** The first draft of this paper was written with Claude Code
(Claude Opus 5.6), including literature metadata and the numerical comparison with MATLAB PREP. Claude Code also
suggested later changes to the text, searched for the studies that use `PyPREP`, and determined how they use and cite
it. The automated tests, which include the comparison with MATLAB PREP described above, run on every pull request. The
authors made the core design decisions, and reviewed, edited, and validated all AI-assisted output.

# Acknowledgements

We invited everyone who had contributed more than development tooling or formatting to `PyPREP` to become an author.
Those who made a substantial contribution of their own, and who agreed to be accountable for the work, could opt in.
We thank Jonte Dancker for a contribution to the development tooling, and Mainak Jas and Eric Larson for discussions
about the design and validation of the software. The corresponding author received no funding for this work and
declares no conflicts of interest. **[Add contributors who did not opt in, and funding and conflicts of interest of
the other authors.]**

# References
