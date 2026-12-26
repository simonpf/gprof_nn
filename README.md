# GPROF-NN

This repository contains the implementation of the GPROF-NN retrieval framework
used to implement the GPROF-NN XPR [1], the GPROF-NN simulator (Sim V08) [2], and
GPROF V08 [3] retrievals.

[1] Pfreundschuh, Simon, and Christian D. Kummerow. "Bridging the Sensitivity
Gap in Precipitation Estimates from Spaceborne Radars using Passive Microwave
Observations." arXiv preprint arXiv:2604.23745 (2026).

[2] Pfreundschuh, Simon, Brown, Paula J., and Christian D. Kummerow. "Towards GPROF V08:
A Machine-Learning Framework for Simulating Passive Microwave Observations of
Precipitation." arXiv preprint arXiv:2611.19966 (2026).

[3] Pfreundschuh, Simon, Brown, Paula J., and Christian D. Kummerow. "GPROF V08: Improving
Satellite Precipitation Estimates Across a Heterogeneous Constellation of Passive-Microwave Sensors",
 arXiv preprint arXiv:2611.19978 (2026).

## Overview

This repository provides the ``gprof_nn``package, which implements the training
pipeline and inference code for the GPROF-NN retrieval. The package can be used 
to produce precipitation retrievals for all GPM sensors using the V07 and V08
GPM L1C data distributed by NASA. An example demonstrating how to run the GPROF V08
retrieval on GMI observations interactively in a Jupyter notebook is available 
[here](https://github.com/simonpf/gprof_nn/blob/v0.8/notebooks/examples/gmi_retrieval.ipynb).

## Quick start

Alternatively, retrieval can be run using the ``gprof_nn`` command line interface:

````
pip install git+https://github.com/simonpf/gprof_nn@v0.8
gprof_nn download test_data gmi l1c
gprof_nn retrieve test_data/gmi/1C-R.GPM.GMI.XCAL2016-C.20241008-S051110-E064423.060255.V07B.HDF5
````

## Documentation

Detailed documentation is available on
[readthedocs](https://gprof-nn.readthedocs.io/en/latest/).
