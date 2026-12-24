# wsn-ocsvm-dfn

**English** · [Français](README.fr.md) · [Nederlands](README.nl.md) · [Tiếng Việt](README.vi.md)

This is the repository to go with the paper "Data driven hyperparameter optimization of one-class support vector machines for anomaly detection in wireless sensor networks" In 2017 International Conference on Advanced Technologies for Communications (ATC), pp. 6-10. IEEE, 2017. It contains all the code to replicate the results. Please cite our paper below if it is useful for you: https://ieeexplore.ieee.org/abstract/document/8167642

## Results dashboard

[Open the offline dashboard](docs/results-dashboard.html) after cloning or downloading the repository. The report runs in a local browser without a server.

![Running results dashboard](docs/images/interface.webp)

The Python implementation estimates Gaussian bandwidth from a normal-data near/far kernel contrast using a deterministic log-grid and bounded scalar minimization. Unlike the archived MATLAB objective, this version uses squared Euclidean distances, consistent with the RBF kernel. A separate 20% within-sensor block sets the threshold using a finite-sample quantile. It does not tune on test labels.

```bash
python -m pip install -r python/requirements.txt
python python/detector.py --output python/results
cd python && python -m unittest -v test_detector
```

[Python results](python/results/summary.json) · [ROC and precision–recall](python/results/benchmark.png) · [Saved MATLAB model replay](docs/images/saved-model-replay.png)

The fresh run uses 3,000 fit rows, 16,438 calibration rows and 13,955 labelled test rows. The last archive is unusually separable; overlap between the historical data collections has not been independently audited. These sample-level results are not a prospective WSN performance estimate. The original MATLAB files and model remain unchanged; the separate saved-model replay applies the adjustment in `script.m`.

