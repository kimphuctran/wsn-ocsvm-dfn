# DFN–OCSVM

[English](README.md) · [Français](README.fr.md) · **Nederlands** · [Tiếng Việt](README.vi.md)

Draadloze sensornetwerken · Evaluatie van archiefgegevens met Python

Bronvermelding

Van Vuong Trinh, Kim Phuc Tran, Truong Thu Huong. [Data driven hyperparameter optimization of one-class support vector machines for anomaly detection in wireless sensor networks](https://ieeexplore.ieee.org/abstract/document/8167642). 2017 International Conference on Advanced Technologies for Communications (ATC), pp. 6-10. IEEE, 2017.

## Resultatendashboard

Download of kloon de repository en open het [dashboard](docs/results-dashboard.html) in een browser. Het werkt offline. Kies **Nederlands** in het menu bovenaan.

![Resultatendashboard](docs/images/interface.webp)

Python schat de breedte van de gaussische kern door nabije en verre punten in normale gegevens te vergelijken. Dat gebeurt met een vast logaritmisch rooster en begrensde scalaire minimalisatie. Het kwadraat van de euclidische afstand sluit aan bij de RBF-kern en verschilt van de gearchiveerde MATLAB-doelfunctie.

Per sensor bepaalt een apart blok van 20% de drempel via een eindigesteekproefkwantiel, zonder gebruik van testlabels. De analyse gebruikt 3.000 trainingswaarnemingen, 16.438 kalibratiewaarnemingen en 13.955 gelabelde testwaarnemingen.

Nieuwe uitvoering met Python. De klassen in de gearchiveerde testgegevens zijn opvallend goed te scheiden. De toekomstige prestaties van de sensoren zijn daarmee niet vastgesteld. Mogelijke overlap tussen de historische trainings- en teststeekproeven is niet onafhankelijk gecontroleerd.

Herhaling met het gearchiveerde LIBSVM-model en de aangepaste drempel uit script.m. Voor deze weergave is geen model opnieuw getraind.

## Resultaten reproduceren

```bash
python -m pip install -r python/requirements.txt
python python/detector.py --output python/results
cd python && python -m unittest -v test_detector
```

[Python-resultaten](python/results/summary.json) · [ROC-curve en precisie-sensitiviteitscurve](python/results/benchmark.png) · [MATLAB-archief](docs/images/saved-model-replay.png)
