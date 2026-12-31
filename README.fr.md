# DFN–OCSVM

[English](README.md) · **Français** · [Nederlands](README.nl.md) · [Tiếng Việt](README.vi.md)

Réseaux de capteurs sans fil · Évaluation des archives avec Python

Pour citer cette méthode

Van Vuong Trinh, Kim Phuc Tran, Truong Thu Huong. [Data driven hyperparameter optimization of one-class support vector machines for anomaly detection in wireless sensor networks](https://ieeexplore.ieee.org/abstract/document/8167642). 2017 International Conference on Advanced Technologies for Communications (ATC), pp. 6-10. IEEE, 2017.

## Tableau de bord des résultats

Après avoir téléchargé ou cloné le dépôt, ouvrez le [tableau de bord](docs/results-dashboard.html) dans votre navigateur. Il fonctionne hors ligne. Sélectionnez **Français** dans le menu en haut de la page.

![Tableau de bord des résultats](docs/images/interface.webp)

La version Python estime la largeur du noyau gaussien en comparant les paires proches et éloignées sur les données normales. Elle utilise une grille logarithmique déterministe et une minimisation scalaire bornée. La distance euclidienne au carré assure la cohérence avec le noyau RBF, ce qui diffère de l’objectif MATLAB archivé.

Pour chaque capteur, un bloc séparé de 20 % permet de fixer le seuil par un quantile d’échantillon fini, sans accès aux étiquettes de test. L’étude compte 3 000 observations d’ajustement, 16 438 de calibration et 13 955 de test étiquetées.

Nouvelle exécution sous Python. Les classes des données de test archivées sont exceptionnellement faciles à distinguer. Les performances futures des capteurs restent à établir. Le chevauchement entre les échantillons historiques d’entraînement et de test n’a pas fait l’objet d’un audit indépendant.

Réévaluation du modèle LIBSVM archivé avec l’ajustement du seuil de script.m. Aucun modèle n’a été réentraîné pour cet affichage.

## Reproduire les résultats

```bash
python -m pip install -r python/requirements.txt
python python/detector.py --output python/results
cd python && python -m unittest -v test_detector
```

[Résultats Python](python/results/summary.json) · [Courbes ROC et précision-rappel](python/results/benchmark.png) · [Archives MATLAB](docs/images/saved-model-replay.png)
