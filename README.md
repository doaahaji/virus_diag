# virus_diag - Projet de génie logiciel

## Installation et utilisation
Lancer : `pip install numpy` puis `python main.py`

## Réponses
**2.** Le **polymorphisme** (via le *duck typing* en Python), appuyé sur une **abstraction/interface**
commune (`Model` avec `predict()`) et la **composition** (le prédicteur *possède* un modèle).
`ClinicalPredictor` dépend d'une interface, pas d'une classe concrète.

**3.** Séparer prédiction et entraînement permet : (1) **responsabilité unique** (SRP) : chaque classe a une
seule raison de changer ; (2) **déploiement léger** : en production on charge un modèle déjà entraîné, sans
code d'entraînement, d'optimiseur ni de données d'apprentissage ; (3) **sécurité** : le prédicteur ne peut
pas modifier les poids du modèle (important en contexte médical) ; (4) **testabilité et réutilisabilité** :
on peut tester avec un faux modèle et remplacer le modèle sans toucher à l'application ;
(5) **reproductibilité/traçabilité** : on ré-entraîne et on versionne le modèle indépendamment de l'interface.

## Exercice GitHub Actions

- Installer les dépendances de développement avec `python -m pip install -r requirements-dev.txt`.
- Exécuter les tests avec `python -m pytest -q`.
- Le workflow exécute Lint, Test et Build dans cet ordre. Un push validé sur `main` publie l’archive dans GitHub Releases.
- Les tests créent leurs propres données fictives. Pour lancer `main.py` en local, fournir le fichier `data/patient_data.csv` avec les colonnes `temperature,toux,spo2,age,crp,infecte`.

## Exercice : Design Pattern Builder

Le `VirusModelBuilder` (`pipeline/builder.py`) construit un `VirusDiagnosisSystem`
(`pipeline/diagnosis_system.py`) en étapes : préparation des données, choix du scaler,
choix du modèle, entraînement, évaluation et assemblage final.

```python
from core.dataset import Dataset
from core.logistic_regression import LogisticRegression
from pipeline.trainer import build_diagnosis_system

system = build_diagnosis_system(Dataset("data/patient_data.csv"), LogisticRegression())
print(system.metrics)
print(system.diagnose_payload({"temperature": 39.2, "toux": 1, "spo2": 90, "age": 70, "crp": 80}))
```

La fonction `build_diagnosis_system()` dans `pipeline/trainer.py` orchestre le Builder.
Le scaler est ajusté uniquement sur l'ensemble d'entraînement puis réutilisé pour
l'évaluation et la prédiction. Le Builder refuse les étapes dans le mauvais ordre
et produit un système prêt à l'emploi sans modifier les modèles existants.

Les tests de `tests/test_builder.py` utilisent des données fictives et vérifient
les deux modèles, le produit assemblé, l'absence de fuite du scaler, l'ordre des
étapes, l'équivalence avec l'API et l'indépendance des systèmes.
