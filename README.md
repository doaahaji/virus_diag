# virus_diag - Installation et utilisation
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
