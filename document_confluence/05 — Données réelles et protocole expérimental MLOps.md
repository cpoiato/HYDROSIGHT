# 05 — Données réelles et protocole expérimental MLOps

# Données expérimentales, validation et MLOps — Calgary

Ce document sépare les **constats mesurés** des **tests à réaliser**. Il n’existe actuellement aucune preuve qu’un modèle ML bat les baselines.

## 1. Jeux réels disponibles

- Ruptures d’eau Calgary : 37 555 enregistrements au total; 2 153 événements de 2016 à 2025 et 338 en 2024–2025; source [dpcu-jr23](https://data.calgary.ca/resource/dpcu-jr23.json).
- Inventaire public actuel : 60 740 tronçons; source [w6h9-w33i](https://data.calgary.ca/resource/w6h9-w33i.json).
- Climat historique : 6 209 observations récupérées, avec au moins 300 jours de température chaque année entre 2016 et 2025. La présence et la qualité de la neige et des précipitations restent à contrôler individuellement.
- Services actuels : 5 hôpitaux et 506 écoles, géométries valides; hors variables ML.

## 2. Benchmarks exploratoires historiques — capture top 10 %

| Maille | Année | Exposition actuelle approximative | Récence | Total historique |
| --- | --- | --- | --- | --- |
| 500 m | 2024 | 26,40 % | 42,13 % | 41,57 % |
| 500 m | 2025 | 20,00 % | 35,63 % | 43,75 % |
| 1 km | 2024 | 26,97 % | 40,45 % | 44,94 % |
| 1 km | 2025 | 34,38 % | 41,25 % | 40,62 % |

Ces chiffres décrivent des méthodes statistiques, et non une performance ML. Le nombre de secteurs évalués est de 2 398 à 500 m et 697 à 1 km; l’inventaire actuel a servi à filtrer les cellules et ne constitue pas une exposition historiquement valide.

### Référence actuelle validée (grille de 500 m)

La population canonique est constituée des 2 516 secteurs dont la longueur de conduites est strictement positive, sur 3 615 cellules. Les PR 24 et 25 ont confirmé l'identité des secteurs avec la référence indépendante. Les 252 secteurs prioritaires sont classés selon les ruptures enregistrées de 2016 à 2023.

| Année de test | Ruptures capturées | Ruptures observées | Taux |
| --- | ---: | ---: | ---: |
| 2024 | 77 | 178 | 43,3 % |
| 2025 | 72 | 160 | 45,0 % |

Ces valeurs remplacent la référence opérationnelle ancienne pour la population actuelle; les benchmarks ci-dessus restent des résultats exploratoires historiques. La comparaison future devra utiliser les mêmes données, critères et fenêtres d'évaluation.

## 3. Protocole de validation du développement

Les résultats historiques de la section 2 portent sur des ruptures physiques. Le critère actuel porte sur les secteurs-mois positifs.

1. Figer la grille, les règles d’inclusion des secteurs, la définition de la cible et les dates de coupure sans consulter le résultat de l’année future.
2. Contrôler les doublons potentiels (21 correspondances jour/position/type; 30 paires très proches le même jour) sans les supprimer automatiquement.
3. Utiliser les variables déjà implémentées : ruptures sur 1, 3, 6 et 12 mois précédant la référence, et météo des 30 jours précédents (six agrégats et six compteurs de jours manquants). Le contexte géographique courant (longueur du réseau, nombres de services essentiels par secteur) est construit séparément, sans l’utiliser comme prédicteur historique. Finaliser l’assemblage des variables historiques. Cible binaire sur les six mois calendaires à compter de la référence mensuelle incluse.
4. Valider sur trois périodes de douze mois (août 2020 à juillet 2021, août 2021 à juillet 2022, août 2022 à juillet 2023). Exclure de l’entraînement les cinq mois qui précèdent chaque pli. Garder 2024–2025 pour le test final et 2026 en réserve.
5. Retenir chaque mois les 252 premiers secteurs sur 2 516 par score décroissant puis cell_id croissant. Diviser les secteurs-mois positifs retenus par tous les positifs du pli. Maximiser la moyenne des trois rappels (Recall@Top10%, cible ≥ 40 %). À égalité, conserver la première configuration tirée. Publier les écarts à B02 (ruptures des douze mois précédents) et à la cible en points de pourcentage.
6. Tester l’apport marginal du climat par ablation, en comparaison exacte avec le modèle sans climat.
7. Inspecter la calibration, la stabilité interannuelle, les secteurs jamais accidentés et la robustesse au filtrage de cellules basé sur le réseau actuel.

## 4. Validation de l’absence de fuite temporelle

Pour chaque date de référence mensuelle, les observations de rupture et météorologiques retenues comme caractéristiques doivent être strictement antérieures à cette date. Les températures interpolées sont filtrées selon leur date de disponibilité strictement antérieure à la référence; les dates d'observation servent de proxy pour les précipitations et la neige, sans certification du délai de publication. La validation réelle du PR 25 a confirmé 122 références, 12 variables météo, huit mesures indisponibles exclues dans trois fenêtres et aucun agrégat manquant. La couverture historique des étiquettes et les partitions futures restent à valider. Les encodages, normalisations, imputations et calibrages sont ajustés sur l’entraînement uniquement. Des tests automatiques doivent échouer lorsqu’une variable utilise une date future; la présence d’un rapport d’audit ne suffit pas à prouver l’absence de fuite.

## 5. Actualisation, supervision et réentraînement

Comparer au moins deux captures datées de dpcu-jr23 au moyen d’identifiants stables ou d’empreintes documentées. Distinguer variation de métadonnées, corrections historiques et nouveaux événements. Archiver les lots et versions; évaluer le drift des variables, puis la performance lorsque les nouvelles étiquettes de rupture sont connues. Réentraîner uniquement en cas de dérive confirmée et de performance démontrée du candidat; conserver la possibilité de retour à la version précédente.

## 6. Critères de décision

| Critère | État |
| --- | --- |
| Données réelles historiques et points spatiaux | Acquis |
| Climat, hôpitaux, écoles téléchargés | Acquis |
| Anti-fuite validée automatiquement | Tests des fenêtres historiques et de la disponibilité météo réussis; validation du dataset final et des partitions à réaliser |
| ML supérieur aux références de manière robuste | À démontrer |
| Nouvelles observations réelles entre captures | À démontrer |
| Microservice, dashboard, CI/CD et surveillance | CI et reproduction DVC/validation réelle opérationnelles; microservice, déploiement et surveillance à réaliser |

**Décision actuelle :** poursuivre le benchmark expérimental sectoriel; ne pas certifier encore la faisabilité complète du système MLOps.
