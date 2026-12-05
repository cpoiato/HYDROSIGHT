# 03 — Architecture technique et intelligence artificielle

# Architecture technique et IA — Calgary

**État :** proposition technique à confirmer après benchmark. Cette architecture s’applique à une prévision par secteur, non par conduite.

## 1. Chaîne fonctionnelle

1. Ingestion périodique des sources municipales et météorologiques avec horodatage de collecte.
2. Validation de schémas, coordonnées, dates, doublons et complétude.
3. Persistance immuable des observations originales et production de tables normalisées dans PostgreSQL/PostGIS.
4. Définition de la grille fixe, cibles et variables disponibles au moment de la prédiction.
5. Entraînement supervisé et comparaison chronologique aux références statistiques.
6. Publication conditionnelle des prévisions via API FastAPI.
7. Dashboard sectoriel; surcouche de proximité actuelle des services essentiels.
8. Surveillance des données, dérive et performance; réentraînement contrôlé.

## 2. Services et responsabilités

| Composant | Rôle exclusif |
| --- | --- |
| Collecte/qualité Python | Sources, instantanés, provenance et validations |
| PostgreSQL/PostGIS | Observations, secteurs, expériences, prévisions et audit |
| Pipeline ML scikit-learn | Construction temporelle des variables, entraînement, backtesting et version du modèle |
| Microservice FastAPI | Exposer prévisions et métadonnées, sans recalcul ad hoc ni seconde logique métier |
| Dashboard Streamlit/Plotly | Cartographie et explication des résultats issus de l’API |
| CI/CD GitHub Actions et Docker | Tests, analyse statique, versionnement, construction et déploiement expérimental |

## État de la chaîne de données après les PR 24 et 25

Git/DVC et Cloudflare R2 versionnent les données et les résultats du prétraitement. Le Feature Engineering consomme le résumé spatial canonique pour la population commune à la baseline et au modèle (longueur positive), sans refaire l'association des conduites. La cible et les variables historiques/météorologiques sont implémentées et contrôlées sur données réelles. Le contexte géographique courant (longueur de conduites, nombres d'hôpitaux et d'écoles par secteur) est construit séparément des prédicteurs historiques. Le dataset final n'est pas encore persisté. Les services et le déploiement proposés ci-dessus ne sont pas présentés comme opérationnels.

## 3. Séparation prédiction / impact

Le **score prédictif** est construit avec les ruptures historiques et des variables connues à la date de référence. La **priorité opérationnelle** exploite ensuite les localisations actuelles des hôpitaux et écoles, indépendamment de la formation du modèle. On ne déduit pas d’une distance géographique l’appartenance à une même zone hydraulique.

## 4. Barrières anti-fuite

- Pour chaque référence mensuelle, les variables de rupture utilisent les 1, 3, 6 et 12 mois précédents et les variables météo les 30 jours précédents. La cible binaire couvre le mois de référence et les cinq mois suivants. Aucune observation de cette fenêtre future n'alimente les variables.
- Transformation, imputation, encodage, sélection de variables et calibrage s’ajustent uniquement aux partitions d’entraînement.
- Test final sur 2024–2025, sélection des hyperparamètres exclusivement sur des années antérieures; ne pas réutiliser le holdout comme validation itérative.
- Inventaire actuel de 60 740 tronçons conservé en référence contemporaine, sans attribuer son matériau/longueur historique aux années anciennes.
- La sélection météo exige une date de disponibilité strictement antérieure à la référence pour les températures, y compris interpolées; les mesures de précipitation et de neige conservent leurs jours manquants. Le délai de publication des sources reste à vérifier.

## 5. Exploitabilité et sécurité

Traçabilité des sources, journalisation, contrôles de schéma, migration des tables et tests unitaires/intégration/régression. Le système ne dépend pas de données simulées en fonctionnement. L’exécution locale est prioritaire et les coûts des services cloud restent à valider.

## 6. Condition de passage à l’implémentation

Le déploiement de cette architecture est conditionné à un gain reproductible du ML sur les baselines et à l’établissement d’une politique crédible d’actualisation des étiquettes.
