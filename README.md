# Ensemble Learning – Classification utilisation de 15 modèles

Projet de comparaison de quinze variantes d’apprentissage ensembliste sur seize jeux tabulaires, à partir de Mahajan et al. (2024). Le protocole et les réglages diffèrent de ceux de l’article. Les résultats sont destinés à la recherche pédagogique.

## Livrables

- [Rapport final en PDF](livrables/rapport_latex.pdf)
- [Sources LaTeX pour Overleaf](livrables/rapport_latex_sources.zip)
- [Présentation PowerPoint](livrables/presentation_finale.pptx)
- [Références des données et ressources](livrables/references_donnees.md)
- Tableau de bord interactif hors ligne dans `dashboard/index.html`.

## Installation

Utiliser Python 3.10 ou supérieur dans un environnement virtuel. Les versions observées dans l’environnement actuel figurent dans `requirements-lock.txt`. Les dépendances principales sont déclarées dans `requirements.txt`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Exécution

Depuis la racine du projet, avec les sources locales dans `DATA/` et le PDF dans `reference/`.

```powershell
python clean_data.py
python pipeline_experimentation.py --workers 4
```

Le nettoyage autonome est facultatif avant l’expérimentation. Le pipeline expérimental ajuste à nouveau le nettoyage dans chaque pli, puis exporte les partitions finales. La campagne complète peut prendre du temps.

Pour reprendre une campagne interrompue avec les mêmes réglages

```powershell
python pipeline_experimentation.py --resume --workers 4
```

Pour un essai limité dans des dossiers séparés

```powershell
python pipeline_experimentation.py --datasets D4 --variants 1 --neighbors 3 --rf-trees 10 --output essais/resultats --cleaned-output essais/nettoyage
```

Ouvrir `dashboard/index.html` dans un navigateur. Pour un dossier de sortie personnalisé, le tableau de bord se trouve dans son sous-dossier `dashboard/`. Le dossier contient les ressources JavaScript locales. Les noms techniques des modèles sont conservés pour permettre la correspondance avec les tableaux de l’article et les fichiers enregistrés.

## Organisation

| Fichier | Rôle |
|---|---|
| `clean_data.py` | Pipeline autonome de nettoyage et transformateur appris |
| `pipeline_experimentation.py` | Entraînement, validation, test, comparaison, synthèse et tableau de bord |
| `dataset_catalog.py` | Chemins, cibles, exclusions et groupes |
| `models.py` | Construction des modèles et empilement groupé |
| `article_reference.py` | Lecture des six tableaux de mesures du PDF |
| `dashboard_template.html` | Interface interactive |
| `DATA/cleaned/` | Partitions nettoyées et transformateurs ajustés |
| `outputs/` | Mesures, réglages, prédictions, modèles et comparaisons |

## Méthode

Une partition de test est réservée par séparation stratifiée groupée. Les doublons de prédicteurs restent ensemble. Pour HAM10000, les groupes correspondent aux identifiants de lésion. Le nettoyage standardise les variables numériques avant imputation KNN. Une forêt aléatoire impute chaque variable catégorielle à partir des autres variables. Un classifieur constant appris traite les cas sans classe alternative ou sans prédicteur utilisable. Le codage indicateur et les indicateurs de valeurs manquantes complètent la transformation.

La campagne enregistrée utilise la graine 42, trois plis de validation, les nombres de voisins 3 et 7, quarante arbres pour l’imputation et deux réglages par modèle. Une forêt de soixante arbres compare les réglages KNN. Les modèles sont sélectionnés selon l’exactitude moyenne en validation. Le test est réservé jusqu’à la sélection. L’empilement utilise des probabilités hors pli groupées pour son méta-modèle. Le nettoyage de ces plis internes est celui ajusté sur l’ensemble d’entraînement du pli externe, ce qui peut influencer la sélection interne.

Les exports nettoyés servent à l’inspection et à l’inférence. Pour une nouvelle validation, repartir des données brutes afin d’ajuster le nettoyage dans chaque pli.

## Résultats de la campagne

Les 240 évaluations couvrent 16 jeux et 15 modèles. L’exactitude moyenne des modèles sélectionnés en validation est de 83,60 %. L’empilement classique obtient 83,85 % d’exactitude moyenne descriptive et CatBoost 83,81 %. Les résultats détaillés se trouvent dans `outputs/results.csv`. Les écarts avec les tableaux publiés sont dans `outputs/article_comparison.csv`.

La comparaison du modèle sélectionné au maximum publié donne deux jeux au-dessus, deux à égalité à la précision affichée et douze en dessous. Les pourcentages de l’article sont arrondis. Les modèles et protocoles peuvent différer.

## Pourquoi les résultats diffèrent de l’article ?

Notre test est séparé par groupes, avec trois plis de validation et deux réglages par modèle. L’article décrit une recherche sur grille avec cinq plis. Les versions des données, les variables et certaines implémentations peuvent également différer. D7 exclut des champs postérieurs au diagnostic, D15 regroupe les observations d’une même lésion et D10 contient 951 lignes contre 952 dans l’article.

La comparaison principale oppose le modèle choisi en validation au maximum publié. Sur D3, notre modèle choisi obtient 72,41 % contre 100 % pour le maximum publié. Le meilleur score de test observé dans notre campagne atteint 84,24 %, valeur descriptive. Sur D14, le test compte 18 lignes et le modèle choisi obtient 77,78 % contre 100 %. Sur D15, le modèle choisi et le meilleur score de test du projet atteignent 71,11 %, contre 100 % pour le maximum publié.

Ces différences de protocole sont des explications plausibles. Leur contribution individuelle n’a pas été mesurée par une expérience contrôlée. Le rapport détaille les comparaisons et les limites.

## Limites

- D5 prédit le champ de partition BUPA. L’UCI précise que ce champ ne représente pas un diagnostic hépatique.
- D7 exclut plusieurs variables postérieures au diagnostic. D15 utilise les métadonnées HAM10000 et sépare les lésions. La disponibilité des variables au moment de la prédiction doit être vérifiée.
- D10 contient 951 lignes dans le fichier utilisé. Des sources proches peuvent se recouper entre jeux.
- Sans identifiants patients, le regroupement des doublons ne garantit pas l’indépendance des patients.
- Une seule séparation et deux réglages par modèle limitent les conclusions. Une validation externe est nécessaire avant toute utilisation clinique.

## Reproductibilité

La graine, les réglages et les chemins de campagne sont enregistrés dans `outputs/run_config.json`. Chaque dossier `outputs/D*/` contient les résultats, les validations, les prédictions de test, la matrice de confusion et le modèle sélectionné. Les fichiers `joblib` doivent provenir d’une source de confiance. Les versions du fichier de verrouillage décrivent l’environnement actuel et ne garantissent pas une reproduction bit à bit des résultats antérieurs.

Référence principale [Mahajan et al. (2024)](https://doi.org/10.1007/s12553-024-00835-w). Les références complémentaires figurent dans le rapport.
