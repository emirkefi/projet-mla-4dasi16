# Rapport LaTeX

Le fichier principal est `rapport.tex`. Les dossiers `figures/` et `tableaux/` sont nécessaires à la compilation.

## Overleaf

Importer l’archive `rapport_latex_sources.zip` comme nouveau projet, sélectionner **XeLaTeX** dans les paramètres et compiler `rapport.tex`.

## En local

Avec une distribution TeX incluant XeLaTeX et les polices Latin Modern

```powershell
xelatex rapport.tex
xelatex rapport.tex
```

Ou avec Tectonic

```powershell
tectonic rapport.tex
```

La compilation peut télécharger les composants LaTeX manquants. Les tableaux et figures sont déjà inclus. Pour les recalculer depuis la campagne du projet, exécuter `python .fabrication/generer_rapport_latex.py` depuis la racine du projet ML, puis recompiler. Ce script requiert les dépendances Python du projet.
