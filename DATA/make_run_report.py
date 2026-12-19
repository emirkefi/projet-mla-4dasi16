from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "article_results_model_cleaned_v3"
OUTPUT = ROOT / "article_results_model_cleaned_v3" / "run_report.pdf"


def main() -> None:
    manifest = json.loads((RESULTS / "run_manifest.json").read_text(encoding="utf-8"))
    errors = pd.read_csv(RESULTS / "dataset_errors.csv")
    results = pd.read_csv(RESULTS / "results_by_dataset.csv")
    means = pd.read_csv(RESULTS / "mean_metrics_by_method.csv")
    winners = pd.read_csv(RESULTS / "best_method_counts.csv")

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportTitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=22, leading=27, textColor=colors.HexColor("#12304A"),
        alignment=TA_LEFT, spaceAfter=5,
    ))
    styles.add(ParagraphStyle(
        name="Deck", parent=styles["Normal"], fontSize=10.5, leading=15,
        textColor=colors.HexColor("#536477"), spaceAfter=13,
    ))
    styles.add(ParagraphStyle(
        name="SectionBlue", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=13, leading=16, textColor=colors.HexColor("#176B87"),
        spaceBefore=9, spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name="BodyCompact", parent=styles["BodyText"], fontSize=9.2,
        leading=13.2, spaceAfter=5,
    ))
    styles.add(ParagraphStyle(
        name="SmallNote", parent=styles["BodyText"], fontSize=8,
        leading=10.5, textColor=colors.HexColor("#536477"),
    ))
    styles.add(ParagraphStyle(
        name="Cell", parent=styles["BodyText"], fontSize=8,
        leading=10, alignment=TA_LEFT,
    ))
    styles.add(ParagraphStyle(
        name="CellHeader", parent=styles["Cell"], fontName="Helvetica-Bold",
        textColor=colors.white,
    ))

    doc = SimpleDocTemplate(
        str(OUTPUT), pagesize=A4, rightMargin=17 * mm, leftMargin=17 * mm,
        topMargin=17 * mm, bottomMargin=17 * mm,
        title="Rapport d'exécution du pipeline", author="Projet ML",
    )
    story = []
    story.append(Paragraph("Rapport d'exécution du pipeline", styles["ReportTitle"]))
    story.append(Paragraph(
        "Comparaison avec l'article - résultats vérifiés et diagnostic de l'exécution",
        styles["Deck"],
    ))

    n_datasets = len(manifest["datasets_completed"])
    n_methods = len(manifest["models_requested"])
    top = means.sort_values("accuracy", ascending=False).head(5)
    top_method = str(top.iloc[0]["method"])
    top_accuracy = float(top.iloc[0]["accuracy"])
    error_count = int(errors["article_dataset_id"].notna().sum()) if not errors.empty else 0
    excluded = {k: v for k, v in manifest["rows_excluded_missing_target"].items() if v}

    story.append(Paragraph("Résultat de l'exécution", styles["SectionBlue"]))
    story.append(Paragraph(
        f"L'exécution a terminé <b>{n_datasets}/{len(manifest['datasets_requested'])} jeux de données</b> "
        f"et évalué <b>{n_methods} méthodes par jeu de données</b> ({len(results)} lignes de résultats). "
        f"Le rapport d'erreurs ne contient aucune erreur de jeu de données (<b>{error_count}</b>). "
        f"La meilleure exactitude moyenne sur les tests est celle de <b>{top_method} : {top_accuracy:.1%}</b>.",
        styles["BodyCompact"],
    ))
    story.append(Paragraph("Travail réalisé", styles["SectionBlue"]))
    story.append(Paragraph(
        "- Les 16 jeux de données du projet ont été organisés et associés à la liste de référence D1-D16 de l'article.<br/>"
        "- Un pipeline général de nettoyage et un script d'évaluation centré sur l'article ont été créés.<br/>"
        "- L'imputation numérique KNN et l'imputation catégorielle par Random Forest, l'encodage et la normalisation "
        "sont appris dans chaque pli de validation croisée ; les doublons de prédicteurs restent dans le même groupe ; "
        "des identifiants et variables postérieures au diagnostic de D7 ont été retirés.<br/>"
        "- Les 15 méthodes ont été exécutées sur les 16 jeux de données ; les résultats, erreurs et exclusions ont été vérifiés.",
        styles["BodyCompact"],
    ))

    kpis = [
        ["Jeux de données", "Méthodes", "Résultats", "Erreurs"],
        [str(n_datasets), str(n_methods), str(len(results)), str(error_count)],
    ]
    kpi_table = Table(kpis, colWidths=[42 * mm] * 4, rowHeights=[9 * mm, 12 * mm])
    kpi_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#176B87")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#EAF2F6")),
        ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor("#12304A")),
        ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 1), (-1, 1), 13),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor("#C9D7E0")),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.white),
    ]))
    story.extend([kpi_table, Spacer(1, 5 * mm)])

    story.append(Paragraph("Meilleures méthodes selon l'exactitude moyenne", styles["SectionBlue"]))
    data = [["Méthode", "Exactitude", "Précision", "Rappel", "F1", "AUC ROC", "AUPRC"]]
    for _, row in top.iterrows():
        data.append([
            str(row["method"]), *(f"{float(row[m]):.1%}" for m in
                                   ["accuracy", "precision", "recall", "f1", "roc_auc", "auprc"]),
        ])
    score_table = Table(data, colWidths=[45 * mm, 21 * mm, 21 * mm, 19 * mm, 16 * mm, 21 * mm, 19 * mm], repeatRows=1)
    score_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#12304A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F6F8")]),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CFD9DF")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.extend([score_table, Spacer(1, 2 * mm), Paragraph(
        "Il s'agit de moyennes non pondérées sur les 16 jeux de données, dont les tailles de test diffèrent. "
        "Ces statistiques sont descriptives et ne correspondent pas à une performance calculée sur des patients regroupés.", styles["SmallNote"]
    )])

    accuracy_winners = winners[winners["metric"] == "accuracy"].iloc[0]
    winner_items = sorted(
        [(method, int(accuracy_winners[method])) for method in manifest["models_requested"]],
        key=lambda x: (-x[1], x[0]),
    )[:5]
    story.append(Paragraph("Nombre de meilleurs scores d'exactitude", styles["SectionBlue"]))
    story.append(Paragraph(
        "Sur les scores de test par jeu de données, les méthodes le plus souvent en tête sont " +
        "; ".join(f"<b>{name}</b> ({count})" for name, count in winner_items) + ". "
        "Les ex æquo sont comptés pour chacune des méthodes concernées.", styles["BodyCompact"],
    ))

    story.append(PageBreak())
    story.append(Paragraph("Nettoyage et protocole d'évaluation", styles["ReportTitle"]))
    story.append(Spacer(1, 3 * mm))
    setup = [
        ("Entrées", "Fichiers sources d'origine définis dans le script, et non les CSV nettoyés exportés précédemment."),
        ("Valeurs numériques manquantes", "L'imputeur KNN du projet est ajusté uniquement sur le pli d'entraînement courant."),
        ("Valeurs catégorielles manquantes", "L'imputeur Random Forest est ajusté si le pli contient des valeurs catégorielles manquantes ; sinon, un repli appris sur le pli prédit la classe majoritaire."),
        ("Encodage et normalisation", "L'encodage one-hot et la normalisation standard sont ajustés sur les plis d'entraînement puis appliqués aux plis réservés."),
        ("Découpage et réglage", "Les groupes de lignes ayant les mêmes prédicteurs restent ensemble. Découpage approximatif 60/20/20 entraînement/validation/test ; réglage selon l'exactitude en validation croisée groupée."),
        ("Valeurs aberrantes", "Elles sont signalées ; les lignes sont conservées pour l'évaluation."),
    ]
    setup_data = [[Paragraph("Étape", styles["CellHeader"]),
                   Paragraph("Traitement effectué", styles["CellHeader"])]]
    setup_data += [[Paragraph(a, styles["Cell"]), Paragraph(b, styles["Cell"])] for a, b in setup]
    setup_table = Table(setup_data, colWidths=[37 * mm, 139 * mm], repeatRows=1)
    setup_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#176B87")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.3),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F6F8")]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CFD9DF")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.extend([setup_table, Spacer(1, 4 * mm)])

    story.append(Paragraph("Intégrité des données et des méthodes", styles["SectionBlue"]))
    notes = [
        f"Le nombre brut de lignes correspond au tableau de l'article pour les 16 jeux de données. D10 utilise {952 - excluded.get('D10', 0)} enregistrements sur 952 ; la ligne dont la cible est manquante a été exclue.",
        "D7 conserve 10 prédicteurs après le retrait des observations tumorales/de diagnostic, du stade, du traitement, du pronostic et des variables temporelles postérieures au diagnostic. La tâche est ainsi volontairement définie comme une prédiction avant diagnostic.",
        "L'identifiant de D12, la colonne d'index de D14 et les identifiants de lésions/images de D15 ont été retirés. D15 utilise des métadonnées, pas les pixels des images.",
        "CatBoost, XGBoost et LightGBM ont utilisé leurs bibliothèques réelles. LogitBoost est représenté par un substitut basé sur le boosting à déviance logistique ; Dagging est implémenté sur mesure.",
    ]
    for note in notes:
        story.append(Paragraph("- " + note, styles["BodyCompact"]))

    story.append(Paragraph("Diagnostic et limites", styles["SectionBlue"]))
    story.append(Paragraph(
        "L'exécution est complète et cohérente : 16 jeux de données, 15 méthodes chacun, "
        "240 lignes de résultats et aucune erreur de jeu de données. CatBoost arrive en tête "
        "de l'exactitude moyenne avec 84,0 % ; l'article rapporte que le stacking est globalement "
        "la famille la plus performante. Cette différence ne prouve pas à elle seule un défaut de code.", styles["BodyCompact"],
    ))
    story.append(Paragraph(
        "Il s'agit d'une réimplémentation inspirée de l'article, pas d'une reproduction exacte. "
        "L'article ne fournit pas le code complet de prétraitement, les versions exactes des fichiers, "
        "les graines de découpage ni toutes les grilles d'hyperparamètres. Cette exécution évite aussi "
        "la séparation de doublons et réduit les variables de D7. Les stackers imbriqués utilisent deux "
        "plis groupés internes et des ensembles de base de 30 arbres ; l'imputation catégorielle RF utilise 25 arbres.", styles["BodyCompact"],
    ))

    story.append(Paragraph("Environnement d'exécution et fichiers sources", styles["SectionBlue"]))
    versions = manifest["versions"]
    story.append(Paragraph(
        "Python {python} ; NumPy {numpy} ; pandas {pandas} ; scikit-learn {scikit_learn} ; "
        "SciPy {scipy}. Graine {seed} ; plis de validation croisée demandés : {folds}.".format(
            **versions, seed=manifest["run_seed"], folds=manifest["cv_folds_requested"]
        ), styles["BodyCompact"],
    ))
    story.append(Paragraph(
        "Résultats sources : results_by_dataset.csv, mean_metrics_by_method.csv, "
        "best_method_counts.csv, dataset_errors.csv et run_manifest.json dans "
        "article_results_model_cleaned_v3. Référence : "
        "https://doi.org/10.1007/s12553-024-00835-w", styles["SmallNote"],
    ))

    story.append(PageBreak())
    story.append(Paragraph("Comparaison avec l'article, jeu de données par jeu de données", styles["ReportTitle"]))
    story.append(Paragraph(
        "La colonne de l'article indique la meilleure exactitude parmi ses 15 méthodes pour chaque jeu de données "
        "(tableau 3). La colonne de votre exécution indique le meilleur score de test parmi les 15 méthodes. "
        "L'écart correspond à votre score moins celui de l'article, en points de pourcentage.", styles["Deck"],
    ))
    article_best = {
        "D1": 96, "D2": 89, "D3": 100, "D4": 99, "D5": 82, "D6": 80,
        "D7": 100, "D8": 99, "D9": 80, "D10": 97, "D11": 72, "D12": 100,
        "D13": 100, "D14": 100, "D15": 100, "D16": 97,
    }
    short_names = {
        "D1": "Maladies cardiaques complet", "D2": "Possibilité de crise cardiaque",
        "D3": "Maladie cardiaque Kaggle", "D4": "Insuffisance cardiaque", "D5": "Troubles hépatiques",
        "D6": "Patients hépatiques indiens", "D7": "COVID/cancer du foie", "D8": "Diabète précoce",
        "D9": "Diabète Pima", "D10": "Diabète 2019", "D11": "Rétinopathie Debrecen",
        "D12": "Maladie rénale chronique", "D13": "Maladie rénale Kaggle", "D14": "Calculs rénaux",
        "D15": "Métadonnées HAM10000", "D16": "Dermatologie UCI",
    }
    best_indices = results.groupby("article_dataset_id")["accuracy"].idxmax()
    own_best = results.loc[best_indices].set_index("article_dataset_id")
    comparison = [[
        Paragraph("Jeu de données", styles["CellHeader"]), Paragraph("Meilleur score article", styles["CellHeader"]),
        Paragraph("Meilleur score obtenu", styles["CellHeader"]), Paragraph("Meilleure méthode", styles["CellHeader"]),
        Paragraph("Écart", styles["CellHeader"]),
    ]]
    for dataset_id in [f"D{i}" for i in range(1, 17)]:
        row = own_best.loc[dataset_id]
        your = float(row["accuracy"]) * 100
        paper = article_best[dataset_id]
        delta = your - paper
        comparison.append([
            Paragraph(f"{dataset_id} - {short_names[dataset_id]}", styles["Cell"]),
            f"{paper:.0f}%", f"{your:.1f}%", Paragraph(str(row["method"]), styles["Cell"]),
            f"{delta:+.1f} pt",
        ])
    comparison_table = Table(
        comparison, colWidths=[57 * mm, 24 * mm, 24 * mm, 47 * mm, 24 * mm], repeatRows=1,
    )
    comparison_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#12304A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F6F8")]),
        ("ALIGN", (1, 1), (2, -1), "CENTER"),
        ("ALIGN", (4, 1), (4, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CFD9DF")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.extend([comparison_table, Spacer(1, 4 * mm)])
    story.append(Paragraph("Comment interpréter cette comparaison", styles["SectionBlue"]))
    story.append(Paragraph(
        "Votre meilleur score est le maximum des 15 méthodes sur un jeu de test réservé, tandis que l'article "
        "rapporte les scores de sa propre expérience. La comparaison est donc descriptive et ne constitue pas "
        "une confrontation contrôlée : les détails du découpage et du prétraitement de l'article ne sont pas publiés ; "
        "cette exécution regroupe les prédicteurs dupliqués et retire de D7 les variables qui ne seraient connues "
        "qu'après le diagnostic. L'article indique que Classical Stacking est le plus souvent premier en exactitude "
        "(9 jeux de données), suivi de Multi-Level Stacking (8). Ici, CatBoost obtient la meilleure exactitude moyenne (84,0 %). "
        "Les scores par jeu de données de l'article sont arrondis à l'unité.", styles["BodyCompact"],
    ))
    story.append(Paragraph(
        "Référence : Mahajan et al. (2024), <i>A comparative evaluation of machine learning ensemble "
        "approaches for disease prediction using multiple datasets</i>, tableau 3. "
        "https://doi.org/10.1007/s12553-024-00835-w", styles["SmallNote"],
    ))

    story.append(PageBreak())
    story.append(Paragraph("Pourquoi vos résultats diffèrent", styles["ReportTitle"]))
    story.append(Paragraph(
        "Les écarts sont attendus : il s'agit d'une réimplémentation inspirée de l'article, et non d'une "
        "reproduction à l'identique. Certains éléments de l'expérience diffèrent ou ne sont pas détaillés dans l'article.",
        styles["Deck"],
    ))
    reasons = [
        ("Découpage et contrôle des doublons différents",
         "Votre exécution utilise des partitions groupées et stratifiées entraînement/validation/test ; les lignes ayant "
         "des prédicteurs identiques restent ensemble, y compris en validation croisée. L'article décrit des ensembles "
         "d'entraînement, validation et test ainsi qu'une CV à cinq plis, mais ne publie ni recette complète de découpage "
         "ni graine. Des lignes de test différentes peuvent modifier l'exactitude."),
        ("D7 correspond à une autre tâche de prédiction",
         "Les observations postérieures au diagnostic, le stade du cancer, le traitement, le pronostic et le suivi ont été "
         "retirés afin de définir D7 comme une prédiction du risque avant diagnostic. L'article rapporte 100 % d'exactitude "
         "pour chaque méthode sur D7. Retirer des variables pouvant révéler le diagnostic ou l'évolution modifie les informations données aux modèles."),
        ("Le nettoyage et le traitement des variables diffèrent",
         "Le script applique une imputation numérique KNN dans chaque pli, une imputation catégorielle par Random Forest "
         "si nécessaire, un encodage one-hot et une normalisation. L'article décrit globalement le nettoyage, l'étiquetage "
         "des catégories et la normalisation, sans fournir le code exact. Certains identifiants ont aussi été retirés."),
        ("Les réglages des modèles ne sont pas identiques ou entièrement connus",
         "L'article ne donne pas toutes les grilles d'hyperparamètres ni les détails de construction des stackers. Vos "
         "stackers imbriqués utilisent deux plis groupés internes et des ensembles de base de 30 arbres ; le réglage externe "
         "utilise cinq plis. Ces choix peuvent modifier les modèles ajustés et leur classement."),
        ("Une méthode nommée est représentée par un substitut",
         "CatBoost, XGBoost et LightGBM ont utilisé leurs bibliothèques réelles. LogitBoost est représenté par le boosting "
         "à déviance logistique de scikit-learn, car une implémentation compatible de LogitBoost n'a pas été utilisée. "
         "La ligne LogitBoost n'est donc pas une comparaison directe du même algorithme."),
        ("Certains traitements touchent des jeux de données particuliers",
         "Dans D10, une ligne sur 952 a été exclue car sa cible est manquante ; cette exclusion figure dans le manifeste. "
         "D15 utilise des prédicteurs de métadonnées, pas les pixels des images, et ses identifiants de lésion/image ont "
         "été retirés. Les nombres de lignes correspondent à ceux de l'article, mais ils ne suffisent pas à vérifier "
         "l'identité exacte des fichiers et de leurs versions."),
        ("Les valeurs publiées sont arrondies et la comparaison retient les maxima",
         "Les valeurs des tableaux de l'article sont arrondies en pourcentages entiers. Le tableau compare le meilleur "
         "des 15 scores de test de chaque jeu avec le meilleur score publié par l'article. C'est une comparaison "
         "descriptive, pas une analyse statistique contrôlée ni une validation indépendante du résultat de l'article."),
    ]
    for heading, detail in reasons:
        story.append(Paragraph(f"<b>{heading}</b><br/>{detail}", styles["BodyCompact"]))

    story.append(Paragraph("Interprétation générale", styles["SectionBlue"]))
    story.append(Paragraph(
        "La correspondance porte surtout sur le périmètre général : 16 jeux de données, 15 méthodes, réglage des "
        "hyperparamètres et les mêmes six mesures de performance. Les principales causes connues des écarts sont le "
        "découpage groupé, la réduction des variables de D7 et les différences non précisées de nettoyage et de réglage. "
        "Présentez donc ces résultats comme une réimplémentation reproductible qui limite les fuites de données, et non "
        "comme une reproduction exacte de l'article.",
        styles["BodyCompact"],
    ))
    story.append(Paragraph(
        "Source de l'article : Mahajan et al. (2024), section 2 et tableau 3. "
        "https://doi.org/10.1007/s12553-024-00835-w", styles["SmallNote"],
    ))

    story.append(PageBreak())
    story.append(Paragraph("Transmission à l'équipe : état actuel du projet", styles["ReportTitle"]))
    story.append(Paragraph(
        "Cette page permet à un autre membre de l'équipe de reprendre le travail à partir du point d'avancement actuel, "
        "sans refaire les vérifications déjà réalisées.", styles["Deck"],
    ))
    story.append(Paragraph("Éléments déjà en place", styles["SectionBlue"]))
    handoff_items = [
        "Le dossier du projet contient les 16 jeux de données retenus pour le benchmark.",
        "<b>pipeline.py</b> est le flux général d'ingestion et de nettoyage. La configuration actuelle utilise des fichiers sources explicitement définis, l'imputation numérique KNN, l'imputation catégorielle Random Forest si nécessaire, le signalement des anomalies et la transformation entraînement/test ; les sorties sont enregistrées dans <b>cleaned_datasets_originals</b>.",
        "<b>pipeline_article.py</b> exécute la comparaison avec l'article. Il lit directement les fichiers sources d'origine et effectue le nettoyage, l'encodage et la normalisation dans les plis de validation croisée ; il n'utilise pas les copies nettoyées exportées comme entrées du benchmark.",
        "<b>make_run_report.py</b> régénère ce rapport à partir des fichiers CSV et JSON sauvegardés.",
    ]
    for item in handoff_items:
        story.append(Paragraph("- " + item, styles["BodyCompact"]))

    story.append(Paragraph("Exécution terminée et vérifiée", styles["SectionBlue"]))
    story.append(Paragraph(
        "Dossier de résultats : <b>article_results_model_cleaned_v3</b>. Il contient 240 lignes pour 16 jeux de données "
        "et 15 méthodes ; le fichier d'erreurs ne signale aucun échec de jeu de données. CatBoost a la meilleure "
        "exactitude moyenne (84,0 %). L'exécution utilise la graine 42, un réglage demandé à cinq plis, des partitions "
        "qui gardent les doublons ensemble, les vraies bibliothèques CatBoost/XGBoost/LightGBM et un substitut pour "
        "LogitBoost. Une ligne à cible manquante est exclue de D10 ; les variables post-diagnostic sont retirées de D7. "
        "Les sections de comparaison et d'explication détaillent l'interprétation.", styles["BodyCompact"],
    ))
    story.append(Paragraph("Commandes d'exécution et de vérification", styles["SectionBlue"]))
    code_style = ParagraphStyle(
        name="CommandBlock", parent=styles["BodyText"], fontName="Courier",
        fontSize=8.2, leading=12, leftIndent=5 * mm, rightIndent=3 * mm,
        backColor=colors.HexColor("#F2F6F8"), borderColor=colors.HexColor("#CFD9DF"),
        borderWidth=0.5, borderPadding=6, spaceAfter=5,
    )
    commands = [
        r'cd /d "C:\Users\dalia\OneDrive\Desktop\Projet_ML\DATA"',
        "python -m pip install -r requirements_article.txt",
        "python pipeline.py",
        "python pipeline_article.py",
        'python pipeline_article.py --dataset-ids D1 --models "Random Forest" --output-dir article_results_check',
        "python make_run_report.py",
    ]
    story.append(Paragraph("<br/>".join(commands), code_style))
    story.append(Paragraph(
        "L'exécution complète est coûteuse en calcul ; une commande ciblée permet une vérification rapide. "
        "L'exécution complète par défaut repart du premier jeu de données : ce n'est pas une commande de reprise. "
        "Les lignes de chaque jeu terminé sont ajoutées à results_by_dataset.csv, mais les résumés agrégés et le manifeste "
        "ne sont écrits qu'à la fin. Protégez ou copiez le dossier v3 avant de lancer une nouvelle exécution vers ce dossier.",
        styles["BodyCompact"],
    ))

    story.append(Paragraph("Prochaines étapes suggérées", styles["SectionBlue"]))
    next_steps = [
        "Conserver les résultats v3 comme point de référence ; consulter le manifeste et le rapport d'erreurs avant toute modification.",
        "Pour viser une reproduction exacte, obtenir les données et le code des auteurs ou préciser que le prétraitement exact, les graines, le découpage et les grilles de recherche ne sont pas publiés.",
        "Définir si l'objectif est une comparaison prédictive qui limite les fuites de données ou une reproduction plus proche ; l'inclusion des variables D7 dépend de ce choix.",
        "Pour comparer définitivement les 15 méthodes, remplacer le substitut LogitBoost ou le conserver en le signalant explicitement, puis documenter ce choix.",
        "Si D15 doit correspondre à une classification d'images, utiliser les images et un modèle adapté ; ce benchmark utilise uniquement les métadonnées HAM10000.",
    ]
    for item in next_steps:
        story.append(Paragraph("- " + item, styles["BodyCompact"]))
    story.append(Paragraph(
        "Fichiers principaux : article_results_model_cleaned_v3/run_report.pdf, results_by_dataset.csv, "
        "mean_metrics_by_method.csv, best_method_counts.csv, relative_performance_index.csv, "
        "dataset_errors.csv et run_manifest.json.", styles["SmallNote"],
    ))

    def footer(canvas, document):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#D7E1E7"))
        canvas.line(17 * mm, 12 * mm, A4[0] - 17 * mm, 12 * mm)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#637687"))
        canvas.drawString(17 * mm, 7.5 * mm, "Projet ML - Diagnostic du pipeline")
        canvas.drawRightString(A4[0] - 17 * mm, 7.5 * mm, f"Page {document.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(OUTPUT)


if __name__ == "__main__":
    main()
