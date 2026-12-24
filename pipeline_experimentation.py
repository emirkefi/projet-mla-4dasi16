"""Entraînement, évaluation et tableau de bord des 16 jeux de données."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix)
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits

from article_reference import load_reference, VARIANTS
from clean_data import ModelCleaner, grouped_splits, export_cleaned
from dataset_catalog import DATA, DATASETS, load_dataset, ROOT
from models import MODEL_NAMES, make_model, fit_with_groups, aligned

METRICS = ['accuracy','precision','recall','f1','roc_auc','auprc']


def measure(y,pred,proba,classes,positive):
    """Calcule les mesures binaires sur la classe positive et les mesures multiclasse pondérées."""
    if len(classes)==2:
        pos = positive if positive is not None else 1
        truth,guess = (y==pos).astype(int),(pred==pos).astype(int)
        precision = precision_score(truth,guess,zero_division=0)
        recall = recall_score(truth,guess,zero_division=0)
        f1 = f1_score(truth,guess,zero_division=0)
    else:
        precision = precision_score(y,pred,average='weighted',zero_division=0)
        recall = recall_score(y,pred,average='weighted',zero_division=0)
        f1 = f1_score(y,pred,average='weighted',zero_division=0)
    try:
        if len(classes)==2:
            auc = roc_auc_score(truth,proba[:,pos])
            ap = average_precision_score(truth,proba[:,pos])
        else:
            auc = roc_auc_score(y,proba,multi_class='ovr',average='macro',labels=np.arange(len(classes)))
            ap = average_precision_score(np.eye(len(classes))[y],proba,average='macro')
    except ValueError:
        auc = ap = np.nan
    return dict(accuracy=float(accuracy_score(y,pred)),precision=float(precision),
                recall=float(recall),f1=float(f1),roc_auc=float(auc),auprc=float(ap))


def train_dataset(spec,args,reference):
    """Prépare un jeu, sélectionne les réglages et mesure les modèles sur le test."""
    X,labels,groups,group_type = load_dataset(spec)
    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)
    positive = None
    if spec.positive is not None:
        found = np.flatnonzero(encoder.classes_==spec.positive)
        if len(found)!=1: raise ValueError('Classe positive configurée introuvable')
        positive = int(found[0])
    train,test = grouped_splits(y,groups,5,args.seed)[0]
    yt,gt = y[train],groups[train]
    folds = grouped_splits(yt,gt,args.folds,args.seed+1)
    folder = args.output/spec.id
    folder.mkdir(parents=True,exist_ok=True)

    # Étape 1. Compare les réglages KNN sur les plis d’entraînement.
    # Les plis préparés sont réutilisés par chaque classifieur.
    cleaning_scores, prepared = [], {}
    for k in args.neighbors:
        blocks, scores = [], []
        for fit,val in folds:
            cleaner = ModelCleaner(k,args.rf_trees,args.seed).fit(X.iloc[train[fit]])
            a,b = cleaner.transform(X.iloc[train[fit]]),cleaner.transform(X.iloc[train[val]])
            blocks.append((a,b,yt[fit],yt[val],gt[fit]))
            proxy = RandomForestClassifier(n_estimators=60,n_jobs=1,random_state=args.seed)
            proxy.fit(a,yt[fit])
            scores.append(accuracy_score(yt[val],proxy.predict(b)))
        prepared[k] = blocks
        cleaning_scores.append(dict(neighbors=k,cv_accuracy=float(np.mean(scores))))
    k = max(cleaning_scores,key=lambda r:r['cv_accuracy'])['neighbors']
    pd.DataFrame(cleaning_scores).to_csv(folder/'cleaner_validation.csv',index=False)

    # Étape 2. Sélectionne la capacité de chaque modèle en validation groupée.
    chosen, trials = {}, []
    for name in MODEL_NAMES:
        scores = []
        for variant in range(args.variants):
            fold_scores = []
            for a,b,ya,yb,ga in prepared[k]:
                fitted = fit_with_groups(make_model(name,variant,args.seed),a,ya,ga)
                fold_scores.append(accuracy_score(yb,fitted.predict(b)))
            score = float(np.mean(fold_scores))
            scores.append(score)
            trials.append(dict(model=name,variant=variant,cv_accuracy=score,cv_std=float(np.std(fold_scores))))
        best_variant = int(np.argmax(scores))
        chosen[name] = (best_variant,scores[best_variant])
    pd.DataFrame(trials).to_csv(folder/'model_validation.csv',index=False)

    # Étape 3. Ajuste le nettoyage sur tout l’entraînement. Le test
    # est transformé après la sélection des réglages.
    cleaner = ModelCleaner(k,args.rf_trees,args.seed).fit(X.iloc[train])
    a,b = cleaner.transform(X.iloc[train]),cleaner.transform(X.iloc[test])
    # Les exports utilisent exactement les indices et le nettoyage de la campagne.
    export_cleaned(spec,X,labels,train,test,cleaner,root=args.cleaned_output)
    selected_name = max(chosen,key=lambda name:chosen[name][1])
    rows, selected_model, selected_proba = [], None, None
    for name,(variant,cv_score) in chosen.items():
        start = time.perf_counter()
        model = fit_with_groups(make_model(name,variant,args.seed),a,yt,gt)
        seconds = time.perf_counter()-start
        proba = aligned(model,b,np.arange(len(encoder.classes_)))
        pred = proba.argmax(axis=1)
        metrics = measure(y[test],pred,proba,encoder.classes_,positive)
        rows.append(dict(dataset_id=spec.id,dataset=spec.name,model=name,variant=variant,
            neighbors=k,cv_accuracy=cv_score,selected_by_cv=name==selected_name,
            fit_seconds=seconds,train_rows=len(train),test_rows=len(test),grouping=group_type,**metrics))
        if name==selected_name:
            selected_model,selected_proba = model,proba

    # Étape 4. Enregistre le modèle choisi et ses prédictions de test.
    joblib.dump(dict(cleaner=cleaner,model=selected_model,label_encoder=encoder,
                     columns=X.columns.tolist(),model_name=selected_name),folder/'model.joblib')
    predictions = pd.DataFrame({'row_position':test,'actual':labels[test],
        'predicted':encoder.inverse_transform(selected_proba.argmax(axis=1))})
    for j,label in enumerate(encoder.classes_):
        predictions['probability_'+str(label)] = selected_proba[:,j]
    predictions.to_csv(folder/'test_predictions.csv',index=False)
    (folder/'evaluation.json').write_text(json.dumps({
        'dataset_id':spec.id,'selected_model':selected_name,'grouping':group_type,
        'classes':encoder.classes_.tolist(),'seed':args.seed,
        'confusion_matrix':confusion_matrix(y[test],selected_proba.argmax(axis=1),
                                           labels=np.arange(len(encoder.classes_))).tolist(),
        'target_note':'Le champ BUPA selector indique une partition et ne constitue pas un diagnostic.' if spec.id=='D5' else None
    },indent=2),encoding='utf-8')
    pd.DataFrame(rows).to_csv(folder/'results.csv',index=False)
    return rows


def compare(results,reference,output):
    """Compare les variantes portant le même nom aux valeurs publiées."""
    records = []
    for row in results.to_dict('records'):
        for metric in METRICS:
            key = (row['dataset_id'],row['model'],metric)
            records.append(dict(dataset_id=row['dataset_id'],model=row['model'],metric=metric,
                project=row[metric],article=reference[key],difference_pp=100*(row[metric]-reference[key])))
    pd.DataFrame(records).to_csv(output/'article_comparison.csv',index=False)


def train_worker(spec,args):
    # Chaque processus traite un jeu et limite les bibliothèques numériques
    # à un fil pour limiter la concurrence sur le processeur.
    with threadpool_limits(limits=1):
        return train_dataset(spec,args,None)


def executer_entrainement():
    p = argparse.ArgumentParser(description='Entraînement, évaluation et tableau de bord.')
    p.add_argument('--datasets',nargs='*')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--folds',type=int,default=3)
    p.add_argument('--variants',type=int,choices=[1,2],default=2)
    p.add_argument('--neighbors',type=int,nargs='+',default=[3,7])
    p.add_argument('--rf-trees',type=int,default=40)
    p.add_argument('--workers',type=int,default=1,help='Processus indépendants par jeu')
    p.add_argument('--output',type=Path,default=ROOT/'outputs')
    p.add_argument('--cleaned-output',type=Path,default=DATA/'cleaned',
                   help='Dossier des exports nettoyés')
    p.add_argument('--resume',action='store_true')
    args = p.parse_args()
    ids = {s.id for s in DATASETS}
    if args.datasets and set(args.datasets)-ids: p.error('Identifiant de jeu inconnu')
    if min(args.neighbors)<1 or args.rf_trees<1 or args.folds<2 or args.workers<1: p.error('Nombre de paramètres invalide')
    args.output.mkdir(parents=True,exist_ok=True)
    # Une reprise ne doit pas mélanger des campagnes aux réglages différents.
    config_file = args.output/'run_config.json'
    if args.resume and config_file.exists():
        previous = json.loads(config_file.read_text(encoding='utf-8'))
        for key in ('seed','folds','variants','neighbors','rf_trees'):
            if previous.get(key) != getattr(args,key):
                p.error(f'Reprise incompatible pour {key}. Utiliser un autre dossier de sortie.')
    reference = load_reference()
    rows,errors = [],[]
    pending = []
    for spec in DATASETS:
        if args.datasets and spec.id not in args.datasets: continue
        result_file = args.output/spec.id/'results.csv'
        if args.resume and result_file.exists():
            rows.extend(pd.read_csv(result_file).to_dict('records'))
        else:
            pending.append(spec)

    def save():
        if rows:
            df = pd.DataFrame(rows).sort_values('dataset_id',key=lambda s:s.str[1:].astype(int))
            df.to_csv(args.output/'results.csv',index=False)
            compare(df,reference,args.output)
        pd.DataFrame(errors,columns=['dataset','error']).to_csv(args.output/'errors.csv',index=False)

    if args.workers==1:
        for spec in pending:
            print('Entraînement',spec.id,spec.name,flush=True)
            try:
                rows.extend(train_worker(spec,args))
            except Exception as exc:
                errors.append(dict(dataset=spec.id,error=f'{type(exc).__name__}: {exc}'))
                print('Échec',spec.id,repr(exc),flush=True)
            save()
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(train_worker,spec,args):spec for spec in pending}
            for future in as_completed(futures):
                spec = futures[future]
                try:
                    rows.extend(future.result())
                    print('Terminé',spec.id,flush=True)
                except Exception as exc:
                    errors.append(dict(dataset=spec.id,error=f'{type(exc).__name__}: {exc}'))
                    print('Échec',spec.id,repr(exc),flush=True)
                save()
    save()
    (args.output/'run_config.json').write_text(json.dumps(vars(args),default=str,indent=2),encoding='utf-8')
    return (1 if errors else 0), args.output



"""Construit le tableau de bord hors ligne à partir des résultats."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs
from scipy.stats import friedmanchisquare, rankdata, studentized_range

from article_reference import load_reference
from dataset_catalog import DATASETS, ROOT

OUTPUT = ROOT/'outputs'
DEST = ROOT/'dashboard'


def make_figures(results):
    """Crée les figures à partir des prédictions et mesures enregistrées."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, auc
    folder = DEST/'figures'
    folder.mkdir(parents=True,exist_ok=True)
    ids = sorted(results.dataset_id.unique(),key=lambda s:int(s[1:]))
    methods = list(dict.fromkeys(results.model))
    figures = []
    def save(fig,name,title):
        fig.tight_layout()
        fig.savefig(folder/name,dpi=150,bbox_inches='tight')
        plt.close(fig)
        figures.append(dict(file='figures/'+name,title=title))
    for metric in ['accuracy','f1','roc_auc']:
        matrix = results.pivot(index='dataset_id',columns='model',values=metric).reindex(index=ids,columns=methods)
        fig,ax = plt.subplots(figsize=(14,8))
        im = ax.imshow(matrix,aspect='auto',vmin=0,vmax=1,cmap='viridis')
        ax.set_xticks(range(len(methods)),methods,rotation=55,ha='right')
        ax.set_yticks(range(len(ids)),ids)
        nom = {'accuracy':'Exactitude','f1':'F1','roc_auc':'ROC-AUC'}[metric]
        ax.set_title(nom+' par jeu et modèle')
        fig.colorbar(im,ax=ax)
        save(fig,metric+'_heatmap.png',nom+' · carte thermique')
    fig,axes = plt.subplots(4,4,figsize=(15,13))
    for ax,d in zip(axes.flat,ids):
        ev = json.loads((OUTPUT/d/'evaluation.json').read_text(encoding='utf-8'))
        ax.imshow(ev['confusion_matrix'],cmap='Blues')
        ax.set_title(d+' · '+ev['selected_model'],fontsize=9)
        ax.set_xlabel('Prédit'); ax.set_ylabel('Réel')
    for ax in list(axes.flat)[len(ids):]: ax.axis('off')
    save(fig,'confusion_matrices.png','Matrices de confusion · modèles sélectionnés en validation')
    fig,axes = plt.subplots(4,4,figsize=(15,13))
    specs = {s.id:s for s in DATASETS}
    for ax,d in zip(axes.flat,ids):
        ev = json.loads((OUTPUT/d/'evaluation.json').read_text(encoding='utf-8'))
        pred = pd.read_csv(OUTPUT/d/'test_predictions.csv',dtype=str)
        classes = ev['classes']
        curves = []
        for label in classes:
            truth = (pred.actual==label).astype(int)
            if truth.nunique()<2: continue
            col = 'probability_'+label
            fpr,tpr,_ = roc_curve(truth,pred[col].astype(float))
            curves.append((fpr,tpr))
        if curves:
            grid = np.linspace(0,1,200)
            mean = np.mean([np.interp(grid,x,y) for x,y in curves],axis=0)
            ax.plot(grid,mean,label=f'OvR AUC {auc(grid,mean):.3f}')
            ax.legend(fontsize=7)
        ax.plot([0,1],[0,1],'--',color='gray',linewidth=1)
        ax.set_title(d,fontsize=10); ax.set_xlabel('Taux de faux positifs'); ax.set_ylabel('Taux de vrais positifs')
    for ax in list(axes.flat)[len(ids):]: ax.axis('off')
    save(fig,'roc_curves.png','ROC macro un contre tous · modèles sélectionnés en validation')
    return figures


def construire_tableau_de_bord():
    DEST.mkdir(parents=True,exist_ok=True)
    results = pd.read_csv(OUTPUT/'results.csv')
    if results.empty: raise ValueError('No completed results')
    ids = sorted(results.dataset_id.unique(),key=lambda s:int(s[1:]))
    methods = list(dict.fromkeys(results.model))
    reference = load_reference()
    stats = {}
    for metric in ['accuracy','f1','roc_auc']:
        matrix = results.pivot(index='dataset_id',columns='model',values=metric).reindex(
            index=ids,columns=methods).dropna()
        if len(matrix)<3 or len(methods)<3: continue
        n,k = matrix.shape
        ranks = np.mean([rankdata(-row) for row in matrix.to_numpy()],axis=0)
        test = friedmanchisquare(*matrix.to_numpy().T)
        cd = studentized_range.ppf(.95,k,np.inf)/np.sqrt(2)*np.sqrt(k*(k+1)/(6*n))
        stats[metric] = dict(n=n,k=k,chi2=float(test.statistic),p=float(test.pvalue),
                             cd=float(cd),ranks=dict(zip(methods,ranks.tolist())))
    refs = [dict(dataset_id=d,model=m,metric=t,article=v)
            for (d,m,t),v in reference.items() if d in ids]
    payload = dict(results=results.replace([np.inf,-np.inf],np.nan).astype(object)
                   .where(pd.notna(results),None).to_dict('records'),
                   reference=refs,stats=stats,metrics=METRICS,ids=ids,methods=methods,
                   figures=make_figures(results))
    (DEST/'plotly.min.js').write_text(get_plotlyjs(),encoding='utf-8')
    template = (ROOT/'dashboard_template.html').read_text(encoding='utf-8')
    (DEST/'index.html').write_text(template.replace('__PAYLOAD__',
        json.dumps(payload,allow_nan=False).replace('<','\\u003c')),encoding='utf-8')
    print('Tableau de bord :',DEST/'index.html')



def produire_resume(output):
    """Résume les modèles sélectionnés sur les seules données d’entraînement."""
    r = pd.read_csv(output/'results.csv')
    ref = load_reference()
    selected = r[r.selected_by_cv].sort_values('dataset_id',key=lambda s:s.str[1:].astype(int))
    lines = ['# Synthèse des expériences', '',
        f"{r.dataset_id.nunique()} jeux, {r.model.nunique()} modèles, {len(r)} évaluations.",
        f"Exactitude moyenne des modèles sélectionnés en validation : **{selected.accuracy.mean():.2%}**.", '',
        '| Jeu | Modèle sélectionné en validation | Exactitude test | Meilleur résultat article | Écart (points) |',
        '|---|---|---:|---:|---:|']
    for row in selected.itertuples():
        paper = max(v for (d,m,k),v in ref.items() if d==row.dataset_id and k=='accuracy')
        lines.append(f'| {row.dataset_id} {row.dataset} | {row.model} | {row.accuracy:.2%} | {paper:.0%} | {100*(row.accuracy-paper):+.2f} |')
    lines += ['', '## Limites', '', 'Les valeurs publiées sont arrondies. Le protocole et les variables peuvent différer. '
        'Le maximum de l’article est comparé au modèle choisi en validation.', '',
        'D5 prédit un indicateur de partition BUPA et ne constitue pas un diagnostic. '
        'D15 utilise les métadonnées HAM10000 avec séparation par lésion.']
    (output/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    """Entraîne, produit la synthèse et actualise le tableau de bord."""
    global OUTPUT, DEST
    status, OUTPUT = executer_entrainement()
    if status:
        return status
    DEST = ROOT/'dashboard' if OUTPUT.resolve()==(ROOT/'outputs').resolve() else OUTPUT/'dashboard'
    produire_resume(OUTPUT)
    construire_tableau_de_bord()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
