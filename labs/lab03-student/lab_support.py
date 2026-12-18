"""Готовая инфраструктура ЛР3: данные, рисунки и небольшие проверки.

Решения алгоритмов в этот файл не входят. Эксперименты получают функции
из ноутбука студента и вызывают именно их. Интернет при выполнении не нужен:
Digits входит в установленный scikit-learn, остальные данные синтетические.
"""
from pathlib import Path
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import logsumexp
from scipy.cluster.hierarchy import dendrogram, linkage as scipy_linkage, cut_tree as scipy_cut_tree
from sklearn.datasets import load_digits, make_moons, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import adjusted_rand_score, silhouette_score, accuracy_score
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans, DBSCAN
from threadpoolctl import threadpool_limits

VARIANTS = {
    1: {"cluster": "K", "covariance": "diag"},
    2: {"cluster": "K", "covariance": "spherical"},
    3: {"cluster": "D", "covariance": "diag"},
    4: {"cluster": "D", "covariance": "spherical"},
    5: {"cluster": "H", "covariance": "diag"},
    6: {"cluster": "H", "covariance": "spherical"},
}
COLORS = ['#20639b','#e07a3f','#3e8f71','#b54b73','#7864b2','#bd9a36','#37a0a5','#775c48','#6b8438','#bc609d','#5e677c','#9298a2']
plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 130, 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titleweight': 'semibold', 'axes.grid': False})


def variant_config(number):
    if number not in VARIANTS:
        raise ValueError('Номер варианта: целое число от 1 до 6.')
    return VARIANTS[number].copy()


def pairwise_squared(X, Y):
    """Предоставленный примитив: квадрат евклидова расстояния, форма n×m."""
    X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    diff = X[:, None, :] - Y[None, :, :]
    return np.einsum('nmd,nmd->nm', diff, diff)


def log_gaussian(X, means, variances):
    """Готовая log N(x;mean,diag(var)); var всегда K×d, >0."""
    diff = X[:, None, :] - means[None, :, :]
    return -0.5 * (X.shape[1] * np.log(2*np.pi)
                   + np.log(variances).sum(axis=1)[None, :]
                   + (diff**2 / variances[None, :, :]).sum(axis=2))


def digits_data():
    """60/20/20, фиксированные ID; масштаб 0…16 переводится в 0…1."""
    raw = load_digits()
    ids = np.arange(len(raw.target))
    train, rest = train_test_split(ids, train_size=0.6, random_state=42,
                                  stratify=raw.target)
    val, test = train_test_split(rest, test_size=0.5, random_state=43,
                                stratify=raw.target[rest])
    X, y = raw.data / 16.0, raw.target
    return {"X": X, "y": y, "train": train, "val": val, "test": test,
            "source": 'sklearn.datasets.load_digits; intensity /16'}


def fixed_representation():
    """Общая B/C-геометрия: готовый PCA(q=8), без меток и whitening.

    Этот PCA отделен от учебного A и не использует подобранный по меткам q.
    Тем самым ошибка A не блокирует B/C, а supervised tuning не переносится
    молча в unsupervised исследование. Обучение только на train.
    """
    data = digits_data()
    model = PCA(n_components=8, svd_solver='full').fit(data['X'][data['train']])
    data['Z'] = model.transform(data['X'])
    data['pca'] = model
    local = np.arange(len(data['train']))
    selected, _ = train_test_split(local, train_size=160, random_state=19,
                                  stratify=data['y'][data['train']])
    data['cluster_ids'] = data['train'][selected]
    return data


def print_table(rows, columns=None, title=None):
    """Короткая таблица работает и в Jupyter, и при запуске Python."""
    if title:
        print('\n' + title)
    if not rows:
        print('(пусто)'); return
    columns = columns or list(rows[0])
    def fmt(value):
        if value is None: return 'не определён'
        if isinstance(value, (float, np.floating)): return f'{value:.4f}'
        return str(value)
    matrix = [[fmt(row.get(c, '')) for c in columns] for row in rows]
    width = [max(len(str(c)), *(len(r[j]) for r in matrix)) for j,c in enumerate(columns)]
    print(' | '.join(str(c).ljust(w) for c,w in zip(columns,width)))
    print('-+-'.join('-'*w for w in width))
    for row in matrix: print(' | '.join(v.ljust(w) for v,w in zip(row,width)))


def cluster_metrics(X, labels, truth=None):
    """Силуэт только для непомеченных шумом, с явным покрытием.

    ARI_all treats noise as one label (diagnostic only); ARI_covered evaluates
    retained points and must always be read together with coverage.
    """
    labels = np.asarray(labels)
    mask = labels >= 0
    groups = np.unique(labels[mask])
    kept = int(mask.sum())
    sil = None
    if 2 <= len(groups) <= kept - 1:
        sil = float(silhouette_score(X[mask], labels[mask]))
    result = {'clusters': int(len(groups)), 'coverage': float(mask.mean()),
              'noise': int((~mask).sum()), 'silhouette': sil}
    if truth is not None:
        result['ARI_all'] = float(adjusted_rand_score(truth, labels))
        result['ARI_covered'] = (float(adjusted_rand_score(np.asarray(truth)[mask], labels[mask]))
                                 if kept >= 2 else None)
    return result


def scatter_groups(ax, X, labels, title, core=None):
    labels = np.asarray(labels)
    for value in sorted(np.unique(labels)):
        mask = labels == value
        color = '#c5c8cf' if value < 0 else COLORS[int(value) % len(COLORS)]
        ax.scatter(X[mask,0], X[mask,1], s=18, c=color, alpha=.8,
                   marker='x' if value < 0 else 'o', linewidths=.6)
    if core is not None:
        border = (labels >= 0) & ~core
        ax.scatter(X[border,0], X[border,1], s=48, facecolors='none',
                   edgecolors='#152439', linewidths=.8)
    ax.set_title(title); ax.set_xlabel('координата 1'); ax.set_ylabel('координата 2')


def plot_history(history, title, ylabel):
    fig, ax = plt.subplots(figsize=(6.4,3.4), layout='constrained')
    ax.plot(np.arange(len(history)), history, '.-', color=COLORS[0])
    ax.set(xlabel='завершённых обновлений', ylabel=ylabel, title=title)
    return fig


def initial_gmm(X, K, covariance, seed=0, floor=1e-4):
    """Инициализация дана: случайные строки и общий разброс, метки не нужны."""
    rng = np.random.default_rng(seed)
    means = X[rng.choice(len(X), K, replace=False)].copy()
    var = X.var(axis=0)
    if covariance == 'spherical': var[:] = var.mean()
    var = np.maximum(var, floor)
    return {'weights': np.full(K,1/K), 'means': means,
            'variances': np.repeat(var[None,:],K,axis=0)}


def finish_figures(figures, show):
    if show: plt.show()
    return figures


def check_pca_fit(fit_pca, choose_q):
    X = np.array([[-2.,0.],[-1.,0.],[1.,0.],[2.,0.]]) + [3.,5.]
    m = fit_pca(X)
    assert np.allclose(m['mean'], [3.,5.]), 'Сохраните среднее обучающей матрицы.'
    assert np.allclose(m['variance'], [2.5,0.]), 'Спектр в ЛР: S²/n, не S²/(n−1).'
    assert choose_q(m,.9) == 1
    try: choose_q(fit_pca(np.ones((4,2))), .9)
    except ValueError: pass
    else: raise AssertionError('При нулевой суммарной дисперсии доля не определена.')
    print('A1: среднее, спектр, выбор q и нулевой спектр — OK')


def check_pca_projection(fit_pca, project_pca, restore_pca):
    rng = np.random.default_rng(4)
    X = rng.normal(size=(20,3)) * [3.,1.,.2] + [7.,4.,-2.]
    model = fit_pca(X)
    Z = project_pca(X,model,3,whiten=True)
    assert np.allclose(Z.T@Z/len(X), np.eye(3), atol=1e-9)
    assert np.allclose(restore_pca(Z,model,whiten=True),X)
    query = np.array([[8.,3.,-2.]])
    assert np.allclose(project_pca(query,model,2),
                       project_pca(np.vstack([query,query+1]),model,2)[:1]), 'Новый batch не центрируется заново.'
    q=2; restored=restore_pca(project_pca(X,model,q),model)
    assert np.allclose(((X-restored)**2).sum()/len(X), model['variance'][q:].sum())
    print('A2: whitening, обратное преобразование и остаточный спектр — OK')


def _knn_predict(X, y, query, k):
    with threadpool_limits(limits=1):
        return KNeighborsClassifier(n_neighbors=k, weights='uniform', algorithm='brute').fit(X,y).predict(query)


def _pca_sweep(Xtrain,ytrain,Xval,yval,model,q_values,ks,api):
    rows=[]
    for q in q_values:
        for white in (False,True):
            Ztrain=api['project_pca'](Xtrain,model,q,whiten=white)
            Zval=api['project_pca'](Xval,model,q,whiten=white)
            recon=api['restore_pca'](Zval,model,whiten=white)
            for k in ks:
                pred=_knn_predict(Ztrain,ytrain,Zval,k)
                rows.append({'q':q,'whiten':white,'k':k,
                             'retained':float(model['ratio'][:q].sum()),
                             'MSE':float(((Xval-recon)**2).mean()),
                             'val_accuracy':float(accuracy_score(yval,pred))})
    return rows


def pca_counterexample(api):
    rng=np.random.default_rng(42)
    y=np.tile([0,1],400)
    X=np.column_stack([rng.normal(0,8,len(y)), 2*y-1+rng.normal(0,.18,len(y))])
    tr,va=train_test_split(np.arange(len(y)),test_size=.3,random_state=17,stratify=y)
    model=api['fit_pca'](X[tr]); q=api['choose_q'](model,.95)
    rows=_pca_sweep(X[tr],y[tr],X[va],y[va],model,[1,2],[5],api)
    raw=accuracy_score(y[va],_knn_predict(X[tr],y[tr],X[va],5))
    fig,axes=plt.subplots(1,3,figsize=(12.4,3.3),layout='constrained')
    for label in (0,1):
        mask=y[va]==label
        axes[0].scatter(X[va][mask,0],X[va][mask,1],s=13,c=COLORS[label],alpha=.6)
        z=api['project_pca'](X[va],model,1)
        axes[1].scatter(z[mask,0],rng.normal(0,.04,mask.sum()),s=13,c=COLORS[label],alpha=.6)
    axes[0].set(title='Ненужный большой разброс + малый сигнал',xlabel='шум: std=8',ylabel='признак класса')
    axes[1].set(title=f'PCA q=1: сохранено {model["ratio"][0]:.1%}',xlabel='первая координата PCA',yticks=[])
    names=['raw','q1','q2','q2 + W']
    vals=[raw,rows[0]['val_accuracy'],rows[2]['val_accuracy'],rows[3]['val_accuracy']]
    axes[2].bar(names,vals,color=[COLORS[2],COLORS[0],COLORS[0],COLORS[1]])
    axes[2].set(ylim=(0,1.05),ylabel='validation accuracy',title='Дисперсия не равна полезности для kNN')
    return {'rows':rows,'raw_accuracy':float(raw),'q95':int(q),'retained_q1':float(model['ratio'][0]),'figure':fig}


def run_pca(api, route='R1', show=True):
    """Вызывает собственные PCA-функции; все рисунки и kNN даны."""
    data=digits_data(); tr,va,te=(data[k] for k in ('train','val','test'))
    X,y=data['X'],data['y']; model=api['fit_pca'](X[tr]); q90=api['choose_q'](model,.90)
    q_values=sorted(set([2,8,16,32,int(q90)])) if route=='R1' else [2,8,16]
    ks=[1,5,15] if route=='R1' else [5]
    rows=_pca_sweep(X[tr],y[tr],X[va],y[va],model,q_values,ks,api)
    # Явный tie-break: выше accuracy; затем меньше q, k; затем без whitening.
    best=min(rows,key=lambda r:(-r['val_accuracy'],r['q'],r['k'],r['whiten']))
    Ztr=api['project_pca'](X[tr],model,best['q'],whiten=best['whiten'])
    Zte=api['project_pca'](X[te],model,best['q'],whiten=best['whiten'])
    test_accuracy=float(accuracy_score(y[te],_knn_predict(Ztr,y[tr],Zte,best['k'])))
    raw_accuracy=float(accuracy_score(y[va],_knn_predict(X[tr],y[tr],X[va],5)))
    figures=[]
    fig,axs=plt.subplots(1,2,figsize=(10,3.2),layout='constrained')
    axs[0].plot(np.arange(1,len(model['variance'])+1),model['variance'],'.-',color=COLORS[0]); axs[0].set(xlabel='компонента',ylabel='S²/n',title='Digits: спектр train')
    axs[1].plot(np.arange(1,len(model['ratio'])+1),np.cumsum(model['ratio']),color=COLORS[0]); axs[1].axhline(.9,c=COLORS[1],ls='--'); axs[1].axvline(q90,c=COLORS[2],ls=':'); axs[1].set(xlabel='q',ylabel='накопленная доля',title=f'Правило 90% даёт q={q90}')
    figures.append(('a_spectrum',fig))
    fig,axs=plt.subplots(2,len(q_values),figsize=(max(9,2.1*len(q_values)),5.2),layout='constrained',squeeze=False)
    example=X[va[:2]]
    for col,q in enumerate(q_values):
        rec=api['restore_pca'](api['project_pca'](example,model,q),model)
        for row in range(2):
            axs[row,col].imshow(rec[row].reshape(8,8),cmap='gray_r',vmin=0,vmax=1);axs[row,col].axis('off');axs[row,col].set_title(f'q={q}; класс {y[va[row]]}')
    fig.suptitle('Восстановление двух validation-изображений; шкала пикселей общая')
    figures.append(('a_reconstruction',fig))
    fig,axs=plt.subplots(1,2,figsize=(10.4,3.5),layout='constrained')
    for white,ax in zip([False,True],axs):
        grid=np.array([[next(r['val_accuracy'] for r in rows if r['q']==q and r['k']==k and r['whiten']==white) for q in q_values] for k in ks])
        ax.imshow(grid,aspect='auto',vmin=.65,vmax=1,cmap='Blues')
        ax.set(xticks=range(len(q_values)),xticklabels=q_values,yticks=range(len(ks)),yticklabels=ks,xlabel='q',ylabel='k в kNN',title='Whitening '+('включён' if white else 'выключен'))
        for i in range(len(ks)):
            for j in range(len(q_values)): ax.text(j,i,f'{grid[i,j]:.3f}',ha='center',va='center',color='black')
    figures.append(('a_accuracy',fig))
    # Один query и реальные train-соседи в трех геометриях, без «своего» train-query.
    query_id=int(va[0]); modes=[('raw',X[tr],X[[query_id]]),('PCA q=8',api['project_pca'](X[tr],model,8),api['project_pca'](X[[query_id]],model,8)),('PCA q=8 + W',api['project_pca'](X[tr],model,8,True),api['project_pca'](X[[query_id]],model,8,True))]
    fig,axs=plt.subplots(3,6,figsize=(10,5.0),layout='constrained')
    for row,(name,base,query) in enumerate(modes):
        nearest=np.argsort(pairwise_squared(query,base)[0],kind='stable')[:5]
        ids=[query_id]+list(tr[nearest])
        for col,idx in enumerate(ids):
            axs[row,col].imshow(X[idx].reshape(8,8),cmap='gray_r',vmin=0,vmax=1);axs[row,col].axis('off');axs[row,col].set_title(('запрос' if col==0 else f'y={y[idx]}'),fontsize=9)
        axs[row,0].text(-.1,.5,name,transform=axs[row,0].transAxes,rotation=90,ha='right',va='center')
    fig.suptitle('Пять соседей одного validation-запроса: меняется геометрия')
    figures.append(('a_neighbors',fig))
    counter=pca_counterexample(api); figures.append(('a_counterexample',counter.pop('figure')))
    if route=='R2':
        kept={name for name in ['a_counterexample','a_reconstruction','a_accuracy']}
        for name,fig in figures:
            if name not in kept: plt.close(fig)
        by_name=dict(figures)
        figures=[(name,by_name[name]) for name in ['a_counterexample','a_reconstruction','a_accuracy']]
        print_table(counter['rows'],title='A/R2: основной синтетический контрпример')
    print_table(rows,title='A: Digits, подбор только по validation; MSE на пиксель')
    print(f'Raw kNN k=5 validation={raw_accuracy:.4f}; выбранная конфигурация: {best}')
    print(f'Единственная контрольная оценка test для выбранной конфигурации: {test_accuracy:.4f}')
    if route=='R1': print_table(counter['rows'],title='A: контрпример, новый отдельный синтетический эксперимент')
    if route=='R2': print('R2: основной разбор — синтетический контрпример; Digits — краткая проверка переноса, а не повтор полного R1.')
    finish_figures(figures,show)
    return {'route':route,'rows':rows,'best':best,'test_accuracy':test_accuracy,
            'raw_val_accuracy':raw_accuracy,'q90':int(q90),'counterexample':counter,'figures':figures}


def cluster_probe(family):
    """Контролируемые данные: метки — только описание генератора, не вход fit."""
    rng=np.random.default_rng(21)
    if family=='K':
        X=np.vstack([rng.normal([-5.,0.],.12,(120,2)),rng.normal([5.,0.],.12,(30,2)),rng.normal([5.,1.3],.12,(30,2))])
        return X,np.repeat([0,1,2],[120,30,30]),'Неравные группы и плохой старт'
    if family=='D':
        angle=np.arange(16)*2*np.pi/16
        X=np.vstack([rng.uniform(-.04,.04,(80,2)),rng.uniform(-.04,.04,(80,2))+[.6,0],np.column_stack([3+.9*np.cos(angle),.9*np.sin(angle)])])
        return X,np.repeat([0,1,2],[80,80,16]),'Две плотные группы и редкое кольцо'
    X,y=make_moons(n_samples=140,noise=.025,random_state=12)
    return X,y,'Нелинейные группы: правило linkage меняет результат'


def _dbscan(api,X,eps,min_samples):
    neighbors,core=api['density_graph'](X,eps,min_samples)
    labels=api['core_components'](neighbors,core)
    return api['attach_border'](neighbors,core,labels)


def check_clustering(api,family):
    if family=='K':
        X=np.array([[0.],[0.],[1.],[8.],[9.]])
        centers=api['kmeans_plus_plus'](X,2,np.random.default_rng(3))
        result=api['kmeans_lloyd'](X,centers)
        assert np.all(np.diff(result['history'])<=1e-8)
        D=pairwise_squared(X,result['centers'])
        assert np.array_equal(result['labels'],D.argmin(axis=1))
        assert np.isclose(result['history'][-1],D.min(axis=1).sum())
        print('B/K: итоговые метки/центры, история и дубликаты — OK')
    elif family=='D':
        X=np.array([[0.],[.1],[.2],[.3],[4.]])
        neighbors,core=api['density_graph'](X,.11,3)
        result=api['attach_border'](neighbors,core,api['core_components'](neighbors,core))
        assert np.array_equal(core,[False,True,True,False,False])
        assert np.array_equal(result['labels'],[0,0,0,0,-1])
        assert not result['ambiguous'].any()
        print('B/D: собственная точка, core, border и noise — OK')
    else:
        X=np.array([[0.],[1.],[4.],[10.]])
        Z=api['agglomerate'](X,'average')
        assert np.allclose(Z[:,2],[1.,3.5,25/3])
        labels=api['cut_tree'](Z,2)
        assert adjusted_rand_score([0,0,0,1],labels)==1
        assert len(np.unique(api['cut_tree'](Z,4)))==4
        print('B/H: взвешенное average, дерево и точное число групп — OK')


def _digit_cluster_gallery(data,labels,title):
    ids=data['cluster_ids']; clusters=np.unique(labels[labels>=0])[:10]
    rows=max(1,len(clusters)); fig,axs=plt.subplots(rows,4,figsize=(6,1.25*rows),squeeze=False,layout='constrained')
    if not len(clusters):
        for ax in axs.flat: ax.axis('off')
        axs[0,0].text(0,.5,'Все точки — шум',transform=axs[0,0].transAxes)
    for row,c in enumerate(clusters):
        members=ids[labels==c]
        for col in range(4):
            ax=axs[row,col];ax.axis('off')
            if col<len(members):
                idx=members[col];ax.imshow(data['X'][idx].reshape(8,8),cmap='gray_r',vmin=0,vmax=1);ax.set_title(f'группа {c}; y={data["y"][idx]}',fontsize=8)
    fig.suptitle(title+'; первые четыре строки каждой группы, не лучшие примеры')
    return fig


def run_clustering(api,variant=1,route='R1',show=True):
    config=variant_config(variant); family=config['cluster']; data=fixed_representation()
    ids=data['cluster_ids']; DX=data['Z'][ids]; dy=data['y'][ids]
    TX,ty,toy_title=cluster_probe(family)
    rows=[]; figures=[]; detail={}
    if family=='K':
        mainX,mainy=(DX,dy) if route=='R1' else (TX,ty)
        K=10 if route=='R1' else 3
        runs=[]; best_by={}
        for mode in ['random','kmeans++']:
            best=None
            for seed in range(8):
                rng=np.random.default_rng(seed)
                init=mainX[rng.choice(len(mainX),K,replace=False)] if mode=='random' else api['kmeans_plus_plus'](mainX,K,rng)
                out=api['kmeans_lloyd'](mainX,init,max_iter=100)
                row={'init':mode,'seed':seed,'J':float(out['history'][-1]),'n_iter':out['n_iter'],'converged':out['converged']}
                runs.append(row)
                if best is None or out['history'][-1]<best['history'][-1]:best=out
            best_by[mode]=best
        rows.extend(runs)
        fig,axs=plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
        for j,mode in enumerate(['random','kmeans++']):
            rr=[r for r in runs if r['init']==mode]
            axs[0].scatter([j]*len(rr),[r['J'] for r in rr],c=COLORS[j],alpha=.65,s=35)
            axs[1].scatter([r['n_iter'] for r in rr],[r['J'] for r in rr],label=mode,c=COLORS[j],s=35)
        axs[0].set(xticks=[0,1],xticklabels=['random','kmeans++'],ylabel='финальная SSE',title='Восемь стартов каждого типа')
        axs[1].set(xlabel='итераций Lloyd',ylabel='финальная SSE',title='Цена и качество — разные величины');axs[1].legend()
        figures.append(('b_starts',fig))
        fig,axs=plt.subplots(1,2,figsize=(10,3.4),layout='constrained')
        for ax,mode in zip(axs,['random','kmeans++']):scatter_groups(ax,mainX,best_by[mode]['labels'],f'{mode}: лучший из восьми')
        if route=='R1':fig.suptitle('Показаны только первые 2 из 8 координат: это проекция результата')
        figures.append(('b_partitions',fig))
        bad=api['kmeans_lloyd'](TX,TX[:3].copy());good=api['kmeans_lloyd'](TX,api['kmeans_plus_plus'](TX,3,np.random.default_rng(7)))
        fig,axs=plt.subplots(1,3,figsize=(12,3.4),layout='constrained')
        scatter_groups(axs[0],TX,bad['labels'],f'Три центра слева: J={bad["history"][-1]:.1f}')
        scatter_groups(axs[1],TX,good['labels'],f'k-means++: J={good["history"][-1]:.1f}')
        axs[2].plot(bad['history'],label='неудачный старт');axs[2].plot(good['history'],label='k-means++');axs[2].set(xlabel='обновление',ylabel='SSE',title='Монотонность не гарантирует оптимум');axs[2].legend(fontsize=8)
        axs[2].set_yscale('log')
        figures.append(('b_bad_start',fig))
        detail['bad_start_J']=float(bad['history'][-1]);detail['good_start_J']=float(good['history'][-1])
        if route=='R2':
            moon,my=make_moons(n_samples=180,noise=.04,random_state=11)
            mout=api['kmeans_lloyd'](moon,api['kmeans_plus_plus'](moon,2,np.random.default_rng(4)))
            digitout=api['kmeans_lloyd'](DX,api['kmeans_plus_plus'](DX,10,np.random.default_rng(4)))
            fig,axs=plt.subplots(1,2,figsize=(10,3.4),layout='constrained')
            scatter_groups(axs[0],moon,mout['labels'],'Даже хороший старт не исправляет форму групп')
            scatter_groups(axs[1],DX,digitout['labels'],'Краткий перенос: Digits, q=8, K=10')
            figures.append(('b_transfer',fig));detail['moon_ARI']=float(adjusted_rand_score(my,mout['labels']))
            active=digitout
        else:
            active=best_by['kmeans++'];figures.append(('b_members',_digit_cluster_gallery(data,active['labels'],'Digits: содержание групп')))
        detail['digits_metrics']=cluster_metrics(DX,active['labels'],dy)
    elif family=='D':
        # Фиксированный диагностический диапазон; не подгоняем по истинным цифрам.
        distances=np.sqrt(pairwise_squared(DX,DX))
        kth=np.sort(distances,axis=1)[:,4]
        quantiles=[.15,.4,.7,.9] if route=='R1' else [.7]
        eps_values=np.quantile(kth,quantiles)
        digitouts=[]
        for eps in eps_values:
            out=_dbscan(api,DX,float(eps),5);digitouts.append(out)
            rows.append({'data':'Digits','eps':float(eps),'min_samples':5,**cluster_metrics(DX,out['labels'],dy),'ambiguous':int(out['ambiguous'].sum())})
        toyouts=[]
        for eps in [.12,.4,.55,.72]:
            out=_dbscan(api,TX,eps,5);toyouts.append(out)
            rows.append({'data':'density probe','eps':eps,'min_samples':5,**cluster_metrics(TX,out['labels'],ty),'ambiguous':int(out['ambiguous'].sum())})
        fig,axs=plt.subplots(1,2,figsize=(10,3.3),layout='constrained')
        axs[0].plot(np.sort(kth),c=COLORS[0]);axs[0].set(xlabel='отсортированный объект',ylabel='расстояние до 5-го, считая себя',title='Digits: диагностический k-distance')
        for eps in eps_values:axs[0].axhline(eps,ls=':',lw=.8,c=COLORS[1])
        dr=rows[:len(digitouts)];axs[1].plot(eps_values,[r['coverage'] for r in dr],'o-',label='покрытие');axs[1].plot(eps_values,[r['clusters']/10 for r in dr],'s-',label='число групп /10');axs[1].set(xlabel='eps',title='Покрытие вместе с числом групп');axs[1].legend()
        figures.append(('b_density_scale',fig))
        fig,axs=plt.subplots(1,4,figsize=(13,3.2),layout='constrained')
        for ax,eps,out in zip(axs,[.12,.4,.55,.72],toyouts):scatter_groups(ax,TX,out['labels'],f'eps={eps}; core={out["core"].sum()}',out['core'])
        fig.suptitle('Один радиус: кольцо становится core после слияния двух плотных групп')
        figures.append(('b_variable_density',fig))
        fig,axs=plt.subplots(1,len(digitouts),figsize=(13 if route=='R1' else 5.5,3.2),layout='constrained',squeeze=False)
        for ax,eps,out in zip(axs.flat,eps_values,digitouts):scatter_groups(ax,DX,out['labels'],f'eps={eps:.2f}',out['core'])
        fig.suptitle('Digits: первые 2 из 8 координат; серые кресты — noise')
        figures.append(('b_digits',fig))
        moon,my=make_moons(n_samples=220,noise=.04,random_state=11);mout=_dbscan(api,moon,.19,5)
        fig,axs=plt.subplots(1,2,figsize=(10,3.3),layout='constrained')
        scatter_groups(axs[0],moon,my,'Полумесяцы: метки генератора')
        scatter_groups(axs[1],moon,mout['labels'],'Связность одинаковой плотности помогает',mout['core'])
        figures.append(('b_moons',fig))
        detail['digits_metrics']=rows[min(2,len(digitouts)-1)];detail['probe_metrics']=rows[len(digitouts):];detail['moon_metrics']=cluster_metrics(moon,mout['labels'],my)
        if route=='R2':figures=[figures[1],figures[3],figures[0],figures[2]]
    else:
        mainX,mainy=(DX,dy) if route=='R1' else (TX,ty); K=10 if route=='R1' else 2
        trees={method:api['agglomerate'](mainX,method) for method in ['single','complete','average']}
        outputs={method:api['cut_tree'](tree,K) for method,tree in trees.items()}
        for method in trees:
            rows.append({'data':'Digits' if route=='R1' else 'moons','linkage':method,'K':K,**cluster_metrics(mainX,outputs[method],mainy)})
        fig,axs=plt.subplots(1,3,figsize=(12,3.5),layout='constrained')
        for ax,method in zip(axs,trees):scatter_groups(ax,mainX,outputs[method],method)
        fig.suptitle('Правило linkage меняет последовательность слияний')
        figures.append(('b_linkages',fig))
        fig,ax=plt.subplots(figsize=(10,3.5),layout='constrained')
        dendrogram(trees['average'],truncate_mode='lastp',p=20,ax=ax,color_threshold=0,above_threshold_color=COLORS[0])
        ax.set(ylabel='евклидова высота average',xlabel='усечённое дерево; в скобках число листьев',title='Своя матрица слияний → готовая дендрограмма')
        figures.append(('b_tree',fig))
        values=[2,4,8] if route=='R2' else [6,10,14]
        fig,axs=plt.subplots(1,3,figsize=(12,3.3),layout='constrained')
        for ax,k in zip(axs,values):
            labels=api['cut_tree'](trees['average'],k);scatter_groups(ax,mainX,labels,f'average, K={k}')
            rows.append({'data':'cut','linkage':'average','K':k,**cluster_metrics(mainX,labels,mainy)})
        figures.append(('b_cuts',fig))
        otherX,othery=(TX,ty) if route=='R1' else (DX,dy);otherK=2 if route=='R1' else 10
        fig,axs=plt.subplots(1,2,figsize=(10,3.3),layout='constrained')
        for ax,method in zip(axs,['single','average']):
            out=api['cut_tree'](api['agglomerate'](otherX,method),otherK)
            scatter_groups(ax,otherX,out,('Moons' if route=='R1' else 'Digits')+': '+method)
        figures.append(('b_transfer',fig))
        detail['first_merges']={method:tree[:6].tolist() for method,tree in trees.items()}
    print_table(rows,title=f'B/{family}: сравнивайте метрику, покрытие и рисунок вместе')
    if family=='H':
        for method,merges in detail['first_merges'].items():print(method,'первые 6 слияний:',merges)
    print('Метки цифр использованы для стратификации 160 строк и внешней оценки; кластеризатор их не получает. Метки генератора — только для интерпретации.')
    finish_figures(figures,show)
    return {'route':route,'family':family,'rows':rows,'detail':detail,'figures':figures}


def check_em_steps(api,covariance):
    params={'weights':np.array([.5,.5]),'means':np.array([[-1.,0.],[1.,0.]]),'variances':np.ones((2,2))}
    X=np.array([[-1.,0.],[0.,0.],[1.,0.]])
    soft,log_density=api['e_step'](X,params)
    assert soft.shape==(3,2) and log_density.shape==(3,)
    assert np.allclose(soft.sum(axis=1),1) and np.allclose(soft[1],[.5,.5])
    out=api['m_step'](X,soft,covariance,floor=.1)
    assert np.isclose(out['weights'].sum(),1) and (out['variances']>=.1).all()
    if covariance=='spherical':assert np.allclose(out['variances'][:,0],out['variances'][:,1])
    # Малый сигнал не должен исчезать из-за округления exp(log N) к нулю.
    extreme=np.array([[100.,100.]])
    p,ld=api['e_step'](extreme,params)
    assert np.isfinite(ld).all() and np.allclose(p.sum(axis=1),1)
    print('C1: нормировка, логарифмы, размеры и нижняя граница дисперсии — OK')


def check_em_fit(api,covariance):
    X=np.array([[-2.,-.1],[-2.,.1],[-1.8,0.],[2.,-.1],[2.,.1],[1.8,0.]])
    initials=[initial_gmm(X,2,covariance,s,floor=.01) for s in (2,7)]
    result=api['fit_gmm_restarts'](X,initials,covariance,max_iter=50,floor=.01)
    best=result['best'];soft,ld=api['e_step'](X,best['params'])
    assert np.allclose(best['soft'],soft) and np.allclose(best['log_density'],ld)
    assert np.isclose(best['history'][-1],ld.sum())
    assert np.all(np.diff(best['history'])>=-1e-7)
    assert best['n_iter']+1==len(best['history'])
    print('C2: журнал, лучший старт и финальное состояние — OK')


def _mixture_ellipses(ax,params,color='#152439'):
    from matplotlib.patches import Ellipse
    for mean,var in zip(params['means'],params['variances']):
        ax.add_patch(Ellipse(mean[:2],width=4*np.sqrt(var[0]),height=4*np.sqrt(var[1]),
                             fill=False,ec=color,lw=1.5))
        ax.scatter(mean[0],mean[1],c=color,marker='+',s=70)


def gmm_probe():
    rng=np.random.default_rng(72)
    base=np.vstack([rng.normal([-3.,0.],[.35,1.3],(180,2)),rng.normal([3.,0.],[.35,1.3],(180,2))])
    angle=np.deg2rad(37);rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    y=np.repeat([0,1],180)
    tr,va=train_test_split(np.arange(len(base)),test_size=.3,random_state=15,stratify=y)
    return base,base@rotation.T,y,tr,va,rotation


def density_query_probe(api):
    params={'weights':np.array([.5,.5]),'means':np.array([[-2.,0.],[2.,0.]]),'variances':np.ones((2,2))}
    query=np.array([[-2.,0.],[0.,0.],[8.,0.]])
    soft,ld=api['e_step'](query,params)
    rows=[{'point':name,'x':float(point[0]),'max_soft':float(p.max()),'minus_log_density':float(-d)} for name,point,p,d in zip(['A: центр','B: между','C: далеко'],query,soft,ld)]
    gx,gy=np.meshgrid(np.linspace(-5,9,180),np.linspace(-3,3,90));grid=np.column_stack([gx.ravel(),gy.ravel()])
    gs,gld=api['e_step'](grid,params)
    fig,axs=plt.subplots(1,2,figsize=(11,3.6),layout='constrained')
    im=axs[0].contourf(gx,gy,(-gld).reshape(gx.shape),levels=18,cmap='Blues');fig.colorbar(im,ax=axs[0],label='−log p(x)')
    im=axs[1].contourf(gx,gy,gs.max(axis=1).reshape(gx.shape),levels=np.linspace(.5,1,11),cmap='YlOrBr');fig.colorbar(im,ax=axs[1],label='max мягкого веса')
    for ax,title in zip(axs,['Насколько объект поддержан всей смесью','Насколько однозначно выбирается компонента']):
        ax.set(title=title,xlabel='x₁',ylabel='x₂')
        for label,point in zip('ABC',query):ax.plot(*point,'ko');ax.annotate(label,point,xytext=(6,6),textcoords='offset points')
    return rows,fig


def run_em(api,variant=1,route='R1',show=True):
    covariance=variant_config(variant)['covariance'];data=fixed_representation()
    Xtr=data['Z'][data['train']];Xva=data['Z'][data['val']]
    figures=[];rows=[];runs=[];models={}
    if route=='R1':
        for K in [4,8,12]:
            starts=[initial_gmm(Xtr,K,covariance,s,floor=1e-4) for s in (3,11,29)]
            fitted=api['fit_gmm_restarts'](Xtr,starts,covariance,max_iter=90,tol=1e-6,floor=1e-4)
            out=fitted['best'];models[K]=out
            _,valid_log=api['e_step'](Xva,out['params'])
            row={'data':'Digits q=8','K':K,'covariance':covariance,
                 'train_mean_logp':float(out['history'][-1]/len(Xtr)),
                 'val_mean_logp':float(valid_log.mean()),'best_start':fitted['best_start'],
                 'converged':out['converged'],'n_iter':out['n_iter']}
            rows.append(row);runs.extend([{'K':K,**r} for r in fitted['runs']])
        fig,axs=plt.subplots(1,2,figsize=(11,3.5),layout='constrained')
        for K,out in models.items():axs[0].plot(np.array(out['history'])/len(Xtr),label=f'K={K}')
        axs[0].set(xlabel='обновлений',ylabel='среднее log p(x)',title='Train: лучшие старты, история EM');axs[0].legend()
        axs[1].plot([r['K'] for r in rows],[r['train_mean_logp'] for r in rows],'o-',label='train')
        axs[1].plot([r['K'] for r in rows],[r['val_mean_logp'] for r in rows],'s-',label='validation')
        axs[1].set(xlabel='число компонент K',ylabel='среднее log p(x)',title='Фиксированные признаки q=8 и единицы');axs[1].legend()
        figures.append(('c_likelihood',fig))
        out=models[8]
        fig,axs=plt.subplots(2,8,figsize=(12,3.4),layout='constrained')
        reconstructed=data['pca'].inverse_transform(out['params']['means'])
        _,ld=api['e_step'](Xva,out['params']);low=np.argsort(ld)[:8]
        for j in range(8):
            axs[0,j].imshow(reconstructed[j].reshape(8,8),cmap='gray_r',vmin=0,vmax=1);axs[0,j].axis('off');axs[0,j].set_title(f'μ{j}; π={out["params"]["weights"][j]:.2f}',fontsize=8)
            idx=data['val'][low[j]];axs[1,j].imshow(data['X'][idx].reshape(8,8),cmap='gray_r',vmin=0,vmax=1);axs[1,j].axis('off');axs[1,j].set_title(f'y={data["y"][idx]}; logp={ld[low[j]]:.1f}',fontsize=8)
        fig.suptitle('Верх: средние компонент. Низ: наименее плотные validation-цифры; это не метки «аномалия».')
        figures.append(('c_digits',fig))
    base,rotated,y,tr,va,rotation=gmm_probe();probe_rows=[];probe_out={}
    for name,X in [('axes',base),('rotated',rotated)]:
        starts=[initial_gmm(X[tr],2,covariance,s,floor=1e-4) for s in (3,11,29)]
        fit=api['fit_gmm_restarts'](X[tr],starts,covariance,max_iter=90,tol=1e-6,floor=1e-4)
        out=fit['best'];probe_out[name]=out
        _,ld=api['e_step'](X[va],out['params'])
        probe_rows.append({'data':name,'K':2,'covariance':covariance,'train_mean_logp':float(out['history'][-1]/len(tr)), 'val_mean_logp':float(ld.mean()),'n_iter':out['n_iter'],'converged':out['converged']})
        if route=='R2':runs.extend([{'data':name,**r} for r in fit['runs']])
    fig,axs=plt.subplots(1,2,figsize=(10.6,3.5),layout='constrained')
    for ax,name,X in zip(axs,['axes','rotated'],[base,rotated]):
        out=probe_out[name];ps,_=api['e_step'](X,out['params']);scatter_groups(ax,X,ps.argmax(axis=1),f'{name}; covariance={covariance}')
        _mixture_ellipses(ax,out['params'])
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlim(-5,5); ax.set_ylim(-5,5)
    fig.suptitle('Те же объекты до и после поворота; эллипсы 2σ, не доверительные интервалы')
    figures.append(('c_covariance',fig))
    qrows,qfig=density_query_probe(api);figures.append(('c_density_vs_choice',qfig))
    if route=='R2':
        rows=probe_rows.copy()
        # Небольшая проверка переноса: одна фиксированная K=8, без сетки R1.
        fit=api['fit_gmm_restarts'](Xtr,[initial_gmm(Xtr,8,covariance,s) for s in (3,11)],covariance,max_iter=90)
        out=fit['best'];_,ld=api['e_step'](Xva,out['params'])
        rows.append({'data':'Digits transfer q=8','K':8,'covariance':covariance,'train_mean_logp':float(out['history'][-1]/len(Xtr)),'val_mean_logp':float(ld.mean()),'n_iter':out['n_iter'],'converged':out['converged']})
        fig,axs=plt.subplots(1,2,figsize=(10.6,3.3),layout='constrained')
        for name,o in probe_out.items():axs[0].plot(np.array(o['history'])/len(tr),label=name)
        axs[0].set(xlabel='обновлений',ylabel='среднее log p(x)',title='Сходимость не снимает ограничений семейства');axs[0].legend()
        # Готовый диагностический эталон full только для сравнения, не часть student kernel.
        full=[]
        with threadpool_limits(limits=1):
            for name,X in [('axes',base),('rotated',rotated)]:
                gm=GaussianMixture(2,covariance_type='full',n_init=3,random_state=7,reg_covar=1e-4).fit(X[tr]);full.append(float(gm.score(X[va])))
        x=np.arange(2);axs[1].bar(x-.18,[r['val_mean_logp'] for r in probe_rows],width=.36,label='своя '+covariance);axs[1].bar(x+.18,full,width=.36,label='готовая full, ориентир')
        axs[1].set(xticks=x,xticklabels=['axes','rotated'],ylabel='validation mean log p(x)',title='Одинаковые размерность и ортогональное преобразование');axs[1].legend(fontsize=8)
        figures.insert(1,('c_history_transfer',fig))
    print_table(rows,title=f'C: EM, covariance={covariance}')
    print_table(runs,title='C: каждый старт: успешный, остановлен по пределу или численный отказ')
    if route=='R1':print_table(probe_rows,title='C: короткая проверка формы компонент до/после поворота')
    print_table(qrows,title='C: известная смесь: мягкий выбор и низкая плотность различаются')
    print('Не сравнивайте log-likelihood для разных q или разных единиц измерения. Низкая плотность без определения событий не даёт метку аномалии.')
    finish_figures(figures,show)
    return {'route':route,'covariance':covariance,'rows':rows,'runs':runs,'probe':probe_rows,'queries':qrows,'figures':figures}


def save_experiment(result,directory,prefix):
    """Сохранение чисел и рисунков для преподавательского ревью."""
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    assets=[]
    for name,fig in result['figures']:
        filename=f'{prefix}_{name}.png';fig.savefig(directory/filename,bbox_inches='tight')
        assets.append(filename);plt.close(fig)
    payload={k:v for k,v in result.items() if k!='figures'};payload['assets']=assets
    def default(value):
        if isinstance(value,np.generic):return value.item()
        if isinstance(value,np.ndarray):return value.tolist()
        raise TypeError(type(value).__name__)
    (directory/f'{prefix}.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2,default=default),encoding='utf-8')
    return payload



# Выбор варианта, запуск экспериментов и самопроверка.
TASK_FUNCTIONS = {
    'A1': ('fit_pca', 'choose_q'), 'A2': ('project_pca', 'restore_pca'),
    'B1K': ('kmeans_plus_plus',), 'B2K': ('kmeans_lloyd',),
    'B1D': ('density_graph', 'core_components'), 'B2D': ('attach_border',),
    'B1H': ('linkage_update',), 'B2H': ('agglomerate', 'cut_tree'),
    'C1': ('e_step', 'm_step'), 'C2': ('fit_gmm', 'fit_gmm_restarts'),
    'C3': ('infer_occluded',), 'C4': ('semi_state', 'fit_semisupervised'),
}


def start_lab(variant, namespace):
    if type(variant) is not int or variant not in VARIANTS:
        raise ValueError('В первой кодовой ячейке укажите свой номер от 1 до 6 в VARIANT.')
    if type(namespace.get('VARIANT')) is not int or namespace['VARIANT'] != variant:
        raise ValueError('Укажите один и тот же номер в VARIANT и при запуске работы.')
    previous = namespace.get('LAB')
    if isinstance(previous, LabSession):
        previous._check_selection(namespace)
        return previous
    lab = LabSession(variant, namespace)
    namespace['LAB'] = lab
    return lab


class LabSession:
    """Хранит выбранный вариант и результаты его четырёх экспериментов."""
    def __init__(self, variant, namespace):
        self._variant = variant
        self._namespace = namespace
        self._runs = {}
        self._failures = {}

    @property
    def variant(self):
        return self._variant

    @property
    def branch(self):
        return VARIANTS[self.variant]['cluster']

    @property
    def covariance(self):
        return VARIANTS[self.variant]['covariance']

    @property
    def star(self):
        return 'C3' if self.variant <= 3 else 'C4'

    @property
    def active_tasks(self):
        return ('A1', 'A2', 'B1' + self.branch, 'B2' + self.branch, 'C1', 'C2', self.star)

    def _check_selection(self, namespace=None):
        if namespace is not None and namespace is not self._namespace:
            raise ValueError('Проверку нужно выполнить в ноутбуке, где был выбран вариант.')
        current = self._namespace.get('VARIANT')
        if type(current) is not int or current != self.variant:
            raise RuntimeError(f'Для этой работы уже выбран вариант {self.variant}. Верните его номер в VARIANT.')

    def active(self, task_id):
        self._check_selection()
        if task_id not in TASK_FUNCTIONS:
            raise ValueError(f'Неизвестное задание {task_id}.')
        return task_id in self.active_tasks

    def show_task(self, task_id, text):
        if not self.active(task_id):
            return
        try:
            from IPython import get_ipython
            from IPython.display import Markdown, display
        except ImportError:
            pass
        else:
            if getattr(get_ipython(), 'kernel', None) is not None:
                display(Markdown(text))
                return
        print(text)

    def _functions_for_block(self, block):
        if block == 'star':
            # Оба эксперимента строят собственную базовую смесь и затем сравнивают результаты.
            names = ('e_step', 'm_step', 'fit_gmm') + TASK_FUNCTIONS[self.star]
        else:
            tasks = {'A': ('A1', 'A2'), 'B': ('B1' + self.branch, 'B2' + self.branch),
                     'C': ('C1', 'C2')}[block]
            names = [name for task in tasks for name in TASK_FUNCTIONS[task]]
        return {name: self._namespace.get(name) for name in names}

    def run_block(self, block, show=True):
        self._check_selection()
        if block not in ('A', 'B', 'C', 'star'):
            raise ValueError('Выберите один из экспериментов A, B, C или star.')
        label = self.star if block == 'star' else block
        self._runs.pop(block, None)
        self._failures[block] = f'Повторите эксперимент {label}.'
        try:
            functions = self._functions_for_block(block)
            for name, function in functions.items():
                _completion_require(callable(function), f'Допишите функцию {name}.')
            if block == 'A':
                result = run_pca(self._namespace, 'R1', show)
            elif block == 'B':
                result = run_clustering(self._namespace, self.variant, 'R1', show)
            elif block == 'C':
                result = run_em(self._namespace, self.variant, 'R1', show)
            else:
                result = run_star(self.star, self._namespace, self.covariance, show=show)
            _completion_experiment(result)
            self._check_selection()
            self._runs[block] = (result, functions)
            del self._failures[block]
            return result
        except Exception as error:
            message = _completion_error(error)
            self._failures[block] = message
            print(f'{label}. {message}')
            return None


def _completion_error(error):
    if isinstance(error, NotImplementedError):
        return f'Допишите функцию {error}.' if str(error) else 'Допишите функцию из задания.'
    return str(error).strip() or type(error).__name__


def _completion_require(condition, message):
    if not condition:
        raise ValueError(message)


def _completion_close(actual, expected, name):
    actual, expected = np.asarray(actual), np.asarray(expected)
    _completion_require(actual.shape == expected.shape, f'{name}: неверная форма результата.')
    _completion_require(np.all(np.isfinite(actual)) and np.allclose(actual, expected),
                        f'{name}: результат не совпадает с малым контрольным примером.')


def _completion_experiment(result):
    _completion_require(isinstance(result, dict), 'Эксперимент должен вернуть dict.')
    rows, figures = result.get('rows'), result.get('figures')
    _completion_require(isinstance(rows, list) and bool(rows)
                        and all(isinstance(row, dict) and bool(row) for row in rows),
                        'В результате нужны непустые rows со строками-словарями.')
    _completion_require(isinstance(figures, list) and bool(figures),
                        'В результате нужны непустые figures.')
    for pair in figures:
        _completion_require(isinstance(pair, (tuple, list)) and len(pair) == 2
                            and isinstance(pair[0], str) and bool(pair[0].strip())
                            and isinstance(pair[1], plt.Figure),
                            'Каждый рисунок должен быть парой (имя, Figure).')


def _completion_gmm_state(state, X, covariance):
    params = state['params']
    weights, means, variances = (np.asarray(params[key])
                                for key in ('weights', 'means', 'variances'))
    _completion_require(weights.shape == (2,) and means.shape == variances.shape == (2, 2),
                        'EM: неверные формы параметров.')
    _completion_require(np.all(np.isfinite(means)) and np.all(np.isfinite(variances))
                        and np.all(weights > 0) and np.isclose(weights.sum(), 1)
                        and np.all(variances >= .01), 'EM: недопустимые параметры.')
    if covariance == 'spherical':
        _completion_close(variances[:, 0], variances[:, 1], 'EM spherical')
    joint = log_gaussian(X, means, variances) + np.log(weights)[None, :]
    density = logsumexp(joint, axis=1)
    _completion_close(state['log_density'], density, 'EM log_density')
    _completion_close(state['soft'], np.exp(joint - density[:, None]), 'EM soft')
    history = np.asarray(state['history'])
    _completion_require(history.shape == (2,) and np.all(np.isfinite(history))
                        and history[1] >= history[0] - 1e-7 and state['n_iter'] == 1
                        and isinstance(state['converged'], (bool, np.bool_)),
                        'EM: неверная история одного обновления.')
    _completion_close(history[-1], density.sum(), 'EM финальная история')


def _completion_probe(task, api, covariance):
    """Только небольшие фиксированные примеры; это не полный набор тестов."""
    if task == 'A1':
        X = np.array([[1., 5.], [2., 5.], [4., 5.], [5., 5.]])
        model = api['fit_pca'](X)
        for key, expected in (('mean', [3., 5.]), ('variance', [2.5, 0.]), ('ratio', [1., 0.])):
            _completion_close(model[key], expected, 'fit_pca ' + key)
        components = np.asarray(model['components'])
        _completion_require(components.shape == (2, 2), 'fit_pca: неверная форма components.')
        _completion_close(components @ components.T, np.eye(2), 'fit_pca components')
        q = api['choose_q'](model, .9)
        _completion_require(isinstance(q, (int, np.integer)) and not isinstance(q, (bool, np.bool_))
                            and q == 1, 'choose_q: ожидается q=1.')
    elif task == 'A2':
        X = np.array([[3., 5.], [-1., 1.]])
        model = dict(mean=np.array([1., 3.]), components=np.eye(2),
                     variance=np.array([4., 1.]), ratio=np.array([.8, .2]))
        Z = api['project_pca'](X, model, 2, whiten=True)
        _completion_close(Z, [[1., 2.], [-1., -2.]], 'project_pca whitening')
        _completion_close(api['restore_pca'](Z, model, whiten=True), X, 'restore_pca')
        _completion_close(api['project_pca'](X, model, 1), [[2.], [-2.]], 'project_pca q=1')
    elif task == 'B1K':
        X = np.array([[0.], [0.], [2.], [9.]])
        centers = api['kmeans_plus_plus'](X, 3, np.random.default_rng(3))
        centers = np.asarray(centers)
        _completion_require(centers.shape == (3, 1), 'kmeans_plus_plus: ожидается форма K×d.')
        _completion_close(np.sort(centers[:, 0]), [0., 2., 9.], 'kmeans_plus_plus центры')
    elif task == 'B2K':
        X = np.array([[0.], [2.], [8.], [10.]])
        out = api['kmeans_lloyd'](X, np.array([[0.], [10.]]), max_iter=2)
        _completion_close(out['centers'], [[1.], [9.]], 'kmeans_lloyd centers')
        _completion_close(out['labels'], [0, 0, 1, 1], 'kmeans_lloyd labels')
        _completion_close(out['history'], [8., 4., 4.], 'kmeans_lloyd history')
        _completion_require(out['n_iter'] == 2 and isinstance(out['converged'], (bool, np.bool_)),
                            'kmeans_lloyd: неверное описание завершения.')
    elif task == 'B1D':
        neighbors, core = api['density_graph'](np.array([[0.], [.5], [1.], [3.]]), .5, 3)
        _completion_require(len(neighbors) == 4, 'density_graph: неверное число окрестностей.')
        for actual, expected in zip(neighbors, ([0, 1], [0, 1, 2], [1, 2], [3])):
            _completion_close(np.sort(actual), expected, 'density_graph окрестность')
        _completion_close(core, [False, True, False, False], 'density_graph core')
        _completion_close(api['core_components'](neighbors, core), [-1, 0, -1, -1],
                          'core_components')
    elif task == 'B2D':
        neighbors = [np.array(x) for x in ([0, 1, 2], [0, 1], [0, 2, 3], [2, 3], [4])]
        core = np.array([True, False, False, True, False])
        out = api['attach_border'](neighbors, core, np.array([0, -1, -1, 1, -1]))
        for key, expected in (('labels', [0, 0, 0, 1, -1]), ('core', core),
                              ('ambiguous', [False, False, True, False, False])):
            _completion_close(out[key], expected, 'attach_border ' + key)
    elif task == 'B1H':
        da, db = np.array([1., 6.]), np.array([5., 2.])
        for method, expected in (('average', [2., 5.]), ('single', [1., 2.]), ('complete', [5., 6.])):
            _completion_close(api['linkage_update'](da, db, 3, 1, method), expected, 'linkage_update')
    elif task == 'B2H':
        Z = np.asarray(api['agglomerate'](np.array([[0.], [1.], [4.], [10.]]), 'average'))
        _completion_require(Z.shape == (3, 4), 'agglomerate: неверная форма дерева.')
        _completion_close(Z[:, 2:], [[1., 2.], [3.5, 3.], [25 / 3, 4.]], 'agglomerate')
        labels = np.asarray(api['cut_tree'](Z, 2))
        _completion_require(labels.shape == (4,), 'cut_tree: неверная форма меток.')
        expected = np.array([0, 0, 0, 1])
        _completion_close(labels[:, None] == labels, expected[:, None] == expected, 'cut_tree')
    elif task == 'C1':
        X = np.array([[-1., 0.], [1., 0.]])
        params = dict(weights=np.array([.5, .5]), means=X.copy(), variances=np.ones((2, 2)))
        soft, density = api['e_step'](X, params)
        p = 1 / (1 + np.exp(-2))
        _completion_close(soft, [[p, 1 - p], [1 - p, p]], 'e_step soft')
        value = np.log(.5 * (1 + np.exp(-2))) - np.log(2 * np.pi)
        _completion_close(density, [value, value], 'e_step log_density')
        X = np.array([[-1., -.1], [-1., .1], [1., -.1], [1., .1]])
        out = api['m_step'](X, np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]]),
                            covariance, floor=.004)
        _completion_close(out['weights'], [.5, .5], 'm_step weights')
        _completion_close(out['means'], [[-1., 0.], [1., 0.]], 'm_step means')
        expected = [[.004, .01]] * 2 if covariance == 'diag' else [[.005, .005]] * 2
        _completion_close(out['variances'], expected, 'm_step variances')
    elif task == 'C2':
        X = np.array([[-2., -.1], [-2., .1], [2., -.1], [2., .1]])
        initials = [dict(weights=np.array([.5, .5]), means=np.array([[-m, 0.], [m, 0.]]),
                         variances=np.ones((2, 2))) for m in (1., .5)]
        state = api['fit_gmm'](X, initials[0], covariance, max_iter=1, floor=.01)
        _completion_gmm_state(state, X, covariance)
        out = api['fit_gmm_restarts'](X, initials, covariance, max_iter=1, floor=.01)
        _completion_gmm_state(out['best'], X, covariance)
        runs = out['runs']
        _completion_require(isinstance(runs, list) and len(runs) == 2, 'EM: нужен журнал двух стартов.')
        for i, run in enumerate(runs):
            _completion_require(run['start'] == i and run['ok'] is True and run['error'] is None
                                and run['n_iter'] == 1 and isinstance(run['converged'], (bool, np.bool_)),
                                'EM: неполный или неверный журнал стартов.')
        scores = np.asarray([run['log_likelihood'] for run in runs])
        _completion_require(np.all(np.isfinite(scores)) and out['best_start'] == int(np.argmax(scores)),
                            'EM: лучший старт не совпадает с журналом.')
        _completion_close(out['best']['history'][-1], scores.max(), 'EM лучший результат')
    elif task in ('C3', 'C4'):
        if check_star(task, api, covariance) is False:
            raise ValueError(f'Проверьте решение {task} на малом примере.')
    else:
        raise ValueError(f'Неизвестное задание {task}.')


def check_completion(lab, namespace, answers, verbose=True):
    """Проверить семь выбранных заданий, актуальность экспериментов и тексты выводов."""
    report = dict(variant=lab.variant, complete=False, tasks=[], experiments=[], conclusions=[])
    selection = dict(id='VARIANT', ok=True, message=f'Вариант {lab.variant}')
    try:
        lab._check_selection(namespace)
    except Exception as error:
        selection.update(ok=False, message=_completion_error(error))
    report['selection'] = selection

    for task in lab.active_tasks:
        row = dict(id=task, ok=False, message=selection['message'])
        if selection['ok']:
            try:
                lab._check_selection(namespace)
                for name in TASK_FUNCTIONS[task]:
                    _completion_require(callable(namespace.get(name)), f'Допишите функцию {name}.')
                _completion_probe(task, namespace, lab.covariance)
                row.update(ok=True, message='Готово.')
            except Exception as error:
                row['message'] = _completion_error(error)
        report['tasks'].append(row)

    for block in ('A', 'B', 'C', 'star'):
        label = lab.star if block == 'star' else block
        row = dict(id=block, ok=False, message=selection['message'])
        if selection['ok']:
            try:
                lab._check_selection(namespace)
                _completion_require(block in lab._runs,
                                    lab._failures.get(block, f'Запустите эксперимент {label}.'))
                experiment, functions = lab._runs[block]
                for name, function in functions.items():
                    if namespace.get(name) is not function:
                        raise ValueError(f'Изменилась {name}. Повторите эксперимент {label}.')
                _completion_experiment(experiment)
                row.update(ok=True, message='Готово.')
            except Exception as error:
                row['message'] = _completion_error(error)
        report['experiments'].append(row)
        answer = answers.get(block) if isinstance(answers, dict) else None
        present = isinstance(answer, str) and bool(answer.strip())
        report['conclusions'].append(dict(id=block, ok=present,
            message='Готово.' if present else f'Добавьте наблюдение в ANSWERS["{block}"].'))

    report['complete'] = selection['ok'] and all(row['ok'] for key in ('tasks', 'experiments', 'conclusions')
                                                for row in report[key])
    if verbose:
        if not selection['ok']:
            print(selection['message'])
        elif report['complete']:
            print(f'Вариант {lab.variant}. Все семь заданий выполнены, эксперименты запущены и выводы заполнены.')
        else:
            ready = sum(row['ok'] for row in report['tasks'])
            print(f'Вариант {lab.variant}. Готово заданий: {ready} из 7.')
            for key, title in (('tasks', 'Задания'), ('experiments', 'Эксперименты'), ('conclusions', 'Выводы')):
                pending = [row for row in report[key] if not row['ok']]
                if pending:
                    print('\n' + title)
                    for row in pending:
                        label = lab.star if row['id'] == 'star' else row['id']
                        print(f'  {label}. {row["message"]}')
    return report

def collect_gmm_runs(X, initials, covariance, max_iter, tol, floor, fit):
    """Запустить переданную функцию и вернуть журнал и состояния в порядке стартов.

    При численном сбое соответствующее состояние равно None. Пустой список,
    разные K и ошибки в параметрах требуют исправления входных данных.
    """
    if not initials:
        raise ValueError("Передайте хотя бы один старт.")
    n_components = len(initials[0]["weights"])
    if any(len(initial["weights"]) != n_components for initial in initials):
        raise ValueError("Во всех стартах должно быть одинаковое число компонент.")
    runs, states = [], []
    for index, initial in enumerate(initials):
        try:
            state = fit(X, initial, covariance=covariance, max_iter=max_iter, tol=tol, floor=floor)
            score = float(state["history"][-1])
            if not np.isfinite(score):
                raise FloatingPointError("Неконечное итоговое логарифмическое правдоподобие.")
        except FloatingPointError as error:
            states.append(None)
            runs.append(dict(start=index, ok=False, log_likelihood=None,
                             converged=False, n_iter=None, error=str(error)))
        else:
            states.append(state)
            runs.append(dict(start=index, ok=True, log_likelihood=score,
                             converged=state["converged"], n_iter=state["n_iter"], error=None))
    return runs, states


"""Вводные рисунки R1. Для их построения достаточно данных из lab_support."""


def preview_base(task):
    """Вернуть вводный рисунок для задания или обзорный рисунок B."""
    drawings = {
        'A1': _preview_digit_examples,
        'A2': _preview_digit_neighbors,
        'B': _preview_digit_map,
        'B1K': _preview_seeds,
        'B2K': _preview_lloyd,
        'B1D': _preview_density,
        'B2D': _preview_border,
        'B1H': _preview_linkage,
        'B2H': _preview_tree,
        'C1': _preview_density_slice,
        'C2': _preview_starting_mixtures,
    }
    if task not in drawings:
        raise ValueError(f'Неизвестный вводный рисунок {task!r}')
    return drawings[task]()


def _preview_digit_examples():
    import matplotlib.pyplot as plt
    import numpy as np
    from lab_support import digits_data

    data = digits_data()
    train = data['train']
    ids = train[data['y'][train] == 2][:7]
    fig, axes = plt.subplots(1, len(ids), figsize=(8.5, 1.75), layout='constrained')
    for axis, idx in zip(axes, ids):
        axis.imshow(data['X'][idx].reshape(8, 8), cmap='gray_r', interpolation='nearest', vmin=0, vmax=1)
        axis.set_axis_off()
    fig.suptitle('Семь написаний двойки')
    return fig


def _preview_digit_neighbors():
    import matplotlib.pyplot as plt
    import numpy as np
    from lab_support import digits_data, pairwise_squared

    data = digits_data()
    train = data['train']
    query = int(data['val'][0])
    distances = pairwise_squared(data['X'][[query]], data['X'][train])[0]
    nearby = train[np.argsort(distances, kind='stable')[:5]]
    fig, axes = plt.subplots(1, 6, figsize=(8.5, 1.75), layout='constrained')
    for j, (axis, idx) in enumerate(zip(axes, [query, *nearby])):
        axis.imshow(data['X'][idx].reshape(8, 8), cmap='gray_r', interpolation='nearest', vmin=0, vmax=1)
        axis.set_title('Запрос' if j == 0 else f'Сосед {j}', fontsize=10)
        axis.set_axis_off()
    return fig


def _preview_digit_map():
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.offsetbox import AnnotationBbox, OffsetImage
    from lab_support import fixed_representation

    data = fixed_representation()
    ids = data['cluster_ids']
    coords = data['Z'][ids, :2]
    fig, ax = plt.subplots(figsize=(7, 3.9), layout='constrained')
    ax.scatter(*coords.T, s=14, color='#527686', alpha=0.68)
    directions = [(-1, 1), (-1, -1), (1, 1), (1, -1)]
    for dx, dy in directions:
        j = int(np.argmax(dx * coords[:, 0] + dy * coords[:, 1]))
        img = OffsetImage(data['X'][ids[j]].reshape(8, 8), cmap='gray_r', interpolation='nearest', zoom=3)
        img.image.set_clim(0, 1)
        ax.add_artist(AnnotationBbox(img, coords[j], xybox=(20 * dx, 12 * dy), boxcoords='offset points',
                                     bboxprops={'edgecolor':'#b4c1c6', 'linewidth':0.8},
                                     arrowprops={'arrowstyle':'-', 'color':'#3e5966', 'linewidth':1}))
    ax.margins(x=0.20, y=0.20)
    ax.set(xlabel='Первая координата PCA', ylabel='Вторая координата PCA', title='Одна точка — одно изображение')
    return fig


def _preview_axis(ax, left, right, ticks):
    ax.set(xlim=(left, right), ylim=(-0.34, 0.72), xticks=ticks, yticks=[])
    ax.spines[['left','right','top','bottom']].set_visible(False)
    ax.tick_params(axis='x', length=0, pad=-9)
    ax.axhline(0, color='#8a9aa3', linewidth=1, zorder=0)


def _preview_seeds():
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 2.1), layout='constrained')
    _preview_axis(ax, -0.44, 3.35, [0, 1, 2, 3])
    ax.scatter([0, 0, 1, 3], [0, .14, 0, 0], s=70, color='#28677a', zorder=3)
    ax.scatter([0], [0], marker='x', s=165, color='#a34528', linewidths=2.3, zorder=4)
    ax.annotate('Две строки с координатой 0', xy=(0, .14), xytext=(.22, .42),
                arrowprops={'arrowstyle':'-', 'color':'#607680'}, fontsize=10)
    ax.set_title('Первый центр отмечен крестиком')
    return fig


def _preview_lloyd():
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 1.8), layout='constrained')
    _preview_axis(ax, -0.55, 9.55, [0, 2, 9])
    ax.scatter([0, 2, 9], [0]*3, s=100, color='#28677a', label='Наблюдение')
    ax.scatter([0, 9], [0]*2, s=190, marker='x', linewidths=2.5, color='#cb783c', label='Начальный центр')
    ax.legend(loc='upper center', ncol=2, frameon=False)
    return fig


def _preview_density():
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from lab_support import cluster_probe

    X, _, _ = cluster_probe('D')
    fig, ax = plt.subplots(figsize=(8.3, 3.3), layout='constrained')
    ax.scatter(*X.T, c='#28677a', s=16, alpha=0.68)
    for j in (14, 160):
        ax.add_patch(Circle(X[j], radius=.4, facecolor='#e99553', edgecolor='#ad562b', alpha=.23, lw=2))
        ax.scatter(*X[j], c='#a34528', s=39, edgecolor='white', linewidth=.7)
    ax.set(aspect='equal', xlabel='Первая координата', ylabel='Вторая координата',
           title='Окрестности одинакового радиуса', xlim=(-.55, 4.45), ylim=(-1.15,1.15))
    return fig


def _preview_border():
    import matplotlib.pyplot as plt
    import numpy as np

    x = np.array([-1.7,-1.6,-1.5,-.9,0.,.9,1.5,1.6,1.7])
    fig, ax = plt.subplots(figsize=(8.0, 2.2), layout='constrained')
    _preview_axis(ax, -2, 2, [-1.5, -.9, 0, .9, 1.5])
    ax.axvspan(-1, 1, color='#edc799', alpha=.36)
    ax.vlines([-1, 1], -.07, .20, color='#ab622b', lw=1.2)
    ax.scatter(x[x!=0], np.zeros(8), s=58, c='#28677a', edgecolor='white', linewidth=.5)
    ax.scatter([0], [0], marker='D', s=88, c='#b85937')
    ax.text(0, .37, 'Окрестность точки в нуле', ha='center', color='#76431e')
    ax.set_title('Радиус 1, ядру нужны четыре наблюдения')
    return fig


def _preview_linkage():
    import matplotlib.pyplot as plt
    import numpy as np

    groups = {'A':([0.,.4,.8],[.2,.65,.09],'#28677a','o'),
              'B':([2.1],[.43],'#ae5a38','s'),
              'C':([4.1,4.65],[.25,.64],'#71669b','D')}
    fig, ax = plt.subplots(figsize=(7.5, 2.6), layout='constrained')
    for label,(x,y,color,marker) in groups.items():
        ax.scatter(x,y,c=color,s=68,marker=marker)
        ax.text(np.mean(x), max(y)+.12, label, ha='center', weight='bold', color=color)
    ax.set(xlim=(-.4, 5.05),ylim=(-.12,1),aspect='equal',xlabel='Первая координата',ylabel='Вторая координата')
    return fig


def _preview_tree():
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7., 2.05), layout='constrained')
    _preview_axis(ax, -.32, 2.32, [0, 1, 2])
    ax.scatter([0,1,2], [0]*3, s=85, c='#28677a')
    for value in [0,1,2]:
        ax.text(value, .23, f'Объект {value}', ha='center')
    ax.set_title('Исходные точки до первого слияния')
    return fig


def _preview_density_slice():
    import matplotlib.pyplot as plt
    import numpy as np

    x = np.linspace(-5.5,8.5,351)
    fig, ax = plt.subplots(figsize=(8.4, 3.1), layout='constrained')
    for center,color,label in [(-2.,'#28677a','Левая компонента'), (2.,'#b45a37','Правая компонента')]:
        weighted = .5 * np.exp(-.5*(x-center)**2)/(2*np.pi)
        ax.plot(x, weighted, color=color, linewidth=2.3,label=label)
    for letter,position in zip('ABC', [-2,0,8]):
        ax.plot(position,0,'o', c='#273843', zorder=3, ms=4.8)
        ax.annotate(letter, (position,0), xytext=(0,-12), textcoords='offset points', ha='center', weight='bold')
    ax.set(xlim=(-5.5,8.6),ylim=(-.019,.108),xlabel='Первая координата (вторая равна нулю)',
           ylabel='Вклад в плотность',yticks=[0,.03,.06,.09])
    ax.legend(loc='upper right', frameon=False, fontsize=9)
    return fig


def _preview_starting_mixtures():
    import matplotlib.pyplot as plt
    import numpy as np
    from lab_support import gmm_probe

    base, _, _, tr, _, _ = gmm_probe()
    X = base[tr]
    targets = [[(-3.,-1.1),(-3.,1.4)], [(-3.,-.8),(3.,1.2)]]
    fig, axes = plt.subplots(1,2,figsize=(8.0,3.05),sharex=True,sharey=True,layout='constrained')
    for number, (axis, targets_for_panel) in enumerate(zip(axes, targets), start=1):
        ids = [np.argmin(np.sum((X-np.asarray(p))**2,axis=1)) for p in targets_for_panel]
        axis.scatter(*X.T,s=10,color='#648796',alpha=.55)
        axis.scatter(*X[ids].T,marker='x',s=117,color='#ab431d',linewidth=2.8)
        axis.set(aspect='equal',xlabel='Первая координата',title=f'Старт {number}')
    axes[0].set_ylabel('Вторая координата')
    return fig


# Данные и рисунки звёздочных заданий. При сборке этот код входит в lab_support.py.

def _pixel_masks():
    grid = np.arange(8)
    return {'закрыт низ': np.broadcast_to(grid[:, None] < 4, (8, 8)).ravel(),
            'закрыта правая половина': np.broadcast_to(grid[None, :] < 4, (8, 8)).ravel()}


def _show_digit(ax, values):
    palette = plt.get_cmap('gray_r').copy()
    palette.set_bad('#b8d5db')
    ax.imshow(np.ma.masked_invalid(np.asarray(values).reshape(8, 8)), cmap=palette,
              interpolation='nearest', vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _scattered_labels():
    """Те же обучающие и проверочные объекты для каждого режима раскрытия."""
    rng = np.random.default_rng(904)
    means = np.array([[-1.65, -.4], [1.65, -.3], [0, 1.95]])
    scales = np.array([[1.0, .9], [1.0, .9], [1.05, .85]])
    y = np.repeat(np.arange(3), 125)
    X = rng.normal(means[y], scales[y])
    train, valid = train_test_split(np.arange(len(X)), test_size=.28, random_state=38, stratify=y)
    Xtr, ytr = X[train], y[train]
    d2 = pairwise_squared(Xtr, means)
    central = np.full(len(train), -1, dtype=int)
    overlap = central.copy()
    for component in range(3):
        rows = np.flatnonzero(ytr == component)
        # Для каждой порождающей компоненты раскрываем четыре близких к её
        # центру точки или четыре близких к биссектрисе с другим центром.
        near = rows[np.argsort(d2[rows, component], kind='stable')[:4]]
        central[near] = component
        candidates = np.setdiff1d(rows, near)
        own = d2[candidates, component]
        rival = np.min(np.delete(d2[candidates], component, axis=1), axis=1)
        boundary = candidates[np.argsort(np.abs(own - rival), kind='stable')[:4]]
        overlap[boundary] = component
    return Xtr, X[valid], y[valid], {'без меток': np.full(len(train), -1, int),
                                   'у центров': central, 'в перекрытии': overlap}


def preview_star(task):
    """Вводный рисунок: только исходные наблюдения и условие своей ветки."""
    if task == 'C3':
        data = digits_data()
        X = data['X'][data['val'][:3]]
        masks = _pixel_masks()
        fig, axes = plt.subplots(3, 3, figsize=(6.7, 5.3), layout='constrained')
        for row, x in enumerate(X):
            _show_digit(axes[row, 0], x)
            for col, visible in enumerate(masks.values(), start=1):
                _show_digit(axes[row, col], np.where(visible, x, np.nan))
        for ax, title in zip(axes[0], ['Исходная цифра', 'Закрыт низ', 'Закрыта правая половина']):
            ax.set_title(title, fontsize=10)
        fig.suptitle('Какую часть цифры видит модель? Закрытые пиксели выделены голубым')
        return fig
    if task == 'C4':
        X, _, _, modes = _scattered_labels()
        fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.6), sharex=True, sharey=True, layout='constrained')
        for ax, name in zip(axes, ('у центров', 'в перекрытии')):
            known = modes[name]
            ax.scatter(X[:, 0], X[:, 1], color='#bdcbd1', s=12, alpha=.65)
            for component in range(3):
                points = X[known == component]
                ax.scatter(points[:, 0], points[:, 1], color=COLORS[component], edgecolors='black',
                           linewidths=.5, s=38, label=f'z = {component}')
            ax.set(xlabel='координата 1', title=f'Известные назначения {name}')
        axes[0].set_ylabel('координата 2')
        axes[1].legend(fontsize=8)
        fig.suptitle('Одна обучающая выборка. В каждом режиме известны 12 назначений')
        return fig
    raise ValueError('Неизвестное задание со звёздочкой')


def _run_occluded(ns, covariance):
    data = digits_data()
    Xtr, truth = data['X'][data['train']], data['X'][data['val']]
    initial = initial_gmm(Xtr, 10, covariance, seed=17, floor=.003)
    fitted = ns['fit_gmm'](Xtr, initial, covariance, max_iter=70, floor=.003)
    train_mean = Xtr.mean(axis=0)
    fig, axes = plt.subplots(4, 6, figsize=(11.6, 6.7), layout='constrained')
    rows = []
    for m, (mask_name, visible) in enumerate(_pixel_masks().items()):
        observed = np.broadcast_to(visible, truth.shape).copy()
        query = np.where(observed, truth, np.nan)
        # Невидимые значения доступны только коду подсчёта ошибки и показа оригиналов.
        soft, completed = ns['infer_occluded'](query.copy(), observed.copy(), fitted['params'])
        baseline = np.where(observed, query, train_mean)
        err_mixture = np.square(completed[:, ~visible] - truth[:, ~visible]).mean(axis=1)
        err_mean = np.square(baseline[:, ~visible] - truth[:, ~visible]).mean(axis=1)
        rows.append({'маска': mask_name, 'validation': len(truth), 'скрытых пикселей': int((~visible).sum()),
                     'MSE смеси': float(err_mixture.mean()), 'MSE среднего': float(err_mean.mean()),
                     'доля изображений с меньшей MSE у смеси': float(np.mean(err_mixture < err_mean))})
        for j in range(3):
            col = 3*m+j
            for ax, x in zip(axes[:, col], (query[j], baseline[j], completed[j], truth[j])):
                _show_digit(ax, x)
            axes[0, col].set_title(f'id {data["val"][j]}\n' + ('закрыт низ' if m == 0 else 'закрыто справа'), fontsize=9)
            axes[2, col].set_xlabel(f'max r = {np.max(soft[j]):.2f}', fontsize=8)
    for ax, title in zip(axes[:, 0], ('Видно', 'Среднее train', 'Смесь', 'Оригинал')):
        ax.set_ylabel(title, fontsize=10)
    fig.suptitle('Восстановление по видимой части. Те же три объекта и две маски')
    print_table(rows, title='C3. Ошибка на скрытых пикселях всех проверочных цифр')
    return {'task': 'C3', 'covariance': covariance, 'rows': rows, 'figures': [('star_hidden', fig)]}


def _run_semisupervised(ns, covariance):
    X, Xval, truth, modes = _scattered_labels()
    starts = [initial_gmm(X, 3, covariance, seed=s, floor=.01) for s in (4, 13, 91)]
    rows, best_by = [], {}
    for name, known in modes.items():
        candidates = []
        for start, params in enumerate(starts):
            # Каждый запуск получает отдельную копию одного и того же набора стартов.
            initial = {key: arr.copy() for key, arr in params.items()}
            try:
                if name == 'без меток':
                    fit = ns['fit_gmm'](X, initial, covariance, max_iter=85, floor=.01)
                else:
                    fit = ns['fit_semisupervised'](X, known.copy(), initial, covariance, max_iter=85, floor=.01)
                final = float(fit['history'][-1])
                if not np.isfinite(final):
                    raise FloatingPointError('Неконечное итоговое значение цели')
            except FloatingPointError as error:
                rows.append({'открытые метки': name, 'старт': start, 'train L': None, 'ARI validation': None,
                             'среднее log p validation': None, 'причина': str(error)})
                continue
            val_soft, val_logp = ns['e_step'](Xval, fit['params'])
            predicted = np.argmax(val_soft, axis=1)
            rows.append({'открытые метки': name, 'старт': start, 'train L': final,
                         'ARI validation': float(adjusted_rand_score(truth, predicted)),
                         'среднее log p validation': float(np.mean(val_logp)),
                         'причина': 'сходимость' if fit['converged'] else 'лимит обновлений'})
            candidates.append((final, start, predicted))
        if not candidates:
            raise RuntimeError('Все старты завершились численной ошибкой в режиме «'+name+'»')
        best_by[name] = max(candidates, key=lambda result: result[0])
    fig, axes = plt.subplots(1, 4, figsize=(13.1, 3.2), sharex=True, sharey=True, layout='constrained')
    scatter_groups(axes[0], Xval, truth, 'Источник генератора')
    for ax, (name, (_, start, predicted)) in zip(axes[1:], best_by.items()):
        scatter_groups(ax, Xval, predicted, name + f'\nстарт {start}')
    fig.suptitle('Проверочные объекты. Цвет — номер источника или компоненты модели')
    print_table(rows, title='C4. Общие начальные параметры и одни и те же проверочные объекты')
    print('Лучший старт по train L выбран внутри своего режима. Для сравнения разных режимов смотрите общие показатели validation.')
    return {'task': 'C4', 'covariance': covariance, 'rows': rows,
            'best_start': {key: value[1] for key, value in best_by.items()},
            'figures': [('star_revealed', fig)]}


def run_star(task, ns, covariance, show=True):
    if task == 'C3':
        result = _run_occluded(ns, covariance)
    elif task == 'C4':
        result = _run_semisupervised(ns, covariance)
    else:
        raise ValueError('Неизвестное задание со звёздочкой')
    finish_figures(result['figures'], show)
    return result


def check_star(task, ns, covariance):
    """Короткие примеры. Успех возвращает None, ошибку сопровождает подсказка."""
    if task == 'C3':
        model = dict(weights=np.array([.75, .25]), means=np.array([[0., 1.], [2., 5.]]),
                     variances=np.ones((2, 2)))
        X = np.array([[2., np.nan], [np.nan, 3.], [np.nan, np.nan], [1., 3.]])
        visible = np.isfinite(X)
        soft, completed = ns['infer_occluded'](X.copy(), visible.copy(), model)
        left = 3*np.exp(-2) / (1 + 3*np.exp(-2))
        expected_soft = np.array([[left, 1-left], [.75, .25], [.75, .25], [.75, .25]])
        assert np.shape(soft) == (4, 2) and np.allclose(soft, expected_soft), 'Проверьте вероятности по видимым координатам и случай пустой маски.'
        target = np.array([[2, left + 5*(1-left)], [.5, 3], [.5, 2], [1, 3]])
        assert np.shape(completed) == (4, 2) and np.allclose(completed, target), 'Сохраните видимые значения и восстановите скрытые с учётом вероятностей компонент.'
        other_soft, other_image = ns['infer_occluded'](np.where(visible, X, -231.0), visible.copy(), model)
        assert np.allclose(soft, other_soft) and np.allclose(completed, other_image), 'Подстановка под маской повлияла на результат.'
        return
    if task == 'C4':
        model = dict(weights=np.array([.3, .7]), means=np.array([[-1.], [1.]]), variances=np.ones((2, 1)))
        X = np.array([[0.], [0.], [-900.]])
        soft, log_obs = ns['semi_state'](X, np.array([-1, 0, 1]), model)
        assert np.shape(soft) == (3, 2) and np.allclose(soft, [[.3, .7], [1, 0], [0, 1]]), 'Проверьте назначения известных и неизвестных объектов.'
        mid = -.5*(np.log(2*np.pi)+1)
        far = -.5*(np.log(2*np.pi)+901**2)
        assert np.shape(log_obs) == (3,) and np.allclose(log_obs, [mid, mid+np.log(.3), far+np.log(.7)]), 'Проверьте вклад известного номера в цель, в том числе для далёкого объекта.'
        X = np.array([[-3.], [-1.], [1.], [3.]])
        known = np.array([0, 0, 1, 1])
        fit = ns['fit_semisupervised'](X, known, model, covariance, max_iter=1)
        assert np.allclose(fit['params']['means'], [[-2.], [2.]]) and fit['n_iter'] == 1, 'Проверьте, какие назначения получает M-шаг, когда известны все метки.'
        _, final_log = ns['semi_state'](X, known, fit['params'])
        assert len(fit['history']) == 2 and np.isclose(fit['history'][-1], final_log.sum()), 'Пересчитайте последнюю запись истории по итоговым параметрам и известным меткам.'
        return
    raise ValueError('Неизвестное задание со звёздочкой')


_READING_HTML = {'theory-A': '<h2>Что остаётся от цифры после сжатия?</h2><p>Для алгоритма изображение — это вектор <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>x</mi><mi>i</mi></msub><annotation encoding="application/x-tex">x_i</annotation></semantics></math> из 64 значений яркости. В матрице <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>X</mi><annotation encoding="application/x-tex">X</annotation></semantics></math> одна строка соответствует одному изображению, а один столбец — одному пикселю. Вектор средних яркостей обозначим через <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>μ</mi><annotation encoding="application/x-tex">\\mu</annotation></semantics></math>. Если расположить его значения на сетке <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>8</mn><mo>×</mo><mn>8</mn></mrow><annotation encoding="application/x-tex">8\\times8</annotation></semantics></math>, получится среднее изображение обучающей выборки.</p>\n<p>PCA ищет направление, вдоль которого разброс изображений относительно среднего особенно велик. Затем ищет следующее такое направление среди перпендикулярных первому. Дисперсию вдоль оси <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>j</mi><annotation encoding="application/x-tex">j</annotation></semantics></math> обозначим через <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>λ</mi><mi>j</mi></msub><annotation encoding="application/x-tex">\\lambda_j</annotation></semantics></math>. Первые <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>q</mi><annotation encoding="application/x-tex">q</annotation></semantics></math> осей дают новое представление изображения из <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>q</mi><annotation encoding="application/x-tex">q</annotation></semantics></math> координат.</p>', 'theory-B': '<h2>Что алгоритм считает кластером?</h2><p>Для k-means точки образуют <strong>кластер (группу)</strong> вокруг общего центра. Для DBSCAN важна связность плотных участков, поэтому кластер может вытянуться вдоль дуги. В иерархической кластеризации состав кластера зависит от того, какие слияния уже произошли. Метки цифр понадобятся после обучения, когда вы будете разбираться, какие объекты оказались вместе.</p>', 'theory-C': '<h2>Что гауссовская смесь может сказать об изображении?</h2><p>У компоненты <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> есть вес <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>π</mi><mi>k</mi></msub><annotation encoding="application/x-tex">\\pi_k</annotation></semantics></math>, центр <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>μ</mi><mi>k</mi></msub><annotation encoding="application/x-tex">\\mu_k</annotation></semantics></math> и ковариация <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>Σ</mi><mi>k</mi></msub><annotation encoding="application/x-tex">\\Sigma_k</annotation></semantics></math>, которая описывает разброс. Плотность в точке <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>x</mi><annotation encoding="application/x-tex">x</annotation></semantics></math> складывается из вкладов всех компонент:</p>\n<p><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>p</mi><mi>θ</mi></msub><mrow><mo stretchy="true" form="prefix">(</mo><mi>x</mi><mo stretchy="true" form="postfix">)</mo></mrow><mo>=</mo><munderover><mo>∑</mo><mrow><mi>k</mi><mo>=</mo><mn>1</mn></mrow><mi>K</mi></munderover><msub><mi>π</mi><mi>k</mi></msub><mspace width="0.167em"></mspace><mi>𝒩</mi><mrow><mo stretchy="true" form="prefix">(</mo><mi>x</mi><mo>∣</mo><msub><mi>μ</mi><mi>k</mi></msub><mo>,</mo><msub><mi>Σ</mi><mi>k</mi></msub><mo stretchy="true" form="postfix">)</mo></mrow><mi>.</mi></mrow><annotation encoding="application/x-tex">p_\\theta(x)=\\sum_{k=1}^{K}\\pi_k\\,\\mathcal N(x\\mid\\mu_k,\\Sigma_k).</annotation></semantics></math></p>\n<p>Когда <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>x</mi><mi>i</mi></msub><annotation encoding="application/x-tex">x_i</annotation></semantics></math> уже известно, можно оценить, насколько вероятно, что оно пришло из компоненты <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math>. Обозначим эту условную вероятность через <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>r</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><annotation encoding="application/x-tex">r_{ik}</annotation></semantics></math>. Таким образом, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>p</mi><mi>θ</mi></msub><mrow><mo stretchy="true" form="prefix">(</mo><msub><mi>x</mi><mi>i</mi></msub><mo stretchy="true" form="postfix">)</mo></mrow></mrow><annotation encoding="application/x-tex">p_\\theta(x_i)</annotation></semantics></math> характеризует точку относительно всей смеси, а строка <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>r</mi><mrow><mi>i</mi><mn>1</mn></mrow></msub><mo>,</mo><mi>…</mi><mo>,</mo><msub><mi>r</mi><mrow><mi>i</mi><mi>K</mi></mrow></msub></mrow><annotation encoding="application/x-tex">r_{i1},\\ldots,r_{iK}</annotation></semantics></math> распределяет её принадлежность между компонентами. В EM обе величины зависят от текущих параметров модели. Эти обозначения используются в лекции 12, на слайдах 24–27.</p>', 'caption-B': '<p>Каждая точка на рисунке — одно изображение цифры. Рядом с несколькими точками показаны сами изображения. Вы видите первые две координаты PCA. В эксперименте алгоритм измеряет расстояния по восьми.</p>', 'A1': '<h3>A1. Найдите главные направления</h3><p>В <code>fit_pca</code> вычтите среднее обучающее изображение из каждой строки <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>X</mi><annotation encoding="application/x-tex">X</annotation></semantics></math> и найдите главные направления с помощью <strong>сокращённого сингулярного разложения (SVD)</strong>. Главные направления задаются правыми сингулярными векторами. Если <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>σ</mi><mi>j</mi></msub><annotation encoding="application/x-tex">\\sigma_j</annotation></semantics></math> — соответствующее сингулярное число, а <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>n</mi><annotation encoding="application/x-tex">n</annotation></semantics></math> — число обучающих изображений, то <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>λ</mi><mi>j</mi></msub><mo>=</mo><msubsup><mi>σ</mi><mi>j</mi><mn>2</mn></msubsup><mi>/</mi><mi>n</mi></mrow><annotation encoding="application/x-tex">\\lambda_j=\\sigma_j^2/n</annotation></semantics></math>.</p>\n<p>Сохраните среднее, направления, их дисперсии и долю общей дисперсии, которая приходится на каждое направление. В <code>choose_q</code> найдите наименьшее <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>q</mi><annotation encoding="application/x-tex">q</annotation></semantics></math>, при котором сохранённые оси вместе объясняют заданную долю дисперсии.</p>\n<p><strong>Где это разобрано.</strong> Почему правые сингулярные векторы задают оси PCA и откуда берётся квадрат сингулярного числа, показано в <a href="https://drive.google.com/file/d/1zIJPdbAZQAaUW8fLb19pVIK9x1c15mF7/view">лекции 10, слайд 77, приложение A11 «SVD: оси из матрицы данных»</a>. Дополнительное чтение — <a href="https://github.com/probml/pml-book/releases/download/2025-04-18/book1.pdf#page=693">К. Мёрфи, <em>Probabilistic Machine Learning: An Introduction</em>, §20.1.3.3 «Computing PCA using SVD», с. 663</a>.</p><details><summary>Формат результата</summary><p><code>fit_pca(X)</code> возвращает словарь. Среднее <code>mean</code> имеет форму <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="true" form="prefix">(</mo><mi>d</mi><mo>,</mo><mo stretchy="true" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(d,)</annotation></semantics></math>, матрица направлений <code>components</code> — <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="true" form="prefix">(</mo><mi>r</mi><mo>,</mo><mi>d</mi><mo stretchy="true" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(r,d)</annotation></semantics></math>, где <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>r</mi><mo>=</mo><mo>min</mo><mrow><mo stretchy="true" form="prefix">(</mo><mi>n</mi><mo>,</mo><mi>d</mi><mo stretchy="true" form="postfix">)</mo></mrow></mrow><annotation encoding="application/x-tex">r=\\min(n,d)</annotation></semantics></math>. Дисперсии <code>variance</code> и их доли <code>ratio</code> имеют форму <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="true" form="prefix">(</mo><mi>r</mi><mo>,</mo><mo stretchy="true" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(r,)</annotation></semantics></math>. Направления идут по убыванию дисперсии, знак оси можно выбрать произвольно. Для нулевого спектра запишите в <code>ratio</code> нули.</p>\n<p><code>choose_q(model, retained=0.9)</code> возвращает целое <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>q</mi><mo>≥</mo><mn>1</mn></mrow><annotation encoding="application/x-tex">q\\geq1</annotation></semantics></math>. Допустимый порог удовлетворяет <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>0</mn><mo>&lt;</mo><mtext mathvariant="monospace">𝚛𝚎𝚝𝚊𝚒𝚗𝚎𝚍</mtext><mo>≤</mo><mn>1</mn></mrow><annotation encoding="application/x-tex">0&lt;\\texttt{retained}\\leq1</annotation></semantics></math>. При неверном пороге или нулевой общей дисперсии выдайте <code>ValueError</code>.</p></details>', 'caption-A1': '<i><p>На рисунке несколько написаний одной цифры. Каждое изображение состоит из <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>8</mn><mo>×</mo><mn>8</mn></mrow><annotation encoding="application/x-tex">8\\times8</annotation></semantics></math> пикселей. Посмотрите, что происходит с соседними пикселями, когда штрих смещается вправо или становится толще.</p></i>', 'A2': '<h3>A2. Сожмите изображение и найдите его соседей</h3><p>В <code>project_pca</code> выразите изображение в координатах первых <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>q</mi><annotation encoding="application/x-tex">q</annotation></semantics></math> осей. Для новых изображений используйте среднее и оси, найденные на обучающей выборке. Добавьте режим <code>whiten=True</code>. В нём координата вдоль оси <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>j</mi><annotation encoding="application/x-tex">j</annotation></semantics></math> измеряется в единицах её стандартного отклонения.</p>\n<p>В <code>restore_pca</code> восстановите изображение по сохранённым координатам. Учтите режим, в котором была сделана проекция. Затем запустите эксперимент. В нём <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>q</mi><annotation encoding="application/x-tex">q</annotation></semantics></math> управляет представлением изображения, а <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> задаёт число соседей, которые голосуют за ответ kNN.</p><details><summary>Формат результата</summary><p><code>project_pca</code> возвращает массив формы <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="true" form="prefix">(</mo><mi>n</mi><mo>,</mo><mi>q</mi><mo stretchy="true" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(n,q)</annotation></semantics></math>, <code>restore_pca</code> — <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="true" form="prefix">(</mo><mi>n</mi><mo>,</mo><mi>d</mi><mo stretchy="true" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(n,d)</annotation></semantics></math>. При восстановлении определите <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>q</mi><annotation encoding="application/x-tex">q</annotation></semantics></math> по числу столбцов <code>Z</code>. Для whitening масштаб оси равен <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msqrt><mrow><mo>max</mo><mrow><mo stretchy="true" form="prefix">(</mo><msub><mi>λ</mi><mi>j</mi></msub><mo>,</mo><mtext mathvariant="monospace">𝚏𝚕𝚘𝚘𝚛</mtext><mo stretchy="true" form="postfix">)</mo></mrow></mrow></msqrt><annotation encoding="application/x-tex">\\sqrt{\\max(\\lambda_j,\\texttt{floor})}</annotation></semantics></math>. Если <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>q</mi><annotation encoding="application/x-tex">q</annotation></semantics></math> вне диапазона от 1 до <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>r</mi><annotation encoding="application/x-tex">r</annotation></semantics></math> или <code>floor</code> неположительно, выдайте <code>ValueError</code>.</p>\n<p>MSE в таблице — средний квадрат ошибки в расчёте на один пиксель. Доля верных ответов kNN вычисляется на тех же проверочных изображениях. Настройки выбираются по validation.</p></details>', 'caption-A2': '<i><p>Слева показана цифра из проверочной выборки. Справа — ближайшие к ней обучающие изображения, если измерять расстояние по всем 64 пикселям. После сжатия вы снова увидите эту цифру и её соседей.</p></i>', 'A2-after': '<h3>После эксперимента</h3><p><strong>Для чего вы бы использовали сжатые координаты?</strong> Представьте две задачи. В первой из сохранённых чисел нужно восстановить изображение для человека. Во второй по ним нужно найти похожие цифры для классификатора. Какое представление вы выбрали бы для каждой задачи? Начните с того, что в каждой из них означает «хорошо сохранили цифру». Затем найдите в своём эксперименте свидетельства в пользу выбора. Решения для двух задач могут совпасть или различаться.</p>\n<p><strong>Как понять, что именно повлияло на результат?</strong> Выберите наблюдение, которое вам хотелось бы объяснить. Подберите сравнение, где можно отделить интересующее вас изменение от остальных настроек. Объясните, почему выбранные запуски сопоставимы. Посмотрите, видно ли то же явление на отдельных изображениях и согласуется ли оно с результатом на всей выборке.</p>\n<p><strong>Где заканчивается ваше объяснение?</strong> Вернитесь к искусственному примеру с известными классами. Перенеслась бы на него рекомендация, которую вы дали для Digits? Покажите, какое свойство данных здесь существенно. Если рекомендация сохранилась, опишите изменение в данных, при котором вы ожидали бы другого результата.</p>', 'B1K': '<h3>B1K. Выберите начальные центры</h3><p>В <code>kmeans_plus_plus</code> выберите первый центр равновероятно из строк <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>X</mi><annotation encoding="application/x-tex">X</annotation></semantics></math>. Каждый следующий центр выбирайте с вероятностью, пропорциональной квадрату расстояния до ближайшего уже выбранного центра. Используйте переданный <code>rng</code>, чтобы выбор можно было воспроизвести. <a href="https://drive.google.com/file/d/1TSdu3UxwxDDhTJkr98JjsQf5t1Ejxoms/view">Лекция 11, слайды 24–25</a> · <a href="https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf#page=3">Д. Артур и С. Васильвицкий, <em>k-means++: The Advantages of Careful Seeding</em>, §2.2</a>.</p><details><summary>Формат результата</summary><p><code>kmeans_plus_plus(X, K, rng)</code> возвращает <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>K</mi><annotation encoding="application/x-tex">K</annotation></semantics></math> строк выборки в матрице <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="true" form="prefix">(</mo><mi>K</mi><mo>,</mo><mi>d</mi><mo stretchy="true" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(K,d)</annotation></semantics></math>. <code>pairwise_squared</code> уже даёт квадраты расстояний. Требуется <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>1</mn><mo>≤</mo><mi>K</mi><mo>≤</mo></mrow><annotation encoding="application/x-tex">1\\leq K\\leq</annotation></semantics></math> числу различных строк, иначе выдайте <code>ValueError</code>. При допустимом <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>K</mi><annotation encoding="application/x-tex">K</annotation></semantics></math> нулевая или неконечная сумма весов перед нормировкой означает численный сбой (<code>FloatingPointError</code>).</p></details>', 'caption-B1K': '<i><p>На оси расположены наблюдения <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>0</mn><mo>,</mo><mn>0</mn><mo>,</mo><mn>1</mn><mo>,</mo><mn>3</mn></mrow><annotation encoding="application/x-tex">0,0,1,3</annotation></semantics></math>. Первый центр оказался в нуле. У каких точек теперь есть шанс стать вторым центром? Как этот шанс связан с расстоянием до нуля?</p></i>', 'B2K': '<h3>B2K. Проследите за движением центров</h3><p>В <code>kmeans_lloyd</code> реализуйте итерации Ллойда. Значение, за которым вы будете следить, — сумма квадратов расстояний от точек до ближайших центров:</p>\n<p><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>J</mi><mo>=</mo><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover><munder><mo>min</mo><mrow><mn>1</mn><mo>≤</mo><mi>j</mi><mo>≤</mo><mi>K</mi></mrow></munder><mo stretchy="false" form="prefix">∥</mo><msub><mi>x</mi><mi>i</mi></msub><mo>−</mo><msub><mi>c</mi><mi>j</mi></msub><msup><mo stretchy="false" form="postfix">∥</mo><mn>2</mn></msup><mi>.</mi></mrow><annotation encoding="application/x-tex">J=\\sum_{i=1}^{n}\\min_{1\\leq j\\leq K}\\lVert x_i-c_j\\rVert^2.</annotation></semantics></math></p>\n<p>Сохраните <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>J</mi><annotation encoding="application/x-tex">J</annotation></semantics></math> для исходных центров и после каждого обновления. Если кластер опустел, сохраните его прежний центр. При равных расстояниях используйте меньший индекс. По завершении метки точек должны соответствовать последним центрам.</p><details><summary>Формат результата</summary><p>Верните словарь с <code>centers</code> формы <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="true" form="prefix">(</mo><mi>K</mi><mo>,</mo><mi>d</mi><mo stretchy="true" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(K,d)</annotation></semantics></math>, целыми <code>labels</code> формы <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="true" form="prefix">(</mo><mi>n</mi><mo>,</mo><mo stretchy="true" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(n,)</annotation></semantics></math>, <code>history</code>, <code>n_iter</code> и <code>converged</code>. Длина <code>history</code> равна <code>n_iter + 1</code>. Условие сходимости выполнено, когда максимальная длина сдвига одного центра не превышает <code>tol</code>. Если исчерпан только лимит <code>max_iter</code>, <code>converged=False</code>.</p></details>', 'caption-B2K': '<i><p>Кружками отмечены точки <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>0</mn><mo>,</mo><mn>2</mn><mo>,</mo><mn>9</mn></mrow><annotation encoding="application/x-tex">0,2,9</annotation></semantics></math>, крестиками — начальные центры <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0</mn><annotation encoding="application/x-tex">0</annotation></semantics></math> и <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9</mn><annotation encoding="application/x-tex">9</annotation></semantics></math>. Где окажется каждый крестик после первого обновления?</p></i>', 'B2K-after': '<h3>После эксперимента</h3><p>Для следующего запуска на похожих данных вам нужно выбрать способ инициализации. Что в серии проведённых запусков влияет на ваше решение? Выберите сравнение, которое позволяет обсуждать сам способ выбора центров. Объясните, насколько типично для всей серии то, что вы увидели в выбранном примере.</p>\n<p>Рассмотрите один из полученных кластеров. По какому свойству изображений вы сами дали бы ему название? Насколько это описание согласуется с тем, что оптимизирует k-means? С помощью контрольного облака или галереи цифр разберите, какую проблему можно объяснить выбором начальных центров, а какая могла бы сохраниться даже после удачного старта.</p>', 'B1D': '<h3>B1D. Найдите ядра кластеров</h3><p>Окрестность радиуса <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>ε</mi><annotation encoding="application/x-tex">\\varepsilon</annotation></semantics></math> включает саму точку и все наблюдения на расстоянии не больше <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>ε</mi><annotation encoding="application/x-tex">\\varepsilon</annotation></semantics></math>. Если в ней хотя бы <code>min_samples</code> наблюдений, точку называют <strong>ядром</strong>. Совпадающие строки с разными индексами считаются отдельными наблюдениями.</p>\n<p>В <code>density_graph</code> найдите соседей каждой точки и отметьте ядра. В <code>core_components</code> найдите компоненты связности среди соседних ядер. Метки всех остальных точек на этом шаге равны <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>−</mi><mn>1</mn></mrow><annotation encoding="application/x-tex">-1</annotation></semantics></math>.</p><details><summary>Формат результата</summary><p><code>density_graph</code> возвращает пару <code>(neighbors, core)</code>. В <code>neighbors</code> хранится по одномерному массиву индексов на точку, <code>core</code> — булева маска длины <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>n</mi><annotation encoding="application/x-tex">n</annotation></semantics></math>. Требуются положительное <code>eps</code> и целое <code>min_samples</code> от 1. Можно хранить полную матрицу расстояний.</p>\n<p><code>core_components</code> возвращает целые метки формы <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="true" form="prefix">(</mo><mi>n</mi><mo>,</mo><mo stretchy="true" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(n,)</annotation></semantics></math>. Присваивайте номера с нуля, начиная новый обход с наименьшего индекса ещё не посещённого ядра.</p></details>', 'caption-B1D': '<i><p>На рисунке два плотных скопления и кольцо из редко расставленных точек. Вокруг нескольких точек проведены окружности одного радиуса. Одинаковый радиус охватывает в этих местах разное число наблюдений.</p></i>', 'B2D': '<h3>B2D. Присоедините границу</h3><p>В <code>attach_border</code> присоедините граничные точки к уже найденным кластерам. Если точка соседствует с ядрами разных кластеров, отметьте назначение как неоднозначное и выберите меньшую метку. Если соседних ядер нет, точка останется шумом. При присоединении границы сохраняйте кластеры ядер, найденные в B1.</p><details><summary>Формат результата</summary><p>Верните словарь с целыми <code>labels</code> и булевыми <code>core</code>, <code>ambiguous</code>. Все три массива имеют длину <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>n</mi><annotation encoding="application/x-tex">n</annotation></semantics></math>. Исходные метки ядер и маску <code>core</code> сохраните. Неоднозначное назначение возможно только у точки, которая сама не является ядром. Для шума используйте метку <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>−</mi><mn>1</mn></mrow><annotation encoding="application/x-tex">-1</annotation></semantics></math>.</p>\n<p>Покрытие в таблице — доля точек, попавших в кластеры. Силуэт рассчитан по покрытым точкам, если число кластеров лежит от двух до числа покрытых точек минус один.</p></details>', 'caption-B2D': '<i><p>Выделенная точка лежит между двумя плотными участками. В её окрестность попадают ядра с обеих сторон, хотя сама она ядром не стала. Какую часть разбиения можно однозначно восстановить по этому рисунку?</p></i>', 'B2D-after': '<h3>После эксперимента</h3><p>Какое разбиение вы показали бы человеку, который хочет понять структуру этой выборки? Обоснуйте выбор через судьбу самих объектов. Какие соседства алгоритм сохранил? Какие объекты оставил за пределами кластеров? Решите, какие из этих свойств существенны для вашего объяснения.</p>\n<p>Найдите результат, о котором легко составить неполное впечатление по одному рисунку или показателю. Что вы посмотрели дополнительно и изменило ли это вашу оценку? Проверьте свой довод на данных другой формы или плотности. При каких условиях вы продолжили бы подбирать радиус, а при каких пересмотрели бы выбор самого алгоритма?</p>', 'B1H': '<h3>B1H. Определите расстояние после слияния</h3><p>В <code>linkage_update</code> реализуйте три правила связи. В <code>single</code> расстояние между кластерами задаёт ближайшая пара объектов, в <code>complete</code> — самая далёкая. В <code>average</code> все пары объектов из двух сравниваемых кластеров вносят одинаковый вклад. Используйте это определение, чтобы пересчитать расстояния после слияния кластеров разного размера.</p><details><summary>Формат результата</summary><p><code>da</code> и <code>db</code> — векторы расстояний от <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>A</mi><annotation encoding="application/x-tex">A</annotation></semantics></math> и <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>B</mi><annotation encoding="application/x-tex">B</annotation></semantics></math> до остальных кластеров в одном порядке. <code>na</code> и <code>nb</code> — числа объектов в <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>A</mi><annotation encoding="application/x-tex">A</annotation></semantics></math> и <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>B</mi><annotation encoding="application/x-tex">B</annotation></semantics></math>. Верните вектор расстояний той же формы. Исходное расстояние между объектами — евклидово.</p></details>', 'caption-B1H': '<i><p>На рисунке кластеры <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>A</mi><annotation encoding="application/x-tex">A</annotation></semantics></math>, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>B</mi><annotation encoding="application/x-tex">B</annotation></semantics></math> и <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>C</mi><annotation encoding="application/x-tex">C</annotation></semantics></math>. В <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>A</mi><annotation encoding="application/x-tex">A</annotation></semantics></math> больше точек, чем в <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>B</mi><annotation encoding="application/x-tex">B</annotation></semantics></math>. Представьте, что <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>A</mi><annotation encoding="application/x-tex">A</annotation></semantics></math> и <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>B</mi><annotation encoding="application/x-tex">B</annotation></semantics></math> объединились. Как их прежние расстояния до <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>C</mi><annotation encoding="application/x-tex">C</annotation></semantics></math> участвуют в новом расстоянии?</p></i>', 'B2H': '<h3>B2H. Постройте дерево слияний</h3><p>В <code>agglomerate</code> начните с отдельных объектов и постройте дерево последовательных слияний. После каждого слияния используйте <code>linkage_update</code>. Сохраните, какие кластеры объединились, на каком расстоянии это произошло и сколько объектов вошло в новый кластер.</p>\n<p>В <code>cut_tree</code> получите из готового дерева разбиение на заданное число кластеров <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>K</mi><annotation encoding="application/x-tex">K</annotation></semantics></math>. Одна и та же история слияний должна позволять менять <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>K</mi><annotation encoding="application/x-tex">K</annotation></semantics></math> без повторного обучения.</p><details><summary>Формат результата</summary><p>Матрица <code>Z</code> имеет форму <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="true" form="prefix">(</mo><mi>n</mi><mo>−</mo><mn>1</mn><mo>,</mo><mn>4</mn><mo stretchy="true" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(n-1,4)</annotation></semantics></math>. В строке <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>t</mi><annotation encoding="application/x-tex">t</annotation></semantics></math> запишите <code>[a, b, height, size]</code> при <code>a &lt; b</code>. Номера листьев идут от 0 до <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>n</mi><mo>−</mo><mn>1</mn></mrow><annotation encoding="application/x-tex">n-1</annotation></semantics></math>, номер нового кластера равен <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>n</mi><mo>+</mo><mi>t</mi></mrow><annotation encoding="application/x-tex">n+t</annotation></semantics></math>. Из пар с одинаковым минимальным расстоянием выбирайте лексикографически первую пару <code>(a, b)</code>.</p>\n<p><code>cut_tree</code> возвращает целый вектор длины <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>n</mi><annotation encoding="application/x-tex">n</annotation></semantics></math>. Нумеруйте кластеры с нуля в порядке возрастания наименьшего индекса объекта в каждом. Допустимые значения <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>K</mi><annotation encoding="application/x-tex">K</annotation></semantics></math> лежат от 1 до <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>n</mi><annotation encoding="application/x-tex">n</annotation></semantics></math>.</p></details>', 'caption-B2H': '<i><p>На оси три точки с координатами <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>0</mn><mo>,</mo><mn>1</mn><mo>,</mo><mn>2</mn></mrow><annotation encoding="application/x-tex">0,1,2</annotation></semantics></math>. Сразу две пары претендуют на первое слияние. Если сохранить только высоту этого слияния, какую информацию мы потеряем?</p></i>', 'B2H-after': '<h3>После эксперимента</h3><p>Выберите фрагмент разбиения, для которого вам интересно объяснить, почему объекты оказались вместе или разошлись. Могло ли это произойти из-за самого правила связи? Из-за того, где вы остановили слияния? Подберите в эксперименте сравнения, которые помогут различить эти объяснения.</p>\n<p>Какое правило вы бы рекомендовали для данных выбранной вами формы? Сопоставьте своё представление о естественном кластере с тем, какие расстояния использует правило. Найдите пример, на котором ваша рекомендация выглядит убедительно, и опишите данные, на которых она вызвала бы у вас сомнение.</p>', 'C1': '<h3>C1. Оцените принадлежности и параметры смеси</h3><p><strong><code>e_step</code>.</strong> Даны точки и параметры смеси. Для каждой точки определите вероятность принадлежности к каждой компоненте и логарифм плотности всей смеси. Реализация должна работать и для точек, далёких от всех центров. Вам доступны <code>log_gaussian</code> и <code>logsumexp</code>.</p>\n<p><strong><code>m_step</code>.</strong> Теперь даны точки и таблица <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>r</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><annotation encoding="application/x-tex">r_{ik}</annotation></semantics></math>. Найдите веса, центры и дисперсии компонент, которые лучше всего описывают выборку при этих фиксированных принадлежностях. Объект может вносить вклад сразу в несколько компонент. Чем больше его <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>r</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><annotation encoding="application/x-tex">r_{ik}</annotation></semantics></math>, тем сильнее он влияет на параметры компоненты <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math>.</p>\n<p>В варианте <code>diag</code> у компоненты своя дисперсия по каждому признаку. В варианте <code>spherical</code> у каждой компоненты одна дисперсия, общая для всех её направлений. Параметр <code>floor</code> задаёт наименьшую допустимую дисперсию.</p>\n<p>Перед полным экспериментом придумайте небольшой набор точек и принадлежностей, для которого вы можете заранее предсказать <strong>хотя бы одно свойство результата</strong>. Подберите такой пример, чтобы по нему можно было заметить содержательную ошибку в вашей реализации.</p><details><summary>Формат результата</summary><p><code>e_step</code> возвращает <code>(soft, log_density)</code> размеров <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="true" form="prefix">(</mo><mi>n</mi><mo>,</mo><mi>K</mi><mo stretchy="true" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(n,K)</annotation></semantics></math> и <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="true" form="prefix">(</mo><mi>n</mi><mo>,</mo><mo stretchy="true" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(n,)</annotation></semantics></math>. Сумма вероятностей в каждой строке <code>soft</code> равна 1. В словаре модели <code>weights</code> имеет форму <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="true" form="prefix">(</mo><mi>K</mi><mo>,</mo><mo stretchy="true" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(K,)</annotation></semantics></math>, <code>means</code> и <code>variances</code> — <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="true" form="prefix">(</mo><mi>K</mi><mo>,</mo><mi>d</mi><mo stretchy="true" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(K,d)</annotation></semantics></math>. Веса положительны и суммируются в 1. Дисперсии положительны.</p>\n<p><code>m_step</code> возвращает словарь модели того же формата. В сферическом варианте вся строка <code>variances</code> содержит одну и ту же дисперсию компоненты. Применяйте нижнюю границу <code>floor</code> к оценке дисперсии, принятой для вашей модели. Если суммарная принадлежность к компоненте меньше <code>min_mass</code>, выдайте <code>FloatingPointError</code> до деления на неё.</p></details>', 'caption-C1': '<i><p>На рисунке показаны вклады двух компонент смеси. Отмечены три точки — вблизи одного из центров, между центрами и вдали от обоих. Для какой точки легче всего выбрать компоненту? Где вы ожидали бы чаще встретить наблюдения?</p></i>', 'C2': '<h3>C2. Обучите смесь и сравните результаты запусков</h3><p>В <code>fit_gmm</code> обучите смесь из заданного начального состояния. История обучения должна позволять проследить, как изменялось полное логарифмическое правдоподобие выборки,</p>\n<p><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>L</mi><mrow><mo stretchy="true" form="prefix">(</mo><mi>θ</mi><mo stretchy="true" form="postfix">)</mo></mrow><mo>=</mo><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover><mo>log</mo><msub><mi>p</mi><mi>θ</mi></msub><mrow><mo stretchy="true" form="prefix">(</mo><msub><mi>x</mi><mi>i</mi></msub><mo stretchy="true" form="postfix">)</mo></mrow><mo>,</mo></mrow><annotation encoding="application/x-tex">L(\\theta)=\\sum_{i=1}^{n}\\log p_\\theta(x_i),</annotation></semantics></math></p>\n<p>и понять, почему запуск завершился. Возвращаемые параметры, принадлежности и плотности должны описывать одно и то же состояние модели.</p>\n<p>В <code>fit_gmm_restarts</code> сравните несколько начальных состояний для одной выборки и одной конфигурации смеси. Сохраните модель с наибольшим достигнутым <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>L</mi><annotation encoding="application/x-tex">L</annotation></semantics></math> и сведения, по которым можно объяснить этот выбор. Если отдельный старт завершился численной ошибкой, остальные попытки всё равно должны участвовать в сравнении. Для запуска попыток и заполнения журнала дана функция <code>collect_gmm_runs</code>. Затем примените обученную смесь к новым изображениям.</p><details><summary>Формат результата</summary><p><code>fit_gmm</code> возвращает <code>params</code>, <code>soft</code>, <code>log_density</code>, <code>history</code>, <code>n_iter</code> и <code>converged</code>. История включает исходное состояние. При <code>max_iter=0</code> в ней одна запись. Масштаб для проверки остановки равен <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>s</mi><mo>=</mo><mo>max</mo><mrow><mo stretchy="true" form="prefix">(</mo><mn>1</mn><mo>,</mo><mo stretchy="false" form="prefix">|</mo><msub><mi>L</mi><mrow><mi mathvariant="normal">o</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">d</mi></mrow></msub><mo stretchy="false" form="postfix">|</mo><mo stretchy="true" form="postfix">)</mo></mrow></mrow><annotation encoding="application/x-tex">s=\\max(1,\\lvert L_{\\mathrm{old}}\\rvert)</annotation></semantics></math>. Условие сходимости — <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false" form="prefix">|</mo><mi>Δ</mi><mi>L</mi><mo stretchy="false" form="postfix">|</mo><mo>≤</mo><mtext mathvariant="monospace">𝚝𝚘𝚕</mtext><mspace width="0.167em"></mspace><mi>s</mi></mrow><annotation encoding="application/x-tex">\\lvert\\Delta L\\rvert\\leq\\texttt{tol}\\,s</annotation></semantics></math>. Уменьшение <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>Δ</mi><mi>L</mi><mo>&lt;</mo><mi>−</mi><msup><mn>10</mn><mrow><mi>−</mi><mn>8</mn></mrow></msup><mi>s</mi></mrow><annotation encoding="application/x-tex">\\Delta L &lt; -10^{-8}s</annotation></semantics></math> считается численной ошибкой. При исчерпании только лимита <code>converged=False</code>. Начальные дисперсии согласованы с формой модели и не меньше <code>floor</code>.</p>\n<p>Аргумент <code>state_fn</code> передаётся по имени. Значение <code>None</code> выбирает вашу <code>e_step</code>. Если передана функция, используйте её с тем же интерфейсом <code>(X, params) → (soft, log_density)</code> для начального состояния и при последующих оценках.</p>\n<p><code>runs, states = collect_gmm_runs(X, initials, covariance, max_iter, tol, floor, fit_gmm)</code> выполняет попытки и ведёт журнал в исходном порядке. <code>states[i]</code> — результат запуска либо <code>None</code> после численного сбоя. <code>fit_gmm_restarts</code> возвращает словарь с полным результатом <code>best</code>, исходным индексом <code>best_start</code> и готовым журналом <code>runs</code>. Сравниваются все успешные попытки, включая завершившиеся по лимиту. При равном конечном <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>L</mi><annotation encoding="application/x-tex">L</annotation></semantics></math> выбирается первая. Если сравнивать нечего из-за численных сбоев, выдайте <code>RuntimeError</code>.</p></details>', 'caption-C2': '<i><p>На обеих панелях одно и то же облако точек. Крестиками обозначены два разных набора начальных центров. Какие наблюдения могли бы повлиять на дальнейшее движение центров по-разному?</p></i>', 'C2-after': '<h3>После эксперимента</h3><p><strong>Какую смесь вы оставили бы для новых изображений?</strong> Определите, по каким результатам вы готовы сравнивать модели. Разберитесь, где различия относятся к удачному или неудачному запуску, а где меняются возможности самой модели. Объясните, почему выбранное вами сравнение помогает разделить эти причины.</p>\n<p><strong>Что именно смесь узнала о данных?</strong> Найдите наблюдение, которое удаётся объяснить через форму компонент вашего варианта. Испытайте это объяснение на одном из контрольных опытов. Что вы ожидали увидеть заранее, что увидели в действительности и какая особенность модели связывает эти результаты?</p>\n<p><strong>Какой вывод допустим про отдельный объект?</strong> Выберите точку или изображение, для которого слова «модель уверена» требуют уточнения. Сформулируйте два содержательно разных вопроса, которые можно задать смеси про этот объект. Найдите свидетельство для каждого ответа. Если бы по результату требовалось отправить изображение на ручную проверку, какой информации вам ещё не хватало бы для решения?</p>', 'C3': '<h3>C3. Скрытая часть ★</h3><p>Смесь обучена на полных изображениях Digits. У новых цифр часть пикселей закрыта. В <code>infer_occluded</code> используйте только видимую часть, чтобы оценить вероятности компонент и предложить значения скрытых пикселей. Восстановленное изображение должно сохранить все видимые штрихи.</p>\n<p>В этом опыте ваша модель обучается непосредственно на 64 яркостях пикселей. Маска задаётся в тех же координатах. Служебная ячейка подготовит модель на обучающей выборке, закроет участки проверочных изображений и сравнит ваш результат с заполнением по среднему обучающему изображению.</p>\n<p>Сначала придумайте, каким должен быть результат, если открыть все пиксели. Затем рассмотрите обратный случай — закрыто всё изображение.</p><details><summary>Формат результата</summary><p><code>infer_occluded(X, observed, params)</code> возвращает <code>(soft, completed)</code> размеров <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="true" form="prefix">(</mo><mi>n</mi><mo>,</mo><mi>K</mi><mo stretchy="true" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(n,K)</annotation></semantics></math> и <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="true" form="prefix">(</mo><mi>n</mi><mo>,</mo><mi>d</mi><mo stretchy="true" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(n,d)</annotation></semantics></math>. Маска <code>observed</code> логическая, <code>True</code> отмечает видимые координаты. Принимаются маска <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="true" form="prefix">(</mo><mi>n</mi><mo>,</mo><mi>d</mi><mo stretchy="true" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(n,d)</annotation></semantics></math> с отдельной строкой на объект или одна общая маска <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="true" form="prefix">(</mo><mi>d</mi><mo>,</mo><mo stretchy="true" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(d,)</annotation></semantics></math>. Скрытые значения в <code>X</code> могут быть <code>NaN</code>. Результат не должен зависеть от подставленного под маску числа.</p>\n<p>Для скрытой координаты верните условное среднее её яркости в обученной смеси при наблюдаемых пикселях. Для полностью закрытой строки модель располагает только априорными весами. Ошибка в эксперименте усредняется только по скрытым пикселям.</p></details>', 'caption-C3': '<i><p>В каждой строке один и тот же рукописный знак. Рядом с оригиналом показаны два способа закрыть часть изображения — снизу и справа. Представьте, что вам видна лишь одна из этих частей. Какие продолжения штрихов всё ещё возможны?</p></i>', 'C3-after': '<h3>После эксперимента</h3><p>По какому свойству восстановления вы судите, что модель использовала видимую часть именно этой цифры? Выберите изображения и сравнение, по которым это можно показать. Обоснуйте, в какой ситуации простое заполнение средним оказывается убедительным соперником.</p>\n<p>Найдите изображение, у которого по видимому фрагменту можно предложить несколько продолжений. Как вы интерпретируете восстановленные штрихи? Рассмотрите другую маску или другую цифру и решите, сохраняется ли ваше объяснение. Что в вашем выводе зависит от показателя ошибки, а что видно при просмотре самих изображений?</p>', 'C4': '<h3>C4. Учитель рядом проходил ★</h3><p>Для небольшой части обучающих точек известна компонента, которая их породила. Для остальных известны только координаты. Измените EM так, чтобы обе части выборки участвовали в обучении. В этом опыте используются искусственные облака, поэтому известный номер имеет точный смысл.</p>\n<p>В <code>semi_state</code> выразите, что известно о каждой точке при заданных параметрах. Для наблюдения без метки вам известен <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>x</mi><mi>i</mi></msub><annotation encoding="application/x-tex">x_i</annotation></semantics></math>, а для наблюдения с меткой — пара <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="true" form="prefix">(</mo><msub><mi>x</mi><mi>i</mi></msub><mo>,</mo><msub><mi>z</mi><mi>i</mi></msub><mo stretchy="true" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(x_i,z_i)</annotation></semantics></math>. Как это изменяет вероятности принадлежности и вклад отдельной точки в правдоподобие?</p>\n<p>В <code>fit_semisupervised</code> обучите модель с такими наблюдениями. Используйте итерационный цикл из C2. После обучения сравните обычный EM и обучение с известными номерами компонент на одних и тех же данных.</p><details><summary>Формат результата</summary><p><code>known</code> — целочисленный вектор размера <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="true" form="prefix">(</mo><mi>n</mi><mo>,</mo><mo stretchy="true" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(n,)</annotation></semantics></math>. Значение <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>−</mi><mn>1</mn></mrow><annotation encoding="application/x-tex">-1</annotation></semantics></math> означает неизвестную компоненту, значения от 0 до <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>K</mi><mo>−</mo><mn>1</mn></mrow><annotation encoding="application/x-tex">K-1</annotation></semantics></math> задают известный номер. Все объекты имеют единичный вес. <code>semi_state(X, known, params)</code> возвращает <code>(soft, observed_log)</code> размеров <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="true" form="prefix">(</mo><mi>n</mi><mo>,</mo><mi>K</mi><mo stretchy="true" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(n,K)</annotation></semantics></math> и <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="true" form="prefix">(</mo><mi>n</mi><mo>,</mo><mo stretchy="true" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(n,)</annotation></semantics></math>. Известному номеру соответствует вероятность 1. В <code>observed_log</code> храните <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>log</mo><msub><mi>p</mi><mi>θ</mi></msub><mrow><mo stretchy="true" form="prefix">(</mo><msub><mi>x</mi><mi>i</mi></msub><mo>,</mo><msub><mi>z</mi><mi>i</mi></msub><mo stretchy="true" form="postfix">)</mo></mrow></mrow><annotation encoding="application/x-tex">\\log p_\\theta(x_i,z_i)</annotation></semantics></math> для размеченной строки и <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>log</mo><msub><mi>p</mi><mi>θ</mi></msub><mrow><mo stretchy="true" form="prefix">(</mo><msub><mi>x</mi><mi>i</mi></msub><mo stretchy="true" form="postfix">)</mo></mrow></mrow><annotation encoding="application/x-tex">\\log p_\\theta(x_i)</annotation></semantics></math> для остальных.</p>\n<p><code>fit_semisupervised</code> возвращает те же поля, что и <code>fit_gmm</code>. Поле <code>log_density</code> для этой функции содержит индивидуальные вклады <code>observed_log</code>, а записи <code>history</code> — их сумму. Функцию состояния можно передать в <code>fit_gmm</code> через <code>state_fn</code>. Для новых точек без меток снова доступен обычный E-шаг.</p></details>', 'caption-C4': '<i><p>На двух панелях показана одна и та же обучающая выборка. Цветом отмечены несколько точек, для которых известна породившая их компонента. На одной панели такие точки расположены ближе к центрам, на другой — в областях перекрытия. Остальные наблюдения даны без меток.</p></i>', 'C4-after': '<h3>После эксперимента</h3><p>При каком выборе известных точек вы видите наиболее содержательное изменение в обучении? Решите, какие результаты позволяют связать это изменение именно с раскрытыми метками. Учитывайте, что на обучающей выборке обычная и частично размеченная модели оценивают разные наблюдения.</p>\n<p>Найдите участок облака, который помогает объяснить ваш вывод. Что даёт знание номера компоненты именно в этом месте? Если бы можно было раскрыть ещё несколько меток, какие точки вы бы выбрали и какое изменение результата считали бы подтверждением своего объяснения?</p>'}

def _emit_reading(fragment):
    """Отобразить учебный текст в Jupyter или в терминале."""
    try:
        from IPython import get_ipython
        from IPython.display import HTML, display
        if getattr(get_ipython(), "kernel", None) is not None:
            display(HTML(fragment))
            return
    except ImportError:
        pass
    from html import unescape
    import re
    plain = re.sub(r"<annotation[^>]*>.*?</annotation>", "", fragment, flags=re.S)
    print(unescape(re.sub(r"<[^>]+>", " ", plain)).strip())


def reading(key):
    _emit_reading(_READING_HTML[key])


def preview(task):
    if task in ("C3", "C4"):
        preview_star(task)
    else:
        preview_base(task)
    plt.show()
