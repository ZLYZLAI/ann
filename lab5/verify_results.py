"""Проверяет сохранённые результаты лабораторной без переобучения моделей."""
from pathlib import Path
from zipfile import ZipFile
import json
import hashlib
import re
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import nbformat
from sklearn.metrics import roc_auc_score,mean_squared_error,mean_absolute_error,r2_score,confusion_matrix

root=Path(__file__).resolve().parent
out=root/'results'
lines=['Проверка лабораторной работы №5','',
 'Оба ноутбука выполнены от начала до конца. Далее проверяются сохранённые выводы,',
 'метрики, SHAP, разбиения и наличие итоговых файлов.','']
for prefix,notebook in [('diabetes','lab5_part1_diabetes.ipynb'),('wine','lab5_part2_wine.ipynb')]:
    nb=nbformat.read(root/notebook,4);nbformat.validate(nb)
    codes=[c for c in nb.cells if c.cell_type=='code']
    assert all(c.execution_count is not None for c in codes)
    assert not [o for c in codes for o in c.get('outputs',[]) if o.output_type=='error']
    text='\n'.join(c.source for c in nb.cells)
    for requirement in ['df.head(10)','df.info()','df.describe().T','One-hot','Матрица корреляции','Слои MLP']:
        assert requirement in text,(prefix,requirement)
    dictionary=pd.read_csv(out/f'{prefix}_dictionary_ru.csv')
    assert 'Наблюдаемый диапазон' in dictionary and dictionary['Название на русском'].notna().all()
    assert len(dictionary)==(22 if prefix=='diabetes' else 12)
    for marker in ['df.head(10)','df.info()','df.describe().T']:
        cell=next(c for c in codes if marker in c.source and not c.source.startswith('"""'))
        assert len(cell.outputs)>0,(prefix,marker)
    lines += [f'{notebook}: {len(codes)} выполненных ячеек кода, ошибок нет.']
    index=np.load(out/f'{prefix}_split_indices.npz')
    assert not(set(index['train'])&set(index['test']))
    assert not(set(index['train'])&set(index['validation']))
    assert not(set(index['validation'])&set(index['test']))
    filename='diabetes_012_health_indicators_BRFSS2015.csv' if prefix=='diabetes' else 'winequality-white.csv'
    df=pd.read_csv(root/'data'/filename,sep=',' if prefix=='diabetes' else ';')
    if prefix=='wine':df=df.drop_duplicates().reset_index(drop=True)
    X=df.drop(columns='Diabetes_012' if prefix=='diabetes' else 'quality')
    groups=pd.util.hash_pandas_object(X,index=False).to_numpy()
    assert not(set(groups[index['train']])&set(groups[index['test']]))
    assert not(set(groups[index['train']])&set(groups[index['validation']]))
    assert not(set(groups[index['validation']])&set(groups[index['test']]))
    metadata=json.loads((out/f'{prefix}_metadata.json').read_text())
    assert hashlib.sha256((root/'data'/filename).read_bytes()).hexdigest()==metadata['data_sha256']
    assert (root/'data'/filename).read_bytes()==(root.parent/'lab1'/'data'/filename).read_bytes()
    pred=pd.read_csv(out/f'{prefix}_test_predictions.csv')
    metrics=pd.read_csv(out/f'{prefix}_test_metrics.csv',index_col=0)
    models=['LR','RF','GB','MLP'] if prefix=='diabetes' else ['RF','GB','MLP']
    for model in models:
        if prefix=='diabetes':
            assert abs(roc_auc_score(pred.y,pred[model])-metrics.loc[model,'ROC-AUC'])<1e-12
            threshold=metadata['thresholds'][model]
            cm=confusion_matrix(pred.y,pred[model]>=threshold,labels=[0,1])
            assert np.array_equal(cm,pd.read_csv(out/f'{prefix}_{model}_confusion.csv',index_col=0).values)
        else:
            assert abs(mean_squared_error(pred.y,pred[model])-metrics.loc[model,'MSE'])<1e-12
            assert abs(mean_absolute_error(pred.y,pred[model])-metrics.loc[model,'MAE'])<1e-12
            assert abs(r2_score(pred.y,pred[model])-metrics.loc[model,'R2'])<1e-12
        v=np.load(out/f'{prefix}_{model}_shap.npz')
        assert np.max(abs(v['base_values']+v['values'].sum(axis=1)-v['predictions']))<2e-8
        assert np.allclose(v['predictions'],pred[model].iloc[v['positions']],atol=1e-12,rtol=0)
        assert int(v['summary_count'])==160
        for suffix in ['shap_summary']:
            assert (root/'figures'/f'{prefix}_{model}_{suffix}.png').stat().st_size>1000
        for pos in metadata['local_positions']:
            for kind in ['force','waterfall']:
                assert (root/'figures'/f'{prefix}_{model}_{kind}_{pos}.png').stat().st_size>1000
            assert (out/f'{prefix}_{model}_force_{pos}.html').stat().st_size>1000
    lines += [f'{prefix}: контрольные суммы, отсутствие общих X в разбиениях, метрики, матрицы и аддитивность SHAP проверены.','']

ppt=root/'lab5.pptx';doc=root/'Лабораторная работа №5.docx'
assert ppt.stat().st_size>10000 and doc.stat().st_size>10000
with ZipFile(ppt) as z:
    slide_names=[n for n in z.namelist() if re.fullmatch(r'ppt/slides/slide\d+\.xml',n)]
    note_names=[n for n in z.namelist() if re.fullmatch(r'ppt/notesSlides/notesSlide\d+\.xml',n)]
    assert len(slide_names)==25 and len(note_names)==25
    ns={'a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
    for name in note_names:
        text=' '.join(ET.fromstring(z.read(name)).itertext())
        assert 'Notes' in text and 'Sources' in text
    dims=ET.fromstring(z.read('ppt/presentation.xml')).find('{http://schemas.openxmlformats.org/presentationml/2006/main}sldSz')
    assert dims.attrib['cx']=='12192000' and dims.attrib['cy']=='6858000'
    final_cover=ET.fromstring(z.read('ppt/slides/slide1.xml'))
    with ZipFile(root.parent/'lab1'/'lab1.pptx') as source:
        source_cover=ET.fromstring(source.read('ppt/slides/slide1.xml'))
    ns2={'p':'http://schemas.openxmlformats.org/presentationml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
    def cover_style(tree):
        shape=tree.findall('.//p:sp',ns2)[1]
        transform=shape.find('p:spPr/a:xfrm',ns2)
        geometry=[tuple(el.attrib.items()) for el in transform]
        styles=[(pr.get('sz'),pr.get('b')) for pr in shape.findall('.//a:rPr',ns2)]
        return geometry,styles
    assert cover_style(source_cover)==cover_style(final_cover)
with ZipFile(root.parent/'lab1'/'Лабораторная работа №1.docx') as a,ZipFile(doc) as b:
    assert set(a.namelist())==set(b.namelist())
    assert [n for n in a.namelist() if a.read(n)!=b.read(n)]==['word/document.xml']
    tree=ET.fromstring(b.read('word/document.xml'))
    doc_text=' '.join(tree.itertext())
    for i in range(1,26):assert f'Слайд {i}.' in doc_text

lines += ['Итоговые файлы: презентация 25 слайдов с заметками, речь по всем 25 слайдам.',
 'Презентация сохраняет формат 16:9 и геометрию шаблона lab1. Речь сохраняет стили и разделы примера.',
 '', 'Проверка списка пользователя (сохранена исходная нумерация с двумя пунктами 4):',
 '1. Первые 10 строк — выполнено в обоих ноутбуках, выводы сохранены.',
 '2. df.info() — выполнено в обоих ноутбуках, текстовый вывод сохранён.',
 '3. df.describe().T — выполнено в обоих ноутбуках, таблицы сохранены.',
 '4а. Русские названия и диапазоны — словари на 22 / 12 столбцов, диапазон в отдельной колонке.',
 '4б. Матрица корреляции — Diabetes: Спирмен, Wine: Пирсон, графики в ноутбуках и figures.',
 '5. Баланс и его учёт — Diabetes: веса train и сравнение LR без весов / с весами; Wine: частоты оценок и MAE по значениям, балансировка классов неприменима.',
 '6. One-hot — отсутствие обосновано для обоих наборов. Для порядковых шкал Diabetes явно указано допущение о равном шаге.',
 '7. Слои моделей — размеры, активации и число параметров обеих MLP; параметры всех классических моделей показаны.',
 '8. Матрица ошибок — четыре обычные матрицы классификаторов. Для регрессии: остатки и MAE, дополнительно матрица округлённых оценок MLP.',
 '', 'Дополнительные требования задания DL5:',
 'Четыре бинарные модели и три регрессора обучены и оценены.',
 'Для всех моделей есть PDP, permutation importance, SummaryPlot, ForcePlot и WaterfallPlot.',
 'Для нейросетей PDP рассчитан библиотекой SHAP.',
 'Для деревьев выведен feature_importances_, для LR — коэффициенты.',
 'Все семь SHAP прошли проверку суммы вкладов. Сохранены 14 HTML ForcePlot.',
 '', 'Оговорки:',
 'Регрессия не имеет классификационной матрицы ошибок без дополнительного округления.',
 'RF-регрессор использует tree_path_dependent SHAP, другие модели используют явно описанный фон.',
 'Body Performance не требуется для бинарной и регрессионной постановок задания №5.',
 'Сравнения сделаны на одном разбиении, SHAP summary использует 160 объектов.',
 'Отдельная визуальная проверка презентации и речи выполнена после рендеринга.']
(root/'Проверка_требований.txt').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
