"""Build-time consistency checks for the paired, standalone preprints."""
from pathlib import Path
import re
import sys
import zlib
import subprocess as sp


def ensure(condition, name):
    if not condition:
        raise RuntimeError(name)


def run(*args):
    return sp.check_output(args, text=True)


def inspect(stage, lang, with_supplement):
    base = stage/lang
    pdf = str(base.with_suffix('.pdf'))
    body = Path(pdf).read_bytes()
    streams = [body]
    for marker in re.finditer(rb'stream\r?\n',body):
        try:
            streams.append(zlib.decompress(body[marker.end():]))
        except zlib.error:
            continue
    for chunk in streams:
        ensure(all(k not in chunk for k in
                   (b'/mnt/',b'/home/',b'/Users/',b'/PTEX.FileName',b'file:///')), 'local path in PDF')
    info = run('pdfinfo',pdf)
    pages = int(re.search(r'Pages:\s+(\d+)',info).group(1))
    ensure(pages == (15 if with_supplement else 6) and '612 x 792 pts (letter)' in info, 'length or paper size')
    raw = base.with_suffix('.txt').read_text()
    ensure(len([p for p in raw.split('\f') if len(p.strip())>650]) == pages, 'nearly empty page')
    for bad in ('??','AUTHORERR','Title Suppressed','Under review by','Appearing in','/home/',
                '/mnt/','\ufffd','placeholder','TODO','wai Wong','Anonymous Authors','匿名作者','withheld'):
        ensure(bad not in raw, f'{lang} contains {bad}')
    flat = re.sub(r'\s+','',raw)
    for key in ('422','425','613','704','685','697','606','590','673','44',
                '77.71','63.58','63.47','63.52','126.95','63.43','52.85','26.46','11.80',
                '0.003533','0.003206','0.000326','0.000184','0.000467','0.000206','9.2%',
                '372.26','188.80','142.91','326.41','34','PCG64','27122308','Preprint.',
                'PaesLeme','2609.28053','1205.2842','2310.08454','2508.12801'):
        ensure(key in flat, f'{lang} missing {key}')
    ensure('EasonQin' in flat and 'EasonQin' in info and
           ('ShanghaiTechUniversity' if lang=='en' else '上海科技大学') in flat,'public byline')
    fonts = run('pdffonts',pdf).splitlines()[2:]
    ensure(fonts and all('Type 3' not in s and s.split()[-5]=='yes' and s.split()[-3]=='yes' for s in fonts),
           'font embedding and Unicode coverage')
    outline = base.with_suffix('.out').read_text()
    ensure(outline.count(r'\BOOKMARK')==(16 if with_supplement else 7),'navigation')
    aux = base.with_suffix('.aux').read_text()
    labels = dict(re.findall(r'\\newlabel\{((?:fig|tab|sec|eq|th|app):[^}]+)\}\{\{([^}]*)\}',aux))
    citations = set(re.findall(r'\\bibcite\{([^}]+)\}',aux))
    urls = {r.split()[-1] for r in run('pdfinfo','-url',pdf).splitlines()[1:] if r.strip()}
    src = (Path(__file__).resolve().parent/'sources.bib').read_text()
    repo='https://github.com/Q-Yicheng/MoE-FirstChoice'
    ensure(repo in urls,'repository link')
    urls.discard(repo)
    ensure(urls == set(re.findall(r'\\href\{(https[^}]+)\}',src)) and len(urls)==14, 'bibliography links')
    ensure(len(citations)==14, 'missing citations')
    if with_supplement:
        page_ids = re.findall(r'\\newlabel\{app:([a-i])\}\{\{([A-I])\}\{([0-9]+)\}',aux)
        ensure(page_ids==[(k,k.upper(),str(p)) for p,k in enumerate('abcdefghi',7)],
               f'{lang} section numbering or page breaks {page_ids}')
        expected = {f'app:{x}' for x in 'abcdefghi'}
        expected |= {f'tab:{x}' for x in ('ledger','ties','grid','slack','brackets','case','branch',
                                            'layers','readout','controls','backend','files')}
        expected |= {f'fig:{x}' for x in ('books','pairs','timing')}
        ensure(expected<=labels.keys() and len(labels)==21+len(expected),'missing appendix labels')
        extra=re.sub(r'[\s,]+','', ''.join(raw.split('\f')[6:]))
        for k in ('1405','21580928','18608','60.42','62.76','63.49','48.61','697','137.82','0.972831',
                  '0.020306','291.63','451.29','27122139','40700','7510'):
            ensure(k in extra,f'{lang} appendix missing {k}')
    else:
        ensure(len(labels)==21,'unexpected main labels')
    print(lang, pages, 'pages,',len(citations),'linked references,',len(labels),'matching labels')
    return pages, labels, citations, urls


if __name__=='__main__':
    folder=Path(sys.argv[1])
    full=len(sys.argv)==2 or sys.argv[2]!='body'
    ensure(inspect(folder,'en',full)==inspect(folder,'zh',full), 'bilingual mismatch')
