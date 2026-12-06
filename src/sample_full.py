"""从只读 Excel 按工作表行均匀随机抽样并保留原始行号。"""
import argparse, csv, hashlib, json, random, time
from pathlib import Path
import openpyxl

def sample_excel(source, out, count=1500, seed=42, sheet='SQuIRL', exclude_csv=None):
    source=Path(source); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    if count<=0: raise ValueError('抽样数量必须为正')
    start=time.perf_counter(); digest=hashlib.sha256()
    with source.open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b''): digest.update(chunk)
    book=openpyxl.load_workbook(source,read_only=True,data_only=True); ws=book[sheet]
    total=ws.max_row-1
    excluded=set()
    if exclude_csv:
        with Path(exclude_csv).open(encoding='utf-8-sig',newline='') as f:
            excluded={int(row['source_excel_row']) for row in csv.DictReader(f)}
        if any(row<2 or row>ws.max_row for row in excluded): raise ValueError('排除行号超出工作表范围')
    eligible=[row for row in range(2,ws.max_row+1) if row not in excluded]
    if len(eligible)<count: raise ValueError('抽样数量超过可用记录数')
    selected=set(random.Random(seed).sample(eligible,count))
    with (out/'sample.csv').open('w',newline='',encoding='utf-8-sig') as handle:
        writer=csv.writer(handle); rows=ws.iter_rows(values_only=True)
        writer.writerow(['source_excel_row',*next(rows)]); written=0
        for rownum,row in enumerate(rows,start=2):
            if rownum in selected:
                writer.writerow([rownum,*row]); written+=1
            if rownum%25000==0: print(f'扫描行数 {rownum}/{ws.max_row}，已抽取 {written}',flush=True)
            if written==count: break
    book.close()
    if written!=count: raise ValueError(f'工作表实际行数与声明不符，只读取到 {written} 条')
    meta={'source':str(source.resolve()),'sha256':digest.hexdigest(),'sheet':sheet,'source_data_rows':total,'sampling':'uniform random rows without replacement','excluded_rows':len(excluded),'exclude_csv':str(Path(exclude_csv).resolve()) if exclude_csv else None,'seed':seed,'count':count,'seconds':time.perf_counter()-start}
    (out/'sample_metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(meta,ensure_ascii=False),flush=True)
    return meta

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',default='SQuIRL_date_full.xlsx'); p.add_argument('--out',default='outputs/full_sample'); p.add_argument('--count',type=int,default=1500); p.add_argument('--seed',type=int,default=42); p.add_argument('--sheet',default='SQuIRL'); p.add_argument('--exclude-csv',help='含 source_excel_row 的既有样本，将排除其行号'); a=p.parse_args(); sample_excel(a.data,a.out,a.count,a.seed,a.sheet,a.exclude_csv)
