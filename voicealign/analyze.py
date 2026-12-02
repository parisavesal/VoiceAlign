"""Rebuild enhanced reports from an existing checkpoint, without any API calls."""
import argparse,json
from pathlib import Path
from .benchmark import write_report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if (a.out/'results.json').resolve()==a.source.resolve():p.error('Choose a separate output directory to preserve the original checkpoint.')
    d=json.loads(a.source.read_text(encoding='utf-8-sig'))
    write_report(a.out,d['runs'],d['metadata'])
    print(f'Report: {a.out / "report.html"} (no API calls)')
if __name__=='__main__':main()
