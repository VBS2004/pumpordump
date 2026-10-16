"""solution.py (cells marked with '# %%') -> solution.ipynb.  Usage: build_nb.py [source.py [out.ipynb]]"""
import re, sys, nbformat
from nbformat import v4

SRC = sys.argv[1] if len(sys.argv) > 1 else 'solution.py'
OUT = sys.argv[2] if len(sys.argv) > 2 else SRC.replace('.py', '.ipynb')
src = open(SRC).read().replace("if __name__ == '__main__':\n    main()", "submission, TE, ev, P = main()")
cells, kind, buf = [], None, []
def flush():
    if kind is None: return
    text = '\n'.join(buf).strip('\n')
    if not text: return
    if kind == 'md':
        text = '\n'.join(l[2:] if l.startswith('# ') else l.lstrip('#') for l in text.split('\n'))
        cells.append(v4.new_markdown_cell(text))
    else:
        cells.append(v4.new_code_cell(text))
for line in src.split('\n'):
    m = re.match(r'# %%( \[markdown\])?\s*$', line)
    if m:
        flush(); kind = 'md' if m.group(1) else 'code'; buf = []
    else:
        buf.append(line)
flush()
nb = v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                                            'language_info': {'name': 'python'}})
nbformat.validate(nb); nbformat.write(nb, OUT)
print(len(cells), 'cells:', [c.cell_type[0] for c in cells])
