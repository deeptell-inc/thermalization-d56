"""Fetch Morita's description file of the 10-state, 8-symbol universal reversible Turing machine.
  python scripts/fetch_morita_table.py                    download the PDF (about 19 MB), check it, extract the file
  python scripts/fetch_morita_table.py Morita_URTM.pdf    use a copy of the PDF that you already have
The description file urtm10-8.txt is an attachment of the PDF of K. Morita, "Constructing small universal
reversible Turing machines", Hiroshima University Institutional Repository, record 2000034
(https://hiroshima.repo.nii.ac.jp/records/2000034).  It is not redistributed with this repository.
The PDF and the extracted file are accepted only if their SHA-256 equal the values below.
Writes data/urtm10-8.txt with Unix line ends.  Needs PyMuPDF."""
import hashlib, os, sys, urllib.request
URL = 'https://hiroshima.repo.nii.ac.jp/record/2000034/files/Morita_URTM.pdf'
SHA256_PDF = 'e36b9edd31d80d52d6f4cdc7433510e4c1ff3d9cf0359386ae3d3bd63f4b9524'
SHA256_TXT = '89d9b8272f9e5e007906a40bf0eec9bac2a0982881fe8592a209f0cb3c32da35'   # after CRLF -> LF
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = os.path.join(ROOT, 'data'); os.makedirs(out, exist_ok=True)
pdf = sys.argv[1] if len(sys.argv) > 1 else os.path.join(out, 'Morita_URTM.pdf')
downloaded = not os.path.exists(pdf)
if downloaded:
    print('downloading', URL); urllib.request.urlretrieve(URL, pdf)
got = hashlib.sha256(open(pdf, 'rb').read()).hexdigest()
if got != SHA256_PDF:
    if downloaded: os.remove(pdf)   # do not let the next run reuse a bad download
    sys.exit(f'SHA-256 of {pdf} is {got}, expected {SHA256_PDF}; nothing written')
import fitz  # PyMuPDF
txt = fitz.open(pdf).embfile_get('urtm10-8.txt').replace(b'\r\n', b'\n')
got = hashlib.sha256(txt).hexdigest()
if got != SHA256_TXT: sys.exit(f'SHA-256 of the extracted file is {got}, expected {SHA256_TXT}; nothing written')
target = os.path.join(out, 'urtm10-8.txt')
open(target, 'wb').write(txt)
sys.path.insert(0, ROOT)
import tagsys
rules = tagsys.load('10-8')
assert len(rules) == 63, len(rules)
print(f'wrote {target}: {len(rules)} quintuples')
