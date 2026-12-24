$pdf_mode = 1;
$bibtex_use = 2;
$out_dir = 'build';
ensure_path('BIBINPUTS', '../docs', '../../docs');   # BibTeX may run in report/ or in report/build/
$pdflatex = 'pdflatex -interaction=nonstopmode -file-line-error -synctex=1 %O %S';
$success_cmd = 'powershell -NoProfile -Command "Copy-Item -Force build/main.pdf main.pdf"';
@default_files = ('main.tex');
