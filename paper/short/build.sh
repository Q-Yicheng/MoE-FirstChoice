#!/usr/bin/env bash
# Rebuild the two compact preprints from a single bilingual source.
set -euo pipefail
cd -- "$(dirname -- "$0")"
mode=release
if [[ $# -eq 1 && $1 == --draft ]]; then mode=draft; shift; fi
if [[ $# -eq 1 && $1 == --body ]]; then mode=body; shift; fi
[[ $# == 0 ]] || { echo 'usage: ./build.sh [--draft|--body]' >&2; exit 2; }
src=$(pwd -P)
root=$(cd ../.. && pwd -P)
mkdir -p "$root/.work"
stage=$(mktemp -d "$root/.work/short-tex.XXXXXXXX")
export TEXINPUTS="$stage:$src/../venue//:.:$src//:"
export BSTINPUTS="$src/../venue//:"
export BIBINPUTS="$src:"
export SOURCE_DATE_EPOCH=1798387200 FORCE_SOURCE_DATE=1 TZ=Asia/Shanghai
echo "$stage"
# Set the XeTeX file ID from the source, independent of the checkout location.
export LC_ALL=C
edition_id=$({
    sha256sum -- *.tex data/results.tex sources.bib figures/{swap,records,nll}_zh.pdf ../venue/*.{sty,bst}
    if [[ $mode != body ]]; then
        sha256sum -- supp/*.tex data/appendix.tex figures/{books,pairs,timing}_zh.pdf
    fi
} | sha256sum | cut -c1-32)
printf '\\special{pdf:trailerid [<%s> <%s>]}\n' "$edition_id" "$edition_id" > "$stage/short-edition-id.tex"
compile() {
    "$engine" -halt-on-error -file-line-error -no-shell-escape -interaction=nonstopmode \
      -output-directory="$stage" -jobname="$lang" "$entry" > "$stage/$lang.stdout" ||
      { tail -27 "$stage/$lang.stdout" >&2; return 1; }
}
edition() {
    local lang=$1 engine=$2
    local base="$stage/$lang"
    local entry="$lang.tex"
    if [[ $mode == body ]]; then entry="\\def\\BodyOnly{}\\input{$lang.tex}"; fi
    compile
    (cd "$stage" && bibtex "$lang") > "$base.biblog" || { cat "$base.biblog"; return 1; }
    compile
    compile
    if grep -q 'Rerun to get' "$base.log"; then compile; fi
    if grep -A1 -E 'Overfull|Missing character|undefined (references|citations)|multiply-defined|Citation .* undefined|Reference .* undefined|Rerun to get|Title exceeds|AUTHORERR|Warning--' "$base.log" "$base.biblog"; then
        [[ "$mode" == draft ]] || return 1
    fi
    pdfinfo "$base.pdf" | grep -E '^(Title|Pages|Page size|File size)'
    pdftotext -layout "$base.pdf" "$base.txt"
    if grep -E 'AUTHORERR|Title Suppressed|\?\?' "$base.txt"; then
        [[ "$mode" == draft ]] || return 1
    fi
}
edition en pdflatex
edition zh xelatex
if [[ "$mode" == draft ]]; then exit 0; fi
if [[ -x "$root/.venv/bin/python" ]]; then python="$root/.venv/bin/python"; else python=python3; fi
"$python" -B verify_pdf.py "$stage" "$mode"
if [[ $mode == body ]]; then
    mv -- "$stage/en.pdf" "$src/body_en.pdf"
    mv -- "$stage/zh.pdf" "$src/body_zh.pdf"
else
    mv -- "$stage/en.pdf" "$root/paper/first-choice-moe.pdf"
    mv -- "$stage/zh.pdf" "$root/paper/first-choice-moe-zh.pdf"
fi
rm -rf -- "$stage"
echo 'Both PDFs passed validation.'
