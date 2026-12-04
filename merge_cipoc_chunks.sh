#!/usr/bin/env bash
# Rebuild original JSON files from <stem>_part_NNN.json chunks.
# Run repair_cipoc_chunks.sh on the chunk directory first.
# If MANIFEST.txt is in the chunk directory, every chunk and every merged file
# is checked against it, and any bad or missing chunk is named.
# Usage: merge_cipoc_chunks.sh [chunk_dir] [out_dir]
set -euo pipefail

chunk_dir="${1:-.}"
out_dir="${2:-$chunk_dir}"
manifest="$chunk_dir/MANIFEST.txt"
shopt -s nullglob
mkdir -p -- "$out_dir"

# Must match HASH_FILTER in chunk_cipoc_files.py (number normalisation makes the
# hash identical across jq versions).
HASH_FILTER='def n: if type=="object" then map_values(n) elif type=="array" then map(n) elif type=="number" then .+0 else . end; n'
jhash() { jq -cS "$HASH_FILTER" "$1" | sha256sum | cut -d' ' -f1; }
expected() { [[ -f "$manifest" ]] && awk -v n="$1" '$2 == n { print $1 }' "$manifest" | tr -d '\r'; }

stems=()
for f in "$chunk_dir"/*_part_*.json; do
    stem="$(basename -- "$f")"
    stem="${stem%_part_*.json}"
    [[ " ${stems[*]-} " == *" $stem "* ]] || stems+=("$stem")
done

if ((${#stems[@]} == 0)); then
    printf 'No chunk files found in %s\n' "$chunk_dir" >&2
    exit 1
fi

bad=0
if [[ -f "$manifest" ]]; then
    while read -r want name; do
        [[ "$name" == *_part_*.json ]] || continue
        f="$chunk_dir/$name"
        if [[ ! -s "$f" ]]; then
            printf 'MISSING/EMPTY  %s\n' "$name" >&2; bad=1
        elif ! got="$(jhash "$f" 2>/dev/null)"; then
            printf 'INVALID JSON   %s\n' "$name" >&2; bad=1
        elif [[ "$got" != "$want" ]]; then
            printf 'MISMATCH       %s\n' "$name" >&2; bad=1
        fi
    done < <(tr -d '\r' < "$manifest")
    ((bad == 0)) && printf 'All chunks match MANIFEST.txt.\n'
else
    printf 'No MANIFEST.txt in %s; skipping per-chunk checks.\n' "$chunk_dir" >&2
    for f in "$chunk_dir"/*_part_*.json; do
        [[ -s "$f" ]] || { printf 'EMPTY  %s\n' "$(basename -- "$f")" >&2; bad=1; }
    done
fi
if ((bad)); then
    printf 'Fix the chunks above (re-paste, then re-run repair) before merging.\n' >&2
    exit 1
fi

for stem in "${stems[@]}"; do
    parts=("$chunk_dir/${stem}"_part_*.json)
    out="$out_dir/${stem}.json"
    jq -n --ascii-output 'reduce inputs as $p ({}; . * $p)' "${parts[@]}" > "$out.tmp"
    mv -- "$out.tmp" "$out"
    got="$(jhash "$out")"
    want="$(expected "${stem}.json" || true)"
    if [[ -z "$want" ]]; then status="(no manifest entry)"
    elif [[ "$got" == "$want" ]]; then status="OK"
    else status="MISMATCH"; bad=1
    fi
    printf '%-8s %s  (%d parts)  %s\n' "$status" "$(basename -- "$out")" "${#parts[@]}" "$got"
done
exit "$bad"
