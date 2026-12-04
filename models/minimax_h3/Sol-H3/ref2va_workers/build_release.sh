#!/usr/bin/env bash
# Build the 4-step release on the gateway host (2026-12-04): a copy of release 20261124-ref2va-av-0ecc04708fcc with two
# files from the Sana sol-engine working tree, adapter_profiles.json (adds smd-ref2va-4step) and
# tests/test_adapter_profiles.py (expects it); every other file is byte-identical. The directory is named like the
# earlier releases: <date>-<name>-<first 12 hex of source_sha256>, source_sha256 = sha256 of manifest.sha256
# (sha256sum of every file, paths sorted), and it is made read-only. Prints the release's Sol-H3 path.
set -euo pipefail
umask 022
here=$(cd "$(dirname "$0")" && pwd)
releases=/home/jeff/sol-h3-h200/releases
base=$releases/20261124-ref2va-av-0ecc04708fcc
build=$releases/.build-ref2va-smd4-$$
mkdir "$build"
trap 'chmod -R u+w "$build" 2>/dev/null; rm -rf "$build"' ERR
cp -a "$base/Sol-H3" "$build/Sol-H3"
chmod u+w "$build/Sol-H3" "$build/Sol-H3/tests" "$build/Sol-H3/adapter_profiles.json" \
    "$build/Sol-H3/tests/test_adapter_profiles.py"
install -m 0444 "$here/release-inputs/adapter_profiles.json" "$build/Sol-H3/adapter_profiles.json"
install -m 0444 "$here/release-inputs/test_adapter_profiles.py" "$build/Sol-H3/tests/test_adapter_profiles.py"
cd "$build/Sol-H3"
find . -type f | sed 's|^\./||' | LC_ALL=C sort > ../files.txt
xargs -d '\n' sha256sum < ../files.txt > ../manifest.sha256
source_sha256=$(sha256sum ../manifest.sha256 | cut -c1-64)
name=20261204-ref2va-smd4-${source_sha256:0:12}
cp "$here/source.patch" ../source.patch
python3 - "$releases/$name/Sol-H3" "$source_sha256" "$base/Sol-H3" > ../release.json <<'PY'
import json, sys
release_dir, digest, base = sys.argv[1:]
print(json.dumps({
    "release_dir": release_dir,
    "source_sha256": digest,
    "source_sha256_definition": "sha256 of manifest.sha256 (sha256sum of every file, paths sorted)",
    "base_release": base,
    "base_commit": "051a337",
    "committed": "no: two files from the Sana sol-engine working tree; source.patch is their diff against 051a337, "
                 "where both equal the base release's copies",
    "change": "adds adapter profile smd-ref2va-4step (zjwfufu/SMD-MiniMax-H3-Ref2VA-4step at 79cee597, "
              "smd_lora.safetensors sha256 b8cd339e..., 4 transformer forwards, final step x0.5, shifts 12/3, "
              "reference image short edge 512) and its expected values in tests/test_adapter_profiles.py; every "
              "other file is byte-identical to the base release",
    "built_from": "copy of the base release plus deployment/ref2va-smd4-solbsa-20261204/release-inputs, on the "
                  "gateway host, 2026-12-04",
    "previous_release": base}, indent=1))
PY
cd "$releases"
diff -rq "$base/Sol-H3" "$build/Sol-H3" > "$here/release-diff.txt" || true
chmod -R a-w "$build"
mv "$build" "$releases/$name"
trap - ERR
echo "$releases/$name/Sol-H3"
