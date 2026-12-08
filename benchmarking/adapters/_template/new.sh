#!/usr/bin/env bash
# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Create benchmarking/adapters/<dir> from the *.tmpl files next to this script.
# Usage: benchmarking/adapters/_template/new.sh <dir>        e.g. new.sh librivad-vit
set -euo pipefail
dir=${1:?usage: new.sh <adapter directory name>}
# the name goes into a path, a sed expression, a project name and a module name
[[ $dir =~ ^[a-z0-9]+(-[a-z0-9]+)*$ ]] || { echo "'$dir': use lower-case letters, digits and single hyphens" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
target="$here/../$dir"
[ ! -e "$target" ] || { echo "$target exists" >&2; exit 1; }
module="openvad_adapter_${dir//-/_}"
mkdir -p "$target/src/$module" "$target/tests/$module"
sub() { sed -e "s/@DIR@/$dir/g" -e "s/@MODULE@/$module/g" -e "s/@PROJECT@/openvad-adapter-$dir/g" "$1" >"$2"; }
sub "$here/pyproject.toml.tmpl" "$target/pyproject.toml"
sub "$here/system.toml.tmpl" "$target/system.toml"
sub "$here/README.md.tmpl" "$target/README.md"
sub "$here/__init__.py.tmpl" "$target/src/$module/__init__.py"
sub "$here/adapter.py.tmpl" "$target/src/$module/adapter.py"
sub "$here/_download.py.tmpl" "$target/src/$module/_download.py" # delete it when the adapter has no weights file
sub "$here/test_adapter.py.tmpl" "$target/tests/$module/adapter.py"
echo "created $target"
