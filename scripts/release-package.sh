#!/bin/bash
# Print `package=<name>` and `crates=<cargo packages>` for the release
# workflows ($GITHUB_OUTPUT format).
#
# Usage: release-package.sh <event> <tag> <input-package>
#
# Maps a release tag to what it releases and checks that the tag's version
# matches every crate it covers:
#   batchcorder-vX.Y.Z                   -> the batchcorder wheel
#   batchcorder-datafusion-vX.Y.Z        -> the batchcorder-datafusion wheel
#   crates-vX.Y.Z                        -> batchcorder-core and
#                                           batchcorder-pyo3 on crates.io
#   batchcorder-datafusion-crate-vX.Y.Z  -> batchcorder-datafusion on crates.io
# `crates` lists what to `cargo publish`, in dependency order; it is empty for
# a wheel.  <tag> is the published release's tag, or for a workflow_dispatch
# the tag the run was dispatched on (empty when dispatched on a branch).  A
# dispatch must run on a release tag, and <input-package> must be the package
# the tag names, so a dispatch publishes exactly what a release of that tag
# would.
set -euo pipefail

event="$1"
tag="$2"
input_package="$3"

if [ "$event" != "release" ] && [ -z "$tag" ]; then
    echo "Dispatch ci-release.yaml on a release tag, not a branch" >&2
    exit 1
fi

# versioned: the crates whose version is the tag's; crates: what to publish
# on crates.io (none for a wheel, which build-wheels builds instead).
case "$tag" in
    batchcorder-datafusion-crate-v*)
        package=batchcorder-datafusion-crate
        versioned=(batchcorder-datafusion) crates=(batchcorder-datafusion) ;;
    batchcorder-datafusion-v*)
        package=batchcorder-datafusion
        versioned=(batchcorder-datafusion-py) crates=() ;;
    batchcorder-v*)
        package=batchcorder
        versioned=(batchcorder) crates=() ;;
    crates-v*)
        package=crates
        versioned=(batchcorder-core batchcorder-pyo3)
        crates=(batchcorder-core batchcorder-pyo3) ;;
    *)
        echo "Release tag '$tag' names no package; expected batchcorder-vX.Y.Z," \
            "batchcorder-datafusion-vX.Y.Z, crates-vX.Y.Z or" \
            "batchcorder-datafusion-crate-vX.Y.Z" >&2
        exit 1
        ;;
esac

if [ "$event" != "release" ] && [ "$input_package" != "$package" ]; then
    echo "Tag '$tag' releases $package, but the dispatch asked for" \
        "'$input_package'" >&2
    exit 1
fi

tag_version="${tag#"$package"-v}"
metadata=$(cargo metadata --no-deps --format-version 1)
for crate in "${versioned[@]}"; do
    crate_version=$(
        python3 -c 'import json, sys; print(next(p["version"] for p in json.load(sys.stdin)["packages"] if p["name"] == sys.argv[1]))' "$crate" <<<"$metadata"
    )
    if [ "$tag_version" != "$crate_version" ]; then
        echo "Release tag '$tag' says $tag_version, but crate $crate is $crate_version" >&2
        exit 1
    fi
done

echo "package=$package"
# `-`: bash before 4.4 (macOS /bin/bash) treats an empty array as unset.
echo "crates=${crates[*]-}"
