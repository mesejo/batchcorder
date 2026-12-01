#!/bin/bash
set -euo pipefail

usage() {
    echo "Usage: $0 <batchcorder|batchcorder-datafusion|crates> <major|minor|patch|X.Y.Z>"
    echo
    echo "batchcorder-datafusion sets the wheel and the provider crate to one"
    echo "version, whose major is the DataFusion major they are built on; move"
    echo "to a new DataFusion major with an explicit X.Y.Z."
    echo "crates sets batchcorder-core and batchcorder-pyo3 to one version; an"
    echo "Arrow major change is a breaking change for them."
}

if [ $# -ne 2 ]; then
    usage
    exit 1
fi

package="$1"
bump="$2"

# The Cargo packages that share the release's version; the first one's
# version names the release.
case "$package" in
    batchcorder) crates=(batchcorder) ;;
    batchcorder-datafusion) crates=(batchcorder-datafusion-py batchcorder-datafusion) ;;
    crates) crates=(batchcorder-core batchcorder-pyo3) ;;
    *)
        echo "Error: unknown package '$package'"
        usage
        exit 1
        ;;
esac

case "$bump" in
    major | minor | patch) set_version_args=(--bump "$bump") ;;
    [0-9]*.[0-9]*.[0-9]*) set_version_args=("$bump") ;;
    *)
        echo "Error: '$bump' is neither a bump type nor a version"
        usage
        exit 1
        ;;
esac

# Step 1: Ensure you're on upstream main
echo "Step 1: Switching to upstream main..."
git switch main && git pull

# Step 2: Bump the version of the package's crates.  The root Cargo.toml is a
# virtual workspace, so name each package explicitly.  The first crate is
# bumped as asked and the others are set to its new version, so they stay
# equal even if they had drifted.  set-version also updates the version
# requirements of path dependencies on them.
echo "Step 2: Setting $package version ($bump)..."
cargo set-version --package "${crates[0]}" "${set_version_args[@]}"
# pkgid prints e.g. path+file:///.../crates/batchcorder-py#batchcorder@0.1.4
version_number=$(cargo pkgid --package "${crates[0]}" | sed 's/.*[@#]//')
for crate in "${crates[@]:1}"; do
    cargo set-version --package "$crate" "$version_number"
done
echo "New version: $version_number"

# Step 3: Create a release branch
echo "Step 3: Creating release branch..."
git switch --create="release-$package-$version_number"

# Step 4: Create commit
echo "Step 4: Creating commit..."
git add --update && git commit -m "release($package): $version_number"

# Step 5: Push the new branch
echo "Step 5: Pushing the new branch..."
git push --set-upstream origin "release-$package-$version_number"

echo "Release branch pushed.  After it merges, publish the GitHub release"
case "$package" in
    batchcorder-datafusion)
        echo "with tag batchcorder-datafusion-crate-v$version_number (the crate)"
        echo "and/or batchcorder-datafusion-v$version_number (the wheel)."
        ;;
    *) echo "with tag $package-v$version_number." ;;
esac
