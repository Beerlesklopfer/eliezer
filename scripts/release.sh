#!/bin/bash
# Builds the Debian packages of a release and the APT repository that serves them from GitHub Releases.
#
#   scripts/release.sh VERSION [VARIANT ...]        build, index and sign: all of it into target/release/VERSION/
#   scripts/release.sh VERSION --build VARIANT ...  only build the packages into target/release/VERSION/
#   scripts/release.sh VERSION --repo               only index and sign the packages in target/release/VERSION/
#   scripts/release.sh VERSION --publish            upload target/release/VERSION/ as GitHub release vVERSION
#
# The release workflow (.github/workflows/release.yml) builds each variant in its own job with --build, then runs
# --repo and --publish; a release can also be made on one machine with the first form and --publish.
#
# VERSION must be the workspace version in Cargo.toml (the user decides it; this script never changes it). Variants
# default to rocm cuda vulkan cpu; one whose toolchain is missing stops the build with the reason.
#
# The repository is a flat APT repository (Packages, InRelease, the .deb files side by side). Every release carries a
# complete one as its assets, and users point apt at
#   deb [signed-by=...] https://github.com/Beerlesklopfer/eliezer/releases/latest/download ./
# apt then fetches .../releases/latest/download/./InRelease and ./<package>.deb; GitHub redirects these to
# the assets of the newest release, and apt follows the redirect. Users add it once and get updates with apt upgrade.
#
# Signing: the repository is signed with the same key as apt.forgeiec.io ("ForgeIEC APT Repository", fingerprint
# below); its secret part must be in the GPG keyring of the machine that runs --repo. ELIEZER_SIGNING_KEY names
# another key for tests. The public key is docs/webpage/static/apt/eliezer-archive-keyring.gpg, which the website
# serves; the script refuses to sign with a key whose fingerprint differs from that file. No key, no repository: an
# unsigned one would teach users to switch off apt's check.
#
# ROCm: the package carries the GPU code of the architectures in AMDGPU_TARGETS (default below: RDNA 2 to RDNA 4 and
# Strix Halo/Point). Every architecture makes the package larger; GitHub allows 2 GiB per file, so the script refuses
# a larger package. Each variant builds in its own target directory (target/release-build/VARIANT), so a release
# never reuses objects that were compiled for the developer's card only.
set -euo pipefail
cd "$(dirname "$0")/.."

repo_slug=Beerlesklopfer/eliezer
version=${1:-}
[ -n "$version" ] || { sed -n '2,7p' "$0" >&2; exit 2; }
shift
workspace=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
if [ "$version" != "$workspace" ]; then
    echo "Version $version is not the workspace version $workspace (Cargo.toml); the user sets it there first." >&2
    exit 2
fi
out=target/release/$version
tag=v$version

need() {
    for tool in "$@"; do
        command -v "$tool" >/dev/null || { echo "$tool is missing" >&2; exit 1; }
    done
}

build() {
    need cargo-deb
    for variant in "$@"; do
        case $variant in
            rocm) [ -e "${ROCM_PATH:-/opt/rocm}/lib/libamdhip64.so" ] || { echo "rocm: ROCm SDK not found" >&2; exit 1; } ;;
            cuda) command -v "${CUDACXX:-nvcc}" >/dev/null || { echo "cuda: nvcc not found (set CUDACXX)" >&2; exit 1; } ;;
            vulkan) command -v glslc >/dev/null || { echo "vulkan: glslc not found (Vulkan SDK / glslc package)" >&2; exit 1; } ;;
            cpu) ;;
            *) echo "unknown variant '$variant'" >&2; exit 2 ;;
        esac
    done
    mkdir -p "$out"
    for variant in "$@"; do
        echo "=== $variant ===" >&2
        (
            export CARGO_TARGET_DIR=$PWD/target/release-build/$variant
            if [ "$variant" = rocm ]; then
                export AMDGPU_TARGETS=${AMDGPU_TARGETS:-gfx1030 gfx1100 gfx1101 gfx1102 gfx1150 gfx1151 gfx1200 gfx1201}
                # The helper servers (stable-diffusion.cpp, whisper.cpp, audio.cpp) must run on any x86-64 CPU.
                export GGML_NATIVE=${GGML_NATIVE:-OFF}
                # Music and speech synthesis with voice cloning, as on the reference machine.
                export AUDIOCPP_MODELS=${AUDIOCPP_MODELS:-minimax_music3,chatterbox}
            fi
            scripts/build-deb.sh "$variant"
        )
        deb=$(ls -t target/debian/eliezer-"$variant"_"$version"*_amd64.deb | head -1)
        size=$(stat -c %s "$deb")
        if [ "$size" -ge $((2 * 1024 * 1024 * 1024)) ]; then
            echo "$deb is $size bytes, over GitHub's 2 GiB per file; build with fewer AMDGPU_TARGETS." >&2
            exit 1
        fi
        rm -f "$out"/eliezer-"$variant"_*.deb
        cp "$deb" "$out/"
    done
}

repo() {
    need dpkg-scanpackages apt-ftparchive gpg
    ls "$out"/eliezer-*_"$version"*_amd64.deb >/dev/null 2>&1 || { echo "No packages in $out." >&2; exit 1; }
    local key=${ELIEZER_SIGNING_KEY:-BEBDFEF8F9802EC58A90B8189A9C91996BB88DB4}
    local keyring=docs/webpage/static/apt/eliezer-archive-keyring.gpg
    gpg --list-secret-keys "$key" >/dev/null 2>&1 || { echo "No secret GPG key '$key' in the keyring." >&2; exit 1; }
    local published signing
    published=$(gpg --show-keys --with-colons "$keyring" | awk -F: '$1 == "fpr" {print $10; exit}')
    signing=$(gpg --list-secret-keys --with-colons "$key" | awk -F: '$1 == "fpr" {print $10; exit}')
    if [ -z "${ELIEZER_SIGNING_KEY:-}" ] && [ "$published" != "$signing" ]; then
        echo "Key $signing is not the key in $keyring ($published), which users install; not signing." >&2
        exit 1
    fi
    (
        cd "$out"
        rm -f Packages Packages.gz Release InRelease Release.gpg SHA256SUMS
        dpkg-scanpackages --multiversion . /dev/null > Packages
        gzip -9kn Packages
        apt-ftparchive -o APT::FTPArchive::Release::Origin=Eliezer -o APT::FTPArchive::Release::Label=Eliezer \
            -o APT::FTPArchive::Release::Architectures=amd64 \
            -o "APT::FTPArchive::Release::Description=Eliezer $version" release . > Release
        gpg --batch --yes --local-user "$key" --clearsign -o InRelease Release
        gpg --batch --yes --local-user "$key" --armor --detach-sign -o Release.gpg Release
        sha256sum ./*.deb Packages Packages.gz Release InRelease Release.gpg > SHA256SUMS
    )
    echo "Release $version is in $out:" >&2
    ls -l "$out" >&2
}

publish() {
    need gh
    [ -f "$out/InRelease" ] || { echo "Nothing signed in $out; run --repo first." >&2; exit 1; }
    if gh release view "$tag" -R "$repo_slug" >/dev/null 2>&1; then
        echo "Release $tag exists already; a published release is not replaced." >&2
        exit 1
    fi
    local notes variants
    notes=$(awk -v v="$version" '$0 ~ "^eliezer \\(" v {f=1; next} f && /^ -- / {exit} f' debian/changelog)
    variants=$(cd "$out" && ls ./*.deb | sed 's|^\./||; s|_.*||' | tr '\n' ' ')
    gh release create "$tag" -R "$repo_slug" --verify-tag --title "Eliezer $version" --notes "Packages: $variants

Install from the APT repository: https://eliezer.bernau.family/#try

$notes" \
        "$out"/*.deb "$out"/Packages "$out"/Packages.gz "$out"/Release "$out"/Release.gpg "$out"/InRelease \
        "$out"/SHA256SUMS
}

case ${1:-} in
    --build)
        shift
        [ $# -gt 0 ] || { echo "--build needs the variants" >&2; exit 2; }
        build "$@"
        ;;
    --repo) repo ;;
    --publish) publish ;;
    *)
        variants=("$@")
        [ ${#variants[@]} -gt 0 ] || variants=(rocm cuda vulkan cpu)
        rm -rf "$out"
        build "${variants[@]}"
        repo
        echo "Check it, then publish with: scripts/release.sh $version --publish" >&2
        ;;
esac
