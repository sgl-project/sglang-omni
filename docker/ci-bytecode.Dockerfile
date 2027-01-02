# Assume BASE_IMAGE is the immutable pinned digest from .github/workflows/test.yaml.
# Torch, sympy, and flashinfer wheels are not edited at runtime.
# Timestamp bytecode avoids rehashing those sources in every worker process.
# An edit that keeps both mtime and size is not detected.
# Explicit timestamp mode: SOURCE_DATE_EPOCH would otherwise select checked-hash.

ARG BASE_IMAGE
FROM ${BASE_IMAGE}

RUN set -eu; \
    site_packages="$(/opt/sglang/bin/python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"; \
    for package in \
        "$site_packages/torch" \
        "$site_packages/sympy" \
        "$site_packages/flashinfer"; do \
        if [ ! -d "$package" ] || [ -L "$package" ]; then \
            echo "missing bytecode directory: $package" >&2; \
            exit 1; \
        fi; \
        /opt/sglang/bin/python3 -m compileall -q -f -j 4 --invalidation-mode timestamp -e "$package" \
            -x '/(tests|examples|third_party)/|/flashinfer/data/' \
            "$package"; \
    done
