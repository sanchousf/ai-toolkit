#!/usr/bin/env bash
set -e
"$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts/setup_base.sh" developer "$@"
