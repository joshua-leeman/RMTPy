set -eu
umask 077
for path in "${PY:?Set PY to Python 3.14}" "${PROJECT:?Set PROJECT to the checkout}" "${LAB:?Set LAB to a private example directory}"
do
    case "$path" in
        /*) ;;
        *) echo "Please use absolute paths" >&2; exit 2 ;;
    esac
done
test -x "$PY" && test -f "$PROJECT/rmtpy/api.py" && test -d "$LAB" || exit 2
mkdir -p "$LAB/home" "$LAB/cache" "$LAB/tmp"
exec env -i PATH=/usr/bin:/bin LC_ALL=C HOME="$LAB/home" \
    TMPDIR="$LAB/tmp" TMP="$LAB/tmp" TEMP="$LAB/tmp" \
    PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PROJECT" \
    XDG_CACHE_HOME="$LAB/cache" NUMBA_CACHE_DIR="$LAB/cache/numba" \
    MPLBACKEND=Agg MPLCONFIGDIR="$LAB/cache/mpl" \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 "$PY" -B "$@"
