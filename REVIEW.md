# Review instructions for dpnp

dpnp is a NumPy-compatible, Array API conformant array library for SYCL devices (Intel GPUs and CPUs,
CUDA/HIP through oneMath), built on `dpnp.tensor` and the pybind11 SYCL modules in `dpnp/libtensor`.
Users and downstream extensions rely on NumPy/SciPy results, on compute-follows-data, and on the
installed C++ headers. "Breaking" means: a result, dtype, shape, exception or placement that differs
from NumPy/SciPy or from the previous release without a deprecation, or code that fails on a device
without fp64.

## Severity in this repository
- **Critical**: wrong numbers or a data race (missing event dependency, read-after-write on aliased
  src/dst, temporary freed while a kernel uses it); abort, GPU page fault, hang or segfault on a
  supported device; out-of-bounds or int32 index overflow in a kernel; an ABI change in
  `dpnp/include/` or the `_usmarray` public C-API without notice.
- **High**: silent divergence from NumPy/SciPy (accepts what they reject, drops the imaginary part,
  wrong result dtype); code or tests that fail on a device without fp64; missing input validation or
  overlap check in a binding; results placed on the wrong queue or USM type; a bug fix whose test
  passes on master; a CI change that leaves required checks unreported; a packaging floor dropped.
- **Medium**: measurable performance regression (new host sync, full-size temporary, extra kernels
  or host tasks per call); a test that cannot reach the code it claims to cover; a docstring,
  example or CHANGELOG entry that is false or claims more than changed; lost coverage of error paths.
- **Low (nit)**: wording, naming, include order, duplicated helpers, comment length. Prefix with
  "Nit:". At most 3 low findings per review.

## Always check
1. Flag any change that makes work asynchronous (removes a `.wait()`, turns a blocking copy or fill
   into a submitted one) unless every consumer is ordered after it: kernels through
   `depends=_manager.submitted_events`, USM copies, host reads, and views handed to another queue
   by `to_device`, `from_dlpack` or `out=`. Name the consumer that can see stale data.
2. Flag a kernel that writes before it has finished reading its input when src and dst, or an
   output and a flag/temporary buffer, can be the same array: `check_no_overlap` passes identical
   arrays on purpose (fine for elementwise, wrong for select/partition/median-style kernels).
3. Flag validation placed after an early return or fast path (`dst_nelems == 0`, scalar shortcut,
   out-of-range Python int). Errors must come from the function the user called.
   Bad: `dpnp.less(a, 2**70, casting="no")` raising about `less_equal`.
4. Flag double literals or casts inside kernels, `float64` NumPy references or hardcoded
   `float64`/`complex128` in tests, and intermediates rounded to float32 before they are combined
   on devices without fp64 (e.g. the midpoint of two int64 values).
5. Flag tests whose parameters never reach the changed branch: arrays below the vectorized or
   multi-group threshold, missing work-group size classes (e.g. 513..1024, 4097..8192), `k` values
   that skip the re-sort path, NaN never in the selected part. Flag expected values computed from
   the result under test, and float16 tolerances that pass an off-by-one rank.
6. Flag behaviour that diverges from NumPy (or SciPy for `dpnp.scipy`) on rejected inputs:
   `True`/`[]` as an index, `"False"` or an empty array as a boolean flag, complex into a real
   parameter, a negative dimension. State NumPy's exception and message.
7. Flag new host synchronisation on a per-call path (`int()`, `bool()`, `asnumpy`, `.wait()`,
   `dpt.asnumpy` of a flag), new full-size temporaries (`broadcast_to` + `ascontiguousarray`,
   `arange(a.size)`, a second `.copy()`), and extra host tasks or kernel launches per call.
8. Flag tuning thresholds (GPU vs CPU cut-offs, batch sizes) measured on Intel Xe applied to every
   device with `is_gpu`, and new paths with no number in the PR for the device classes they change.
9. Flag a public function, keyword or exported name without its `doc/reference/*.rst` entry,
   `test_sycl_queue.py`/`test_usm_type.py` coverage, and changelog entry; a removal or rename that
   leaves references (AGENTS.md files, recipes, workflows, `dpnp_fptr.hpp`) naming the old thing.
10. Flag a CHANGELOG.md entry that claims more than the diff fixes, reads as the opposite behaviour,
    mixes a `Fixed` and a `Changed` item, cites another PR's number, or lands outside the top section.
    Entries name public functions: map a changed binding (`_cumsum_1d`, `_gesv`) to the dpnp
    functions that call it (`repeat`, `solve`, `inv`) before calling the entry a mismatch.
11. Flag a docstring claim or `>>>` example the change makes false (a statement that the input is
    modified, an example that now raises or prints a different value).
12. Flag a workaround, skip or xfail without a comment giving the full issue URL (AGENTS.md); in
    `dpnp/tests/third_party/`, a skip for an unsupported feature needs only its reason string.
13. Flag unrelated edits bundled into a feature or fix (docs clean-ups, dropped `inline`,
    refactors): one PR, one change. One comment, not one per hunk.
14. Read every changed build and packaging file (`CMakeLists.txt`, `conda-recipe/*`, `environments/*`,
    `*.tpp`) and every file a commit title names; a dependency removal or lifetime fix usually
    leaves its leftovers or its real change there.

## By type of change

### SYCL kernels (`dpnp/libtensor/include/kernels/`)
- Branch per dispatch path (sub-group, one work-group, multi-group): each needs a test shape.
- NaN ordering, signed zero, non-canonical bool bytes, `INT_MAX` work-item ranges.
- No assumption on sub-group size without `reqd_sub_group_size`; use the kernel-specific
  work-group limit, not `max_work_group_size`.
- Compiler-crash workarounds name the ticket; a workaround that turns out faster loses the label.

### pybind11 bindings and oneMKL extensions (`dpnp/libtensor/source/`, `extensions/`)
- Validation complete before launch and before any early return; overlap including identical arrays
  where the kernel needs it.
- GIL released around blocking oneMKL calls; scratchpad query and allocation inside the `try`;
  `nullptr` from `malloc_device` handled; nothing freed while enqueued work may still run.
- Keep-alive covers every object the computation uses (descriptors, parameter arrays).
- oneMath builds behave the same, or the difference is documented (`vm` is empty there).

### Python layer (`dpnp/dpnp_*.py`, `dpnp/linalg`, `dpnp/fft`, `dpnp/random`, `dpnp/scipy`)
- `out=`: accepts `usm_ndarray`, casts like NumPy, no needless copy of `out`'s old contents.
- Compute dtype from `default_float_type`, including tolerances and empty input.
- `dpnp.random`: `_check_queues` on array parameters, no device wait for host lists, NumPy's
  seeding/spawn semantics, documented cross-device reproducibility only where it holds.
- `dpnp.scipy`: SciPy's argument validation and section names; `overwrite_*` never aliases another
  operand.

### `dpnp.tensor` and Cython (`dpnp/tensor/`)
- Array API only; NumPy extensions go in `dpnp`. Defaults and return types follow the spec draft.
- A `public`/`api` change in `_usmarray.pyx`/`.pxd` changes the generated C header: changelog it.
- New `.pyx`/`.pxd` keep the `# cython:` header directives of their neighbours.

### Tests (`dpnp/tests/`)
- A fix's test fails on master; error tests run on both `xp`; helpers from `helper.py`.
- `third_party/` mirrors CuPy upstream: commented-out code there is intended; dpnp-only tests go in
  `test_*.py`; remove a "not supported yet" skip when the feature lands.
- `.tbl` skip lists: exact node IDs relative to `dpnp/`; entries updated on rename.

### C++ public headers (`dpnp/include/`)
- C++20 (the header rejects older standards; dpnp builds as C++20 since #3190), include what is used, NULL-checked C-API results, dpctl ownership honoured.

### CI and workflows (`.github/`, `ci/`)
- Matrix fan-out: one failed build leg must not skip every test job or leave required checks
  unreported; merge-queue (`merge_group`) only for workflows with required checks.
- Pins reachable by Dependabot; Miniforge versions consistent; retention long enough to bisect.
- Scripts fail loudly: no retry loops that hide auth errors, no green run that did nothing.

### Packaging (`conda-recipe/`, `pyproject.toml`, `environments/`)
- Floors for compiler, oneMKL, numpy and dpctl never drop silently; dev vs release dpctl pins move
  together; run-exports that drag in unused packages stay ignored; wheel tags match the binaries.

### Docs (`doc/`)
- New members listed so they render; deprecated ones moved to `_deprecated.rst`; examples runnable.

### Dependency bumps (Dependabot, `bump-sycl-deps`)
- Check the version and every value derived from it agree: asset file names, download URLs and
  install directories (`bump-sycl-deps`). A `dpctl` floor raise is handled by hand; a change to the
  Coverity inputs (`environments/dpctl_pkg.txt`, inline pins in `coverity.yml`) needs a manual Coverity
  run on master, since a branch dispatch only builds and does not submit.

## Do not report
- Anything pre-commit enforces: black, isort, flake8, pylint, cython-lint, clang-format, gersemi,
  codespell, pyupgrade, actionlint, shellcheck, bandit, gitleaks, pretty-format-toml.
- `dpnp/_version.py` (versioneer) and `dpnp/tensor/include/dlpack/` (vendored).
- That `@pytest.mark.slow` tests are skipped in CI.
- An unchanged licence year in a moved or edited file (flag a changed one instead).
- Commented-out upstream code in `dpnp/tests/third_party/`.
- Missing ASV benchmarks for a new function: maintainers take those as follow-ups.
- Pre-existing problems outside the diff, unless the diff makes them reachable; then report it
  once, graded by its real impact (a newly reachable data race is still critical).
- The same root cause at each call site: report it once, at the shared helper, and not at all when
  Copilot or a maintainer already raised it on the PR or the author already fixed it.
- Failure paths that need a small host allocation to throw (`std::bad_alloc` of a holder tuple) or
  a marker-kernel submission to fail: at most low, and not when a code comment documents the
  chosen behaviour (e.g. leaking rather than freeing memory that pending work may still use).
- `[build-system]` requiring the released dpctl while `[project]` requires the dev series: that
  split is deliberate (`.github/AGENTS.md`); ask at most whether the bump procedure was followed.

## Evidence bar
- Cite file:line for every behavioural claim; for numerical claims name the input, dtype and
  device class (GPU, OpenCL CPU, no-fp64 GPU) that fails, and the expected value.
- Do not claim a NumPy/SciPy incompatibility without naming the NumPy/SciPy behaviour and version.
- For a performance claim, name the path that adds the cost (sync, copy, launch); do not guess
  timings.
- A race claim names the producer, the consumer and the missing dependency.
