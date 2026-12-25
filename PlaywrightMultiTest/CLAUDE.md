# PlaywrightMultiTest

Unified NUnit + Playwright test runner. Runs ALL tests (desktop + browser) via `dotnet test`.

## Running Tests

```bash
# Full sweep with timestamped results
timestamp=$(date +%Y%m%d_%H%M%S) && dotnet test PlaywrightMultiTest/PlaywrightMultiTest.csproj --logger "trx;LogFileName=results_${timestamp}.trx" --results-directory PlaywrightMultiTest/TestResults

# Scoped dev run — use PMT_FILTER (substring), NOT --filter (see gotcha below)
PMT_FILTER=TensorView_Half_RoundTrip dotnet test PlaywrightMultiTest/PlaywrightMultiTest.csproj
```

PowerShell:

```powershell
$env:PMT_FILTER = "TensorView_Half"
dotnet test PlaywrightMultiTest/PlaywrightMultiTest.csproj -c Release
```

## How It Works
- `ProjectDiscovery` scans for `<PlaywrightMultiTest>` element in `.csproj` files
- **Blazor WASM**: publishes app, starts HTTPS static file server on **https://localhost:5551/** (ML port; ILGPU PMT uses 5451), sets `TEST_SERVER_URL` for desktop subprocesses, launches Chromium (with `--enable-unsafe-webgpu`), navigates to test page, enumerates tests from DOM
- **Console/Exe**: publishes app, runs binary as subprocess per test (via `SpawnDev.UnitTesting.ProcessRunner`); inherits `TEST_SERVER_URL` for HttpClient model/data loads
- Tests surfaced as NUnit `TestCaseSource`

## Parallel Scheduler (default ON)
Execution runs in `ProjectRunner.StartUp` (NUnit `OneTimeSetUp`) as backend **lanes**; `UnitTest1.RunTest` then just reports each cached `ScheduledOutcome` (so the trx + `playwright-latest.json` stay correct without re-running).
- **Phase A (parallel):** browser non-Wasm rows (sequential on the ONE shared Chromium page) ‖ CPU subprocs (cap 4) ‖ CUDA (cap 1) ‖ OpenCL (cap 1). The desktop matrix runs hidden under the browser lane, which is the Phase A long pole.
- **Phase B (isolated):** Wasm rows alone — Wasm pure-spin barrier workers STARVE under CPU oversubscription, so Wasm never overlaps any other CPU-heavy lane.
- **Phase C (alone):** rows of the categories HeavyModel, HeavyCpu, WasmHeavy and **Benchmark**, one at a time. A test that measures a time carries `Category = "Benchmark"`: in Phase A the browser lane and the desktop lanes share the card, and the times mean nothing.
- Lane classify: `DesktopLaneOf(TestTypeName)` (Cuda/CuRand/NvJpeg→cuda, OpenCL→opencl, else cpu); `IsWasm` = TypeName contains "Wasm".

**Env switches:**
- `PMT_PARALLEL=off` → original sequential per-case path (escape hatch).
- `PMT_FILTER=<substring>` → scopes the scheduled set (matches Name/TypeName/MethodName). A part with a minus in front takes tests out: `Conv1D_,-Conv1D_Bench`. Accepts a COMMA-SEPARATED list, matched as OR: `PMT_FILTER=Pipeline_Whisper,Pipeline_ZipVoice` gates both pipelines in ONE sweep instead of two.
- `PMT_EXCLUDE_CATEGORIES` → comma-separated category exclusion list, default includes `HeavyModel` (big-model end-to-end tests, ~minutes each). **Applied REGARDLESS of PMT_FILTER** — a scoped run targeting a HeavyModel test (e.g. the DA3 tests) silently schedules 0 tests and reports a fast trivial pass. To run one: clear the set AND scope by name: `PMT_EXCLUDE_CATEGORIES= PMT_FILTER=DA3_WebGPU_PlanReplay dotnet test ...`. A sub-minute "Passed" on a scoped heavy run means NOTHING RAN — check the `Phase A ... : 0 tests` line.
- `PMT_CONSOLE_LOG=<substring>[,<substring>...]` → a test's own console lines reach the log (browser console.log, desktop subprocess stdout),
  kept when they contain ANY listed substring; `1` or `*` keeps all. Unset = none (a passing test's Console.WriteLine is NOT in the log).
- `PMT_CPU_PARALLELISM` (4) · `PMT_CUDA_PARALLELISM` (1) · `PMT_OPENCL_PARALLELISM` (1) — per-lane caps. GPU lanes default 1 to avoid OOM/contention with the browser WebGPU lane sharing the card.

**⚠ `--filter` GOTCHA:** with the scheduler ON, `dotnet test --filter` does NOT scope EXECUTION — the NUnit adapter consumes `--filter` before it reaches this testhost, and the scheduler already ran the full enumerated set in `StartUp`. `--filter` only narrows what NUnit *reports*. **Use `PMT_FILTER` for scoped runs.**

## Key Constraints
- **Blazor WASM publish** takes under 2 minutes warm; a cold first publish in a fresh clone (package restore) can take well over 5. PMT kills a `dotnet` publish only when it prints nothing for `PMT_DOTNET_IDLE_SECONDS` (default 600) or runs past `PMT_DOTNET_MAX_SECONDS` (default 3600); the reason is in `init_status.log` ("TIMEOUT (no output for ...)"). It was a flat 300 s until 2026-11-18, which killed healthy cold publishes and then refused the whole sweep ("NO BROWSER PAGE").
- **Subprocess output capture**: `ProcessRunner.Run` waits for stream-EOF sentinels before reading output (SpawnDev.UnitTesting 2.5.3+). Without that, concurrent desktop runs can lose the final `TEST: {json}` line.
- **Blazor error detection**: checks `#blazor-error-ui` before/after each test
- **Console capture**: browser console errors/warnings via Playwright `page.Console` event
- **Never start duplicate test processes** — one PMT invocation per editor; pre-flight `Get-Process testhost` filtered to `*SpawnDev.ILGPU.ML*`
