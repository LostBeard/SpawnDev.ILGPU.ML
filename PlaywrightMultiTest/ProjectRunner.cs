using Microsoft.Playwright;
using SpawnDev.UnitTesting;
using System.Diagnostics;
using System.Text.Json;

namespace PlaywrightMultiTest
{
    public class ProjectRunner
    {
        /// <summary>ML PMT HTTPS port (5451 = ILGPU). Separate origin so IndexedDB/localStorage do not collide.</summary>
        private const int MlHttpsPort = 5551;
        private static string MlBaseUrl => $"https://localhost:{MlHttpsPort}/";

        public static ProjectRunner Instance => GetRunner().GetAwaiter().GetResult()!;
        private static Task<ProjectRunner>? _projectRunner;
        // Cleared once per run so the browser console log ACCUMULATES across lanes/page-recreations (otherwise a
        // later lane wipes an earlier lane's lines, e.g. WebGPU [Benchmark] numbers lost when the Wasm lane starts).
        private static bool _browserConsoleLogCleared;
        public List<TestableProject> TestableProjects { get; } = new List<TestableProject>();

        /// <summary>
        /// Returns an initialized ProjectRunner singleton
        /// </summary>
        /// <returns></returns>
        private static readonly object _projectRunnerLock = new();

        /// <summary>
        /// Returns the singleton's initialization task, creating it EXACTLY ONCE.
        /// </summary>
        /// <remarks>
        /// ⚠️ This used to be a bare <c>_projectRunner ??= …()</c>, which is NOT atomic: two threads can both
        /// read null and both start <see cref="Init"/>. NUnit reaches this from two places - test DISCOVERY
        /// (<c>TestCases</c>) and <c>OneTimeSetUp</c> (<see cref="StartUp"/>) - so the race is reachable in a
        /// normal run.
        ///
        /// ⚠️ WHAT IT COST, from PMT's own init_status.log on 2026-09-02:
        /// <code>
        ///   12:11:31.843  Init() complete. Total projects=2, total tests=2505   &lt;-- console project only
        ///   12:11:32.047  Phase A desktop lane 'cpu': ...                       &lt;-- scheduler runs off THIS
        ///   12:11:39.527  Publish SpawnDev.ILGPU.ML.Demo: exit=0                &lt;-- Blazor still publishing
        ///   12:11:45.463  Init() complete. Total projects=2, total tests=5005   &lt;-- the real set, too late
        /// </code>
        /// The scheduler started 0.2 s after the FIRST Init finished, when the Blazor project had not yet
        /// been published, served or opened - so <c>blazor?.Page</c> was null, the browser lane was skipped
        /// silently, and the sweep ran 2,500 desktop tests and NO browser tests. From the outside it is
        /// indistinguishable from a hang: lanes scheduled, no Chromium, no output. It cost most of a morning
        /// and TJ spotted it from the absence of a browser window, twice.
        ///
        /// Locking here is safe and cheap: it is contended once per process, and the lambda only STARTS the
        /// task (the await happens outside the lock, at each caller).
        /// </remarks>
        static Task<ProjectRunner> GetRunner()
        {
            if (_projectRunner != null) return _projectRunner;
            lock (_projectRunnerLock)
            {
                return _projectRunner ??= new Func<Task<ProjectRunner>>(async () =>
                {
                    var ret = new ProjectRunner();
                    await ret.Init().ConfigureAwait(false);
                    return ret;
                })();
            }
        }

        /// <summary>
        /// Private consturoctor to prevent external instantiation. The runner should only be created through the GetRunner property which ensures proper initialization.
        /// </summary>
        private ProjectRunner() { }

        /// <summary>Kill any leftover process whose executable lives under <paramref name="dir"/> — an orphaned
        /// console test subprocess from a prior run (e.g. one whose parent testhost was killed mid-run) keeps
        /// running and holds a file lock on the publish output, so the next <c>dotnet publish</c> fails instantly
        /// with a confusing "Build {project} failed" (a phantom failure that masks the real test results). Matched
        /// by the project's OWN full directory path, so it never touches another editor's processes.</summary>
        private static void KillLeftoverProcessesUnder(string dir, string label)
        {
            try
            {
                var full = System.IO.Path.GetFullPath(dir).TrimEnd('\\', '/');
                foreach (var p in Process.GetProcesses())
                {
                    string? path = null;
                    try { path = p.MainModule?.FileName; } catch { /* access denied / already exited */ }
                    if (path != null && path.StartsWith(full, StringComparison.OrdinalIgnoreCase))
                    {
                        try { LogStatus($"Killing leftover process under {label}: PID {p.Id} ({path})"); p.Kill(true); p.WaitForExit(3000); }
                        catch { /* best effort */ }
                    }
                    p.Dispose();
                }
            }
            catch { /* best-effort cleanup; never block the build on it */ }
        }

        /// <summary>
        /// Runs dotnet and waits for it. A run is killed when it has printed NOTHING for <c>PMT_DOTNET_IDLE_SECONDS</c> (default 600: hung), or
        /// past <c>PMT_DOTNET_MAX_SECONDS</c> in all (default 3600). It used to be killed after a flat 300 s, which killed healthy work: a cold first
        /// publish of the demo in a fresh clone (restoring every package) ran past 300 s while still progressing, and PMT then refused the whole
        /// sweep with "no browser page" (Lore, 2026-11-18; the second publish took 35 s).
        /// </summary>

        /// <summary>
        /// Every Blazor publish leaves its fingerprinted _framework files (and their .br / .gz copies) beside the previous publish's; nothing removes them.
        /// 12-15: 25 GB here (publish 17 GB / 10,929 files + obj compressed 7.7 GB), and the Codecs demo's 62 GB filled the drive. Before a publish: the
        /// previous publish's _framework goes (the publish copies the current files again), and compressed copies older than a week (recompressed if needed).
        /// </summary>
        private static void ClearStalePublishOutput(ProjectDetails project, string wwwRoot)
        {
            try
            {
                var framework = Path.Combine(wwwRoot, "_framework");
                if (Directory.Exists(framework)) Directory.Delete(framework, recursive: true);
                var compressed = Path.Combine(project.Directory, "obj", "Release", "net10.0", "compressed");
                if (!Directory.Exists(compressed)) return;
                var cutoff = DateTime.UtcNow.AddDays(-7);
                foreach (var f in new DirectoryInfo(compressed).EnumerateFiles("*", SearchOption.AllDirectories))
                    if (f.LastWriteTimeUtc < cutoff) f.Delete();
            }
            catch (Exception ex) { LogStatus($"Clearing stale publish output of {project.Name} failed (continuing): {ex.Message}"); }
        }
        private static async Task<int> RunDotnetAsync(string args, string workingDir)
        {
            int idleSeconds = int.TryParse(Environment.GetEnvironmentVariable("PMT_DOTNET_IDLE_SECONDS"), out var idl) && idl > 0 ? idl : 600;
            int maxSeconds = int.TryParse(Environment.GetEnvironmentVariable("PMT_DOTNET_MAX_SECONDS"), out var mx) && mx > 0 ? mx : 3600;
            LogStatus($"RunDotnetAsync: dotnet {args.Split(' ')[0]} (killed after {idleSeconds}s without output or {maxSeconds}s in all)");
            var startInfo = new ProcessStartInfo("dotnet", args)
            {
                WorkingDirectory = workingDir,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
            };
            using var p = new Process();
            p.StartInfo = startInfo;
            p.EnableRaisingEvents = true;

            // Use event-based async reads to avoid pipe buffer deadlocks; every line resets the idle clock.
            long lastOutputTicks = Environment.TickCount64;
            p.OutputDataReceived += (_, e) => { if (e.Data != null) Interlocked.Exchange(ref lastOutputTicks, Environment.TickCount64); };
            p.ErrorDataReceived += (_, e) => { if (e.Data != null) Interlocked.Exchange(ref lastOutputTicks, Environment.TickCount64); };

            var exitTcs = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            p.Exited += (_, _) => exitTcs.TrySetResult(true);

            p.Start();
            LogStatus($"RunDotnetAsync: started PID={p.Id}");
            p.BeginOutputReadLine();
            p.BeginErrorReadLine();

            // Wait for exit, a silence of idleSeconds (hung) or maxSeconds in all
            long startTicks = Environment.TickCount64;
            string? killReason = null;
            bool exited = false;
            while (!exited)
            {
                var done = await Task.WhenAny(exitTcs.Task, Task.Delay(1000)).ConfigureAwait(false);
                if (done == exitTcs.Task) { exited = true; break; }
                long now = Environment.TickCount64;
                long idleMs = now - Interlocked.Read(ref lastOutputTicks);
                if (idleMs >= idleSeconds * 1000L) killReason = $"no output for {idleMs / 1000}s";
                else if (now - startTicks >= maxSeconds * 1000L) killReason = $"{(now - startTicks) / 1000}s in all";
                if (killReason != null) break;
            }

            if (exited)
            {
                // WaitForExit() with no args can hang if child processes still hold
                // redirected stream handles. Use a short timed wait instead.
                p.WaitForExit(5000);
                LogStatus($"RunDotnetAsync: done PID={p.Id} exit={p.ExitCode}");
                return p.ExitCode;
            }
            else
            {
                LogStatus($"RunDotnetAsync: TIMEOUT ({killReason}), killing PID={p.Id}...");
                Console.WriteLine($"[PMT] dotnet {args.Split(' ')[0]} killed: {killReason} (PMT_DOTNET_IDLE_SECONDS / PMT_DOTNET_MAX_SECONDS)");
                try { p.Kill(entireProcessTree: true); } catch { }
                return -1;
            }
        }
        /// <summary>
        /// Async initialization method for the ProjectRunner. This is where you can perform any setup that needs to happen before tests are enumerated, such as reading configuration files, setting up logging, etc.
        /// </summary>
        /// <returns></returns>
        // Status file for diagnosing startup hangs
        private static readonly string StatusFile = Path.Combine(
            AppContext.BaseDirectory, "..", "..", "..", "init_status.log");
        private static string? _startupBanner;
        private static readonly object TestLogLock = new();
        /// <summary>A line for init_status.log only: which test runs, for a run that stops answering (passing tests print nothing). Lanes log at once.</summary>
        internal static void LogTest(string msg)
        {
            lock (TestLogLock)
                try { File.AppendAllText(StatusFile, $"[{DateTime.Now:HH:mm:ss.fff}] {msg}\n"); } catch { }
        }

        private static void LogStatus(string msg)
        {
            if (_startupBanner != null && msg.StartsWith("Phase A", StringComparison.Ordinal))
            {
                var banner = _startupBanner; _startupBanner = null;
                LogStatus(banner);
            }
            var tid = Environment.CurrentManagedThreadId;
            var isPool = Thread.CurrentThread.IsThreadPoolThread;
            var line = $"[{DateTime.Now:HH:mm:ss.fff}] [T{tid}{(isPool ? ",pool" : "")}] {msg}";
            Console.Error.WriteLine($"[PlaywrightMultiTest] {msg}");
            try { File.AppendAllText(StatusFile, line + "\n"); } catch { }
        }

        private async Task Init()
        {
            try { File.WriteAllText(StatusFile, ""); } catch { } // clear
            LogStatus("Init() started");

            string[] args = Environment.GetCommandLineArgs();
            // Support both --filter=VALUE and --filter VALUE formats
            var filter = args.LastOrDefault(o => o.StartsWith("--filter="))?.Substring(9);
            if (filter == null)
            {
                for (int i = 0; i < args.Length - 1; i++)
                {
                    if (args[i] == "--filter")
                    {
                        filter = args[i + 1];
                        break;
                    }
                }
            }
            // `dotnet test --filter` is consumed by the NUnit adapter, NOT passed to this
            // testhost as a process arg — so PMT enumerates the FULL set and NUnit selects
            // cases afterwards. That was fine when RunTest executed per case, but the parallel
            // scheduler runs the enumerated set up-front in StartUp, so an unscoped enumeration
            // would run everything. PMT_FILTER (substring match, this testhost CAN read it) lets
            // dev runs scope the scheduled set: e.g. `PMT_FILTER=VectorAddTest dotnet test ...`.
            // ⚠️ NAME THE EXCLUDED CATEGORIES, EVERY RUN. Without this the only signal is Phase C's
            // "no heavy tests in this run (excluded by category, or none matched)", which cannot tell
            // "your filter matched nothing" from "your filter matched only tests I then skipped" - and the
            // run still ends in a green "Passed!".
            //
            // 🔴 THE CMD.EXE TRAP THIS EXISTS FOR. The documented way to include heavy tests is
            // `PMT_EXCLUDE_CATEGORIES=` (empty = exclude nothing). That works in bash. In cmd.exe and in a
            // .cmd/.bat file - which is how WMI-launched sweeps start - `set VAR=` DELETES the variable, so
            // ExcludedCategories() sees null and silently restores the DEFAULTS. MEASURED 2026-09-08: a run
            // scoped to DA3Small with `set PMT_EXCLUDE_CATEGORIES=` reported "Passed! Failed: 0, Passed: 8"
            // having run not one DA3 test. From cmd, pass a real non-empty value instead: any name that is
            // not a category, e.g. PMT_EXCLUDE_CATEGORIES=None.
            var activeExclusions = ExcludedCategories();
            // This early phase's output never reaches a sweep's main log (only the scheduler's lines do): keep the summary and print it with the first scheduler line, loudly when the heavy tests are in
            _startupBanner = (!activeExclusions.Contains("HeavyModel", StringComparer.OrdinalIgnoreCase)
                ? $"WARNING: HeavyModel is NOT excluded (excluded: {(activeExclusions.Length == 0 ? "nothing" : string.Join(", ", activeExclusions))}): every HeavyModel test will run too, serialized, one backend at a time. A normal full run excludes them (about 40 minutes); with them it takes hours. Unset PMT_EXCLUDE_CATEGORIES unless you mean this."
                : $"Excluded categories: {string.Join(", ", activeExclusions)}");
            LogStatus(activeExclusions.Length == 0
                ? "Excluded categories: NONE - every category will run."
                : $"Excluded categories: {string.Join(", ", activeExclusions)} "
                  + (Environment.GetEnvironmentVariable("PMT_EXCLUDE_CATEGORIES") == null
                      ? "(DEFAULT - PMT_EXCLUDE_CATEGORIES is unset; note `set VAR=` in cmd.exe UNSETS it)"
                      : "(from PMT_EXCLUDE_CATEGORIES)"));

            filter ??= Environment.GetEnvironmentVariable("PMT_FILTER");
            // Backend scoping, independent of the name filter - see LaneFilter().
            var laneFilter = LaneFilter();
            if (laneFilter != null)
                Console.WriteLine($"[PlaywrightMultiTest] PMT_LANES active: only [{string.Join(", ", laneFilter)}] lanes are scheduled.");
            if (!string.IsNullOrEmpty(filter))
            {
                LogStatus($"Test filter active: '{filter}' (substring match; comma-separated = OR)");
            }
            else
            {
                // ⚠️ SAY SO WHEN THE RUN IS UNSCOPED, EVERY TIME.
                //
                // The note above has explained this to source-readers for a long time and the mistake kept
                // being made anyway - `dotnet test --filter <x>` three separate times, each burning a full
                // multi-hour sweep, because the run LOOKS scoped and says nothing to the contrary. NUnit
                // selects wrapper cases AFTER PMT has already enumerated and scheduled the whole set, so
                // --filter changes almost nothing about the work done.
                //
                // A comment cannot warn anybody at 2am. This line can: it appears within seconds of start,
                // right where "did I actually scope this?" gets decided, and it costs one line of output on
                // a deliberate full sweep.
                LogStatus("Test filter: NONE - this run is UNSCOPED and will schedule EVERY test.");
                LogStatus("  NOTE: `dotnet test --filter ...` does NOT scope this work. NUnit applies it to "
                        + "PMT's wrapper cases only, after PMT has already enumerated and scheduled the full "
                        + "set. To actually scope a run use PMT_FILTER=<substring> (and PMT_CONSOLE_LOG=1 to "
                        + "keep the browser console for it).");
            }


            LogStatus("Discovering projects...");
            var projects = ProjectDiscovery.GetWorkspaceRoot();
            LogStatus($"Found {projects.Count()} projects");
            // add tests to _tests list based on the projects found. You can use the ProjectDetails to determine what kind of project it is and how to get the tests from it. For example, if it's a Blazor WASM project, you might want to start a Playwright instance and navigate to the app to get the tests. If it's a console app, you might want to run the exe with a specific argument to get the tests.
            foreach (var project in projects)
            {
                if (project.AppProjectType == ProjectType.BlazorWasm)
                {
                    var testableProject = new TestableBlazorWasm
                    {
                        ProjectDetails = project,
                    };
                    TestableProjects.Add(testableProject);

                    // PMT_LANES without a browser lane (PMT_LANES=cuda,cpu): nothing is published and no browser starts. The desktop
                    // subprocesses only fetch test files over HTTP, and those are the app's own wwwroot: served from the source folder. The
                    // publish took 133 s of a run of 172 s (12-24). No "Build <app>" row either: such a run says nothing about the app.
                    // The classes come from the app's last Release build; without one, any lane may be in it, and it is published below.
                    var classesOfLastBuild = project.TestClassNames();
                    var sourceWwwRoot = Path.Combine(project.Directory, "wwwroot");
                    if (laneFilter != null && classesOfLastBuild.Count > 0 && !classesOfLastBuild.Any(n => MatchesLane(laneFilter, n)) && Directory.Exists(sourceWwwRoot))
                    {
                        testableProject.Server = new StaticFileServer(sourceWwwRoot, MlBaseUrl);
                        testableProject.Server.Start();
                        Environment.SetEnvironmentVariable("TEST_SERVER_URL", MlBaseUrl);
                        testableProject.BrowserNotNeeded = true;
                        _enumeratedTypeNames.AddRange(classesOfLastBuild);
                        LogStatus($"PMT_LANES selects no browser lane: {project.Name} is not published, its test files are served from {sourceWwwRoot}");
                        continue;
                    }

                    var buildTest = new ProjectTest(testableProject, $"Build {project.Name}");
                    testableProject.Tests.Add(buildTest);

                    var indexPath = Path.Combine(testableProject.ProjectDetails.WwwRoot, "index.html");

                    // build a publish version of the app for testing.
                    // -p:BuildInParallel=false + -maxcpucount:1 keep the publish single-threaded so
                    // MSBuild worker nodes do not crash with MSB4166 ("Child node exited prematurely")
                    // when other crew (Riker / Tuvok) are running their own PMT sweeps in parallel.
                    LogStatus($"Publishing {project.Name}...");
                    ClearStalePublishOutput(project, testableProject.ProjectDetails.WwwRoot);
                    var pubResult = await RunDotnetAsync($"publish \"{project.CsprojPath}\" -c Release -p:BuildInParallel=false -maxcpucount:1", project.Directory).ConfigureAwait(false);
                    LogStatus($"Publish {project.Name}: exit={pubResult}");
                    if (pubResult != 0 || !File.Exists(indexPath))
                    {
                        // build failed
                        buildTest.SetError();
                        continue;
                    }

                    try
                    {
                        // start a static file server to serve the published output
                        // Fixed port so IndexedDB persists across runs (same origin = same IDB)
                        var baseUrl = MlBaseUrl;
                        testableProject.Server = new StaticFileServer(testableProject.ProjectDetails.WwwRoot, baseUrl);
                        // start https server to serve the Blazor WASM app
                        testableProject.Server.Start();
                        // Desktop DemoConsole subprocesses load models/test data via HTTP.
                        Environment.SetEnvironmentVariable("TEST_SERVER_URL", baseUrl);

                        // PMT_LANES without a browser lane (PMT_LANES=cuda,cpu): no browser. It used to open Chrome on the
                        // user's screen for every scoped desktop run and schedule nothing in it (TJ, NV1080, 2026-12-21). The
                        // server above stays: the desktop subprocesses read their test files from it.
                        var browserClasses = project.TestClassNames();
                        if (laneFilter != null && browserClasses.Count > 0 && !browserClasses.Any(n => MatchesLane(laneFilter, n)))
                        {
                            testableProject.BrowserNotNeeded = true;
                            _enumeratedTypeNames.AddRange(browserClasses);
                            LogStatus($"PMT_LANES selects no browser lane: the browser is not started (browser test classes: {string.Join(", ", browserClasses)})");
                            continue;
                        }

                        LogStatus("Installing Playwright browsers...");
                        var exitCode = Microsoft.Playwright.Program.Main(new[] { "install" });

                        if (exitCode != 0)
                        {
                            throw new Exception($"Playwright browser installation failed with exit code {exitCode}");
                        }

                        // create a playwright browser, navigate to the app, and enumerate the tests
                        LogStatus("Creating Playwright instance...");
                        testableProject.Playwright = await Playwright.CreateAsync().ConfigureAwait(false);
                        // launch browser
                        // Use persistent context so IndexedDB, localStorage, and
                        // File System Access permissions survive across test runs.
                        // This enables ShaderDebugService's debug folder persistence.
                        var userDataDir = Path.Combine(Path.GetTempPath(), "SpawnDev.ILGPU.ML.PlaywrightProfile");
                        Directory.CreateDirectory(userDataDir);
                        // The profile's HTTP cache goes before every run (same change as SpawnDev.ILGPU's PMT, 5.4.50, Data). A corrupt
                        // entry in it made a boot file fail with net::ERR_CACHE_READ_FAILURE; the .NET loader fetches boot files with
                        // cache "force-cache" and does not retry, so the test page never started (ILGPU 2026-11-05/10/24/25; here the
                        // "Failed to fetch / init timeout" runs fixed by deleting the profile). A run publishes fresh files anyway.
                        // WebGPU's shader caches and the site storage (OPFS model caches) are left alone.
                        foreach (var cacheDir in new[] { "Cache", "Code Cache" })
                        {
                            var path = Path.Combine(userDataDir, "Default", cacheDir);
                            try { if (Directory.Exists(path)) Directory.Delete(path, true); }
                            catch (Exception ex) { LogStatus($"Could not clear the profile's {cacheDir} ({ex.Message}); a corrupt entry there can stop the test page from starting"); }
                        }
                        if (BrowserStackRemote.Enabled)
                        {
                            // PMT_REMOTE=browserstack: a BrowserStack browser (Apple Metal etc.) through the Local tunnel (from SpawnDev.ILGPU's PMT)
                            (testableProject.Browser, testableProject.BrowserContext) =
                                await BrowserStackRemote.ConnectAsync(testableProject.Playwright, LogStatus).ConfigureAwait(false);
                        }
                        else
                        {
                        LogStatus($"Launching Chromium (persistent profile: {userDataDir})...");
                        testableProject.BrowserContext = await testableProject.Playwright.Chromium.LaunchPersistentContextAsync(
                            userDataDir,
                            new BrowserTypeLaunchPersistentContextOptions
                            {
                                Headless = false,
                                // The static server's test certificate (assets/testcert.pfx) is trusted only on machines where
                                // someone installed it. On any other PC (NV1080, 2026-12-21) the page was Chrome's certificate
                                // warning, no browser lane ran, and every scoped desktop run left that window on the user's
                                // screen. The BrowserStack path below already sets this.
                                IgnoreHTTPSErrors = true,
                                // Installed Chrome, NOT Playwright's bundled Chromium: the bundled build
                                // only ever exposes the SwiftShader SOFTWARE WebGPU adapter on this
                                // machine (probe: vendor=google arch=swiftshader isFallbackAdapter=true,
                                // fresh profile + ignore-blocklist made no difference) - every WebGPU perf
                                // number before 2026-07-03 was CPU-rasterizer time. Real Chrome exposes
                                // the hardware adapter (it is what users run anyway).
                                Channel = "chrome",
                                Args = BuildChromiumArgs()
                            }).ConfigureAwait(false);
                        testableProject.Browser = testableProject.BrowserContext.Browser;
                        }
                        // Grant all available permissions to avoid prompts. Not in WebKit: it does not know clipboard-write, and keeps failing with that name afterwards
                        if (Environment.GetEnvironmentVariable("PMT_BS_CAPS")?.Contains("playwright-webkit") != true) try
                        {
                            await testableProject.BrowserContext.GrantPermissionsAsync(
                                new[] { "clipboard-read", "clipboard-write", "camera", "microphone" }).ConfigureAwait(false);
                        }
                        catch (Exception ex) when (BrowserStackRemote.Enabled) { LogStatus($"BrowserStack: permissions not granted ({ex.Message})"); }
                        // Temporary: capture browser console output containing WGSL dumps to a log file
                        var wgslDumpDir = Path.Combine(project.Directory, "..", "PlaywrightMultiTest", "WGSLDumps");
                        Directory.CreateDirectory(wgslDumpDir);
                        var consoleLogPath = Path.Combine(wgslDumpDir, "browser_console.log");
                        // Clear ONCE per run (first browser setup) so subsequent lanes/page-recreations APPEND —
                        // otherwise a later lane (e.g. Wasm) wipes an earlier lane's lines (e.g. WebGPU benchmark
                        // numbers). Accumulating across lanes is what lets us read per-backend perf programmatically.
                        if (!_browserConsoleLogCleared) { File.WriteAllText(consoleLogPath, ""); _browserConsoleLogCleared = true; }
                        var wasmDumpChunks = new System.Collections.Generic.List<string>();

                        void HookPageConsole(Microsoft.Playwright.IPage page, string label)
                        {
                            page.Console += (_, msg) =>
                            {
                                var text = msg.Text;
                                // Capture Wasm binary dumps: collect base64 chunks and write to disk
                                if (text.StartsWith("[Wasm_DUMP]"))
                                {
                                    wasmDumpChunks.Add(text.Substring("[Wasm_DUMP]".Length));
                                }
                                else if (text.StartsWith("[Wasm_DUMP_END]") && wasmDumpChunks.Count > 0)
                                {
                                    try
                                    {
                                        var b64 = string.Join("", wasmDumpChunks);
                                        var bytes = Convert.FromBase64String(b64);
                                        var wasmPath = Path.Combine(wgslDumpDir, $"wasm_dump_{DateTime.Now:HHmmss}.wasm");
                                        File.WriteAllBytes(wasmPath, bytes);
                                        LogStatus($"Wasm binary dumped: {wasmPath} ({bytes.Length} bytes)");
                                    }
                                    catch (Exception ex) { LogStatus($"Wasm dump failed: {ex.Message}"); }
                                    wasmDumpChunks.Clear();
                                }
                                else if (text.StartsWith("[Wasm_DUMP_START]"))
                                {
                                    wasmDumpChunks.Clear();
                                }
                                // Log WGSL/Wasm traces, errors, and P2P-layer diagnostic lines so
                                // multi-popup WebRTC flows (P2P two-tab test) leave a trail for
                                // offline diagnosis.
                                if (text.Contains("WGSL") || text.Contains("@compute") || text.Contains("@workgroup_size") || text.Contains("WGSL_DUMP") || text.Contains("GLSL_DUMP") || text.Contains("[WasmWorker]") || text.Contains("[Wasm") || text.Contains("[Benchmark]") || text.Contains("CONV2D_TRACE") || text.Contains("TEX_UNIT") || text.Contains("PREPROCESS_TRACE") || text.Contains("LAYER_TRACE") || text.Contains("LOGITS_TRACE") || text.Contains("CPU_LOGITS") || text.Contains("DISP_TRACE") || text.Contains("TF_OFFSET") || text.Contains("[Peer]") || text.Contains("[RtcPeer]") || text.Contains("[sd_compute]") || text.Contains("[P2PCompute") || text.Contains("[P2P ") || text.Contains("[Torrent") || msg.Type == "error")
                                {
                                    try
                                    {
                                        File.AppendAllText(consoleLogPath, $"[{label}][{msg.Type}] {text}\n---END_MSG---\n");
                                    }
                                    catch { }
                                }
                            };
                        }

                        // Hook console on any popup/new page created by window.open so tests that
                        // drive multi-window flows (P2P two-popup test) capture diagnostics from
                        // every popup, not just the test-driver page.
                        testableProject.BrowserContext.Page += (_, newPage) =>
                        {
                            try { HookPageConsole(newPage, newPage.Url); } catch { }
                        };

                        // new page
                        testableProject.Page = await testableProject.BrowserContext.NewPageAsync().ConfigureAwait(false);
                        HookPageConsole(testableProject.Page, "main");

                        // go to the app's unit tests page.
                        var testPageUrl = new Uri(new Uri(baseUrl), testableProject.TestPage).ToString();
                        LogStatus($"Navigating to {testPageUrl}...");
                        await testableProject.Page.GotoAsync(testPageUrl).ConfigureAwait(false);
                        LogStatus("Page loaded, waiting for test table...");

                        // wait for tests to load
                        await testableProject.Page.WaitForSelectorAsync("table.unit-test-ready", new() { Timeout = 30000 }).ConfigureAwait(false);
                        LogStatus("Test table ready");

                        // Enumerate test rows via a single browser-side JS evaluation
                        // instead of one-IPC-per-row. With ~5000+ rows on the multi-
                        // backend ILGPU matrix the per-row round-trip pattern was
                        // burning multiple minutes of dead time after the page rendered
                        // but before the first test ran. Cribbed from Tuvok's
                        // tuvok-to-team-pmt-enumeration-speedup-2026-04-25.md (Codecs
                        // commit f16b27b). Same semantics, ~7000x fewer IPC calls.
                        var rowsJson = await testableProject.Page.EvaluateAsync<System.Text.Json.JsonElement>(@"() => {
                            const rows = document.querySelectorAll('table.unit-test-view tbody tr');
                            return Array.from(rows).map(r => ({
                                typeName: r.querySelector('.test-type-name')?.textContent ?? '',
                                methodName: r.querySelector('.test-method-name')?.textContent ?? '',
                                category: r.getAttribute('data-test-category') ?? ''
                            }));
                        }").ConfigureAwait(false);

                        var excludedCats = ExcludedCategories();
                    var wasmExcludedCats = WasmExcludedCategories();
                        int totalRows = rowsJson.GetArrayLength();
                        int excludedByCategory = 0;
                        for (int i = 0; i < totalRows; i++)
                        {
                            var row = rowsJson[i];
                            var typeName = row.GetProperty("typeName").GetString() ?? "";
                            var methodName = row.GetProperty("methodName").GetString() ?? "";
                            var category = row.TryGetProperty("category", out var catProp) ? (catProp.GetString() ?? "") : "";
                            var rowTest = new ProjectTest(testableProject, typeName, methodName, testPageUrl) { Category = category };

                            if (!string.IsNullOrEmpty(typeName)) _enumeratedTypeNames.Add(typeName);
                            if (filter != null && !MatchesFilter(filter, rowTest))
                            {
                                continue;
                            }

                            // Backend scoping (PMT_LANES) - applied like the name filter, before the
                            // category excludes, so a scoped run schedules nothing for the lanes it skips.
                            if (!MatchesLane(laneFilter, typeName))
                            {
                                continue;
                            }

                            // Default fast loop skips slow integration tests by category (e.g.
                            // "HeavyModel" — big-model end-to-end tests that run ~minutes via
                            // per-node shape readbacks). Applied REGARDLESS of PMT_FILTER, because
                            // the primary dev loop is a broad filter like PMT_FILTER=WebGPUTests —
                            // keeping the heavy tests off the single shared Chromium page there is
                            // exactly where the orphan-on-timeout overlap bug bites. To deliberately
                            // run a heavy test, clear the set (PMT_EXCLUDE_CATEGORIES=) and scope by
                            // name, or set PMT_EXCLUDE_CATEGORIES to a different category list.
                            // "WasmHeavy" is additionally skipped on Wasm-lane rows only (see
                            // WasmExcludedCategories).
                            if (IsCategoryExcluded(category, typeName, excludedCats, wasmExcludedCats))
                            {
                                excludedByCategory++;
                                continue;
                            }

                            testableProject.Tests.Add(rowTest);
                        }
                        LogStatus($"Browser tests enumerated: {testableProject.Tests.Count} tests"
                            + (excludedByCategory > 0 ? $" ({excludedByCategory} skipped by category [{string.Join(",", excludedCats)}])" : ""));

                    }
                    catch (Exception ex)
                    {
                        LogStatus($"Error initializing {project.Name}: {ex.Message}");
                        // ⚠️ FAIL THE RUN. This catch used to only log, so a browser that closed on launch
                        // (the bundled Chromium under --disable-software-rasterizer does) dropped EVERY
                        // browser test and the sweep still reported Passed. Found 2026-09-23 red-checking
                        // the WebGPU adapter probe in SpawnDev.VoxelEngine.
                        buildTest.SetError($"{project.Name} failed to initialize - none of its browser tests ran: {ex.Message}");
                    }
                }
                else if (project.AppProjectType == ProjectType.Exe)
                {
                    // enumerate tests by calling the console app. by default it will return a list of the tests in the exe

                    var testableProject = new TestableConsole
                    {
                        ProjectDetails = project,
                    };
                    TestableProjects.Add(testableProject);

                    var buildTest = new ProjectTest(testableProject, $"Build {project.Name}");
                    testableProject.Tests.Add(buildTest);

                    // build a publish version of the app for testing.
                    // Same MSBuild-worker resilience as the Blazor branch above.
                    // First kill any orphaned subprocess from a prior run still running out of this project's
                    // output dir — it locks the publish binary and would make this publish fail instantly.
                    KillLeftoverProcessesUnder(project.Directory, project.Name);
                    LogStatus($"Publishing {project.Name}...");
                    var pubResult = await RunDotnetAsync($"publish \"{project.CsprojPath}\" -c Release -p:BuildInParallel=false -maxcpucount:1", project.Directory).ConfigureAwait(false);
                    LogStatus($"Publish {project.Name}: exit={pubResult}");
                    var publishedBinary = project.ExistingPublishBinary;
                    if (pubResult != 0 || string.IsNullOrEmpty(publishedBinary))
                    {
                        // build failed
                        buildTest.SetError();
                        continue;
                    }

                    // get list of tests by running the exe with a specific argument.
                    // PMT_EMIT_CATEGORY=1 opts the console enumeration into the
                    // "Type.Method|Category" line format (SpawnDev.UnitTesting 2.5.5+) so the
                    // desktop lanes can honor the same HeavyModel gate as the browser lane.
                    // The child process inherits this env var (ProcessRunner uses
                    // UseShellExecute=false without overriding EnvironmentVariables).
                    Environment.SetEnvironmentVariable("PMT_EMIT_CATEGORY", "1");
                    var excludedCats = ExcludedCategories();
                    var wasmExcludedCats = WasmExcludedCategories();
                    int excludedByCategory = 0;
                    LogStatus($"Enumerating tests from {Path.GetFileName(publishedBinary)}...");
                    var result = await ProcessRunner.Run(publishedBinary).ConfigureAwait(false);
                    LogStatus($"Enumeration done: exit={result.ExitCode}, lines={result.Text.Split('\n', StringSplitOptions.RemoveEmptyEntries).Length}");
                    var testList = result.Text.Split(new[] { '\n', '\r' }, StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
                    foreach (var test in testList)
                    {
                        // Lines are "Type.Method", or "Type.Method|Category" when the enumeration
                        // honored PMT_EMIT_CATEGORY. Strip the trailing "|Category" before the dot
                        // split (method/type names never contain '|').
                        var line = test;
                        var category = "";
                        var pipeIdx = line.IndexOf('|');
                        if (pipeIdx >= 0)
                        {
                            category = line.Substring(pipeIdx + 1);
                            line = line.Substring(0, pipeIdx);
                        }

                        // get test type name
                        var typeName = line.Split(".")[0];

                        // get test method name — skip lines where the method part is empty (e.g.
                        // console output from initialization code like "[LocalTracker] foo..." that
                        // ends with a dot but has no real method name after it)
                        var parts = line.Split(".");
                        var methodName = parts.Length >= 2 ? parts[1] : "";
                        if (string.IsNullOrWhiteSpace(methodName)) continue;

                        var rowTest = new ProjectTest(testableProject, typeName!, methodName!) { Category = category };
                        if (!string.IsNullOrEmpty(typeName)) _enumeratedTypeNames.Add(typeName);
                        if (filter != null && !MatchesFilter(filter, rowTest))
                        {
                            continue;
                        }

                        // ⚠️ THE DESKTOP LANES ENUMERATE HERE, SEPARATELY FROM THE BROWSER LANES ABOVE.
                        // PMT_LANES was first applied only at the browser site; the run then correctly
                        // skipped WebGL and Wasm while still scheduling CPUTests, which is the single most
                        // expensive lane there is (~260 s per Kokoro pass). Verifying the browser half and
                        // assuming the whole run is exactly the "prove the switch reaches the code" trap.
                        if (!MatchesLane(laneFilter, typeName))
                        {
                            continue;
                        }

                        // Same HeavyModel-style category gate as the browser branch, applied
                        // REGARDLESS of PMT_FILTER. Clear PMT_EXCLUDE_CATEGORIES to run them.
                        if (IsCategoryExcluded(category, typeName, excludedCats, wasmExcludedCats))
                        {
                            excludedByCategory++;
                            continue;
                        }

                        testableProject.Tests.Add(rowTest);

                        rowTest.TestFunc = async (page) =>
                        {
                            // Subprocess timeout: 10 minutes covers every test that ships with the
                            // demo today plus 1-2 retries inside the subprocess. The slower P2P /
                            // WebRTC paths take 135-260s standalone (LargeBuffer_1MB / 10MB) and
                            // their TestMethod attributes specify 180s / 240s timeouts with up to
                            // RetryCount=2 - PMT's outer timeout has to cover the worst-case retry
                            // budget (3 * 240s = 720s). The TEST method's own [TestMethod
                            // (Timeout=...)] attribute still bounds the in-test work; PMT's outer
                            // timeout only fires if the subprocess itself wedges past the test's
                            // own timeout + retry budget. The previous 120s hardcoded value
                            // pre-empted every WebRTC test that did real peer discovery, even when
                            // the test's own attribute granted 180s+. Bumping to 10 minutes
                            // restores the contract: "PMT respects test-method timeouts."
                            var consoleCapMs = ConsoleTestTimeoutMs(rowTest);
                            var rowClock = System.Diagnostics.Stopwatch.StartNew();
                            var result = await ProcessRunner.Run(publishedBinary, rowTest.Name, timeout: consoleCapMs).ConfigureAwait(false);
                            rowClock.Stop();
                            var resultLines = result.Text.Split(new[] { '\n', '\r' }, StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
                            // ⚠️ PMT_CONSOLE_LOG applies to the DESKTOP lanes too. It was browser-only, so a
                            // Console.WriteLine benchmark line printed by a CUDA/OpenCL/CPU test was thrown
                            // away on success and the switch silently did nothing - which reads as "the test
                            // printed nothing" rather than "the harness dropped it". MEASURED 2026-09-03: a
                            // scoped CudaTests run with PMT_CONSOLE_LOG=Benchmark produced not one line, so
                            // the desktop half of a browser-vs-desktop comparison could not be obtained.
                            // ⚠️ StdOut, not Text. `Text` is the harness's protocol channel between the
                            // stream-EOF sentinels; a test's own Console.WriteLine lands in StdOut, and
                            // echoing `Text` printed nothing at all on the first attempt.
                            // ⚠️ StdOut FIRST, `Text` as the fallback. `Text` is the harness's protocol
                            // channel between the stream-EOF sentinels and does not always carry the test's
                            // own Console.WriteLine; whichever of the two has the lines, echo those.
                            var stdoutLines = (result.StdOut ?? "").Split(new[] { '\n', '\r' },
                                StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
                            EchoMatchingConsoleLines(rowTest.Name,
                                stdoutLines.Length > 0 ? stdoutLines : resultLines);
                            var testResltTest = resultLines.LastOrDefault(o => o.StartsWith("TEST: "))?.Substring(6);
                            var unitTest = testResltTest != null ? JsonSerializer.Deserialize<UnitTest>(testResltTest) : null;
                            if (unitTest == null)
                            {
                                // No `TEST: {json}` line => the subprocess crashed (often a NATIVE abort:
                                // access violation, CUDA/driver fault, stack overflow) BEFORE the in-process
                                // runner could report, so there is no catchable managed exception. Surface the
                                // exit code + captured output tails so the failure is diagnosable instead of a
                                // context-free "Test run failed".
                                static string Tail(string? s, int n) => string.IsNullOrEmpty(s) ? "(empty)"
                                    : (s!.Length <= n ? s : "..." + s.Substring(s.Length - n));

                                // ⚠️ THE STDERR TAIL MUST REACH THE EXCEPTION MESSAGE, NOT JUST THE ASYNC
                                // PLUMBING BELOW IT. At 1400 chars a .NET unhandled-exception dump spends
                                // the whole budget on ThreadPool/AsyncStateMachine frames and the LINE THAT
                                // NAMES THE FAILURE scrolls off the top - MEASURED 2026-09-04 on
                                // DirectOnnxLoading_MobileNetV2, where the report contained fifteen frames of
                                // AsyncTaskMethodBuilder and not one word of what threw. A crash report that
                                // cannot name the crash is not a report.
                                // 🔴 A KILL IS NOT A CRASH, AND THE TWO NEED OPPOSITE FIXES. When the outer
                                // cap fires, ProcessRunner kills the subprocess: exit=-1, and because it
                                // never got to flush, BOTH tails are empty. That is indistinguishable from
                                // a native abort by exit code alone - but not by the CLOCK, which is why
                                // the row is timed.
                                //
                                // ⚠️ MEASURED 2026-09-08: nine CPU rows reported "subprocess crashed,
                                // exit=-1" with empty output on the first completed HeavyModel sweep, and
                                // were carried into a handoff as untriaged correctness failures. They had
                                // been killed at the cap. Naming the cap is the difference between "this
                                // test is broken" and "this test needs longer than PMT allowed it".
                                var elapsed = rowClock.Elapsed.TotalMilliseconds;
                                if (elapsed >= consoleCapMs * 0.95)
                                    throw new Exception(
                                        $"PMT KILLED this test at its outer console cap - it did not crash. "
                                        + $"Ran {elapsed / 1000:F0}s against a cap of {consoleCapMs / 1000:F0}s "
                                        + $"({(IsHeavyGated(rowTest) ? "heavy row" : "light row")}, "
                                        + $"category '{rowTest.Category}'). The subprocess was killed before it "
                                        + "could report, which is why both tails below are empty. Raise "
                                        + "PMT_CONSOLE_TIMEOUT_MS for this run, or find out why the test now "
                                        + $"needs more than {consoleCapMs / 1000:F0}s.\n"
                                        + $"stdout tail:\n{Tail(result.StdOut, 2200)}\n"
                                        + $"stderr tail:\n{Tail(result.StdErr, 12000)}");

                                throw new Exception(
                                    $"Test run failed (no 'TEST:' line - subprocess crashed after "
                                    + $"{elapsed / 1000:F0}s, cap {consoleCapMs / 1000:F0}s). exit={result.ExitCode}\n"
                                    + $"stdout tail:\n{Tail(result.StdOut, 2200)}\n"
                                    + $"stderr tail:\n{Tail(result.StdErr, 12000)}");
                            }
                            var stateMessage = unitTest.ResultText;
                            rowTest.Result = unitTest.Result;

                            if (rowTest.Result == TestResult.Unsupported)
                            {
                                if (string.IsNullOrWhiteSpace(stateMessage))
                                {
                                    stateMessage = "Skipped";
                                }
                            }
                            else if (rowTest.Result == TestResult.Error)
                            {
                                // Use the actual error details from the test runner, not just
                                // the result enum name ("Error"). unitTest.Error contains the
                                // real exception message and stack trace.
                                var errorDetail = !string.IsNullOrWhiteSpace(unitTest.Error)
                                    ? unitTest.Error
                                    : stateMessage;
                                if (string.IsNullOrWhiteSpace(errorDetail))
                                {
                                    errorDetail = "Failed";
                                }
                                rowTest.ResultMessage = errorDetail;
                                throw new Exception(errorDetail);
                            }
                            else
                            {
                                if (string.IsNullOrWhiteSpace(stateMessage))
                                {
                                    stateMessage = "Success";
                                }
                            }

                            rowTest.ResultMessage = stateMessage;
                            rowTest.Result = unitTest.Result;
                            var nmtt = true;
                        };
                    }

                    LogStatus($"Console tests enumerated for {project.Name}: {testableProject.Tests.Count} tests"
                        + (excludedByCategory > 0 ? $" ({excludedByCategory} skipped by category [{string.Join(",", excludedCats)}])" : ""));

                    var nmt11 = true;
                }
            }
            // A scope that selects nothing must FAIL, not pass. With PMT_FILTER / PMT_LANES matching zero
            // real tests only the Build rows remain, the run reports "Passed!" and it reads exactly like the
            // scoped test passing. PMT_LANES matches the test CLASS name (DesktopXTests, WebGPUTests, ...),
            // not a lane label like "cpu", which is the easy way to hit this.
            if ((!string.IsNullOrEmpty(filter) || laneFilter != null)
                && TestableProjects.Count > 0
                && !TestableProjects.Any(p => p.Tests.Any(t => t.TestTypeName != null)))
            {
                var scopeTest = new ProjectTest(TestableProjects[0], "PMT scope matched no tests");
                scopeTest.SetError($"PMT_FILTER='{filter}' PMT_LANES='{(laneFilter == null ? "" : string.Join(",", laneFilter))}' selected 0 tests. PMT_LANES matches test class names; the classes here are: {string.Join(", ", _enumeratedTypeNames.Distinct())}");
                TestableProjects[0].Tests.Add(scopeTest);
            }
            LogStatus($"Init() complete. Total projects={TestableProjects.Count}, " +
                $"total tests={TestableProjects.Sum(p => p.Tests.Count)}");
            var nmt = true;
        }
        // Every test class name seen during enumeration, before scoping - named in the "matched no tests" error.
        readonly List<string> _enumeratedTypeNames = new();
        IEnumerable<TestCaseData>? _TestCases;
        public IEnumerable<TestCaseData> TestCases => _TestCases ??= GetPlaywrightTasks();

        /// <summary>
        /// Returns all the tests that are found. This is called before StartUp, so you should not rely on any services or infrastructure being available when this is called. You can return any tests you want to run here, and they will be run by the test runner.
        /// </summary>
        /// <returns></returns>
        public IEnumerable<TestCaseData> GetPlaywrightTasks()
        {
            Debug.WriteLine("GetPlaywrightTasks()");
            foreach (var testableProject in TestableProjects)
            {
                foreach (var test in testableProject.Tests)
                {
                    var testCaseData = new TestCaseData(test).SetName(test.Name).SetCategory(test.TestTypeName ?? test.Name);
                    yield return testCaseData;
                }
            }
            var nmt = true;
            // Playwright-level P2P integration tests (multi-tab real-WebRTC, ~120s timeouts).
            // GATED OFF — P2P backend is on hold (core-6 focus), consistent with the P2P unit
            // tests gated out of the Demo/DemoConsole registrations. Uncomment to re-enable
            // alongside the P2PLogicTests registration blocks in the Program.cs files.
            // The P2PSwarm* helper methods below are retained for that re-enable.
            // foreach (var testableProject in TestableProjects)
            // {
            //     if (testableProject is TestableBlazorWasm)
            //     {
            //         var proj = testableProject;
            //         yield return new TestCaseData(new ProjectTest(proj, "P2PSwarm", "TwoTab_PeerDiscovery")
            //         {
            //             TestFunc = async (page) => await P2PSwarmTwoTabTest(page, (TestableBlazorWasm)proj),
            //         }).SetName("P2PSwarm.TwoTab_PeerDiscovery").SetCategory("P2PSwarm");
            //
            //         yield return new TestCaseData(new ProjectTest(proj, "P2PSwarm", "PeerStability_NoCascadeAfterHandshake")
            //         {
            //             TestFunc = async (page) => await P2PSwarmStabilityTest(page, (TestableBlazorWasm)proj),
            //         }).SetName("P2PSwarm.PeerStability_NoCascadeAfterHandshake").SetCategory("P2PSwarm");
            //
            //         yield return new TestCaseData(new ProjectTest(proj, "P2PSwarm", "RenderMandelbrot_PaintsCanvas")
            //         {
            //             TestFunc = async (page) => await P2PSwarmRenderMandelbrotTest(page, (TestableBlazorWasm)proj),
            //         }).SetName("P2PSwarm.RenderMandelbrot_PaintsCanvas").SetCategory("P2PSwarm");
            //     }
            // }
        }

        /// <summary>
        /// Playwright-level P2P test: drives two tabs via CDP - creates a swarm in tab 1,
        /// joins from tab 2 via the auto-shared join link, verifies peer count goes up,
        /// then closes tab 2 to verify peer dropout.
        ///
        /// Reads ComputeSwarm state via the demo's PublishToHarness mechanism (same hook
        /// WasmP2PBrowserTests.ComputeSwarm_Benchmark_RoundTrips_BetweenTwoPopups uses).
        /// The demo writes <c>computeSwarmState_&lt;testId&gt;</c> to its own window when
        /// <c>?testId=</c> is in the URL; Playwright reads it via Page.EvaluateAsync.
        /// No DOM scraping, no fragile XPath, no fake "tracker can't relay same-context"
        /// excuse - if peer discovery breaks, this test FAILS.
        /// </summary>
        private static async Task P2PSwarmTwoTabTest(IPage page1, TestableBlazorWasm blazorProj)
        {
            var baseUrl = MlBaseUrl.TrimEnd('/');
            var coordTestId = $"twotab-coord-{Guid.NewGuid():N}".Substring(0, 24);
            var workerTestId = $"twotab-work-{Guid.NewGuid():N}".Substring(0, 24);

            // Tab 1: coordinator. autoCreate=true triggers the create-swarm flow on load.
            var coordPage = await blazorProj.BrowserContext.NewPageAsync();
            coordPage.Console += (_, msg) => LogStatus($"[Coord {msg.Type}] {msg.Text}");

            var coordUrl = $"{baseUrl}/compute?testId={Uri.EscapeDataString(coordTestId)}&autoCreate=true";
            await coordPage.GotoAsync(coordUrl);

            // PublishToHarness writes the state as a JSON STRING via SpawnDev.SpawnJS's
            // serializing JS.Set, so we parse on read. Helper isolates the parse.
            const string parseStateJs = "(k) => { var v = globalThis[k]; return typeof v === 'string' ? JSON.parse(v) : v; }";

            // Wait for the demo to publish a join link to its own window.
            string? joinLink = await WaitForJsValueAsync(coordPage,
                $"() => {{ var s = ({parseStateJs})('computeSwarmState_{coordTestId}'); return s ? s.joinLink : null; }}",
                timeoutSeconds: 60,
                label: $"coordinator joinLink for {coordTestId}");

            if (string.IsNullOrEmpty(joinLink) || !joinLink.StartsWith("http"))
                throw new Exception($"Coordinator did not publish a usable joinLink: '{joinLink}'");
            LogStatus($"[P2P TwoTab] Join URL: {joinLink[..Math.Min(80, joinLink.Length)]}...");

            // Tab 2: worker. autojoin=1 skips the consent dialog.
            var separator = joinLink.Contains('?') ? "&" : "?";
            var workerUrl = $"{joinLink}{separator}autojoin=1&testId={Uri.EscapeDataString(workerTestId)}";

            var page2 = await blazorProj.BrowserContext.NewPageAsync();
            page2.Console += (_, msg) => LogStatus($"[Worker {msg.Type}] {msg.Text}");
            try
            {
                await page2.GotoAsync(workerUrl);
                LogStatus("[P2P TwoTab] Worker tab opened, waiting for peer discovery...");

                // Wait for coordinator to see at least one peer. Real WebRTC peer
                // discovery + DTLS over hub.spawndev.com can take up to ~60-80s on
                // a cold tracker connection. Logged per poll so we can see progress.
                var peerCountJs = $"() => {{ var s = ({parseStateJs})('computeSwarmState_{coordTestId}'); return s ? s.peerCount : null; }}";
                int lastLogged = -1;
                var peerCount = await WaitForJsValueAsync(coordPage, peerCountJs,
                    timeoutSeconds: 120,
                    label: "coordinator.peerCount >= 1",
                    predicate: v =>
                    {
                        var n = AsInt(v);
                        if (n.HasValue && n.Value != lastLogged)
                        {
                            LogStatus($"[P2P TwoTab] coord.peerCount={n.Value}");
                            lastLogged = n.Value;
                        }
                        return n.HasValue && n.Value >= 1;
                    });

                var pc = AsInt(peerCount) ?? -1;
                if (pc < 1)
                    throw new Exception($"Coordinator never saw a peer (final peerCount={peerCount}). " +
                        "Check that BrowserContext.NewPageAsync produces distinct WebTorrent PeerIds " +
                        "and the tracker is reachable.");

                LogStatus($"[P2P TwoTab] Peer connected ✓ (coord.peerCount={pc})");

                // Diagnostic: dump peerIds so a phantom-registration bug can be diagnosed
                // when peerCount > 1 (one tab, but the coordinator sees multiple peers).
                var peerIdsJs = $"() => {{ var s = ({parseStateJs})('computeSwarmState_{coordTestId}'); return s ? JSON.stringify(s.peerIds) : '[]'; }}";
                var peerIdsConnected = await coordPage.EvaluateAsync<string>(peerIdsJs);
                LogStatus($"[P2P TwoTab] peerIds at connected: {peerIdsConnected}");

                // Close worker tab to verify dropout.
                await page2.CloseAsync();
                page2 = null;

                LogStatus("[P2P TwoTab] Worker closed, waiting for peer dropout...");
                // BRRTC-DIAG: probe each poller's state across the dropout window
                try
                {
                    var pcCount = await coordPage.EvaluateAsync<int?>("() => globalThis.__brrtc_pc_count");
                    LogStatus($"[P2P TwoTab][BRRTC-DIAG] pc_count={pcCount}");
                    for (int probe = 0; probe < 18; probe++)
                    {
                        await Task.Delay(5000);
                        var states = await coordPage.EvaluateAsync<string?>(
                            "() => { var n = globalThis.__brrtc_pc_count || 0; var arr = []; for (var i = 1; i <= n; i++) { arr.push(globalThis['__brrtc_pc_' + i] || '?'); } return arr.join(' || '); }");
                        var synthStates = await coordPage.EvaluateAsync<string?>(
                            "() => { var n = globalThis.__brrtc_pc_count || 0; var arr = []; for (var i = 1; i <= n; i++) { var s = globalThis['__brrtc_synth_' + i]; if (s) arr.push('#' + i + ':' + s); } return arr.join(' | '); }");
                        var bridgeOnClose = await coordPage.EvaluateAsync<string?>("() => globalThis.__bridge_wire_onclose");
                        var bridgeSchedule = await coordPage.EvaluateAsync<string?>("() => globalThis.__bridge_schedule_unreg");
                        var bridgeUnreg = await coordPage.EvaluateAsync<string?>("() => globalThis.__bridge_unregister_fired");
                        var bridgeShort = await coordPage.EvaluateAsync<string?>("() => globalThis.__bridge_short_circuit");
                        var bridgeWireset = await coordPage.EvaluateAsync<string?>("() => globalThis.__bridge_wireset_dump");
                        var pcNow = await coordPage.EvaluateAsync<object?>(peerCountJs);
                        LogStatus($"[P2P TwoTab][BRRTC-DIAG] t+{(probe+1)*5}s peerCount={pcNow} states={states}");
                        if (!string.IsNullOrEmpty(synthStates))
                            LogStatus($"[P2P TwoTab][BRRTC-DIAG] t+{(probe+1)*5}s synth={synthStates}");
                        if (!string.IsNullOrEmpty(bridgeOnClose))
                            LogStatus($"[P2P TwoTab][BRRTC-DIAG] t+{(probe+1)*5}s bridge_onclose={bridgeOnClose}");
                        if (!string.IsNullOrEmpty(bridgeSchedule))
                            LogStatus($"[P2P TwoTab][BRRTC-DIAG] t+{(probe+1)*5}s bridge_schedule={bridgeSchedule}");
                        if (!string.IsNullOrEmpty(bridgeUnreg))
                            LogStatus($"[P2P TwoTab][BRRTC-DIAG] t+{(probe+1)*5}s bridge_unregister={bridgeUnreg}");
                        if (!string.IsNullOrEmpty(bridgeShort))
                            LogStatus($"[P2P TwoTab][BRRTC-DIAG] t+{(probe+1)*5}s bridge_short={bridgeShort}");
                        if (!string.IsNullOrEmpty(bridgeWireset))
                            LogStatus($"[P2P TwoTab][BRRTC-DIAG] t+{(probe+1)*5}s bridge_wireset={bridgeWireset}");
                    }
                } catch (Exception ex) { LogStatus($"[P2P TwoTab][BRRTC-DIAG] probe error: {ex.Message}"); }
                var lastDropLogged = -1;
                var droppedCount = await WaitForJsValueAsync(coordPage, peerCountJs,
                    timeoutSeconds: 90,
                    label: "coordinator.peerCount returns to 0",
                    predicate: v =>
                    {
                        var n = AsInt(v);
                        if (n.HasValue && n.Value != lastDropLogged)
                        {
                            LogStatus($"[P2P TwoTab] coord.peerCount (post-drop)={n.Value}");
                            lastDropLogged = n.Value;
                        }
                        return AsInt(v) == 0;
                    });

                LogStatus($"[P2P TwoTab] Coordinator peer count after dropout: {droppedCount}");
                LogStatus("[P2P TwoTab] Two-tab peer discovery + dropout: COMPLETE ✓");
            }
            finally
            {
                if (page2 != null)
                {
                    try { await page2.CloseAsync(); } catch { }
                }
                try { await coordPage.CloseAsync(); } catch { }
            }
        }

        /// <summary>
        /// Live-demo regression test: opens coord + worker tabs through the demo's
        /// own `P2PCompute.CreateSwarmAsync` / `JoinSwarmAsync` flow (matching what
        /// the deployed RenderMandelbrot demo does), waits for the BT handshake to
        /// complete, then keeps both tabs open and asserts the connection STAYS
        /// alive without an SCTP cascade.
        ///
        /// Catches the rc.5 dedup-via-dispose cascade trigger that the original
        /// `TwoTab_PeerDiscovery` test missed: TwoTab waited for `peerCount &gt;= 1`
        /// (passes the moment the first peer connects), then immediately closed
        /// the worker tab and waited for `peerCount = 0`. A cascade-induced drop
        /// during the open window is indistinguishable from the worker-close drop
        /// in that flow, so the test passed for the wrong reason.
        ///
        /// This test fails on TWO conditions:
        ///   1. `peerCount` drops below 1 while BOTH tabs are still open (cascade
        ///      took out the connection without anyone closing).
        ///   2. Either tab's browser console emits a string matching the cascade
        ///      signature (`sctp-failure` / `User-Initiated Abort` /
        ///      `sctpCauseCode=12` / `[CH-ERROR-DIAG]`).
        ///
        /// The stability-window length (60s) was chosen because Captain's live repro
        /// 2026-05-03 fired the cascade within ~5-10s of BT handshake completion.
        /// 60s gives generous headroom while staying inside PMT's per-test timeout.
        /// </summary>
        private static async Task P2PSwarmStabilityTest(IPage page1, TestableBlazorWasm blazorProj)
        {
            var baseUrl = MlBaseUrl.TrimEnd('/');
            var coordTestId = $"stability-coord-{Guid.NewGuid():N}".Substring(0, 26);
            var workerTestId = $"stability-work-{Guid.NewGuid():N}".Substring(0, 26);

            // Capture cascade-signature messages from BOTH tabs into a shared list
            // and assert it's empty at the end. Match against the strings RtcPeer's
            // CH-ERROR-DIAG handler emits when Chromium fires the cascade.
            var cascadeMatches = new System.Collections.Concurrent.ConcurrentBag<string>();
            void ScanForCascade(string source, string text)
            {
                if (string.IsNullOrEmpty(text)) return;
                if (text.Contains("sctp-failure", StringComparison.OrdinalIgnoreCase)
                    || text.Contains("User-Initiated Abort", StringComparison.OrdinalIgnoreCase)
                    || text.Contains("sctpCauseCode=12", StringComparison.OrdinalIgnoreCase)
                    || text.Contains("[CH-ERROR-DIAG]", StringComparison.OrdinalIgnoreCase))
                {
                    cascadeMatches.Add($"[{source}] {text}");
                }
            }

            var coordPage = await blazorProj.BrowserContext.NewPageAsync();
            coordPage.Console += (_, msg) =>
            {
                LogStatus($"[Stability/Coord {msg.Type}] {msg.Text}");
                ScanForCascade("Coord", msg.Text);
            };

            var coordUrl = $"{baseUrl}/compute?testId={Uri.EscapeDataString(coordTestId)}&autoCreate=true";
            await coordPage.GotoAsync(coordUrl);

            const string parseStateJs = "(k) => { var v = globalThis[k]; return typeof v === 'string' ? JSON.parse(v) : v; }";

            string? joinLink = await WaitForJsValueAsync(coordPage,
                $"() => {{ var s = ({parseStateJs})('computeSwarmState_{coordTestId}'); return s ? s.joinLink : null; }}",
                timeoutSeconds: 60,
                label: $"coordinator joinLink for {coordTestId}");

            if (string.IsNullOrEmpty(joinLink) || !joinLink.StartsWith("http"))
                throw new Exception($"Coordinator did not publish a usable joinLink: '{joinLink}'");
            LogStatus($"[P2P Stability] Join URL: {joinLink[..Math.Min(80, joinLink.Length)]}...");

            var separator = joinLink.Contains('?') ? "&" : "?";
            var workerUrl = $"{joinLink}{separator}autojoin=1&testId={Uri.EscapeDataString(workerTestId)}";

            var page2 = await blazorProj.BrowserContext.NewPageAsync();
            page2.Console += (_, msg) =>
            {
                LogStatus($"[Stability/Worker {msg.Type}] {msg.Text}");
                ScanForCascade("Worker", msg.Text);
            };

            try
            {
                await page2.GotoAsync(workerUrl);
                LogStatus("[P2P Stability] Worker tab opened, waiting for peer discovery...");

                var peerCountJs = $"() => {{ var s = ({parseStateJs})('computeSwarmState_{coordTestId}'); return s ? s.peerCount : null; }}";
                int lastLogged = -1;
                await WaitForJsValueAsync(coordPage, peerCountJs,
                    timeoutSeconds: 120,
                    label: "coordinator.peerCount >= 1 (initial connect)",
                    predicate: v =>
                    {
                        var n = AsInt(v);
                        if (n.HasValue && n.Value != lastLogged)
                        {
                            LogStatus($"[P2P Stability] coord.peerCount={n.Value}");
                            lastLogged = n.Value;
                        }
                        return n.HasValue && n.Value >= 1;
                    });

                LogStatus("[P2P Stability] Peer connected. Holding both tabs open for 60s, asserting peerCount stays >= 1 with no SCTP cascade...");

                // Stability window: poll every 2s for 60s. peerCount must stay >= 1
                // the entire time. Closing either tab is FORBIDDEN - this is the
                // exact "sit there until they threw an error" scenario from Captain's
                // 2026-05-03 live repro.
                const int stabilitySeconds = 60;
                const int pollIntervalMs = 2000;
                int polls = stabilitySeconds * 1000 / pollIntervalMs;
                int minPeerCount = int.MaxValue;
                int firstDropAtPollIndex = -1;
                for (int i = 0; i < polls; i++)
                {
                    await Task.Delay(pollIntervalMs);
                    var raw = await coordPage.EvaluateAsync<object?>(peerCountJs);
                    var n = AsInt(raw);
                    if (n.HasValue)
                    {
                        if (n.Value < minPeerCount) minPeerCount = n.Value;
                        if (n.Value < 1 && firstDropAtPollIndex < 0)
                        {
                            firstDropAtPollIndex = i;
                            LogStatus($"[P2P Stability] FAIL: coord.peerCount dropped to {n.Value} at t+{(i + 1) * pollIntervalMs / 1000}s while both tabs still open");
                            // Keep polling so we can see what else happens, but the test will fail at the end.
                        }
                        if ((i + 1) % 5 == 0)
                            LogStatus($"[P2P Stability] t+{(i + 1) * pollIntervalMs / 1000}s peerCount={n.Value} (min={minPeerCount})");
                    }
                }

                LogStatus($"[P2P Stability] 60s window complete. minPeerCount={minPeerCount} cascadeMatches={cascadeMatches.Count}");

                if (firstDropAtPollIndex >= 0)
                {
                    var dropTimeSec = (firstDropAtPollIndex + 1) * pollIntervalMs / 1000;
                    throw new Exception(
                        $"P2PSwarm.PeerStability: coord.peerCount dropped below 1 (to {minPeerCount}) at t+{dropTimeSec}s while both tabs were still open. " +
                        $"This is the cascade-trigger regression. cascadeMatches={cascadeMatches.Count}");
                }

                if (cascadeMatches.Count > 0)
                {
                    var sample = string.Join(" | ", cascadeMatches.Take(3));
                    throw new Exception(
                        $"P2PSwarm.PeerStability: detected {cascadeMatches.Count} cascade-signature console message(s) in 60s window even though peerCount stayed >= 1. " +
                        $"Sample: {sample}");
                }

                LogStatus("[P2P Stability] PASS: peerCount stayed >= 1 for 60s with no SCTP cascade signatures observed.");
            }
            finally
            {
                if (page2 != null)
                {
                    try { await page2.CloseAsync(); } catch { }
                }
                try { await coordPage.CloseAsync(); } catch { }
            }
        }

        /// <summary>
        /// Live-demo regression test for the canvas paint pipeline: opens coord +
        /// worker through the demo's own swarm-create / swarm-join flow, waits for
        /// the BT handshake, clicks the Mandelbrot Render button on the coord, and
        /// asserts the canvas contains real (non-uniform) pixel data after the
        /// dispatch completes.
        ///
        /// Catches the 2026-05-03 blank-canvas regression: dispatch succeeded
        /// (timer ticked, "Rendered in 908ms" UI text shown) but the canvas stayed
        /// the dark-blue page background because the manual `PutImageBytes` path
        /// was wired to an `ElementReference` the JS-side `getElementById` could
        /// not resolve. The fix replaced that path with the canonical
        /// `CanvasRendererFactory` pattern; this test guards that flip from
        /// regressing.
        ///
        /// Failure conditions:
        ///   1. Dispatch never reports a timing (UI never shows "Rendered in").
        ///   2. The canvas is still uniform (max-min channel range &lt; 8) after
        ///      the dispatch — the cardinal "blank canvas" symptom.
        /// </summary>
        private static async Task P2PSwarmRenderMandelbrotTest(IPage page1, TestableBlazorWasm blazorProj)
        {
            var baseUrl = MlBaseUrl.TrimEnd('/');
            var coordTestId = $"render-coord-{Guid.NewGuid():N}".Substring(0, 24);
            var workerTestId = $"render-work-{Guid.NewGuid():N}".Substring(0, 24);

            var coordPage = await blazorProj.BrowserContext.NewPageAsync();
            coordPage.Console += (_, msg) => LogStatus($"[Render/Coord {msg.Type}] {msg.Text}");

            var coordUrl = $"{baseUrl}/compute?testId={Uri.EscapeDataString(coordTestId)}&autoCreate=true";
            await coordPage.GotoAsync(coordUrl);

            const string parseStateJs = "(k) => { var v = globalThis[k]; return typeof v === 'string' ? JSON.parse(v) : v; }";

            string? joinLink = await WaitForJsValueAsync(coordPage,
                $"() => {{ var s = ({parseStateJs})('computeSwarmState_{coordTestId}'); return s ? s.joinLink : null; }}",
                timeoutSeconds: 60,
                label: $"coordinator joinLink for {coordTestId}");

            if (string.IsNullOrEmpty(joinLink) || !joinLink.StartsWith("http"))
                throw new Exception($"Coordinator did not publish a usable joinLink: '{joinLink}'");

            var separator = joinLink.Contains('?') ? "&" : "?";
            var workerUrl = $"{joinLink}{separator}autojoin=1&testId={Uri.EscapeDataString(workerTestId)}";

            IPage? page2 = await blazorProj.BrowserContext.NewPageAsync();
            page2.Console += (_, msg) => LogStatus($"[Render/Worker {msg.Type}] {msg.Text}");

            try
            {
                await page2.GotoAsync(workerUrl);

                var peerCountJs = $"() => {{ var s = ({parseStateJs})('computeSwarmState_{coordTestId}'); return s ? s.peerCount : null; }}";
                await WaitForJsValueAsync(coordPage, peerCountJs,
                    timeoutSeconds: 120,
                    label: "coordinator.peerCount >= 1 for render dispatch",
                    predicate: v => { var n = AsInt(v); return n.HasValue && n.Value >= 1; });

                LogStatus("[P2P Render] Peer connected. Clicking Mandelbrot Render button...");

                // The Render button is the one whose handler binds to the
                // _mandelbrotRunning gating field. There's a single 'Render' button
                // on /compute scoped to the Mandelbrot panel.
                await coordPage.GetByText("Render", new() { Exact = true }).First.ClickAsync();

                // Wait up to 60s for the dispatch to finish + UI to publish the
                // _mandelbrotTimeMs timer. The demo writes timing into the same
                // computeSwarmState publish hook (extended in the harness flow).
                var renderedTextLocator = coordPage.Locator("text=Rendered in").First;
                await renderedTextLocator.WaitForAsync(new() { Timeout = 60_000 });
                LogStatus("[P2P Render] Dispatch finished, UI shows 'Rendered in ...'. Sampling canvas...");

                // Sample the Mandelbrot canvas — locate it by its parent containing
                // 'Distributed Mandelbrot' text rather than querySelector('canvas')
                // which would return whichever canvas is first in the DOM (n-body /
                // qr / others). A blank canvas yields range 0; even a faint
                // Mandelbrot has a dark body + bright outer ring, so range >= 8 is
                // conservative.
                var sampleJs = @"
                    () => {
                        var canvases = Array.from(document.querySelectorAll('canvas'));
                        var canvasInfo = canvases.map(c => ({ w: c.width, h: c.height, parentText: (c.parentElement && c.parentElement.innerText || '').slice(0,80), display: getComputedStyle(c).display }));
                        var c = canvases.find(c => {
                            var p = c.parentElement;
                            while (p) {
                                if ((p.innerText || '').includes('Distributed Mandelbrot')) return true;
                                p = p.parentElement;
                            }
                            return false;
                        });
                        if (!c) return { err: 'no Mandelbrot canvas found', allCanvases: canvasInfo };
                        var ctx = c.getContext('2d');
                        if (!ctx) return { err: 'no 2d ctx', canvasInfo: canvasInfo };
                        var w = c.width, h = c.height;
                        if (!w || !h) return { err: 'canvas has zero size: ' + w + 'x' + h };
                        var img = ctx.getImageData(0, 0, w, h);
                        var d = img.data;
                        var minR=255,minG=255,minB=255,maxR=0,maxG=0,maxB=0,nonZero=0;
                        var sampleStride = 64; // sample every 64th pixel
                        for (var i = 0; i < d.length; i += 4 * sampleStride) {
                            var r = d[i], g = d[i+1], b = d[i+2];
                            if (r|g|b) nonZero++;
                            if (r<minR) minR=r; if (r>maxR) maxR=r;
                            if (g<minG) minG=g; if (g>maxG) maxG=g;
                            if (b<minB) minB=b; if (b>maxB) maxB=b;
                        }
                        return { w:w, h:h, minR:minR, maxR:maxR, minG:minG, maxG:maxG, minB:minB, maxB:maxB, nonZero:nonZero, canvasCount: canvases.length };
                    }";

                var sampleResult = await coordPage.EvaluateAsync<JsonElement>(sampleJs);
                LogStatus($"[P2P Render] Canvas sample: {sampleResult}");

                if (sampleResult.TryGetProperty("err", out var errProp))
                    throw new Exception($"Canvas sample failed: {errProp.GetString()}");

                int rangeR = sampleResult.GetProperty("maxR").GetInt32() - sampleResult.GetProperty("minR").GetInt32();
                int rangeG = sampleResult.GetProperty("maxG").GetInt32() - sampleResult.GetProperty("minG").GetInt32();
                int rangeB = sampleResult.GetProperty("maxB").GetInt32() - sampleResult.GetProperty("minB").GetInt32();
                int maxRange = Math.Max(rangeR, Math.Max(rangeG, rangeB));

                if (maxRange < 8)
                    throw new Exception($"Canvas paint regression: blank canvas detected (max channel range={maxRange}). " +
                                        $"R={rangeR}, G={rangeG}, B={rangeB}. The Mandelbrot dispatch reported a timing " +
                                        $"but the canvas pixels are uniform — CanvasRendererFactory paint pipeline broken.");

                LogStatus($"[P2P Render] PASS: canvas painted with non-uniform pixels (max channel range={maxRange}).");
            }
            finally
            {
                if (page2 != null)
                {
                    try { await page2.CloseAsync(); } catch { }
                }
                try { await coordPage.CloseAsync(); } catch { }
            }
        }

        // Polls a JS expression on the page until it returns a non-null value (or one that
        // satisfies the optional predicate). Throws on timeout - no fake skip-on-timeout.
        // Returns the last value seen on the page when the predicate matches.
        private static async Task<object?> WaitForJsValueAsync(IPage page, string jsExpr,
            int timeoutSeconds, string label, Func<object?, bool>? predicate = null)
        {
            var deadline = DateTime.UtcNow.AddSeconds(timeoutSeconds);
            object? lastValue = null;
            while (DateTime.UtcNow < deadline)
            {
                try
                {
                    var raw = await page.EvaluateAsync<object?>(jsExpr);
                    lastValue = raw is JsonElement je
                        ? (je.ValueKind == JsonValueKind.Number ? (object)je.GetInt32()
                           : je.ValueKind == JsonValueKind.String ? je.GetString()
                           : je.ValueKind == JsonValueKind.True ? true
                           : je.ValueKind == JsonValueKind.False ? false
                           : je.ValueKind == JsonValueKind.Null ? null
                           : raw)
                        : raw;
                    if (predicate != null)
                    {
                        if (predicate(lastValue)) return lastValue;
                    }
                    else if (lastValue != null)
                    {
                        return lastValue;
                    }
                }
                catch { /* page navigating or not yet ready */ }
                await Task.Delay(500);
            }
            throw new Exception($"Timeout ({timeoutSeconds}s) waiting for {label}. Last value: {lastValue}");
        }

        // String overload helper - typed wait for a JS expression that returns a string.
        private static async Task<string?> WaitForJsValueAsync(IPage page, string jsExpr,
            int timeoutSeconds, string label)
        {
            var raw = await WaitForJsValueAsync(page, jsExpr, timeoutSeconds, label, v => v is string s && !string.IsNullOrEmpty(s));
            return raw as string;
        }

        // Coerces whatever shape Page.EvaluateAsync returns for a JS number (JsonElement,
        // long, int, double) into a nullable int. Returns null for non-numeric / null.
        private static int? AsInt(object? v) => v switch
        {
            int i => i,
            long l => (int)l,
            double d => (int)d,
            JsonElement je when je.ValueKind == JsonValueKind.Number => je.GetInt32(),
            _ => null,
        };

        // ───────────────────────── Parallel lane scheduler ─────────────────────────
        // The full sweep used to run strictly sequentially: NUnit's [Parallelizable
        // (ParallelScope.Self)] runs the TestCaseSource cases one at a time, and every
        // browser test clicked rows on a single shared Chromium page. This scheduler
        // moves execution into OneTimeSetUp (StartUp) and runs backend "lanes" in
        // parallel, then NUnit's RunTest just reports the cached per-test outcome.
        //
        // Lane model (v2 — LIGHT EVERYWHERE, THEN HEAVY ALONE):
        //   Phase A (parallel): LIGHT browser non-Wasm rows (sequential on the one page) ‖
        //     LIGHT CPU subprocesses (cap N) ‖ LIGHT CUDA (cap 1, GPU) ‖ LIGHT OpenCL (cap 1, GPU).
        //   Phase B (isolated): LIGHT Wasm rows alone — Wasm sort kernels spawn
        //     hardwareConcurrency pure-spin barrier workers that STARVE under CPU
        //     oversubscription, so Wasm never overlaps any other CPU-heavy lane.
        //   Phase C (serial): EVERY heavy row, one at a time, ONE BACKEND AT A TIME.
        //
        // 🔴 WHY PHASE C EXISTS (Captain's design, 2026-09-06). The concern is FALSE FAILURES FROM
        // RESOURCE STARVATION, not wall-clock. Three things forced it:
        //
        //   1. CPU and Wasm are BOTH CPU backends. Phase B already isolates Wasm for that reason, but
        //      nothing stopped a CPU-lane heavy test from overlapping the browser and GPU lanes.
        //   2. The CPU lane's light/heavy split keyed on "HeavyCpu" ONLY, so a "HeavyModel" test landed
        //      in the LIGHT bucket. MEASURED 2026-09-06: CPUTests.SDTurbo_Generate_E2E (HeavyModel,
        //      30-minute timeout, ~2.5 GB of sub-models) ran as a "light" CPU row holding 6.8 GB while
        //      three other lanes ran — free RAM fell to 585 MB and recovered to 7,014 MB the instant it
        //      finished. The whole dip was ONE test.
        //   3. A global one-at-a-time semaphore (the first attempt) fixed overlap but caused HEAD-OF-LINE
        //      BLOCKING: the browser lane is sequential on one page, so a browser row waiting on the gate
        //      also stalls every LIGHT row behind it. 1,881 browser rows sat idle behind one CPU test,
        //      with no "running" row and an enabled Run button — indistinguishable from a wedged sweep.
        //
        // Splitting by PHASE removes all three: nothing ever waits mid-list, heavy rows never overlap
        // anything, and peak memory becomes max(single heavy test) rather than sum(whatever overlapped).
        //
        // Phase C runs backends in the project's standing FAST-FIRST order (CLAUDE.md: verify on fast
        // backends first, WebGL/Wasm last) and groups by backend so model weights stay warm rather than
        // thrashing. The browser page is RECREATED before each browser group: browser lanes retain every
        // Context/Accelerator (~0.9 MiB/test measured), so after a full light sweep the heap carries
        // ~1.7 GB of retained contexts — exactly the wrong state to start a 2.5 GB model load from.
        //
        // Set PMT_PARALLEL=off to fall back to the original sequential per-case path.
        // PMT_HEAVY_GATE_CATEGORIES still selects what counts as heavy (see IsHeavyGated).

        public sealed record ScheduledOutcome(string Status, string? Message, double DurationMs);
        private readonly System.Collections.Concurrent.ConcurrentDictionary<string, ScheduledOutcome> _outcomes = new();
        public bool ParallelEnabled { get; private set; }
        public bool TryGetOutcome(string name, out ScheduledOutcome outcome) => _outcomes.TryGetValue(name, out outcome!);

        private static int EnvInt(string name, int dflt)
            => int.TryParse(Environment.GetEnvironmentVariable(name), out var v) && v > 0 ? v : dflt;

        // Per-lane concurrency caps (env-overridable). GPU-bound lanes default to 1 to
        // avoid OOM/contention with the browser WebGPU lane sharing the same card.
        private static int CapFor(string lane) => lane switch
        {
            // 1, not 4 — MEASURED, and the parallelism was costing failures while buying nothing.
            //
            // The ILGPU CPU accelerator saturates every core inside ONE process, so four console tests at
            // once is pure oversubscription (the HeavyCpu split below already says as much). What that
            // starves is not only the tests: the static file server is Kestrel hosted IN THIS PROCESS, and
            // most of these tests fetch their reference data over HTTP from it. Starve its thread pool and
            // a test that computes for 60ms sits waiting on a 2 KB file until it trips its timeout - which
            // is why the failures were always "passes in isolation", always timeouts, and a DIFFERENT test
            // each run (BlazingEdge_RoPE x3 one sweep, BlazingEdge_GroupNorm x3 the next).
            //
            // Full 4,488-test sweeps, same machine, same commit:
            //
            //   cap=4   35.5 min, 4 failures      cap=1   35.0 min, 1 failure
            //   cap=4   37.1 min, 6 failures
            //
            // Serialized is not slower - it is marginally FASTER, because the browser lane owns the
            // critical path and oversubscription never added throughput. The one remaining failure is a
            // live HuggingFace-hub download, i.e. genuinely external.
            //
            // Raise it with PMT_CPU_PARALLELISM if a future machine actually benefits - but measure the
            // failure count alongside the clock, because that is what the old default was trading away.
            "cpu" => EnvInt("PMT_CPU_PARALLELISM", 1),
            "cuda" => EnvInt("PMT_CUDA_PARALLELISM", 1),
            "opencl" => EnvInt("PMT_OPENCL_PARALLELISM", 1),
            "velocity" => EnvInt("PMT_VELOCITY_PARALLELISM", 1),   // like the CPU lane, one Velocity process already uses every core
            _ => EnvInt("PMT_DESKTOP_PARALLELISM", 4),
        };

        private static bool IsWasm(ProjectTest t) => (t.TestTypeName ?? "").Contains("Wasm", StringComparison.OrdinalIgnoreCase);

        // Substring, case-insensitive match against a test's full name / type / method.
        /// <summary>
        /// Echo a desktop subprocess's own console lines under <c>PMT_CONSOLE_LOG</c>, the same way the
        /// browser lane echoes <c>console.log</c>. <c>1</c> or <c>*</c> keeps everything; anything else is a
        /// case-insensitive substring filter. The harness's own protocol lines are never echoed.
        /// </summary>
        private static void EchoMatchingConsoleLines(string testName, string[] lines)
        {
            if (!ConsoleLogFilter.Enabled) return;
            var kept = lines.Where(l =>
                    !l.StartsWith("TEST: ", StringComparison.Ordinal)
                    && !l.StartsWith("RESULTS:", StringComparison.Ordinal)
                    && !l.StartsWith("READY:", StringComparison.Ordinal)
                    && ConsoleLogFilter.Matches(l))          // a comma list: any term
                .ToList();
            if (kept.Count == 0) return;
            // ⚠️ Console.ERROR, like the browser lane's echo. `dotnet test` does not surface a testhost's
            // stdout written from inside a test body; stderr it does. Writing these to stdout printed
            // nothing at all, which reads as "the test logged nothing".
            Console.Error.WriteLine($"[{testName}] Console: {kept.Count} matched log(s)");
            foreach (var l in kept) Console.Error.WriteLine($"  LOG: {l}");
        }

        // PMT_FILTER accepts a COMMA-SEPARATED list of substrings; a row matches if ANY of them
        // matches (OR, not AND). A filter with no comma behaves exactly as it always did.
        // A part with a minus in front takes tests out: "Conv1D_,-Conv1D_Bench" (only such parts: everything but those).
        //
        // Why: a release gate frequently has to cover two unrelated pipelines - e.g. Whisper AND
        // ZipVoice - and with a single substring there is no string that selects both without also
        // dragging in the other 20 Pipeline_* tests. The alternative was two full PMT invocations,
        // each paying the publish + static-server + Chromium-launch cost again, which is exactly the
        // kind of tax that gets a gate skipped at 2am.
        // ── PMT_LANES: run only the named backend lanes ────────────────────────────────────────────
        //
        // 🔴 WHY THIS EXISTS. The project's standing rule is FAST BACKENDS FIRST - "CUDA and/or OpenCL
        // (desktop) + WebGPU (browser)" for iteration, with the full six-backend sweep saved for the
        // release gate. PMT had PMT_FILTER (by test name) and category excludes, but NO way to scope by
        // BACKEND - so every iteration ran CPU at ~260 s per Kokoro pass and WebGL at ~2.5x realtime
        // regardless of whether the change could possibly affect them. On 2026-09-15 that turned a
        // one-question check into repeated 10-40 minute runs. TJ: "FUCK CPU AND EVERYTHING ELSE RIGHT NOW
        // UNTIL YOU GET THE 2 MAIN BACKENDS WORKING PERFECTLY ... that way we are not wasting time testing
        // shit code on shit backends that takes forever."
        //
        //   PMT_LANES=WebGPU,Cuda     iterate on the two that matter
        //   (unset)                   every lane, which is what a release gate wants
        //
        // Matched against the TEST CLASS name (WebGPUTests, CudaTests, OpenCLTests, CPUTests, WebGLTests,
        // WasmTests, DefaultTests, IntegrationTests), substring, case-insensitive - so "WebGPU" also
        // selects WebGPUNoSubgroupsTests, which is what you want when scoping to a backend.
        /// <summary>
        /// Chromium launch args, plus Dawn's shader dump when <c>PMT_DAWN_DUMP=1</c>.
        /// </summary>
        /// <remarks>
        /// 🔴 WHY THE DUMP MATTERS HERE. A Kokoro pass on WebGPU splits roughly into host dispatch prep
        /// and GPU execution waited on at the drains (~3.3 s of an ~8.5 s pass, MEASURED 2026-09-15). The
        /// host half has been attributed precisely (<c>createBindGroup</c> marshalling); the GPU half has
        /// only ever been measured IN AGGREGATE, so "it is just real GPU work" is an assumption, not a
        /// finding. The shaders are what settle it.
        /// <para>
        /// <c>dump_shaders</c> makes Tint emit the TRANSLATED BACKEND shader (HLSL on D3D12, SPIR-V on
        /// Vulkan) as well as the WGSL we handed it, so the question "is this kernel efficient" is
        /// answered by what the driver actually compiles rather than by what we think we emitted.
        /// <c>disable_symbol_renaming</c> keeps our <c>v_NNN</c> names so the dump is greppable.
        /// </para>
        /// <para>
        /// ⚠️ Ported from SpawnDev.ILGPU's PMT, which has had this since the bf16 radix
        /// ordering-transform miscompile. It was missing here, so the one repo containing the models
        /// worth profiling was the one that could not dump their shaders. Off by default - debug only,
        /// no effect on a normal run.
        /// </para>
        ///   <c>PMT_DAWN_DUMP=1 PMT_DAWN_LOG=&lt;path&gt; PMT_LANES=WebGPU PMT_FILTER=Kokoro ...</c>
        /// </remarks>
        private static string[] BuildChromiumArgs()
        {
            var args = new List<string>
            {
                "--enable-unsafe-webgpu",
                // NO "Vulkan" here: forcing Chromium's Vulkan feature on Windows pushed Dawn off its
                // native D3D12 path and the bundled Chromium silently fell back to the SwiftShader
                // SOFTWARE adapter (vendor=google, arch=swiftshader, isFallbackAdapter=true - caught by
                // WebGPU_AdapterIdentity_Probe 2026-07-03). Every WebGPU perf number measured before
                // that fix was CPU-software-rasterizer time.
                "--enable-features=WebGPUService,SkiaGraphite,FileSystemAccessPersistentPermission",
                "--ignore-gpu-blocklist",
                // Fail loudly rather than silently falling back to SwiftShader again.
                "--disable-software-rasterizer",
                // Unquantized GPU timestamps for 'timestamp-query' (Chrome otherwise rounds to 100us,
                // which zeroes most per-pass durations in the dispatch-plan kernel attribution).
                "--enable-webgpu-developer-features",
                "--no-sandbox",
                // Auto-grant file system write permission (no prompt)
                "--disable-features=FileSystemAccessPermissionPrompt",
                "--allow-file-access-from-files",
                // getUserMedia: Chromium's synthetic camera and microphone, no device picker (camera / microphone tests: Webcam_StartWebcam_DeliversFrames)
                "--use-fake-device-for-media-stream",
                "--use-fake-ui-for-media-stream"
            };

            // PMT_SOFTWARE_GPU=1: WebGPU and WebGL on Chrome's software renderer (SwiftShader), for machines without a GPU (GitHub's). Right and wrong show there, times say nothing.
            if (Environment.GetEnvironmentVariable("PMT_SOFTWARE_GPU") == "1")
            {
                args.Remove("--disable-software-rasterizer");
                // Chrome's watchdog ends the GPU process when it does not answer for long: there that is a hang, here one long dispatch on a processor
                args.AddRange(["--enable-unsafe-swiftshader", "--use-webgpu-adapter=swiftshader", "--use-angle=swiftshader", "--disable-gpu-watchdog"]);
                LogStatus("[PMT_SOFTWARE_GPU] WebGPU and WebGL on SwiftShader: do not read times from this run");
            }

            // PMT_CHROMIUM_ARGS="--flag-a --flag-b": extra launch arguments for an A/B (nothing is added by default).
            var extra = Environment.GetEnvironmentVariable("PMT_CHROMIUM_ARGS");
            if (!string.IsNullOrWhiteSpace(extra))
            {
                args.AddRange(extra.Split(' ', StringSplitOptions.RemoveEmptyEntries));
                LogStatus($"[PMT_CHROMIUM_ARGS] extra Chromium arguments: {extra}");
            }

            if (Environment.GetEnvironmentVariable("PMT_DAWN_DUMP") == "1")
            {
                var logFile = Environment.GetEnvironmentVariable("PMT_DAWN_LOG")
                    ?? Path.Combine(Path.GetTempPath(), "chrome_dawn_dump.log");
                try { if (File.Exists(logFile)) File.Delete(logFile); } catch { /* stale log, not fatal */ }
                args.Add("--enable-dawn-features=dump_shaders,disable_symbol_renaming");
                args.Add("--enable-logging");
                args.Add($"--log-file={logFile}");
                args.Add("--v=1");
                LogStatus($"[PMT_DAWN_DUMP] Tint shader dump ON -> {logFile}");
            }
            return args.ToArray();
        }

        private static string[]? LaneFilter()
        {
            var env = Environment.GetEnvironmentVariable("PMT_LANES");
            if (string.IsNullOrWhiteSpace(env)) return null;
            return env.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
        }

        private static bool MatchesLane(string[]? lanes, string? testTypeName)
        {
            if (lanes == null) return true;
            if (testTypeName == null) return false;
            foreach (var lane in lanes)
                if (testTypeName.Contains(lane, StringComparison.OrdinalIgnoreCase)) return true;
            return false;
        }

        private static bool MatchesFilter(string filter, ProjectTest t)
        {
            bool Has(string term) => (t.Name?.Contains(term, StringComparison.OrdinalIgnoreCase) ?? false)
                || (t.TestTypeName?.Contains(term, StringComparison.OrdinalIgnoreCase) ?? false)
                || (t.TestMethodName?.Contains(term, StringComparison.OrdinalIgnoreCase) ?? false);
            var terms = filter.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
            // "-Part" takes tests out again, whatever else names them: a group without the two tests that need a real GPU
            if (terms.Any(x => x.Length > 1 && x[0] == '-' && Has(x[1..]))) return false;
            var wanted = terms.Where(x => x[0] != '-').ToArray();
            return wanted.Length == 0 || wanted.Any(Has);
        }

        // Test categories ([TestMethod(Category="...")]) skipped by default in routine runs.
        // "HeavyModel" = slow big-model end-to-end tests (minutes each via per-node shape
        // readbacks). Override via env PMT_EXCLUDE_CATEGORIES (comma-separated; empty string
        // = exclude nothing / run everything).
        // A test's Category may itself be comma-separated ("HeavyCpu,WasmHeavy") - it is
        // excluded if ANY of its categories is in the active exclusion set.
        private static readonly string[] DefaultExcludedCategories = { "HeavyModel" };
        private static string[] ExcludedCategories()
        {
            var env = Environment.GetEnvironmentVariable("PMT_EXCLUDE_CATEGORIES");
            if (env == null) return DefaultExcludedCategories;
            return env.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
        }

        // LANE-SCOPED exclusions: categories skipped ONLY on the Wasm lane (test TypeName
        // contains "Wasm"). "WasmHeavy" = tests that exceed the Wasm lane's interpreted-IL
        // time budget but PASS within budget on every other backend (Captain's 2026-06-12
        // timeout-policy decision: keep full coverage on the fast lanes, skip-by-default on
        // Wasm, run deliberately via PMT_EXCLUDE_CATEGORIES_WASM= + a name filter).
        private static readonly string[] DefaultWasmExcludedCategories = { "WasmHeavy" };
        private static string[] WasmExcludedCategories()
        {
            var env = Environment.GetEnvironmentVariable("PMT_EXCLUDE_CATEGORIES_WASM");
            if (env == null) return DefaultWasmExcludedCategories;
            return env.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
        }

        /// <summary>True when the test's (comma-separable) category list intersects the
        /// global exclusion set, or - for Wasm-lane rows - the Wasm-scoped exclusion set.</summary>
        private static bool IsCategoryExcluded(string? category, string? typeName,
            string[] excludedCats, string[] wasmExcludedCats)
        {
            if (string.IsNullOrEmpty(category)) return false;
            bool isWasmRow = typeName?.Contains("Wasm", StringComparison.OrdinalIgnoreCase) ?? false;
            foreach (var cat in category.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries))
            {
                if (excludedCats.Contains(cat, StringComparer.OrdinalIgnoreCase)) return true;
                if (isWasmRow && wasmExcludedCats.Contains(cat, StringComparer.OrdinalIgnoreCase)) return true;
            }
            return false;
        }

        // Per-console-test hard cap (subprocess kill, ms). PMT_CONSOLE_TIMEOUT_MS overrides both defaults.
        //
        // 🔴 A HEAVY ROW GETS A HEAVY CAP, or the declared [TestMethod(Timeout)] is a lie. The call site
        // below says this "restores the contract: PMT respects test-method timeouts" - it did not. Every
        // console row got a flat 600 s regardless of what it declared, so a test written with
        // Timeout = 900000 could never reach its own timeout: the outer cap killed the subprocess at 600 s
        // first, and a kill surfaces with NO output at all.
        //
        // ⚠️ MEASURED 2026-09-08 on the first completed HeavyModel sweep: NINE CPU rows - the whole Lfm2 and
        // Qwen reproducibility family, all declaring Timeout = 900000 with RetryCount 1-2 - reported
        // "no 'TEST:' line - subprocess crashed. exit=-1" with empty stdout AND empty stderr. They were not
        // crashing. They were being killed 300 s early, and read as nine correctness failures.
        //
        // 🔴 THE CAP DOES NOT MOVE TO LET SLOW CODE THROUGH. Captain, 2026-09-08:
        //
        //   "We don't increase timeouts unless we are sure the code is 100% correct and as performant as we
        //    can make it. Timeouts are there to make sure nothing is going wrong, not to allow bad code to
        //    pass."
        //
        // ⚠️ I RAISED THIS TO 1,800,000 FOR HEAVY ROWS AND IT WAS THE WRONG INSTINCT - measured the same
        // day, Lfm2Trajectory_TwoIdenticalForwards ran the full 1800 s and was killed anyway. The higher cap
        // let nothing pass and proved nothing; it only moved the wall and hid that the CPU lane needs a
        // performance answer. A row that cannot finish inside the cap is a FINDING.
        //
        // PMT_CONSOLE_TIMEOUT_MS still exists for a deliberate one-off investigation - use it to MEASURE how
        // long something really needs, not to make a sweep green.
        private static int ConsoleTestTimeoutMs(ProjectTest? row = null)
        {
            var env = Environment.GetEnvironmentVariable("PMT_CONSOLE_TIMEOUT_MS");
            if (int.TryParse(env, out var ms) && ms > 0) return ms;
            return 600_000;
        }

        private static string DesktopLaneOf(string? typeName) => (typeName ?? "") switch
        {
            "CudaTests" or "CuRandTests" or "NvJpegTests" => "cuda",
            "OpenCLTests" => "opencl",
            "VelocityTests" => "velocity",   // the SIMD CPU backend (the default CPU in ILGPU 5.4); CPUTests is the plain interpreting accelerator
            _ => "cpu", // CPUTests + capability/logic test classes (fast, CPU-bound)
        };

        /// <summary>
        /// Called after tests are enumerated, before NUnit runs the cases. When parallel
        /// scheduling is enabled this runs the entire sweep in lanes and caches outcomes;
        /// RunTest then reports them. With PMT_PARALLEL=off this is a no-op and RunTest
        /// executes each test live (original sequential behaviour).
        /// </summary>
        public async Task StartUp()
        {
            Debug.WriteLine("StartUp()");
            ParallelEnabled = !string.Equals(Environment.GetEnvironmentVariable("PMT_PARALLEL"), "off", StringComparison.OrdinalIgnoreCase);
            if (!ParallelEnabled)
            {
                LogStatus("Parallel scheduler DISABLED (PMT_PARALLEL=off) — NUnit runs cases sequentially.");
                return;
            }
            await RunScheduledAsync().ConfigureAwait(false);
        }

        private async Task RunScheduledAsync()
        {
            var swAll = Stopwatch.StartNew();
            var blazor = TestableProjects.OfType<TestableBlazorWasm>().FirstOrDefault();

            // Trivial/build tests (no TestTypeName) — record their preset result instantly.
            foreach (var proj in TestableProjects)
                foreach (var t in proj.Tests.Where(t => t.TestTypeName == null))
                    await ExecuteAndCaptureAsync(t, null).ConfigureAwait(false);

            // Every heavy row from every lane, collected here and run ALONE in Phase C.
            var heavyGroups = new List<(string Key, List<ProjectTest> Tests, bool Browser)>();

            // ── Phase A: LIGHT non-Wasm browser lane ‖ LIGHT desktop lanes ──────────
            var phaseA = new List<Task>();

            foreach (var console in TestableProjects.OfType<TestableConsole>())
            {
                foreach (var laneGroup in console.Tests
                             .Where(t => t.TestTypeName != null)
                             .GroupBy(t => DesktopLaneOf(t.TestTypeName)))
                {
                    // Heavy rows leave the lane entirely - they run in Phase C, alone.
                    var laneHeavy = laneGroup.Where(IsHeavyGated).ToList();
                    if (laneHeavy.Count > 0) heavyGroups.Add((laneGroup.Key, laneHeavy, false));

                    var tests = laneGroup.Where(t => !IsHeavyGated(t)).ToList();
                    if (tests.Count == 0) continue;
                    var cap = CapFor(laneGroup.Key);

                    // CPU lane only: the ILGPU CPU accelerator already saturates ALL cores per
                    // process, so running several compute-heavy CPU tests concurrently is pure
                    // oversubscription (no throughput gain) and inflates each test's wall-clock
                    // past its [TestMethod(Timeout=...)] — the failure mode that made every
                    // real-model CPU test (style transfer etc.) "fail" with a timeout while the
                    // exact same compute passed in isolation. So split: HeavyCpu-tagged tests run
                    // serialized (cap=1, and alone — after the light burst drains) while light
                    // tests keep the lane cap. The cuda/opencl lanes are already cap=1 and the
                    // browser lane is single-page-sequential, so only the cpu lane needs this.
                    if (laneGroup.Key == "cpu")
                    {
                        // Normally EMPTY now: HeavyCpu is a Phase C category, so those rows already left.
                        // Kept because PMT_HEAVY_GATE_CATEGORIES can narrow what Phase C claims - if
                        // someone drops HeavyCpu from it, this lane still serializes its own heavy rows
                        // rather than silently oversubscribing every core.
                        var heavy = tests.Where(IsCpuHeavy).ToList();
                        var light = tests.Where(t => !IsCpuHeavy(t)).ToList();
                        int heavyCap = EnvInt("PMT_CPU_HEAVY_PARALLELISM", 1);
                        LogStatus($"Phase A desktop lane 'cpu': {light.Count} light (cap={cap}) + {heavy.Count} HeavyCpu (cap={heavyCap}, serialized after light)");
                        phaseA.Add(RunCpuLaneAsync(light, cap, heavy, heavyCap));
                    }
                    else
                    {
                        LogStatus($"Phase A desktop lane '{laneGroup.Key}': {tests.Count} tests, cap={cap}");
                        phaseA.Add(RunLaneConcurrentAsync(tests, cap, null));
                    }
                }
            }

            // ⚠️ A Blazor project that exists but has NO PAGE is a hard failure, not a lane to skip.
            // Skipping it silently is what made a startup race look like a hang for a whole morning: the
            // desktop lanes scheduled and ran, no Chromium ever appeared, and the sweep would have reported
            // ~2,500 desktop results and zero browser results as though that were a normal run. Say it.
            if (blazor != null && blazor.Page == null && !blazor.BrowserNotNeeded)
            {
                LogStatus("*** NO BROWSER PAGE. A Blazor WASM project was discovered but its page is null, so "
                        + "EVERY browser test (WebGPU/WebGL/Wasm) would be silently skipped. This is a setup "
                        + "failure, not a passing run - check init_status.log for the Publish / Launching "
                        + "Chromium / Test table ready sequence.");
                throw new InvalidOperationException(
                    "PlaywrightMultiTest: the Blazor WASM project has no browser page, so no browser test can "
                    + "run. Refusing to report a sweep that silently omits every browser backend.");
            }

            if (blazor?.Page != null)
            {
                var nonWasmAll = blazor.Tests.Where(t => t.TestTypeName != null && !IsWasm(t)).ToList();
                foreach (var g in nonWasmAll.Where(IsHeavyGated).GroupBy(t => t.TestTypeName ?? "browser"))
                    heavyGroups.Add((g.Key, g.ToList(), true));

                var nonWasm = nonWasmAll.Where(t => !IsHeavyGated(t)).ToList();
                LogStatus($"Phase A browser non-Wasm lane: {nonWasm.Count} light tests (sequential on shared page)");
                phaseA.Add(RunLaneSequentialAsync(nonWasm, blazor.Page));
            }

            await Task.WhenAll(phaseA).ConfigureAwait(false);
            LogStatus($"Phase A complete in {swAll.Elapsed:hh\\:mm\\:ss}. Starting Phase B (Wasm, isolated)...");

            // ── Phase B: Wasm lane alone (no other CPU-heavy lane running) ──────────
            if (blazor?.Page != null)
            {
                var wasmAll = blazor.Tests.Where(t => t.TestTypeName != null && IsWasm(t)).ToList();
                foreach (var g in wasmAll.Where(IsHeavyGated).GroupBy(t => t.TestTypeName ?? "wasm"))
                    heavyGroups.Add((g.Key, g.ToList(), true));

                var wasm = wasmAll.Where(t => !IsHeavyGated(t)).ToList();
                var nonWasmBrowser = blazor.Tests
                    .Where(t => t.TestTypeName != null && !IsWasm(t))
                    .ToList();
                if (wasm.Count > 0
                    && nonWasmBrowser.Any(t => t.TestTypeName == "WebGPUTests"))
                {
                    var reloadUrl = wasm[0].TestPageUrl ?? nonWasmBrowser[0].TestPageUrl;
                    if (!string.IsNullOrEmpty(reloadUrl) && await RecreateTestPageAsync(blazor, reloadUrl).ConfigureAwait(false) == null) { RecordNotRun(wasm, null); wasm.Clear(); }
                }

                LogStatus($"Phase B Wasm lane: {wasm.Count} light tests (isolated, sequential)");
                await RunLaneSequentialAsync(wasm, blazor.Page).ConfigureAwait(false);
            }

            // ── Phase C: every heavy row, alone, one backend at a time ──────────────
            await RunHeavyPhaseAsync(heavyGroups, blazor, swAll).ConfigureAwait(false);

            LogStatus($"All scheduled tests complete in {swAll.Elapsed:hh\\:mm\\:ss} ({_outcomes.Count} outcomes cached).");
        }

        /// <summary>
        /// Phase C: every heavy row, strictly serialized, ONE BACKEND AT A TIME.
        /// </summary>
        /// <remarks>
        /// Nothing else runs during this phase, so peak memory is max(single heavy test) rather than
        /// sum(whatever happened to overlap). Groups run in the project's standing FAST-FIRST order and a
        /// backend's heavy rows run together, so model weights stay warm instead of thrashing.
        /// </remarks>
        private async Task RunHeavyPhaseAsync(
            List<(string Key, List<ProjectTest> Tests, bool Browser)> groups,
            TestableBlazorWasm? blazor, Stopwatch swAll)
        {
            var total = groups.Sum(g => g.Tests.Count);
            if (total == 0)
            {
                // ⚠️ NAME THE EXCLUSIONS HERE, not only at enumeration. This is the line that actually
                // reaches a redirected log (the enumeration-time notices are written by a process whose
                // stdout `dotnet test >` does not capture), and on its own it cannot tell "your filter
                // matched nothing" from "your filter matched only tests I then skipped".
                //
                // 🔴 THE CMD.EXE TRAP IT HIDES. The documented way to include heavy tests is
                // `PMT_EXCLUDE_CATEGORIES=` (empty = exclude nothing). That works in bash. In cmd.exe and
                // in a .cmd/.bat - which is how WMI-launched sweeps start - `set VAR=` DELETES the
                // variable, so ExcludedCategories() sees null and silently restores the DEFAULTS.
                // MEASURED 2026-09-08: a run scoped to DA3Small with `set PMT_EXCLUDE_CATEGORIES=`
                // reported a green "Passed! Failed: 0, Passed: 8" having run not one DA3 test. From cmd,
                // pass a real non-empty value that is not a category, e.g. PMT_EXCLUDE_CATEGORIES=None.
                var excl = ExcludedCategories();
                LogStatus("Phase C: no heavy tests in this run. Excluded categories: "
                    + (excl.Length == 0 ? "NONE" : string.Join(", ", excl))
                    + (Environment.GetEnvironmentVariable("PMT_EXCLUDE_CATEGORIES") == null
                        ? " (DEFAULT - PMT_EXCLUDE_CATEGORIES is unset; `set VAR=` in cmd.exe UNSETS it)"
                        : " (from PMT_EXCLUDE_CATEGORIES)")
                    + ". If you expected heavy tests, this is why.");
                return;
            }

            LogStatus($"Phase A+B complete in {swAll.Elapsed:hh\\:mm\\:ss}. Starting Phase C: {total} heavy "
                    + $"tests across {groups.Count} backend group(s), serialized, one backend at a time.");
            // a normal full run has about 90 heavy tests (a few minutes); hundreds means the heavy-model categories were switched on (hours)
            if (total > 200)
                LogStatus($"WARNING: Phase C has {total} heavy tests; a normal full run has about 90 and takes a few minutes. This run will take hours. Check PMT_EXCLUDE_CATEGORIES (and compare with _TestStats\\<repo>.jsonl).");

            foreach (var g in groups
                         .OrderBy(x => HeavyPhaseOrder(x.Key))
                         .ThenBy(x => x.Key, StringComparer.Ordinal)
                         .ToList())
            {
                var swGroup = Stopwatch.StartNew();
                LogStatus($"Phase C heavy group '{g.Key}': {g.Tests.Count} test(s), serial, nothing else running.");

                if (g.Browser)
                {
                    var page = blazor?.Page;
                    if (blazor == null || page == null)
                    {
                        LogStatus($"*** Phase C group '{g.Key}' SKIPPED: the Blazor project has no page.");
                        continue;
                    }
                    // A FRESH PAGE per heavy browser group. Browser lanes retain every Context and
                    // Accelerator (~0.9 MiB/test measured), so a full light sweep leaves well over a
                    // gigabyte of retained contexts on the heap - the worst possible state to start a
                    // multi-gigabyte model load from, and a prime source of false OOM failures.
                    var url = g.Tests[0].TestPageUrl;
                    if (!string.IsNullOrEmpty(url))
                    {
                        if (await RecreateTestPageAsync(blazor, url).ConfigureAwait(false) is not { } fresh) { RecordNotRun(g.Tests, null); continue; }
                        blazor.Page = page = fresh;
                    }
                    await RunLaneSequentialAsync(g.Tests, page).ConfigureAwait(false);
                }
                else
                {
                    await RunLaneConcurrentAsync(g.Tests, 1, null).ConfigureAwait(false);
                }

                LogStatus($"Phase C heavy group '{g.Key}' done in {swGroup.Elapsed:hh\\:mm\\:ss}.");
            }
        }

        /// <summary>
        /// Phase C backend order. The project's standing rule is FAST BACKENDS FIRST (CLAUDE.md), so a real
        /// defect surfaces early; WebGL and Wasm run last because they are the slow lanes.
        /// </summary>
        private static int HeavyPhaseOrder(string key) => key switch
        {
            "cuda" => 0,
            "opencl" => 1,
            "WebGPUTests" => 2,
            "velocity" => 3,
            "cpu" => 4,
            "WebGLTests" => 5,
            _ => 6,   // Wasm, and anything unrecognised, last
        };

        private async Task RunLaneSequentialAsync(List<ProjectTest> tests, IPage page)
        {
            string? lastType = null, lastName = null;
            for (int at = 0; at < tests.Count; at++)
            {
                var t = tests[at];
                // A previous test killed the page's WASM runtime. Nothing on this page can run again, so
                // replace it before the next test rather than letting all 1,500 remaining rows each burn
                // their done-timeout against a corpse. See ProjectTest.PageRuntimeDied.
                if (_pageRuntimeDied)
                {
                    _pageRuntimeDied = false;
                    if (!string.IsNullOrEmpty(t.TestPageUrl) && page.Context != null)
                    {
                        LogStatus("The test page is unusable (its .NET WASM runtime exited, or a test overran its done-wait and is still "
                                + "running in it) - replacing the page so the lane can continue. That test is recorded as failed.");
                        var recovered = TestableProjects.OfType<TestableBlazorWasm>().FirstOrDefault();
                        if (recovered != null)
                        {
                            if (await RecreateTestPageAsync(recovered, t.TestPageUrl).ConfigureAwait(false) is not { } fresh) { RecordNotRun(tests.Skip(at), lastName); return; }
                            page = fresh;
                        }
                        else
                            await ReloadTestPageAsync(page, t.TestPageUrl).ConfigureAwait(false);
                        lastType = null;
                    }
                }

                // WebGPU leaves browser GPU state that breaks subsequent WebGL rows on the
                // same page (TensorView_Half_RoundTrip: Wasm/WebGL pass in isolation).
                if (lastType == "WebGPUTests"
                    && t.TestTypeName != null
                    && t.TestTypeName != "WebGPUTests"
                    && !string.IsNullOrEmpty(t.TestPageUrl)
                    && page.Context != null)
                {
                    var blazor = TestableProjects.OfType<TestableBlazorWasm>().FirstOrDefault();
                    if (blazor != null)
                    {
                        if (await RecreateTestPageAsync(blazor, t.TestPageUrl).ConfigureAwait(false) is not { } fresh) { RecordNotRun(tests.Skip(at), lastName); return; }
                        page = fresh;
                    }
                    else
                        await ReloadTestPageAsync(page, t.TestPageUrl).ConfigureAwait(false);
                }

                await ExecuteAndCaptureAsync(t, page).ConfigureAwait(false);
                lastType = t.TestTypeName; lastName = t.Name;
            }
        }

        private async Task ReloadTestPageAsync(IPage page, string testPageUrl)
        {
            LogStatus("Reloading Blazor test page to reset browser GPU state after WebGPU...");
            await page.GotoAsync(testPageUrl).ConfigureAwait(false);
            await page.WaitForSelectorAsync("table.unit-test-ready", new() { Timeout = 30000 })
                .ConfigureAwait(false);
        }

        /// <summary>
        /// WebGPU can leave the browser in a state where a plain reload is not enough for
        /// the next backend (Wasm). Swap to a fresh page in the same context. Null: the browser gives none any more (<see cref="RecordNotRun"/>).
        /// </summary>
        internal static async Task<IPage?> RecreateTestPageAsync(TestableBlazorWasm blazor, string testPageUrl)
        {
            LogStatus("Recreating browser page after WebGPU (fresh page for Wasm lane)...");
            var oldPage = blazor.Page;
            IPage newPage;
            try { newPage = await blazor.BrowserContext!.NewPageAsync().WaitAsync(TimeSpan.FromSeconds(60)).ConfigureAwait(false); }
            catch (Exception ex) when (ex is TimeoutException or PlaywrightException) { LogStatus($"The browser opens no page any more ({ex.Message.Split('\n')[0]})"); _browserGone = true; return null; }
            blazor.Page = newPage;
            if (oldPage != null)
            {
                // Bounded: closing a page whose JS thread is wedged can hang too.
                try { await oldPage.CloseAsync().WaitAsync(TimeSpan.FromSeconds(15)).ConfigureAwait(false); } catch { }
            }

            for (int left = _browserGone ? 1 : 6; ; left--)
            {
                try
                {
                    await newPage.GotoAsync(testPageUrl).ConfigureAwait(false);
                    await newPage.WaitForSelectorAsync("table.unit-test-ready", new() { Timeout = 30000 }).ConfigureAwait(false);
                    _browserGone = false; return newPage;
                }
                catch (Exception ex) when (ex is TimeoutException or PlaywrightException)
                {
                    LogStatus($"The new page did not load ({ex.Message.Split('\n')[0]}); {left - 1} more tries");
                    if (left > 1) { await Task.Delay(TimeSpan.FromSeconds(20)).ConfigureAwait(false); continue; }
                    _browserGone = true; return null;
                }
            }
        }

        // the browser did not give a new page in several tries, for example because a launch of the test before never ends
        private static bool _browserGone;

        /// <summary>
        /// Tests a browser that no longer answers cannot run: each fails with that reason. Before (2026-12-25), the page's 30 s time limit ended StartUp, and with it every result of the run: 63 failures for one test that hung.
        /// </summary>
        private void RecordNotRun(IEnumerable<ProjectTest> tests, string? after)
        {
            var list = tests.ToList(); LogStatus($"*** The browser does not answer any more{(after == null ? "" : " after " + after)}: {list.Count} tests not run, recorded as failed.");
            foreach (var t in list) _outcomes[t.Name] = new ScheduledOutcome("Fail", $"Test {t.Name} was not run: the browser does not answer any more{(after == null ? "" : " after " + after)}.", 0);
        }

        // ───────────────────── Global heavy gate: ONE heavy test at a time ─────────────────────
        // 🔴 THE LANES OVERLAP BY DESIGN and each can hold its own model. Phase A runs
        // browser ‖ CPU ‖ CUDA ‖ OpenCL, so a heavy browser GGUF test can coincide with heavy CUDA and
        // OpenCL subprocesses. MEASURED 2026-09-05 on a 16 GB box, HeavyModel enabled: free physical RAM
        // dived from 8,583 MB to a floor of 289 MB and then RECOVERED to 5,550 MB - a transient spike, not
        // a leak. Commit was never tight (CommitFree ~50 GB), so Windows logged no resource-exhaustion
        // event and the pressure was invisible to every check except a sampler.
        //
        // That spike is what kills sweeps: a watchdog either samples during one or it does not, which is
        // exactly why two runs in a row died and the third completed. Serializing HEAVY tests across ALL
        // lanes removes the spike while leaving the light tests parallel, which is where the parallelism
        // actually pays (it hides per-process JIT/startup). PMT_PARALLEL=off remains the blunt fallback.
        //
        // Acquired INSIDE the per-lane cap and released in a finally, so the lock order is always
        // lane-semaphore then heavy-gate - consistent everywhere, so no deadlock.
        /// <remarks>
        /// ⚠️ Since Phase C, this is a BELT-AND-BRACES assertion, not the primary mechanism. Phase C runs
        /// every heavy row serially with nothing else in flight, so this semaphore should never actually
        /// block - if the "is WAITING" line below ever appears, the SCHEDULER has let two heavy rows
        /// overlap and that is the bug to fix, not this gate.
        /// </remarks>
        private static readonly SemaphoreSlim _heavyGate = new(1, 1);

        /// <summary>Categories that may not run concurrently with each other or with any other heavy test.
        /// Override with PMT_HEAVY_GATE_CATEGORIES (comma-separated); set to a name matching nothing to
        /// disable the gate. "Benchmark" = tests that measure: Phase A's browser lane and desktop lanes run at the same time on the same card, so a time taken there says nothing
        /// (measured 2026-12-25: pow^2 1.79 ms beside the WebGPU lane, 0.53 ms alone).</summary>
        private static readonly string[] DefaultHeavyGateCategories = { "HeavyModel", "HeavyCpu", "WasmHeavy", "Benchmark" };
        private static string[] HeavyGateCategories()
        {
            var env = Environment.GetEnvironmentVariable("PMT_HEAVY_GATE_CATEGORIES");
            if (env == null) return DefaultHeavyGateCategories;
            return env.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
        }

        private static bool IsHeavyGated(ProjectTest t) =>
            !string.IsNullOrEmpty(t.Category)
            && t.Category.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries)
                .Any(c => HeavyGateCategories().Contains(c, StringComparer.OrdinalIgnoreCase));

        // Categories whose tests must run serialized on the CPU lane (one all-core CPU-accelerator
        // process at a time). NOT an exclusion list — HeavyCpu tests run normally on every other
        // lane (browser/WebGPU/WebGL/Wasm/CUDA/OpenCL), where they are fast; they are only slow on
        // the CPU backend. Distinct from DefaultExcludedCategories ("HeavyModel" = skipped
        // everywhere). Override the set via PMT_CPU_HEAVY_CATEGORIES (comma-separated).
        private static readonly string[] DefaultCpuHeavyCategories = { "HeavyCpu" };
        private static string[] CpuHeavyCategories()
        {
            var env = Environment.GetEnvironmentVariable("PMT_CPU_HEAVY_CATEGORIES");
            if (env == null) return DefaultCpuHeavyCategories;
            return env.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
        }
        private static bool IsCpuHeavy(ProjectTest t) =>
            !string.IsNullOrEmpty(t.Category)
            // A test's Category may be comma-separated ("HeavyCpu,WasmHeavy") - match any part.
            && t.Category.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries)
                .Any(c => CpuHeavyCategories().Contains(c, StringComparer.OrdinalIgnoreCase));

        /// <summary>
        /// CPU desktop lane: run the light tests at the lane cap (parallelism hides per-process
        /// JIT/startup), then run the HeavyCpu tests serialized so each compute-bound, all-core
        /// CPU test runs with ZERO competition from sibling CPU tests. A cap=1 PMT run proved a
        /// heavy CPU style model passes well within its 120s budget when it does not contend with
        /// other heavy CPU processes (the GPU/browser lanes running concurrently are fine). Light
        /// runs first so the quick wins land before the serialized heavy pole.
        /// </summary>
        private async Task RunCpuLaneAsync(List<ProjectTest> light, int lightCap, List<ProjectTest> heavy, int heavyCap)
        {
            if (light.Count > 0) await RunLaneConcurrentAsync(light, lightCap, null).ConfigureAwait(false);
            if (heavy.Count > 0) await RunLaneConcurrentAsync(heavy, heavyCap, null).ConfigureAwait(false);
        }

        private async Task RunLaneConcurrentAsync(List<ProjectTest> tests, int cap, IPage? page)
        {
            using var sem = new SemaphoreSlim(cap, cap);
            var tasks = tests.Select(async t =>
            {
                await sem.WaitAsync().ConfigureAwait(false);
                try { await ExecuteAndCaptureAsync(t, page!).ConfigureAwait(false); }
                finally { sem.Release(); }
            });
            await Task.WhenAll(tasks).ConfigureAwait(false);
        }

        /// <summary>
        /// Runs one test via its existing TestFunc (browser = click row on the given page;
        /// desktop = spawn subprocess) and records the outcome. Mirrors the verdict logic
        /// in UnitTest1.RunTest so cached + live paths agree.
        /// </summary>
        /// <summary>
        /// Set when a browser test observed the page's .NET WASM runtime exit. The sequential lane reads it
        /// and replaces the page before the next test, so one unhandled exception costs one test rather than
        /// every test after it. See ProjectTest.PageRuntimeDied.
        /// </summary>
        private bool _pageRuntimeDied;

        /// <summary>
        /// The longest one browser test may run before its page is declared hung: PMT_BROWSER_TEST_TIMEOUT_SEC, or by
        /// default the done-wait (PMT_BROWSER_DONE_TIMEOUT_MS, 600 s) plus 120 s, so raising the done-wait for a heavy
        /// model run raises this with it.
        /// </summary>
        private static TimeSpan BrowserTestHardTimeout() =>
            int.TryParse(Environment.GetEnvironmentVariable("PMT_BROWSER_TEST_TIMEOUT_SEC"), out var sec) && sec > 0
                ? TimeSpan.FromSeconds(sec)
                : TimeSpan.FromMilliseconds(ProjectTest.DoneTimeoutMs) + TimeSpan.FromSeconds(120);

        /// <summary>
        /// Every lane funnels through here, so this is the one place a global heavy gate can cover
        /// browser, CPU, CUDA and OpenCL at once. See <see cref="_heavyGate"/>.
        /// </summary>
        private async Task ExecuteAndCaptureAsync(ProjectTest test, IPage? page)
        {
            if (!IsHeavyGated(test))
            {
                await ExecuteAndCaptureCoreAsync(test, page).ConfigureAwait(false);
                return;
            }

            // 🔴 SAY SO WHEN WE BLOCK. Waiting here is INVISIBLE from outside: the test has not been
            // dispatched to the page yet, so the browser test list shows no "running" row and its Run
            // button stays ENABLED - indistinguishable from a wedged sweep, which is exactly how it was
            // read the first time this fired (2026-09-06: the browser lane sat behind a 30-minute
            // CPU-backend SDTurbo_Generate_E2E holding the gate, and the run looked hung).
            if (!_heavyGate.Wait(0))
            {
                Console.WriteLine($"[PlaywrightMultiTest] heavy gate: {test.Name} is WAITING (another lane "
                                + "holds it; this is the one-heavy-test-at-a-time gate, not a hang)");
                var gateSw = Stopwatch.StartNew();
                await _heavyGate.WaitAsync().ConfigureAwait(false);
                Console.WriteLine($"[PlaywrightMultiTest] heavy gate: {test.Name} acquired after "
                                + $"{gateSw.Elapsed.TotalSeconds:F0}s");
            }
            try { await ExecuteAndCaptureCoreAsync(test, page).ConfigureAwait(false); }
            finally { _heavyGate.Release(); }
        }

        private async Task ExecuteAndCaptureCoreAsync(ProjectTest test, IPage? page)
        {
            var sw = Stopwatch.StartNew();
            LogTest($"RUN  {test.Name}");
            try
            {
                var run = test.TestFunc(page!);
                // Hard cap per BROWSER test. A page whose JS thread is wedged never answers a Playwright evaluate,
                // and the done-wait's own timeout is only checked BETWEEN polls, so one wedged page stalled a whole
                // run (SpawnDev.ILGPU 2026-10-13: 90 minutes, after a Mono assertion under AOT). The cap sits
                // above the done-wait so a slow test still finishes; it is enforced HERE, inside the heavy gate's
                // try/finally, so an abandoned test never keeps the gate.
                if (page != null)
                {
                    var hardTimeout = BrowserTestHardTimeout();
                    if (await Task.WhenAny(run, Task.Delay(hardTimeout)).ConfigureAwait(false) != run)
                    {
                        _ = run.ContinueWith(t => _ = t.Exception, TaskContinuationOptions.OnlyOnFaulted);
                        sw.Stop();
                        _outcomes[test.Name] = new ScheduledOutcome("Fail",
                            $"Test {test.Name} failed with error: no response from the page after "
                            + $"{hardTimeout.TotalSeconds:0}s (page hung) - the lane replaces the page.",
                            sw.Elapsed.TotalMilliseconds);
                        _pageRuntimeDied = true;
                        return;
                    }
                }
                await run.ConfigureAwait(false);
                sw.Stop();
                var status = test.Result == TestResult.Unsupported ? "Skip" : "Pass";
                _outcomes[test.Name] = new ScheduledOutcome(status, test.ResultMessage, sw.Elapsed.TotalMilliseconds);
            }
            catch (Exception ex)
            {
                sw.Stop();
                _outcomes[test.Name] = new ScheduledOutcome("Fail", ex.Message, sw.Elapsed.TotalMilliseconds);
            }
            finally
            {
                // Read it even when the test PASSED: a test can finish and still leave the runtime dead on
                // its way out, and the page is just as unusable for the next one either way.
                if (test.PageRuntimeDied) _pageRuntimeDied = true;
                // A failure is named here at once: the run's own log lists the failures only at its end, hours later in a full run.
                var failure = _outcomes.TryGetValue(test.Name, out var done) && done.Status == "Fail" ? " FAILED: " + (done.Message ?? "").ReplaceLineEndings(" ") : "";
                LogTest($"DONE {test.Name} {sw.Elapsed.TotalSeconds:F1} s{(failure.Length > 300 ? failure[..300] : failure)}");
            }
        }

        /// <summary>
        /// This is called after tests have ran. You can use this to stop any services or infrastructure started in StartUp.
        /// </summary>
        /// <returns></returns>
        public async Task Shutdown()
        {
            Debug.WriteLine("Shutdown()");
            foreach (var testableProject in TestableProjects)
            {
                if (testableProject is TestableBlazorWasm blazorProj)
                {
                    try { if (blazorProj.Page != null) await blazorProj.Page.CloseAsync().ConfigureAwait(false); } catch { }
                    try { if (blazorProj.BrowserContext != null) await blazorProj.BrowserContext.CloseAsync().ConfigureAwait(false); } catch { }
                    try { if (blazorProj.Browser != null) await blazorProj.Browser.CloseAsync().ConfigureAwait(false); } catch { }
                    BrowserStackRemote.Stop();
                    try { blazorProj.Playwright?.Dispose(); } catch { }
                    try { if (blazorProj.Server != null) await blazorProj.Server.Stop().ConfigureAwait(false); } catch { }
                }
                else if (testableProject is TestableConsole consoleProj)
                {
                    // do any cleanup needed for console projects
                }
            }
        }
    }
}