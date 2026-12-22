using Microsoft.Playwright;
using PlaywrightMultiTest;

public class TestableBlazorWasm : TestableProject
{
    public StaticFileServer Server { get; set; }
    public IPlaywright Playwright { get; set; }
    public IBrowser Browser { get; set; }
    public IBrowserContext BrowserContext { get; set; }
    public IPage Page { get; set; }
    public string TestPage { get; set; } = "tests";
    /// <summary>PMT_LANES selects no test class of this app: it is published and served (the desktop lanes read their
    /// test files from the server), but no browser is started, so a null <see cref="Page"/> is not a failure.</summary>
    public bool BrowserNotNeeded { get; set; }
}
