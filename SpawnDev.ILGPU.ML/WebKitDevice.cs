using SpawnDev.SpawnJS;

namespace SpawnDev.ILGPU.ML;

/// <summary>What a browser of WebKit runs on. Every browser on an iPhone or iPad is one, Chrome and Firefox too.</summary>
internal enum WebKitDevice { None, Mac, Phone, SmallTablet, Tablet }

/// <summary>
/// Tells Apple's devices apart, because WebKit gives a page very different amounts of device memory on them and ends the page without an error beyond that.
/// <para>MEASURED (Lore, 2026-12-24, real devices, our AI Chat page open, 128 MB more at a time until the page was gone). Written with noise: iPhone 17 1,152 MB, iPhone 14 1,792, iPad 10th generation 1,920, iPad Air 5, iPad Air 13 of 2025 and
/// iPad Pro 13 of 2025 4,224, iPad Pro 11 of 2022 4,480. Written with zeros: iPhone 17 Pro Max 1,152, iPhone 16 and 18 Pro Max 1,408, iPad Pro 13 of 2024 and iPad mini of 2026 4,480. Zeros can be too kind: the iPhone 14 "held" 6,784 MB of them, more than it has.</para>
/// <para>A page is not told which iPad it runs on, but the largest buffer tells the small one: 682 MB on the iPad 10th generation, 1,024 on the five others that were asked.</para>
/// </summary>
internal static class WebKitDevices
{
    /// <summary>Device memory that no page got on an iPhone or on a small iPad.</summary>
    internal const long SmallMost = 2048L << 20;
    /// <summary>
    /// What a model can have on a large iPad. A page that does nothing else holds 4,224 MB there, but a model at work needs memory of the page's own as well: on an iPad Pro 13 of 2025 the full Qwen4 answered a short question with 3,065 MB on the device, and
    /// the page was gone in the middle of a prompt of 14,000 characters with 3,439, and in a warm-up with 3,473 and 3,476 (Lore, 2026-12-24). This is 15% below the first of them.
    /// </summary>
    internal const long TabletMost = 2920L << 20;

    /// <summary>The device memory a model can have on <paramref name="device"/> at most; null where that is not known, or a page finds out (<see cref="DeviceRoom"/>).</summary>
    internal static long? Most(WebKitDevice device) => device switch { WebKitDevice.Phone or WebKitDevice.SmallTablet => SmallMost, WebKitDevice.Tablet => TabletMost, _ => null };
    /// <summary>
    /// What may be planned with on <paramref name="device"/>, for a pool that can be smaller as well: 15% below the least that was measured for its kind (iPhone 17 1,152 MB, iPad 10th generation 1,920; the large iPads:
    /// <see cref="TabletMost"/>), because a page is not told which iPhone it runs on. Less than <see cref="Most"/>, which turns a model away and must not do that where one iPhone could run it. Null on a Mac: <see cref="DeviceRoom.WebKitMost"/>.
    /// </summary>
    internal static long? Safe(WebKitDevice device) => device switch { WebKitDevice.Phone => 980L << 20, WebKitDevice.SmallTablet => 1630L << 20, WebKitDevice.Tablet => TabletMost, _ => null };
    /// <summary>An iPad whose largest buffer is smaller than this is a small one.</summary>
    internal const long TabletBuffer = 1024L << 20;

    /// <summary>Tests: the device; null: asks the browser.</summary>
    internal static WebKitDevice? Instead;

    /// <summary>The device this runs on. <paramref name="largestBuffer"/>: the accelerator's <c>MaxBufferLengthInBytes</c>; null when there is none yet: an iPad then counts as a large one.</summary>
    internal static WebKitDevice Here(long? largestBuffer) => Instead ?? (OperatingSystem.IsBrowser() ? Ask(largestBuffer) : WebKitDevice.None);

    static WebKitDevice Ask(long? largestBuffer)
    {
        var js = SpawnJSRuntime.Instance; var agent = js.Get<string?>("navigator.userAgent"); if (!DeviceRoom.IsWebKit(agent)) return WebKitDevice.None;
        int touch = js.Get<int?>("navigator.maxTouchPoints") ?? 0;      // a worker is not told, and counts as a Mac's
        return Of(agent, touch, touch > 1 ? Math.Min(js.Get<int?>("screen.width") ?? 0, js.Get<int?>("screen.height") ?? 0) : 0, largestBuffer);
    }

    /// <summary>An iPad says that it is a Mac, and so does an iPhone that was asked for the desktop's page, but no Mac has a touch screen. <paramref name="shortSide"/>: of the screen, in CSS pixels: at most 440 on an iPhone, at least 744 on an iPad.</summary>
    internal static WebKitDevice Of(string? agent, int touchPoints, int shortSide, long? largestBuffer) =>
        !DeviceRoom.IsWebKit(agent) ? WebKitDevice.None
        : agent!.Contains("(iPhone") || agent.Contains("(iPod") ? WebKitDevice.Phone
        : !agent.Contains("(iPad") && (!agent.Contains("(Macintosh") || touchPoints <= 1) ? WebKitDevice.Mac
        : !agent.Contains("(iPad") && shortSide is > 0 and < 600 ? WebKitDevice.Phone
        : largestBuffer < TabletBuffer ? WebKitDevice.SmallTablet : WebKitDevice.Tablet;
}
