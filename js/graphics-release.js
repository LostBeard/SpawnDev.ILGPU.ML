// A page that is left gives its graphics devices back at once, with the model on them, which can be gigabytes. By itself a device goes when the page has really ended, and a browser may keep a page for the back button; Safari ends a page
// whose memory passes a limit (8 GB on a Mac with up to 16 GB of RAM), so the next load of a large model in the same tab could end there.
// A page the browser brings back has lost its devices: it starts anew, unless something in it cancels the event 'graphicsreleased' because it can go on without them (AI Chat keeps its conversation).
(() => {
  if (!self.GPUAdapter) return
  const devices = new Set(), ask = GPUAdapter.prototype.requestDevice; let left = false
  GPUAdapter.prototype.requestDevice = async function (...args) {
    const device = await ask.apply(this, args)
    devices.add(device); device.lost.then(() => devices.delete(device))
    return device
  }
  addEventListener('pagehide', () => { left = devices.size > 0; for (const device of devices) device.destroy() })
  addEventListener('pageshow', e => { if (e.persisted && left && dispatchEvent(new Event('graphicsreleased', { cancelable: true }))) location.reload() })
})()
