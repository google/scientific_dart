import Cocoa
import FlutterMacOS

class MainFlutterWindow: NSWindow {
  override func awakeFromNib() {
    let flutterViewController = FlutterViewController()
    let windowFrame = NSRect(
      origin: self.frame.origin,
      size: NSSize(width: 1280, height: 760)
    )
    self.contentViewController = flutterViewController
    self.setFrame(windowFrame, display: true)
    self.title = "Scientific Dart — On-Device Semantic Search"

    RegisterGeneratedPlugins(registry: flutterViewController)

    super.awakeFromNib()
  }
}
