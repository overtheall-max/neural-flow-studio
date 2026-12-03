import AppKit
import Foundation
let output = URL(fileURLWithPath: CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "assets")
let iconset = output.appendingPathComponent("icon.iconset")
try FileManager.default.createDirectory(at: iconset, withIntermediateDirectories: true)
func color(_ r: CGFloat, _ g: CGFloat, _ b: CGFloat) -> NSColor { NSColor(srgbRed:r/255, green:g/255, blue:b/255, alpha:1) }
func draw(_ pixels: Int) -> Data {
    let rep = NSBitmapImageRep(bitmapDataPlanes:nil, pixelsWide:pixels, pixelsHigh:pixels, bitsPerSample:8, samplesPerPixel:4, hasAlpha:true, isPlanar:false, colorSpaceName:.deviceRGB, bytesPerRow:0, bitsPerPixel:0)!
    let context = NSGraphicsContext(bitmapImageRep:rep)!
    NSGraphicsContext.saveGraphicsState(); NSGraphicsContext.current = context
    context.cgContext.scaleBy(x:CGFloat(pixels)/1024, y:CGFloat(pixels)/1024)
    let rounded = NSBezierPath(roundedRect:NSRect(x:48,y:48,width:928,height:928), xRadius:212,yRadius:212)
    NSGradient(starting:color(16,27,44), ending:color(27,59,55))!.draw(in:rounded,angle:45)
    let strokes = NSBezierPath();strokes.lineWidth = 32;strokes.lineCapStyle = .round
    strokes.move(to:NSPoint(x:254,y:290));strokes.line(to:NSPoint(x:254,y:734))
    strokes.move(to:NSPoint(x:770,y:290));strokes.line(to:NSPoint(x:770,y:734))
    strokes.move(to:NSPoint(x:270,y:720));strokes.line(to:NSPoint(x:754,y:304))
    strokes.move(to:NSPoint(x:270,y:304));strokes.line(to:NSPoint(x:754,y:720))
    color(126,195,187).setStroke();strokes.stroke()
    color(183,245,213).setFill()
    for (x,y,r) in [(254.0,290.0,57.0),(254,734,57),(512,512,70),(770,290,57),(770,734,57)] {
        NSBezierPath(ovalIn:NSRect(x:x-r,y:y-r,width:r*2,height:r*2)).fill()
    }
    NSGraphicsContext.restoreGraphicsState()
    return rep.representation(using:.png,properties:[:])!
}
for size in [16,32,128,256,512] {
    try draw(size).write(to:iconset.appendingPathComponent("icon_\(size)x\(size).png"))
    try draw(size*2).write(to:iconset.appendingPathComponent("icon_\(size)x\(size)@2x.png"))
}
try draw(1024).write(to:output.appendingPathComponent("icon.png"))
