import CoreGraphics
import Foundation
import Vision

let args = CommandLine.arguments
guard args.count == 3, let pdf = CGPDFDocument(URL(fileURLWithPath: args[1]) as CFURL),
      (1...1000).contains(pdf.numberOfPages) else {
    FileHandle.standardError.write(Data("Usage: notability-ocr INPUT.pdf OUTPUT.txt\n".utf8))
    exit(1)
}

var lines: [String] = []
for number in 1...pdf.numberOfPages {
    try autoreleasepool {
        guard let page = pdf.page(at: number) else { throw CocoaError(.fileReadCorruptFile) }
        let bounds = page.getBoxRect(.cropBox)
        guard bounds.width.isFinite, bounds.height.isFinite, bounds.width > 0, bounds.height > 0 else {
            throw CocoaError(.fileReadCorruptFile)
        }
        let swapped = page.rotationAngle % 180 != 0
        let dimensions = swapped ? CGSize(width: bounds.height, height: bounds.width) : bounds.size
        let scale = min(3, 2400 / max(dimensions.width, dimensions.height))
        let width = max(1, Int((dimensions.width * scale).rounded()))
        let height = max(1, Int((dimensions.height * scale).rounded()))
        guard let context = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8,
                                      bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else {
            throw CocoaError(.fileReadUnknown)
        }
        let canvas = CGRect(x: 0, y: 0, width: width, height: height)
        context.setFillColor(CGColor(gray: 1, alpha: 1))
        context.fill(canvas)
        context.concatenate(page.getDrawingTransform(.cropBox, rect: canvas, rotate: 0, preserveAspectRatio: true))
        context.drawPDFPage(page)
        guard let image = context.makeImage() else { throw CocoaError(.fileReadUnknown) }
        let request = VNRecognizeTextRequest()
        request.recognitionLevel = .accurate
        request.recognitionLanguages = ["en-US"]
        try VNImageRequestHandler(cgImage: image, options: [:]).perform([request])
        let text = (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }
        if !text.isEmpty {
            lines += ["### Page \(number)", ""] + text + [""]
        }
    }
}
try lines.joined(separator: "\n").write(toFile: args[2], atomically: true, encoding: .utf8)
