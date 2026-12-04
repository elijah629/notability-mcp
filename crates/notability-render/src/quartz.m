#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreText/CoreText.h>
#import <ImageIO/ImageIO.h>
#include <stdbool.h>
#include <stdio.h>

static bool present(id value) {
    return value != nil && value != NSNull.null;
}

static CGPoint point(NSArray *value) {
    return CGPointMake([value[0] doubleValue], [value[1] doubleValue]);
}

static CGRect rect(NSArray *value) {
    return CGRectMake([value[0] doubleValue], [value[1] doubleValue],
                      [value[2] doubleValue], [value[3] doubleValue]);
}

static CGColorRef color(NSArray *value) {
    return CGColorCreateSRGB([value[0] doubleValue], [value[1] doubleValue],
                            [value[2] doubleValue], [value[3] doubleValue]);
}

static void fill(CGContextRef ctx, CGRect box, NSArray *value) {
    CGColorRef paint = color(value);
    CGContextSetFillColorWithColor(ctx, paint);
    CGContextFillRect(ctx, box);
    CGColorRelease(paint);
}

static NSURL *file_url(const char *path) {
    return [NSURL fileURLWithFileSystemRepresentation:path isDirectory:NO relativeToURL:nil];
}

static CGPDFDocumentRef pdf(NSURL *url) {
    CGPDFDocumentRef document = CGPDFDocumentCreateWithURL((__bridge CFURLRef)url);
    if (document && !CGPDFDocumentIsUnlocked(document)) {
        CGPDFDocumentRelease(document);
        return NULL;
    }
    return document;
}

size_t note_pdf_pages(const char *path) {
    @autoreleasepool {
        CGPDFDocumentRef document = pdf(file_url(path));
        if (!document) return 0;
        size_t pages = CGPDFDocumentGetNumberOfPages(document);
        CGPDFDocumentRelease(document);
        return pages;
    }
}

bool note_pdf_size(const char *path, size_t number, double *size) {
    @autoreleasepool {
        CGPDFDocumentRef document = pdf(file_url(path));
        if (!document) return false;
        CGPDFPageRef page = CGPDFDocumentGetPage(document, number);
        if (page) {
            CGRect box = CGPDFPageGetBoxRect(page, kCGPDFCropBox);
            bool rotated = CGPDFPageGetRotationAngle(page) % 180 != 0;
            size[0] = rotated ? box.size.height : box.size.width;
            size[1] = rotated ? box.size.width : box.size.height;
        }
        CGPDFDocumentRelease(document);
        return page != NULL;
    }
}

static void paper(CGContextRef ctx, CGRect box, NSDictionary *page) {
    fill(ctx, box, page[@"paper"]);
    NSString *rule = page[@"rule"];
    if ([rule isEqualToString:@"plain"]) return;
    CGContextSetRGBStrokeColor(ctx, .62, .67, .72, .55);
    CGContextSetRGBFillColor(ctx, .62, .67, .72, .65);
    CGContextSetLineWidth(ctx, .45);
    CGFloat spacing = [rule isEqualToString:@"ruled"] ? 24 : 18;
    for (CGFloat y = spacing; y < box.size.height; y += spacing) {
        if ([rule isEqualToString:@"dots"]) {
            for (CGFloat x = spacing; x < box.size.width; x += spacing) {
                CGContextFillEllipseInRect(ctx, CGRectMake(x - .65, y - .65, 1.3, 1.3));
            }
        } else {
            CGContextMoveToPoint(ctx, 0, y);
            CGContextAddLineToPoint(ctx, box.size.width, y);
        }
    }
    if ([rule isEqualToString:@"grid"]) {
        for (CGFloat x = spacing; x < box.size.width; x += spacing) {
            CGContextMoveToPoint(ctx, x, 0);
            CGContextAddLineToPoint(ctx, x, box.size.height);
        }
    }
    CGContextStrokePath(ctx);
}

static bool background(CGContextRef ctx, CGRect box, NSDictionary *asset, NSMutableDictionary *cache) {
    NSString *name = asset[@"path"];
    id cached = cache[name];
    if (!cached) {
        CGPDFDocumentRef document = pdf([NSURL fileURLWithPath:name]);
        if (!document) return false;
        cached = CFBridgingRelease(document);
        cache[name] = cached;
    }
    CGPDFPageRef page = CGPDFDocumentGetPage((__bridge CGPDFDocumentRef)cached, [asset[@"page"] unsignedIntegerValue]);
    if (!page) return false;
    CGContextSaveGState(ctx);
    CGContextClipToRect(ctx, box);
    CGContextConcatCTM(ctx, CGPDFPageGetDrawingTransform(page, kCGPDFCropBox, box, 0, true));
    CGContextDrawPDFPage(ctx, page);
    CGContextRestoreGState(ctx);
    return true;
}

static CGPoint ink_segment(CGContextRef ctx, NSDictionary *segment) {
    CGPoint end = point(segment[@"end"]);
    if (present(segment[@"controls"])) {
        NSArray *controls = segment[@"controls"];
        CGPoint a = point(controls[0]), b = point(controls[1]);
        CGContextAddCurveToPoint(ctx, a.x, a.y, b.x, b.y, end.x, end.y);
    } else {
        CGContextAddLineToPoint(ctx, end.x, end.y);
    }
    return end;
}

static void ink(CGContextRef ctx, NSDictionary *mark) {
    NSArray *paint = mark[@"color"], *dash = mark[@"dash"], *segments = mark[@"segments"];
    CGFloat red = [paint[0] doubleValue], green = [paint[1] doubleValue], blue = [paint[2] doubleValue];
    CGFloat alpha = [paint[3] doubleValue], width = [mark[@"width"] doubleValue];
    if ([mark[@"highlight"] boolValue]) CGContextSetBlendMode(ctx, kCGBlendModeMultiply);
    CGContextSetLineCap(ctx, kCGLineCapRound);
    CGContextSetLineJoin(ctx, kCGLineJoinRound);
    CGFloat pattern[32];
    NSUInteger count = MIN(dash.count, sizeof(pattern) / sizeof(pattern[0]));
    for (NSUInteger i = 0; i < count; i++) pattern[i] = [dash[i] doubleValue];
    if (count) CGContextSetLineDash(ctx, 0, pattern, count);
    CGPoint start = point(mark[@"start"]);
    if (!segments.count) {
        CGContextSetRGBFillColor(ctx, red, green, blue, alpha);
        CGContextFillEllipseInRect(ctx, CGRectMake(start.x - width/2, start.y - width/2, width, width));
        return;
    }
    CGFloat initial = [segments[0][@"weight"] doubleValue];
    CGFloat initialOpacity = [segments[0][@"opacity"] doubleValue];
    bool varying = false;
    for (NSDictionary *segment in segments) {
        if (fabs([segment[@"weight"] doubleValue] - initial) > .001 ||
            fabs([segment[@"opacity"] doubleValue] - initialOpacity) > .001) varying = true;
    }
    if (present(mark[@"fill"])) {
        CGColorRef paint = color(mark[@"fill"]);
        CGContextSetFillColorWithColor(ctx, paint);
        CGColorRelease(paint);
        CGContextMoveToPoint(ctx, start.x, start.y);
        for (NSDictionary *segment in segments) ink_segment(ctx, segment);
        CGContextClosePath(ctx);
        CGContextFillPath(ctx);
    }
    if (varying) {
        CGContextSetAlpha(ctx, alpha);
        CGContextBeginTransparencyLayer(ctx, NULL);
        for (NSDictionary *segment in segments) {
            CGContextSetRGBStrokeColor(ctx, red, green, blue, [segment[@"opacity"] doubleValue]);
            CGContextSetLineWidth(ctx, width * [segment[@"weight"] doubleValue]);
            CGContextMoveToPoint(ctx, start.x, start.y);
            start = ink_segment(ctx, segment);
            CGContextStrokePath(ctx);
        }
        CGContextEndTransparencyLayer(ctx);
    } else {
        CGContextSetRGBStrokeColor(ctx, red, green, blue, alpha * initialOpacity);
        CGContextSetLineWidth(ctx, width * initial);
        CGContextMoveToPoint(ctx, start.x, start.y);
        for (NSDictionary *segment in segments) ink_segment(ctx, segment);
        CGContextStrokePath(ctx);
    }
}

static CGRect positioned(CGContextRef ctx, NSDictionary *mark) {
    CGRect box = rect(mark[@"rect"]);
    CGContextTranslateCTM(ctx, CGRectGetMidX(box), CGRectGetMidY(box));
    CGContextRotateCTM(ctx, [mark[@"rotation"] doubleValue]);
    CGContextTranslateCTM(ctx, -box.size.width / 2, -box.size.height / 2);
    return (CGRect){CGPointZero, box.size};
}

static bool image(CGContextRef ctx, NSDictionary *mark) {
    NSURL *url = [NSURL fileURLWithPath:mark[@"path"]];
    CGImageSourceRef source = CGImageSourceCreateWithURL((__bridge CFURLRef)url, NULL);
    if (!source) return false;
    CGImageRef image = CGImageSourceCreateImageAtIndex(source, 0, NULL);
    CFRelease(source);
    if (!image) return false;
    CGRect box = positioned(ctx, mark);
    CGContextClipToRect(ctx, box);
    CGContextTranslateCTM(ctx, 0, box.size.height);
    CGContextScaleCTM(ctx, 1, -1);
    if (present(mark[@"crop"])) {
        CGRect crop = rect(mark[@"crop"]);
        if ([mark[@"normalized_crop"] boolValue]) {
            CGFloat w = CGImageGetWidth(image), h = CGImageGetHeight(image);
            crop = CGRectMake(crop.origin.x * w, crop.origin.y * h,
                              crop.size.width * w, crop.size.height * h);
        }
        CGFloat sx = box.size.width / crop.size.width, sy = box.size.height / crop.size.height;
        CGFloat height = CGImageGetHeight(image);
        box = CGRectMake(-crop.origin.x * sx, (crop.origin.y + crop.size.height - height) * sy,
                         CGImageGetWidth(image) * sx, height * sy);
    }
    CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
    CGContextDrawImage(ctx, box, image);
    CGImageRelease(image);
    return true;
}

static void draw_outline(CGContextRef ctx, NSDictionary *mark) {
    CGColorRef paint = color(mark[@"color"]);
    CGContextSetFillColorWithColor(ctx, paint);
    CGColorRelease(paint);
    for (NSDictionary *command in mark[@"commands"]) {
        NSArray *points = command[@"points"];
        switch ([command[@"kind"] unsignedIntValue]) {
            case 0: { CGPoint p = point(points[0]); CGContextMoveToPoint(ctx, p.x, p.y); break; }
            case 1: { CGPoint p = point(points[0]); CGContextAddLineToPoint(ctx, p.x, p.y); break; }
            case 2: {
                CGPoint a = point(points[0]), b = point(points[1]);
                CGContextAddQuadCurveToPoint(ctx, a.x, a.y, b.x, b.y); break;
            }
            case 3: {
                CGPoint a = point(points[0]), b = point(points[1]), c = point(points[2]);
                CGContextAddCurveToPoint(ctx, a.x, a.y, b.x, b.y, c.x, c.y); break;
            }
            case 4: CGContextClosePath(ctx); break;
        }
    }
    CGContextFillPath(ctx);
}

static bool equation(CGContextRef ctx, NSDictionary *mark, NSMutableDictionary *cache) {
    CGRect box = positioned(ctx, mark);
    CGContextTranslateCTM(ctx, 0, box.size.height);
    CGContextScaleCTM(ctx, 1, -1);
    return background(ctx, box, @{@"path": mark[@"path"], @"page": @1}, cache);
}

static NSMutableDictionary *text_attrs(NSString *name, CGFloat size, NSArray *paint) {
    CTFontRef font = CTFontCreateWithName((__bridge CFStringRef)name, size, NULL);
    CGColorRef rgb = color(paint);
    return [@{(__bridge NSString *)kCTFontAttributeName: CFBridgingRelease(font),
              (__bridge NSString *)kCTForegroundColorAttributeName: CFBridgingRelease(rgb)} mutableCopy];
}

static NSAttributedString *attributed_text(NSDictionary *mark) {
    NSString *contents = mark[@"text"];
    NSString *font = mark[@"font"];
    NSNumber *size = mark[@"size"];
    NSArray *paint = mark[@"color"];
    NSMutableAttributedString *attributed = [[NSMutableAttributedString alloc] initWithString:contents
        attributes:text_attrs(font, size.doubleValue, paint)];
    for (NSDictionary *run in mark[@"runs"]) {
        NSArray *range = run[@"range"];
        NSRange span = NSMakeRange([range[0] unsignedIntegerValue], [range[1] unsignedIntegerValue]);
        if (span.location > contents.length || span.length > contents.length - span.location) continue;
        NSMutableDictionary *attributes = text_attrs(
            present(run[@"font"]) ? run[@"font"] : font,
            present(run[@"size"]) ? [run[@"size"] doubleValue] : size.doubleValue,
            present(run[@"color"]) ? run[@"color"] : paint
        );
        if ([run[@"underline"] boolValue]) attributes[(__bridge NSString *)kCTUnderlineStyleAttributeName] = @1;
        if ([run[@"strike"] boolValue]) attributes[@"NSStrikethrough"] = @1;
        if (present(run[@"baseline"])) attributes[(__bridge NSString *)kCTBaselineOffsetAttributeName] = run[@"baseline"];
        [attributed addAttributes:attributes range:span];
    }
    return attributed;
}

static CTFrameRef text_frame(NSAttributedString *attributed, CGRect box, NSDictionary *mark) CF_RETURNS_RETAINED;
static CTFrameRef text_frame(NSAttributedString *attributed, CGRect box, NSDictionary *mark) {
    CGPathRef path = CGPathCreateWithRect(box, NULL);
    CTFramesetterRef setter = CTFramesetterCreateWithAttributedString((__bridge CFAttributedStringRef)attributed);
    CFIndex start = [mark[@"start"] integerValue];
    CTFrameRef frame = CTFramesetterCreateFrame(setter, CFRangeMake(start, 0), path, NULL);
    CFRelease(setter);
    CGPathRelease(path);
    return frame;
}

NSInteger note_text_visible(const uint8_t *data, size_t size) {
    @autoreleasepool {
        NSData *bytes = [NSData dataWithBytesNoCopy:(void *)data length:size freeWhenDone:NO];
        NSDictionary *mark = [NSJSONSerialization JSONObjectWithData:bytes options:0 error:NULL];
        if (!mark) return -1;
        CGSize dimensions = rect(mark[@"rect"]).size;
        CTFrameRef frame = text_frame(attributed_text(mark), (CGRect){CGPointZero, dimensions}, mark);
        NSInteger visible = CTFrameGetVisibleStringRange(frame).length;
        CFRelease(frame);
        return visible;
    }
}

static void text(CGContextRef ctx, NSDictionary *mark) {
    CGRect box = positioned(ctx, mark);
    if (present(mark[@"fill"])) fill(ctx, box, mark[@"fill"]);
    if (![mark[@"text"] length]) return;
    CGContextClipToRect(ctx, box);
    CGContextTranslateCTM(ctx, 0, box.size.height);
    CGContextScaleCTM(ctx, 1, -1);
    CGContextSetTextMatrix(ctx, CGAffineTransformIdentity);
    CTFrameRef frame = text_frame(attributed_text(mark), box, mark);
    CTFrameDraw(frame, ctx);
    CFRelease(frame);
}

bool note_write_pdf(const uint8_t *data, size_t size, const char *path,
                    char *error, size_t error_len) {
    @autoreleasepool {
        @try {
            NSData *bytes = [NSData dataWithBytesNoCopy:(void *)data length:size freeWhenDone:NO];
            NSError *decode_error = nil;
            NSDictionary *scene = [NSJSONSerialization JSONObjectWithData:bytes options:0 error:&decode_error];
            if (!scene) {
                snprintf(error, error_len, "%s", decode_error.localizedDescription.UTF8String);
                return false;
            }
            CGContextRef ctx = CGPDFContextCreateWithURL((__bridge CFURLRef)file_url(path), NULL, NULL);
            if (!ctx) {
                snprintf(error, error_len, "Could not create PDF output");
                return false;
            }
            NSMutableDictionary *cache = [NSMutableDictionary dictionary];
            bool ok = true;
            for (NSDictionary *page in scene[@"pages"]) {
                CGPoint dim = point(page[@"size"]);
                CGRect box = CGRectMake(0, 0, dim.x, dim.y);
                NSData *box_data = [NSData dataWithBytes:&box length:sizeof(box)];
                CGPDFContextBeginPage(ctx, (__bridge CFDictionaryRef)@{(__bridge NSString *)kCGPDFContextMediaBox: box_data});
                paper(ctx, box, page);
                if (present(page[@"background"])) ok = background(ctx, box, page[@"background"], cache);
                CGContextTranslateCTM(ctx, 0, dim.y);
                CGContextScaleCTM(ctx, 1, -1);
                for (NSDictionary *mark in page[@"marks"]) {
                    if (!ok) break;
                    CGContextSaveGState(ctx);
                    NSString *kind = mark[@"type"];
                    if ([kind isEqualToString:@"ink"]) ink(ctx, mark);
                    if ([kind isEqualToString:@"image"]) ok = image(ctx, mark);
                    if ([kind isEqualToString:@"card"]) paper(ctx, positioned(ctx, mark), mark);
                    if ([kind isEqualToString:@"outline"]) draw_outline(ctx, mark);
                    if ([kind isEqualToString:@"equation"]) ok = equation(ctx, mark, cache);
                    if ([kind isEqualToString:@"text"]) text(ctx, mark);
                    CGContextRestoreGState(ctx);
                }
                CGPDFContextEndPage(ctx);
                if (!ok) break;
            }
            CGPDFContextClose(ctx);
            CGContextRelease(ctx);
            if (!ok) snprintf(error, error_len, "An imported PDF page or image could not be drawn");
            return ok;
        } @catch (NSException *exception) {
            snprintf(error, error_len, "%s", exception.reason.UTF8String);
            return false;
        }
    }
}
