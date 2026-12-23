#include "data_loader.hpp"
#include "ast.hpp"

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include <algorithm>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace sel2metal::detail {

namespace fs = std::filesystem;

std::pair<TensorData, TensorData> decode_images_platform(
    const std::vector<std::pair<int, fs::path>>& files,
    int target_w,
    int target_h,
    const std::string& mode) {
  @autoreleasepool {
    std::vector<CGImageRef> cg_imgs;
    cg_imgs.reserve(files.size());
    bool all_monochrome = true;

    auto release_all = [&]() {
      for (CGImageRef im : cg_imgs) {
        if (im) CGImageRelease(im);
      }
      cg_imgs.clear();
    };

    try {
      for (const auto& [label, fpath] : files) {
        (void)label;
        NSString* ns_path = [NSString stringWithUTF8String:fpath.string().c_str()];
        NSURL* url = [NSURL fileURLWithPath:ns_path];
        CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
        if (!src) {
          throw RefuseError("images: failed to open '" + fpath.string() + "'");
        }
        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
        CFRelease(src);
        if (!img) {
          throw RefuseError("images: failed to decode '" + fpath.string() + "'");
        }
        cg_imgs.push_back(img);
        CGColorSpaceRef cs = CGImageGetColorSpace(img);
        if (!cs || CGColorSpaceGetModel(cs) != kCGColorSpaceModelMonochrome) {
          all_monochrome = false;
        }
      }

      std::string eff_mode = mode;
      if (eff_mode.empty()) {
        eff_mode = all_monochrome ? "gray" : "rgb";
      }
      if (eff_mode != "gray" && eff_mode != "rgb") {
        throw RefuseError("images(path, size, mode): mode must be \"gray\" or \"rgb\"");
      }

      int W = target_w > 0 ? target_w : static_cast<int>(CGImageGetWidth(cg_imgs[0]));
      int H = target_h > 0 ? target_h : static_cast<int>(CGImageGetHeight(cg_imgs[0]));
      const size_t N = cg_imgs.size();

      TensorData x_td;
      TensorData y_td;
      y_td.shape = {static_cast<int64_t>(N)};
      y_td.values.resize(N);

      if (eff_mode == "gray") {
        x_td.shape = {static_cast<int64_t>(N), static_cast<int64_t>(H), static_cast<int64_t>(W)};
        x_td.values.resize(N * static_cast<size_t>(H) * static_cast<size_t>(W), 0.0);
        CGColorSpaceRef gray_cs = CGColorSpaceCreateDeviceGray();
        std::vector<uint8_t> buf(static_cast<size_t>(H) * static_cast<size_t>(W), 0);

        for (size_t i = 0; i < N; ++i) {
          std::fill(buf.begin(), buf.end(), 0);
          CGContextRef ctx = CGBitmapContextCreate(buf.data(), static_cast<size_t>(W),
                                                   static_cast<size_t>(H), 8,
                                                   static_cast<size_t>(W), gray_cs,
                                                   kCGImageAlphaNone);
          if (!ctx) {
            CGColorSpaceRelease(gray_cs);
            throw RefuseError("images: CGBitmapContextCreate (gray) failed");
          }
          CGContextSetInterpolationQuality(ctx, kCGInterpolationMedium);
          CGContextDrawImage(ctx, CGRectMake(0, 0, W, H), cg_imgs[i]);
          CGContextRelease(ctx);

          size_t base = i * static_cast<size_t>(H) * static_cast<size_t>(W);
          for (size_t p = 0; p < buf.size(); ++p) {
            x_td.values[base + p] = static_cast<double>(buf[p]) / 255.0;
          }
          y_td.values[i] = static_cast<double>(files[i].first);
        }
        CGColorSpaceRelease(gray_cs);
      } else {
        x_td.shape = {static_cast<int64_t>(N), static_cast<int64_t>(H), static_cast<int64_t>(W), 3};
        x_td.values.resize(N * static_cast<size_t>(H) * static_cast<size_t>(W) * 3, 0.0);
        CGColorSpaceRef rgb_cs = CGColorSpaceCreateDeviceRGB();
        std::vector<uint8_t> buf(static_cast<size_t>(H) * static_cast<size_t>(W) * 4, 0);
        uint32_t bitmap_info = static_cast<uint32_t>(kCGImageAlphaPremultipliedLast) |
                               static_cast<uint32_t>(kCGBitmapByteOrder32Big);

        for (size_t i = 0; i < N; ++i) {
          std::fill(buf.begin(), buf.end(), 0);
          CGContextRef ctx = CGBitmapContextCreate(
              buf.data(), static_cast<size_t>(W), static_cast<size_t>(H), 8,
              static_cast<size_t>(W) * 4, rgb_cs, bitmap_info);
          if (!ctx) {
            CGColorSpaceRelease(rgb_cs);
            throw RefuseError("images: CGBitmapContextCreate (rgb) failed");
          }
          CGContextSetInterpolationQuality(ctx, kCGInterpolationMedium);
          CGContextDrawImage(ctx, CGRectMake(0, 0, W, H), cg_imgs[i]);
          CGContextRelease(ctx);

          size_t base = i * static_cast<size_t>(H) * static_cast<size_t>(W) * 3;
          size_t npix = static_cast<size_t>(H) * static_cast<size_t>(W);
          for (size_t p = 0; p < npix; ++p) {
            x_td.values[base + p * 3 + 0] = static_cast<double>(buf[p * 4 + 0]) / 255.0;
            x_td.values[base + p * 3 + 1] = static_cast<double>(buf[p * 4 + 1]) / 255.0;
            x_td.values[base + p * 3 + 2] = static_cast<double>(buf[p * 4 + 2]) / 255.0;
          }
          y_td.values[i] = static_cast<double>(files[i].first);
        }
        CGColorSpaceRelease(rgb_cs);
      }

      release_all();
      return {std::move(x_td), std::move(y_td)};
    } catch (...) {
      release_all();
      throw;
    }
  }
}

}  // namespace sel2metal::detail
