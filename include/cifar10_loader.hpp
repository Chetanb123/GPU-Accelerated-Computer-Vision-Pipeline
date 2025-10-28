#pragma once
#include <string>
#include <vector>

struct ImageU8 { int w, h, c; std::vector<unsigned char> data; }; // HWC
// Load up to N images from CIFAR-10 binary batch file (32x32x3)
std::vector<ImageU8> load_cifar10_bin(const std::string& path, int max_images=1000);
