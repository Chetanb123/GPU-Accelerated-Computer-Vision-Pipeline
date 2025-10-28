#include "cifar10_loader.hpp"
#include <fstream>

std::vector<ImageU8> load_cifar10_bin(const std::string& path, int max_images){
  std::ifstream f(path, std::ios::binary);
  std::vector<ImageU8> out;
  if(!f) return out;
  const int W=32,H=32,C=3; const int rec = 1 + W*H*C;
  for(int i=0;i<max_images;++i){
    unsigned char lbl; if(!f.read((char*)&lbl,1)) break;
    std::vector<unsigned char> buf(W*H*C);
    if(!f.read((char*)buf.data(), W*H*C)) break;
    std::vector<unsigned char> hwc(W*H*C);
    for(int p=0;p<W*H;++p){
      hwc[3*p+0] = buf[p];
      hwc[3*p+1] = buf[p + W*H];
      hwc[3*p+2] = buf[p + 2*W*H];
    }
    out.push_back(ImageU8{W,H,C,std::move(hwc)});
  }
  return out;
}
