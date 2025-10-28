#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include "timers.hpp"
#include "kernels.hpp"
#include "cifar10_loader.hpp"

#ifndef CPU_ONLY
  #include <cuda_runtime.h>
  #define CUDA_OK(x) do { auto e=(x); if(e!=cudaSuccess){ \
    std::cerr<<"CUDA error "<<cudaGetErrorString(e)<<"\n"; exit(1);} } while(0)
#endif

struct Stats { float cpu_ms=0, gpu_ms=0; float speedup() const { return cpu_ms / std::max(1e-6f,gpu_ms); } };

static Stats bench_single(const cv::Mat& rgb)
{
  const int W = rgb.cols, H = rgb.rows;

  // ===== CPU baseline (OpenCV) =====
  auto t0 = cv::getTickCount();

  cv::Mat gray_cpu, blur_cpu, sobel_cpu, sharp_cpu, smooth_cpu;
  cv::cvtColor(rgb, gray_cpu, cv::COLOR_RGB2GRAY);
  cv::blur(gray_cpu, blur_cpu, {3,3});

  cv::Mat gx, gy, mag;
  cv::Sobel(gray_cpu, gx, CV_32F, 1, 0, 3);
  cv::Sobel(gray_cpu, gy, CV_32F, 0, 1, 3);
  cv::magnitude(gx, gy, mag);
  mag.convertTo(sobel_cpu, CV_8U);

  // Unsharp
  float alpha = 1.0f;
  cv::Mat gray_f, blur_f, sharp_f;
  gray_cpu.convertTo(gray_f, CV_32F);
  cv::blur(gray_f, blur_f, {3,3});
  sharp_f = gray_f + alpha*(gray_f - blur_f);
  sharp_f.convertTo(sharp_cpu, CV_8U);

  cv::bilateralFilter(gray_cpu, smooth_cpu, 5, 25.0, 2.0);

  double cpu_ms = (cv::getTickCount()-t0) * 1000.0 / cv::getTickFrequency();

  // ===== “GPU” path =====
  float gpu_ms = 0.0f;
  cv::Mat gray(H,W,CV_8U), sobel(H,W,CV_8U), sharp(H,W,CV_8U), smooth(H,W,CV_8U);

#ifndef CPU_ONLY
  // ---- Real CUDA on your NVIDIA PC ----
  unsigned char *d_rgb=nullptr, *d_gray=nullptr, *d_sobel=nullptr, *d_sharp=nullptr, *d_smooth=nullptr;
  CUDA_OK(cudaMalloc(&d_rgb,   W*H*3));
  CUDA_OK(cudaMalloc(&d_gray,  W*H));
  CUDA_OK(cudaMalloc(&d_sobel, W*H));
  CUDA_OK(cudaMalloc(&d_sharp, W*H));
  CUDA_OK(cudaMalloc(&d_smooth,W*H));
  CUDA_OK(cudaMemcpy(d_rgb, rgb.data, W*H*3, cudaMemcpyHostToDevice));

  cudaStream_t s{};  // default stream
  CudaTimer tg; tg.tic(s);

  launch_grayscale_u8(d_rgb, d_gray, W, H, s);
  launch_sobel_u8(d_gray, d_sobel, W, H, s);
  launch_unsharp_u8(d_gray, d_sharp, W, H, 1.0f, s);
  launch_adaptive_u8(d_gray, d_smooth, W, H, 2.0f, 25.0f, s);

  gpu_ms = tg.toc(s);
  CUDA_OK(cudaDeviceSynchronize());

  CUDA_OK(cudaMemcpy(gray.data,   d_gray,   W*H, cudaMemcpyDeviceToHost));
  CUDA_OK(cudaMemcpy(sobel.data,  d_sobel,  W*H, cudaMemcpyDeviceToHost));
  CUDA_OK(cudaMemcpy(sharp.data,  d_sharp,  W*H, cudaMemcpyDeviceToHost));
  CUDA_OK(cudaMemcpy(smooth.data, d_smooth, W*H, cudaMemcpyDeviceToHost));

  cudaFree(d_rgb); cudaFree(d_gray); cudaFree(d_sobel); cudaFree(d_sharp); cudaFree(d_smooth);

#else
  // ---- CPU_ONLY: call the same API but they run on CPU (kernels_cpu.cpp) ----
  auto t1 = cv::getTickCount();
  launch_grayscale_u8(rgb.data, gray.data,  W, H);
  launch_sobel_u8    (gray.data, sobel.data, W, H);
  launch_unsharp_u8  (gray.data, sharp.data, W, H, 1.0f);
  launch_adaptive_u8 (gray.data, smooth.data, W, H, 2.0f, 25.0f);
  gpu_ms = float((cv::getTickCount()-t1) * 1000.0 / cv::getTickFrequency()); // pipeline time on CPU
#endif

  // Save once so you can eyeball output
  cv::imwrite("out_gray.png",   gray);
  cv::imwrite("out_edges.png",  sobel);
  cv::imwrite("out_sharp.png",  sharp);
  cv::imwrite("out_smooth.png", smooth);

  // quick sanity
  auto diff = cv::norm(gray_cpu, gray, cv::NORM_INF);
  std::cout << "Gray max-abs diff vs CPU: " << diff << "\n";

  return Stats{float(cpu_ms), gpu_ms};
}

int main(int argc, char** argv)
{
  if(argc<2){
    std::cout << "Usage:\n"
              << "  ./gpu_cv <image_path>\n"
              << "  ./gpu_cv --cifar data_batch_1.bin [N]\n";
    return 0;
  }

  if(std::string(argv[1]) == "--cifar"){
    std::string path = argv[2];
    int N = (argc>=4) ? std::stoi(argv[3]) : 1000;
    auto imgs = load_cifar10_bin(path, N);
    if(imgs.empty()){ std::cerr<<"Failed to load CIFAR.\n"; return 1; }

    double total_cpu=0, total_gpu=0;
    for(size_t i=0;i<imgs.size();++i){
      cv::Mat rgb(imgs[i].h, imgs[i].w, CV_8UC3, imgs[i].data.data());
      auto st = bench_single(rgb);
      total_cpu += st.cpu_ms; total_gpu += st.gpu_ms;
      if(i==0) std::cout<<"Saved outputs for image 0.\n";
    }
    std::cout<<"CIFAR-10 "<<imgs.size()<<" imgs | CPU: "<<total_cpu<<" ms | GPU-path: "<<total_gpu<<" ms | speedup "<<(total_cpu/total_gpu)<<"x\n";
    return 0;
  }

  cv::Mat bgr = cv::imread(argv[1], cv::IMREAD_COLOR);
  if(bgr.empty()){ std::cerr<<"Cannot read image.\n"; return 1; }
  cv::Mat rgb; cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);

  auto st = bench_single(rgb);
  std::cout<<"Single image CPU: "<<st.cpu_ms<<" ms, GPU-path: "<<st.gpu_ms<<" ms, speedup: "<<st.speedup()<<"x\n";
  return 0;
}
